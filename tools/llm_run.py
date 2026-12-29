#!/usr/bin/env python3
"""Run an explicitly authorized local LLM CLI with lifecycle-only telemetry.

Child stdin/stdout/stderr and environment are inherited unchanged. Command,
input, output and environment are never serialized by this helper.
"""
import argparse
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time
import uuid

DEFAULT = Path.home()/'.cache/brain/llm-requests'
IDENT = re.compile(r'[A-Za-z0-9_.:-]{1,80}\Z')
PROVIDERS = {'anthropic':'claude', 'openai':'gpt', 'google':'agy', 'hermes':'hermes'}
TTL = 600
MAX = 256


def publish(directory, record):
    """Best effort; telemetry errors must not interfere with the CLI."""
    try:
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        path = directory/(record['id']+'.json')
        for old in directory.glob('*.json'):
            try:
                if re.fullmatch(r'[0-9a-f]{32}\.json',old.name) and not old.is_symlink() and time.time()-old.stat().st_mtime >= TTL:
                    old.unlink()
            except OSError:
                pass
        if not path.exists() and len(list(directory.glob('*.json'))) >= MAX:
            return
        with tempfile.NamedTemporaryFile(mode='w',dir=directory,prefix='.tmp-',delete=False) as f:
            temp = Path(f.name)
            json.dump(record,f,separators=(',',':'))
        try:
            os.replace(temp,path)
        finally:
            temp.unlink(missing_ok=True)
    except OSError:
        pass


def run(command, provider, model, label, directory=DEFAULT, heartbeat=20.0):
    if not IDENT.fullmatch(provider) or not IDENT.fullmatch(model) or not (1<=len(label)<=80 and label.isprintable()):
        raise ValueError('invalid public provider/model/label')
    if not command: raise ValueError('missing child command')
    provider=provider.lower()
    started=time.time()
    record=dict(version=2,id=uuid.uuid4().hex,family=PROVIDERS.get(provider,'local'),
                provider=provider,kind='cli',label=label,model=model,
                state='running',started=started,updated=started,pid=None,exit_code=None)
    child=None
    received=[]
    old_handlers={}
    def forward(sig, frame):
        received.append(sig)
        if child is not None and child.poll() is None:
            try: child.send_signal(sig)
            except ProcessLookupError: pass
    for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
        old_handlers[sig]=signal.signal(sig,forward)
    try:
        try:
            # Do not publish a running row until the child actually starts.
            child=subprocess.Popen(command)
        except OSError:
            record.update(state='failed',updated=time.time(),exit_code=127)
            publish(Path(directory),record)
            print('LLM CLI could not be launched',file=sys.stderr)
            return 127
        record.update(pid=child.pid,updated=time.time())
        publish(Path(directory),record)
        if received:
            forward(received[-1], None)
        while True:
            try:
                rc=child.wait(timeout=heartbeat)
                break
            except subprocess.TimeoutExpired:
                # Poll proves child liveness, not output/file activity.
                if child.poll() is None:
                    record.update(updated=time.time())
                    publish(Path(directory),record)
        code=rc if rc>=0 else 128-rc
        record.update(state='finished' if code==0 else 'failed',updated=time.time(),exit_code=code)
        publish(Path(directory),record)
        return code
    finally:
        for sig,handler in old_handlers.items():
            signal.signal(sig,handler)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--provider',required=True,help='Actual provider, e.g. anthropic, google, openai, local')
    p.add_argument('--model',required=True,help='Actual selected model; do not guess')
    p.add_argument('--label',required=True,help='Short public task label; never a prompt or private content')
    p.add_argument('--directory',type=Path,default=DEFAULT,help=argparse.SUPPRESS)
    p.add_argument('command',nargs=argparse.REMAINDER)
    a=p.parse_args()
    command=a.command[1:] if a.command[:1]==['--'] else a.command
    try: return run(command,a.provider,a.model,a.label,a.directory)
    except ValueError as exc: p.error(str(exc))


if __name__=='__main__':
    sys.exit(main())
