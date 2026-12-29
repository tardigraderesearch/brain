"""Explicit request lifecycle from instrumented short-lived local LLM callers."""
import json
import math
import os
import stat
from pathlib import Path
import re

FAMILY = {'claude': ('anthropic', '#FF8A00'), 'gpt': ('openai', '#FFFFFF'),
          'agy': ('google', '#2F8BFF'), 'hermes': ('hermes', '#FFD400'),
          'local': ('local', '#FFFFFF')}
PROVIDERS = {'anthropic':'claude','openai':'gpt','google':'agy','hermes':'hermes'}
KINDS = {'lookup': 'Listen · Quick lookup', 'question': 'Listen · Question', 'call': 'Listen · Conversation'}
TTL = 600
MAX = 256
UUID = re.compile(r'[0-9a-f]{32}\Z')
MODEL = re.compile(r'[A-Za-z0-9_.:-]{1,80}\Z')


# Only a caller that redirected its actual Claude CLI stdout to stream.jsonl
# supplies this evidence. Never search for transcripts or persist stream bytes.
# Tool names and completed outcomes only; no arguments, text, paths or results.
_STREAM_TOOLS = frozenset(('Read','Grep','Glob','Bash','Edit','Write','MultiEdit',
                          'NotebookEdit','Agent','Task','WebFetch','WebSearch',
                          'TodoWrite','TaskCreate','TaskUpdate','AskUserQuestion'))
_STREAM_BUDGET = 1024 * 1024
_STREAM_LINE = 256 * 1024

def _process_started(proc):
    try:
        boot = next(float(line.split()[1]) for line in (proc.parent/'stat').read_text().splitlines()
                    if line.startswith('btime '))
        fields = (proc/'stat').read_text().rsplit(')',1)[1].split()
        if fields[0]=='Z': return None
        return boot + float(fields[19])/os.sysconf('SC_CLK_TCK')
    except (OSError, ValueError, IndexError, StopIteration):
        return None

class StreamProgress:
    def __init__(self):
        self.identity = None
        self.offset = 0
        self.skipping = False
        self.pending = {}
        self.completed = set()
        self.count = 0
        self.last_tool = None
        self.last_outcome = None
        self.last_evidence = None

    def observe(self, record, now, proc_root=Path('/proc')):
        proc = proc_root/str(record['pid'])
        began = _process_started(proc)
        # PID reuse must never read another job's output.
        if began is None or abs(began-record['started'])>5:
            return
        stdout = proc/'fd/1'
        try:
            if Path(os.readlink(stdout)).name != 'stream.jsonl': return
            fd = os.open(stdout, os.O_RDONLY|os.O_NONBLOCK)
            with os.fdopen(fd,'rb') as stream:
                st = os.fstat(stream.fileno())
                if not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid(): return
                identity = st.st_dev, st.st_ino
                if self.identity is not None and identity != self.identity: return
                self.identity = identity
                if st.st_size < self.offset: return  # never replay a rotated/truncated stream
                stream.seek(self.offset)
                budget = _STREAM_BUDGET
                while budget > 0:
                    start = stream.tell()
                    line = stream.readline(min(_STREAM_LINE,budget)+1)
                    if not line: break
                    budget -= len(line)
                    if not line.endswith(b'\n'):
                        if len(line)>_STREAM_LINE or self.skipping:
                            self.skipping = True
                            self.offset = stream.tell()
                            continue
                        # An incomplete normal-sized line is not evidence.
                        self.offset = start
                        break
                    self.offset = stream.tell()
                    if self.skipping or len(line)>_STREAM_LINE:
                        self.skipping = False
                        continue
                    self._metadata(line,now)
        except OSError:
            return

    def _metadata(self, line, now):
        try:
            data = json.loads(line)
            if not isinstance(data,dict) or data.get('type') not in ('assistant','user'): return
            msg = data.get('message')
            if not isinstance(msg,dict): return
            blocks = msg.get('content')
            if not isinstance(blocks,list): return
        except (ValueError,TypeError):
            return
        for block in blocks:
            if not isinstance(block,dict): continue
            if data['type']=='assistant' and block.get('type')=='tool_use':
                call, tool = block.get('id'), block.get('name')
                if isinstance(call,str) and len(call)<=128 and isinstance(tool,str) and tool in _STREAM_TOOLS:
                    if call not in self.completed and len(self.pending)<256 and len(self.completed)<4096: self.pending.setdefault(call,tool)
            elif data['type']=='user' and block.get('type')=='tool_result':
                call = block.get('tool_use_id')
                if not isinstance(call,str): continue
                tool = self.pending.pop(call,None)
                if tool is not None and call not in self.completed:
                    self.completed.add(call)
                    self.count += 1
                    self.last_tool = tool
                    self.last_outcome = 'failed' if block.get('is_error') is True else 'completed'
                    self.last_evidence = now


class Collector:
    def __init__(self, home=None):
        self.directory = Path(home or Path.home())/'.cache/brain/llm-requests'
        self.seen = set()
        self.streams = {}

    def poll(self, now):
        agents, receipts, errors = [], [], []
        live_receipts = set()
        active_streams = set()
        for path in sorted(self.directory.glob('*.json'))[:MAX]:
            try:
                if path.is_symlink() or path.stat().st_size > 2048:
                    raise ValueError
                r = json.loads(path.read_text())
                aid, family, kind, model, state = (r[k] for k in ('id','family','kind','model','state'))
                start, updated = r['started'], r['updated']
                version=r.get('version')
                if version not in (1,2) or not UUID.fullmatch(aid) or path.stem != aid or family not in FAMILY or not MODEL.fullmatch(model) or state not in ('running','finished','failed'):
                    raise ValueError
                if version == 1:
                    if family not in ('claude','gpt') or kind not in KINDS: raise ValueError
                    provider, color = FAMILY[family]
                    label, prefix = KINDS[kind], 'listen:'
                else:
                    provider, label = r['provider'], r['label']
                    if kind!='cli' or not MODEL.fullmatch(provider) or family!=PROVIDERS.get(provider,'local') or not isinstance(label,str) or not 1<=len(label)<=80 or not label.isprintable():
                        raise ValueError
                    rc=r['exit_code']
                    if (state=='running' and rc is not None) or (state!='running' and (type(rc)!=int or not 0<=rc<=255)) or (state=='finished' and rc!=0) or (state=='failed' and rc==0):
                        raise ValueError
                    color=FAMILY[family][1]
                    prefix='cli:'
                if any(type(x) not in (int,float) or not math.isfinite(x) for x in (start,updated)) or not 0 < start <= updated <= now+30:
                    raise ValueError
                pid = r.get('pid')
                if pid is not None and (type(pid) != int or pid <= 0): raise ValueError
                if version==2 and state=='running' and pid is None: raise ValueError
            except (OSError, ValueError, TypeError, KeyError):
                errors.append(dict(collector='requests', error='invalid request record'))
                continue
            if now-updated >= TTL: continue
            aid = prefix + aid
            if state != 'running':
                rid = 'request-result:' + aid
                live_receipts.add(rid)
                if rid not in self.seen:
                    receipts.append(dict(id=rid, t=updated, kind='request', level='ok' if state=='finished' else 'warn', outcome='Finished' if state=='finished' else 'Failed', text=label+' · '+model, agent_id=aid, lane_id=None, provider=provider, model=model, **({'exit_code':rc} if version==2 else {})))
                    self.seen.add(rid)
                continue
            # A heartbeat is liveness only. Actual observed CLI tool completion
            # metadata can advance the activity tile, but never a file path.
            progress = None
            if version==2 and provider=='anthropic' and family=='claude':
                active_streams.add(aid)
                progress = self.streams.setdefault(aid, StreamProgress())
                progress.observe(r,now)
            action = label
            evidence = start if version==2 else updated
            tool = None
            if progress and progress.last_evidence is not None:
                tool = progress.last_tool
                action = f'{tool} {progress.last_outcome} · {progress.count} tool results observed'
                evidence = progress.last_evidence
            agents.append(dict(id=aid, label=label, task=label, family=family, color=color, provider=provider, model=model, parent=None, status='working', state='working', state_reason='Local LLM request', action=action, started=start, task_started=start, last_evidence=evidence, liveness_at=updated, elapsed_s=max(0,now-start), cwd=None, pid=pid, last_tool=tool, target=None))
        self.seen.intersection_update(live_receipts)
        self.streams = {aid: p for aid,p in self.streams.items() if aid in active_streams}
        return dict(agents=agents, receipts=receipts, events=[], errors=errors)
