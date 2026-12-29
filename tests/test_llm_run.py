import json
from pathlib import Path
import subprocess
import sys
import time
import signal


SCRIPT=Path(__file__).resolve().parents[1]/'tools/llm_run.py'

def command(directory,code):
    return [sys.executable,str(SCRIPT),'--provider','anthropic','--model','mock-model',
            '--label','Public fixture','--directory',str(directory),'--',
            sys.executable,'-c',code]


def record(directory):
    files=list(directory.glob('*.json'))
    return json.loads(files[0].read_text()) if files else None


def test_stdout_stderr_and_nonzero(tmp_path):
    p=subprocess.run(command(tmp_path,'import sys; print("secret output"); print("private error",file=sys.stderr); sys.exit(7)'),
                     capture_output=True,text=True)
    assert p.returncode==7 and p.stdout.strip()=='secret output' and p.stderr.strip()=='private error'
    r=record(tmp_path)
    assert r['pid']>0 and r['exit_code']==7 and r['state']=='failed'
    assert 'secret' not in json.dumps(r) and 'private error' not in json.dumps(r)
    assert 'command' not in r


def test_running_pid_and_forward_signal(tmp_path):
    p=subprocess.Popen(command(tmp_path,'import time; time.sleep(60)'),stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    try:
        for _ in range(100):
            r=record(tmp_path)
            if r and r['state']=='running': break
            time.sleep(.02)
        else: raise AssertionError('missing real running row')
        assert r['pid']>0
        p.send_signal(signal.SIGTERM)
        assert p.wait(timeout=5)==143
        r=record(tmp_path)
        assert r['state']=='failed' and r['exit_code']==143
    finally:
        if p.poll() is None: p.kill(); p.wait()


def test_completed_short_request(tmp_path):
    p=subprocess.run(command(tmp_path,'pass'),capture_output=True,text=True)
    assert p.returncode==0 and record(tmp_path)['state']=='finished'
