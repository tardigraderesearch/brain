#!/usr/bin/env python3
"""Launch an isolated live-data server and assert startup/RSS budgets.

Usage: python tools/check_startup.py [--seconds 90] [--port 8804]
Set BRAIN_STARTUP_PROFILE to retain per-stage allocation snapshots separately.
Does not restart or alter the installed service.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.request


def rss_tree(pid):
    total = 0
    try:
        total += int(Path(f'/proc/{pid}/statm').read_text().split()[1]) * os.sysconf('SC_PAGE_SIZE')
        for task in Path(f'/proc/{pid}/task').iterdir():
            for child in (task / 'children').read_text().split():
                total += rss_tree(int(child))
    except (OSError, ValueError):
        pass
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=float, default=90)
    parser.add_argument('--port', type=int, default=8804)
    args = parser.parse_args()
    start = time.monotonic()
    process = subprocess.Popen([sys.executable, 'brain.py', '--port', str(args.port)],
                               cwd=Path(__file__).resolve().parents[1], start_new_session=True)
    first = None
    peak = 0
    data = {}
    failures = 0
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        while time.monotonic() - start < args.seconds:
            if process.poll() is not None:
                raise RuntimeError('server exited')
            peak = max(peak, rss_tree(process.pid))
            try:
                with opener.open(f'http://127.0.0.1:{args.port}/api/brain', timeout=1) as response:
                    data = json.load(response)
                if first is None and len(data['nodes']) > 1000:
                    first = time.monotonic() - start
                    print(json.dumps(dict(first_graph_s=round(first, 2), nodes=len(data['nodes']))), flush=True)
            except OSError:
                if first is not None:
                    failures += 1
            time.sleep(.2)
        print(json.dumps(dict(first_graph_s=first, nodes=len(data.get('nodes', [])),
                              agents=len(data.get('agents', [])), tree_peak_rss_mib=round(peak / 2**20, 1),
                              errors=data.get('errors'), endpoint_failures=failures)), flush=True)
        assert first is not None and first < 45, 'first graph exceeded 45s'
        assert peak < 800 * 2**20, 'process tree exceeded 800 MiB'
        assert failures == 0
    finally:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait()


if __name__ == '__main__':
    main()
