#!/usr/bin/env python3
"""Read only the reserved Claude Code quota pane using the built-in /usage screen.

Never infer a worker pane, never submit a model prompt, never keep raw text.
Only the normalized direct quota receipt is persisted; history is untouched.
"""
import argparse
from datetime import datetime, timedelta
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from zoneinfo import ZoneInfo

SESSION_NAME = re.compile(r'[A-Za-z0-9_.-]{1,64}\Z')  # exact, explicit, dedicated session only
HEADER = re.compile(r'^\s*Settings\s+Status\s+Config\s+Usage\s+Stats\s*$', re.M)
HEADINGS = re.compile(r'^\s*(Current week \(all models\)|Current week \(Fable\)|Current session)(?:\s*·[^\n]*)?\s*$', re.M | re.I)
RESET = re.compile(r'^\s*Resets\s+(?:(?P<month>[A-Z][a-z]{2})\s+(?P<day>\d{1,2})(?:,\s*(?P<year>\d{4}))?,?\s+)?(?P<hour>\d{1,2})(?::(?P<minute>\d{2}))?\s*(?P<ampm>am|pm)\s+\((?P<tz>[A-Za-z_+-]+(?:/[A-Za-z_+-]+)*)\)', re.M | re.I)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def reset_at(match, now):
    if match is None:
        return None
    tz = ZoneInfo(match['tz'])
    current = datetime.fromtimestamp(now, tz)
    hours = int(match['hour'])
    require(1 <= hours <= 12, 'invalid reset hour')
    hour = hours % 12 + (12 if match['ampm'].lower() == 'pm' else 0)
    minute = int(match['minute'] or 0)
    if match['month']:
        month = datetime.strptime(match['month'].title(), '%b').month
        day = int(match['day'])
        year = int(match['year']) if match['year'] else current.year
        target = datetime(year, month, day, hour, minute, tzinfo=tz)
        if not match['year'] and target < current - timedelta(days=1):
            target = target.replace(year=year+1)
    else:
        target = current.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if target <= current:
            target += timedelta(days=1)
    # If the screen reports an expired explicit reset, fail closed.
    require(now <= target.timestamp() <= now + 8*86400, 'reset outside expected window')
    return target.timestamp()


def parse(text, now):
    require(HEADER.search(text), 'not Claude Usage UI')
    text = text[HEADER.search(text).end():]
    matches = list(HEADINGS.finditer(text))
    windows = {}
    mapping = {'current week (all models)':'weekly','current week (fable)':'fable','current session':'five_hour'}
    for i, heading in enumerate(matches):
        name = mapping[heading.group(1).lower()]
        require(name not in windows, 'duplicate usage window')
        section = text[heading.end():matches[i+1].start() if i+1 < len(matches) else len(text)]
        # Only accept the usage bar within the first lines of each window.
        first = '\n'.join(section.splitlines()[:5])
        m = re.search(r'^\s*[^\n]*?\b(\d+(?:\.\d+)?)%\s+used\s*$', first, re.M|re.I)
        require(m is not None, 'missing usage value')
        used = float(m[1])
        require(0 <= used <= 100, 'invalid usage value')
        reset = reset_at(RESET.search(first), now)
        require(reset is not None or (name=='five_hour' and used==0), 'missing reset')
        windows[name] = dict(left=100-used, resets_at=reset)
    require('weekly' in windows, 'missing all-models weekly usage')
    # Fable and session windows may be absent; never fabricate them.
    return dict(set_at=now, source='claude_usage_ui', windows=windows)


def tmux(*args):
    return subprocess.run(['tmux',*args],check=True,capture_output=True,text=True,timeout=5).stdout


def target(session):
    require(isinstance(session,str) and SESSION_NAME.fullmatch(session), 'exact dedicated session required')
    rows=tmux('list-panes','-t','='+session,'-F','#{pane_id}').splitlines()
    require(len(rows)==1 and re.fullmatch(r'%\d+',rows[0]), 'reserved session must have exactly one pane')
    return rows[0]


def pane_info(pane):
    return tmux('display-message','-p','-t',pane,'#{session_name} #{pane_id} #{pane_current_command} #{pane_in_mode} #{pane_dead}').strip()


def capture(pane):
    return tmux('capture-pane','-p','-t',pane)


def idle(text, pane, session):
    if pane_info(pane)!=f'{session} {pane} claude 0 0':
        return False
    rows=text.rstrip('\n').splitlines()[-4:]
    return (len(rows)==4 and rows[1].strip()=='❯'
            and all(re.fullmatch(r'─+',rows[i].strip()) for i in (0,2))
            and 'mode' in rows[3])


def read_overlay(session):
    pane=target(session)
    first=capture(pane)
    require(idle(first,pane,session), 'reserved quota pane not idle')
    time.sleep(.3)
    second=capture(pane)
    require(first==second and idle(second,pane,session), 'reserved quota pane changed')
    tmux('send-keys','-t',pane,'/usage','Enter')
    owned=False
    try:
        for _ in range(8):
            time.sleep(.5)
            screen=capture(pane)
            owned=bool(HEADER.search(screen))
            if owned and 'Current week (all models)' in screen:
                return parse(screen,int(time.time()))
        raise ValueError('usage screen not ready')
    finally:
        if owned and pane_info(pane)==f'{session} {pane} claude 0 0':
            current=capture(pane)
            if HEADER.search(current) and 'Current week (all models)' in current:
                tmux('send-keys','-t',pane,'Escape')


def refresh(home=None, read=None, session=None):
    if read is None:
        require(isinstance(session,str) and SESSION_NAME.fullmatch(session), 'exact dedicated session required')
        read=lambda: read_overlay(session)
    state=Path(home if home is not None else Path.home())/'.hermes/state'
    state.mkdir(parents=True,exist_ok=True)
    with (state/'.claude-direct-usage.lock').open('a') as lock:
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: return False
        receipt=read()
        path=None
        try:
            with tempfile.NamedTemporaryFile(mode='w',dir=state,prefix='.claude-direct-usage.',delete=False) as out:
                path=Path(out.name)
                json.dump(receipt,out,allow_nan=False);out.write('\n');out.flush();os.fsync(out.fileno())
            os.replace(path,state/'claude-direct-usage.json')
        finally:
            if path is not None: path.unlink(missing_ok=True)
        return True


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', required=True, help='Exact name of a dedicated idle Claude Code tmux session; never a worker')
    args=parser.parse_args()
    try: refresh(session=args.session)
    except (ValueError,OSError,subprocess.SubprocessError,OverflowError,KeyError) as exc:
        print('Claude quota refresh skipped/failed: '+type(exc).__name__,file=sys.stderr)
        sys.exit(1)
