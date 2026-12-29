#!/usr/bin/env python3
"""Publish one explicit Dot lifecycle update. Reuse real collaboration IDs."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from collectors.dot import filename, validate, MAX_ROWS, TTL


def publish(directory, aid, status, label, parent=None, cwd=None, now=None):
    now = time.time() if now is None else now
    directory = Path(directory)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = directory / filename(aid)
    started = now
    try:
        previous = json.loads(path.read_text())
        if validate(previous, now) and previous['id'] == aid and previous['status'] in ('running', 'waiting'):
            started = previous['started']
    except (OSError, ValueError, TypeError):
        pass
    record = dict(version=1, id=aid, parent=parent, label=label, cwd=cwd,
                  status=status, started=started, updated=now)
    if not validate(record, now):
        raise ValueError('invalid public lifecycle fields')
    # Reap only expired, valid files in the dedicated directory; never touch other caches.
    for old in directory.glob('*.json'):
        if old == path or old.is_symlink():
            continue
        try:
            value = json.loads(old.read_text())
            if validate(value, now) and old.name == filename(value['id']) and now - value['updated'] >= TTL:
                old.unlink()
        except (OSError, ValueError, TypeError):
            continue
    if not path.exists() and len(list(directory.glob('*.json'))) >= MAX_ROWS:
        raise ValueError('status record limit reached')
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=directory,
                                     prefix='.dot-status-', delete=False) as f:
        temp = Path(f.name)
        json.dump(record, f, ensure_ascii=False, separators=(',', ':'))
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--id', required=True)
    p.add_argument('--status', required=True, choices=('running','waiting','finished','failed','cancelled'))
    p.add_argument('--label', required=True, help='Short public task label; never prompts or reasoning')
    p.add_argument('--parent')
    p.add_argument('--cwd')
    p.add_argument('--directory', type=Path, default=Path.home()/'.cache/brain/dot-status')
    args = p.parse_args()
    publish(args.directory, args.id, args.status, args.label, args.parent, args.cwd)


if __name__ == '__main__':
    main()
