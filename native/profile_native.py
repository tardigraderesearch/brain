#!/usr/bin/env python3
"""Measure the real hidden desktop viewer at 10 fps, including HUD and polling. Explicit benchmarks bypass the Unreal pause flag."""
import argparse
import os
from pathlib import Path


def cpu_seconds():
    fields = Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()
    return (int(fields[11]) + int(fields[12])) / os.sysconf('SC_CLK_TCK')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', required=True)
    parser.add_argument('--seconds', type=float, default=30)
    parser.add_argument('--max-cpu', type=float, default=5)
    parser.add_argument('--warmup', type=float, default=15, help='settling seconds before measurement')
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error('--seconds must be positive')
    if not os.environ.get('DISPLAY'):
        import pyglet
        pyglet.options['headless'] = True
    args.fixture = None
    args.profile_seconds = args.seconds
    from brain_native import desktop
    desktop(args)
    print(f'mean CPU: {args.mean_cpu:.2f}% over {args.seconds:g}s (limit {args.max_cpu:g}%), {args.profile_frames} frames')
    return int(args.mean_cpu > args.max_cpu or args.profile_frames < args.seconds * 9)


if __name__ == '__main__':
    raise SystemExit(main())
