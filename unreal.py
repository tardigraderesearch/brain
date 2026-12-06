"""Read-only Unreal playtest detection, with a two-second per-proc-root cache."""
from collections import OrderedDict
import os
from pathlib import Path
import threading
import time

from brain_config import LIVE_EDITOR_MARKER

LIVE_EDITOR = LIVE_EDITOR_MARKER
_CACHE_SECONDS = 2.0
_cache = OrderedDict()
_lock = threading.Lock()


def _running(proc_root):
    if LIVE_EDITOR and LIVE_EDITOR.exists():
        return True
    try:
        processes = os.scandir(proc_root)
    except OSError:
        return False
    with processes:
        for process in processes:
            if not process.name.isdecimal():
                continue
            try:
                args = (Path(process.path) / 'cmdline').read_bytes().decode(
                    'utf-8', errors='replace').split('\0')
            except OSError:
                continue  # Exited process or permission restriction.
            names = [os.path.basename(arg).casefold() for arg in args if arg]
            if any(name in {'offscreen_pie.sh', 'playtest_smoke.sh'} for name in names):
                return True
            if not any(name in {'unrealeditor', 'unrealeditor-cmd'} for name in names):
                continue
            for arg in args:
                flag = arg.casefold().split('=', 1)[0]
                if flag in {'-game', '-execcmds', '-pie'} or any(
                        marker in arg.casefold() for marker in ('offscreen_pie', 'playtest_smoke')):
                    return True
    return False


def unreal_test_running(proc_root='/proc'):
    """True for Unreal game/PIE/smoke processes or the LIVE_EDITOR marker."""
    root = os.path.abspath(proc_root)
    with _lock:
        now = time.monotonic()
        cached = _cache.get(root)
        if cached is not None and now - cached[0] < _CACHE_SECONDS:
            return cached[1]
        result = _running(root)
        _cache[root] = (time.monotonic(), result)
        _cache.move_to_end(root)
        if len(_cache) > 32:
            _cache.popitem(last=False)
        return result
