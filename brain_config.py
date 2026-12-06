"""Local discovery settings for Brain."""
import os
from pathlib import Path
import tomllib

HOME = Path.home()
CONFIG_FILE = Path(os.environ.get('BRAIN_CONFIG', HOME / '.config/brain/config.toml')).expanduser()
try:
    with CONFIG_FILE.open('rb') as stream:
        CONFIG = tomllib.load(stream)
except (FileNotFoundError, OSError, tomllib.TOMLDecodeError):
    CONFIG = {}

def path_setting(key, default):
    value = os.environ.get('BRAIN_' + key.upper(), CONFIG.get('paths', {}).get(key, default))
    return Path(value).expanduser().resolve()

def optional_path_setting(key):
    value = os.environ.get('BRAIN_' + key.upper())
    if value is None:
        value = CONFIG.get('paths', {}).get(key)
    if isinstance(value, str) and value.strip():
        return Path(value).expanduser().resolve()
    return None

def list_setting(key, section='paths', default=()):
    env = os.environ.get('BRAIN_' + key.upper())
    if env is not None:
        items = env.split(os.pathsep)
    else:
        items = CONFIG.get(section, {}).get(key, default)
        if isinstance(items, str):
            items = items.split(os.pathsep)
    return tuple(str(item).strip() for item in (items or ()) if str(item).strip())

def collector_path(name, default_rel, home=None):
    key = f'{name}_path'
    value = os.environ.get('BRAIN_' + key.upper())
    if not value:
        value = CONFIG.get('collectors', {}).get(key)
    if value:
        return Path(value).expanduser().resolve()
    return Path(home or HOME) / default_rel

PROJECTS = path_setting('projects', HOME / 'Projects')
VAULT = path_setting('vault', HOME / 'Documents/notes')
WORKTREES = optional_path_setting('worktrees')
TRUNK = optional_path_setting('trunk')
MAIN_REPO = optional_path_setting('main_repo')
COMMAND_DIR = optional_path_setting('command_dir')
WATCH_LOG = optional_path_setting('watch_log')
EXTRA_ROOTS = tuple(Path(p).expanduser().resolve() for p in list_setting('extra_roots', 'paths', ()))
EXTRA_DATA_ROOTS = tuple(str(p) for p in EXTRA_ROOTS)
ADMIT_CMD = optional_path_setting('admit_cmd')
LIVE_EDITOR_MARKER = optional_path_setting('live_editor_marker')
DATA_DISK = optional_path_setting('data_disk')
EDITOR_CMD = os.environ.get('BRAIN_EDITOR') or CONFIG.get('editor', {}).get('command') or ''
SYSTEMD_TIMER_PATTERN = os.environ.get('BRAIN_SYSTEMD_TIMERS') or CONFIG.get('schedules', {}).get('systemd_timers') or r'^brain[-.]'
AGY_TMUX_SESSION = os.environ.get('BRAIN_AGY_TMUX_SESSION') or CONFIG.get('collectors', {}).get('agy_tmux_session') or ''
AGY_TMUX_LABEL = os.environ.get('BRAIN_AGY_TMUX_LABEL') or CONFIG.get('collectors', {}).get('agy_tmux_label') or 'Antigravity'

def enabled(name):
    env = os.environ.get('BRAIN_' + name.upper())
    if env is not None:
        return env.lower() not in ('0', 'false', 'no', 'off')
    return CONFIG.get('collectors', {}).get(name, True)
