"""Short plain-words titles and actions from tool metadata (stdlib only).

Only metadata meant for display is used: titles, tool descriptions, file
basenames, task subjects. Message prose never leaves a collector.
"""
import os
import re

STATES = ('working', 'waiting', 'ready', 'quiet', 'lost', 'failed', 'cancelled', 'finished')
TERMINAL = ('failed', 'cancelled', 'finished')


def clip(text, limit=72):
    if not isinstance(text, str):
        return None
    text = ' '.join(text.split())
    if len(text) > limit:
        text = text[:limit - 1].rstrip(' ,.;:-') + '…'
    return text or None


def short_title(text, limit=72):
    """First meaningful line, without parentheticals or trailing sentences."""
    if not isinstance(text, str):
        return None
    line = next((l.strip() for l in text.splitlines() if l.strip()), '')
    line = re.sub(r'^(?:#+\s*|[-*]\s+)', '', line)
    line = re.sub(r'\s*\([^)]*(?:\)|$)', '', line)
    match = re.search(r'(?<=[A-Za-z0-9’\'"])[.!?](?:\s|$)', line)
    if match and match.start() >= 12:
        line = line[:match.start()]
    return clip(line.strip(' .:;-—'), limit)


def base(path):
    if not isinstance(path, str) or not path:
        return None
    return os.path.basename(path.rstrip('/')) or path


def mcp_words(name):
    parts = name.split('__')
    if len(parts) >= 3:
        server = parts[1].replace('plugin_', '').split('_')[0]
        return f"Using {server} {parts[-1].replace('_', ' ')}"
    return None


def claude_action(name, args):
    """Words for a Claude Code tool call, e.g. 'Editing hud.py'."""
    args = args if isinstance(args, dict) else {}
    path = base(args.get('file_path') or args.get('notebook_path') or args.get('path'))
    if name == 'Bash':
        return clip(args.get('description'), 70) or clip('Running ' + str(args.get('command', '')).split('\n')[0], 70)
    if name == 'Read':
        return f'Reading {path}' if path else 'Reading a file'
    if name in ('Edit', 'MultiEdit', 'NotebookEdit'):
        return f'Editing {path}' if path else 'Editing a file'
    if name == 'Write':
        return f'Writing {path}' if path else 'Writing a file'
    if name in ('Grep', 'Glob', 'LS'):
        return 'Searching files' + (f' in {path}' if path else '')
    if name in ('Agent', 'Task'):
        return clip('Started helper: ' + str(args.get('description') or 'subagent'), 70)
    if name == 'SendMessage':
        return clip('Messaging ' + str(args.get('to') or args.get('recipient') or 'an agent'), 70)
    if name == 'TaskCreate':
        return clip('Planning: ' + str(args.get('subject') or 'new step'), 70)
    if name == 'TaskUpdate':
        return 'Updating its task list'
    if name == 'AskUserQuestion':
        return 'Asking you a question'
    if name == 'WebSearch':
        return 'Searching the web'
    if name == 'WebFetch':
        return 'Reading a web page'
    if name == 'Skill':
        return clip('Using skill ' + str(args.get('skill') or ''), 70)
    if name in ('ScheduleWakeup', 'Monitor'):
        return 'Waiting for a scheduled check'
    if name in ('TodoWrite',):
        return 'Updating its task list'
    return mcp_words(name) or clip(name.replace('_', ' '), 70)


def hermes_action(name, args):
    args = args if isinstance(args, dict) else {}
    short = str(name).rsplit('__', 1)[-1]
    path = base(args.get('path'))
    if short == 'read_file':
        return f'Reading {path}' if path else 'Reading a file'
    if short == 'write_file':
        return f'Writing {path}' if path else 'Writing a file'
    if short == 'patch':
        return f'Editing {path}' if path else 'Editing a file'
    if short == 'search_files':
        return 'Searching files'
    if short == 'terminal':
        return clip('Running ' + str(args.get('command', '')).split('\n')[0], 70)
    if short == 'delegate_coding_task':
        return clip('Delegated a coding job' + (f" in {base(args.get('repo') or args.get('repo_path'))}"
                                                 if args.get('repo') or args.get('repo_path') else ''), 70)
    return mcp_words(str(name)) or clip(short.replace('_', ' '), 70)


def ago(seconds):
    seconds = max(0, int(seconds))
    if seconds < 60:
        return f'{seconds}s'
    if seconds < 3600:
        return f'{seconds // 60}m'
    return f'{seconds // 3600}h{seconds % 3600 // 60:02}m'
