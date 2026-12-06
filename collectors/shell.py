"""Conservative, cwd-aware shell operand extraction. Never runs or expands code."""
import os
import re
import shlex


def _path(value, cwd, home):
    if not isinstance(value, str) or not value or any(ord(c) < 32 for c in value):
        return None
    # Dynamic shell expressions cannot reliably be resolved without execution.
    if any(c in value for c in '$`*?') or value in ('-', '&1', '&2'):
        return None
    if value == '~' or value.startswith('~/'):
        value = str(home) + value[1:]
    if not os.path.isabs(value):
        if not cwd:
            return None
        value = os.path.join(cwd, value)
    return os.path.normpath(value)


def _shell(command, cwd, home):
    """Extract literal file operands from common shell commands, never run them."""
    if isinstance(command, list):
        if len(command) >= 3 and command[1] in ('-c', '-lc'):
            command = command[2]
        else:
            command = shlex.join(command)
    if not isinstance(command, str):
        return []
    lexer = shlex.shlex(command, posix=True, punctuation_chars=';&|<>\n')
    lexer.whitespace = ' \t\r'
    lexer.whitespace_split = True
    tokens = list(lexer)
    result = []

    def emit(op, operand):
        path = _path(operand, cwd, home)
        if path:
            result.append((op, path))

    segments, segment = [], []
    for token in tokens + [';']:
        if token and all(c in ';&|\n' for c in token):
            segments.append(segment)
            segment = []
        else:
            segment.append(token)
    for parts in segments:
        args = []
        i = 0
        while i < len(parts):
            token = parts[i]
            if token in ('>', '>>', '>|', '<', '<>') and i + 1 < len(parts):
                if args and args[-1].isdigit():
                    args.pop()
                emit('read' if token == '<' else 'write', parts[i + 1])
                i += 2
            else:
                args.append(token)
                i += 1
        while args and re.match(r'^\w+=', args[0]):
            args.pop(0)
        if not args:
            continue
        name, operands = os.path.basename(args[0]), args[1:]
        if name in ('bash', 'sh', 'zsh') and len(operands) >= 2 and operands[0] in ('-c', '-lc'):
            result.extend(_shell(operands[1], cwd, home))
            continue
        if name == 'cd':
            if operands:
                cwd = _path(operands[0], cwd, home) or cwd
            continue
        if name not in ('cat', 'sed', 'rg', 'ls', 'head', 'tee', 'cp', 'mv'):
            continue
        files, patterns, target = [], [], None
        option_values = {
            'head': {'-n', '-c', '--lines', '--bytes'},
            'ls': {'--color', '--sort', '--time', '--format'},
            'rg': {'-g', '--glob', '-t', '--type', '-T', '--type-not', '-m', '--max-count', '-A', '-B', '-C', '--context', '--encoding', '-j', '--threads'},
            'cp': {'-S', '--suffix'}, 'mv': {'-S', '--suffix'},
        }.get(name, set())
        i, options = 0, True
        inplace = False
        while i < len(operands):
            arg = operands[i]
            i += 1
            if options and arg == '--':
                options = False
                continue
            if options and arg.startswith('-') and arg != '-':
                if name == 'sed' and (arg.startswith('-i') or arg.startswith('--in-place')):
                    inplace = True
                if name in ('sed', 'rg') and arg in ('-e', '--regexp', '--expression', '-f', '--file'):
                    if i < len(operands):
                        patterns.append(operands[i])
                        if arg in ('-f', '--file'):
                            emit('read', operands[i])
                        i += 1
                elif name in ('sed', 'rg') and (arg.startswith('-e') or arg.startswith('--regexp=') or arg.startswith('--expression=')):
                    patterns.append(arg)
                elif name in ('cp', 'mv') and arg in ('-t', '--target-directory'):
                    if i < len(operands):
                        target = operands[i]
                        i += 1
                elif name in ('cp', 'mv') and arg.startswith('--target-directory='):
                    target = arg.split('=', 1)[1]
                elif arg in option_values:
                    i += 1
                continue
            files.append(arg)
        if name in ('sed', 'rg') and not patterns and files and not (name == 'rg' and '--files' in operands):
            files.pop(0)  # script / search pattern, not a filename
        if name in ('cp', 'mv'):
            if target is None and len(files) >= 2:
                target = files.pop()
            for file in files:
                emit('read', file)
            if target:
                emit('write', target)
        else:
            op = 'write' if name == 'tee' or (name == 'sed' and inplace) else 'read'
            for file in files:
                emit(op, file)
            if not files and name in ('ls', 'rg'):
                emit('read', '.')
    return result
