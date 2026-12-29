"""Mission Control panels: LEFT (machine, cost, needs you, activity log) and the
bottom WORKTREES board (Kanban columns). Pure layout: returns text/rect/hit tuples in
HUD layout units, drawn by ``hud.HUD._draw`` into its cached texture.

Text tuples: (text, x, y, size, rgba). Rect tuples: (x, y, w, h, rgba).
Hit tuples: (left, bottom, right, top, kind, ident).
"""
import time
import textwrap
from pathlib import PurePosixPath

LEFT_WIDTH = 450          # layout units (scale with the HUD font)
BOARD_MIN, BOARD_MAX, BOARD_SHARE = 230, 380, .36
BOARD_MIN_WIDTH = 900     # logical px; narrower windows hide the board
LINE = 14
FAMILY = {'hermes': 'Hermes', 'gpt': 'Codex', 'claude': 'Claude', 'agy': 'Antigravity'}
FAMILY_RGB = {'hermes': (255, 212, 0), 'gpt': (255, 255, 255), 'claude': (255, 138, 0), 'agy': (47, 139, 255)}
COLUMN_RGB = {'queued': (140, 150, 165), 'working': (120, 220, 150), 'waiting': (255, 200, 110),
              'review': (130, 175, 255), 'merge-ready': (110, 225, 215), 'merged': (120, 130, 145)}
VERDICT_RGB = {'DO NOT MERGE': (255, 120, 110), 'MERGE AFTER FIXES': (255, 200, 110), 'MERGE': (120, 220, 150)}
LEVEL_RGB = {'fail': (255, 120, 110), 'warn': (255, 200, 110), 'ok': (150, 220, 170), 'info': (160, 175, 195)}
KIND_RGB = {'commit': (190, 215, 245), 'git': (150, 220, 170), 'landed': (150, 220, 170), 'job': (150, 220, 170),
            'handback': (220, 200, 255), 'verdict': (255, 200, 110), 'watch': (160, 175, 195),
            'finish': (150, 220, 170)}
TEXT, DIM, HEAD = (205, 218, 236, 255), (140, 155, 176, 255), (225, 236, 248, 255)


def visible_needs(data, acked=()):
    source = (data.get('mission') or {}).get('needs', data.get('needs_you') or [])
    return [n for n in source if n.get('id') not in acked]


def fit(text, width, size):
    text = ' '.join(str(text).split())
    limit = max(4, int(width / (size * .78)))   # conservative: panel text must not spill
    return text if len(text) <= limit else text[:limit - 1].rstrip(' ·,') + '…'


def ago(seconds):
    if not isinstance(seconds, (int, float)):
        return '?'
    seconds = max(0, int(seconds))
    if seconds < 60:
        return f'{seconds}s'
    if seconds < 3600:
        return f'{seconds // 60}m'
    if seconds < 86400:
        return f'{seconds // 3600}h{seconds % 3600 // 60:02}m'
    return f'{seconds // 86400}d'


def clock(t):
    return time.strftime('%H:%M', time.localtime(t)) if isinstance(t, (int, float)) else '--:--'


def tokens_text(tokens):
    if not isinstance(tokens, dict):
        return None
    def k(v):
        v = v or 0
        return f'{v / 1e6:.1f}M' if v >= 1e6 else f'{v / 1e3:.0f}k' if v >= 1e3 else str(int(v))
    parts = [f"{k(tokens.get('in'))} in", f"{k(tokens.get('out'))} out"]
    if tokens.get('cache_read'):
        parts.append(f"{k(tokens['cache_read'])} cached")
    return ' · '.join(parts)


def model_short(model):
    return (model or '').removeprefix('claude-') or None


class Panels:
    """Builds text/rect/hit lists for one frame of the mission panels."""
    def __init__(self, hud, epoch):
        self.hud, self.epoch = hud, epoch
        self.texts, self.rects, self.hits = [], [], []

    def text(self, value, x, y, width, color=TEXT, size=9):
        if value and getattr(self.hud, 'labels_enabled', True):
            self.texts.append((fit(value, width, size), x, y, size, color))

    def rect(self, x, y, w, h, color):
        self.rects.append((x, y, w, h, color))

    def bar(self, x, y, width, fraction, color, height=6):
        self.rect(x, y, width, height, (45, 55, 72, 255))
        if isinstance(fraction, (int, float)):
            self.rect(x, y, max(0, min(1, fraction)) * width, height, (*color, 255))


def mission(data):
    m = data.get('mission')
    return m if isinstance(m, dict) else {}


# ---- LEFT PANEL ---------------------------------------------------------------
def left_panel(hud, panels, x0, bottom, top, now, panel_width=LEFT_WIDTH):
    """Machine, cost, needs you and the activity log, top to bottom."""
    m = mission(hud.data)
    p, epoch = panels, panels.epoch
    x, width = x0 + 14, panel_width - 26
    y = top - 116                          # status lines and the Unreal switch sit above
    if not m:
        p.text('MISSION · waiting for server data (older server?)', x, y, width, DIM, 10)
        return
    # MACHINE ----------------------------------------------------------------
    machine = m.get('machine') or {}
    budget = machine.get('budget') or {}
    p.text('MACHINE', x, y, width, HEAD, 10)
    y -= 17
    total = budget.get('total') or machine.get('mem_total_gb')
    free = budget.get('free_ram')
    avail = machine.get('mem_available_gb')
    if isinstance(total, (int, float)) and isinstance(free, (int, float)):
        p.text(f"RAM gate: {free:.1f} GB free of {total:.0f} · reserved {budget.get('reserved', 0):.0f}"
               + (f" · OS avail {avail:.0f}" if isinstance(avail, (int, float)) else ''), x, y, width, TEXT, 9)
        p.bar(x, y - 8, width, 1 - free / total if total else None, (255, 120, 110) if free < 4 else (120, 200, 255), 4)
        y -= 22
    vfree, vres = budget.get('free_vram'), budget.get('vram_reserved')
    if isinstance(vfree, (int, float)):
        vused = budget.get('vram_used') or 0
        p.text(f"VRAM gate: {vfree:.1f} GB free · used {vused:.1f} · reserved {vres or 0:.0f}", x, y, width, TEXT, 9)
        y -= 15
    disk = machine.get('disk') or {}
    parts = [f"{label} {d['free_gb']} GB" for label, d in (('home', disk.get('home')), ('data', disk.get('data'))) if d]
    if parts:
        p.text('Disk free · ' + ' · '.join(parts), x, y, width, TEXT, 9)
        y -= 15
    if machine.get('error'):
        p.text(f"machine status: {machine['error']}", x, y, width, LEVEL_RGB['warn'] + (255,), 8)
        y -= 14
    rows = machine.get('rows') or []
    if not rows:
        p.text('Gate: nothing running or waiting', x + 6, y, width - 6, DIM, 8)
        y -= 14
    for row in rows[:6]:
        if row['state'] == 'RUN':
            value = (f"RUN  {row['name']} · {row['kind']} · {row.get('now_gb', 0):.0f}/{row['ram_gb']:.0f} GB"
                     + (f" +{row['vram_gb']:.0f} VRAM" if row.get('vram_gb') else '') + f" · {ago(row.get('seconds'))}")
            color = LEVEL_RGB['ok'] + (255,)
        else:
            value = f"WAIT {row['name']} · {row['kind']} · {ago(row.get('seconds'))} · {row.get('reason') or ''}"
            color = LEVEL_RGB['warn'] + (255,)
        p.text(value, x + 6, y, width - 6, color, 8)
        p.hits.append((x0, y - 3, x0 + panel_width, y + 11, 'lane', row['name']))
        y -= 14
    y -= 8
    # COST -------------------------------------------------------------------
    cost = m.get('cost') or {}
    p.text('COST · plan week used, burn per hour', x, y, width, HEAD, 10)
    y -= 17
    for plan in cost.get('plans') or []:
        used = plan.get('week_used')
        hot = (isinstance(used, (int, float)) and used >= 90) or plan.get('before_reset')
        color = LEVEL_RGB['fail'] if hot else {'claude': (255, 138, 0), 'codex': (235, 240, 248), 'agy': (47, 139, 255)}.get(plan['id'], (200, 200, 200))
        bits = [f"{plan['label']} {used:.0f}%" if isinstance(used, (int, float)) else f"{plan['label']} {plan.get('note') or 'no local data'}"]
        if isinstance(plan.get('reset_in_h'), (int, float)):
            bits.append(f"resets in {plan['reset_in_h']:.1f}h")
        if isinstance(plan.get('per_hour'), (int, float)):
            bits.append(f"+{plan['per_hour']:.1f}%/h")
            if isinstance(plan.get('hours_left'), (int, float)):
                bits.append(('RUNS OUT in ' if plan.get('before_reset') else 'lasts ') + f"{plan['hours_left']:.0f}h")
        elif plan.get('note') and isinstance(used, (int, float)):
            bits.append(plan['note'])
        p.text(' · '.join(bits), x, y, width, (*color, 255), 9)
        p.bar(x, y - 8, width, used / 100 if isinstance(used, (int, float)) else None, color, 4)
        y -= 22
        if plan.get('id') == 'agy' and plan.get('pools'):
            for pool, label in (('gemini', 'Gemini'), ('claude_gpt', 'Claude/GPT')):
                data = plan['pools'].get(pool) or {}
                windows = []
                for key, title in (('weekly', 'week'), ('five_hour', '5h')):
                    value = (data.get(key) or {}).get('left')
                    windows.append(f'{title} {value:.0f}% left' if isinstance(value, (int, float)) else f'{title} no local data')
                p.text(f"{label} · {' · '.join(windows)}", x + 6, y, width - 6, DIM, 8)
                y -= 13
    tokens = cost.get('tokens') or []
    if tokens:
        p.text('Tokens per agent (from transcripts)', x, y, width, DIM, 8)
        y -= 13
    for row in tokens[:4]:
        who = ' · '.join(b for b in (row.get('lane') if row.get('lane') != 'Unknown lane' else (row.get('task') or row['id'][-12:]),
                                     FAMILY.get(row.get('family'), row.get('family')), model_short(row.get('model'))) if b)
        p.text(f"{who} · {tokens_text(row['tokens'])}", x + 6, y, width - 6, TEXT, 8)
        p.hits.append((x0, y - 3, x0 + panel_width, y + 11, 'agent', row['id']))
        y -= 13
    y -= 8
    # NEEDS YOU --------------------------------------------------------------
    needs = visible_needs(hud.data, hud.acked)
    p.text(f'NEEDS YOU · {len(needs)}' if needs else 'NEEDS YOU · nothing', x, y, width,
           (255, 150, 120, 255) if needs else DIM, 10)
    y -= 17
    # One line per item (age at the end); the activity log keeps at least four lines.
    room = max(1, int((y - bottom - 4 * 13 - 40) / 15))
    shown = needs[:min(room, 8)]
    for need in shown:
        color = LEVEL_RGB.get(need.get('level'), LEVEL_RGB['warn']) + (255,)
        age = f" · {ago(epoch - need['t'])}" if need.get('t') else ''
        p.text((need.get('text') or need.get('id')) + age, x + 6, y, width - 52, color, 8)
        p.text('clear', x0 + panel_width - 44, y, 40, (180, 200, 220, 255), 8)
        p.hits.append((x0 + panel_width - 48, y - 3, x0 + panel_width, y + 12, 'ack', need.get('id')))
        target = ('agent', need['agent_id']) if need.get('agent_id') else ('lane', need.get('lane')) if need.get('lane') else None
        if target:
            p.hits.append((x0, y - 3, x0 + panel_width - 48, y + 12, *target))
        y -= 15
    if len(needs) > len(shown):
        p.text(f'+{len(needs) - len(shown)} more needing you', x + 6, y + 4, width, (200, 150, 140, 255), 8)
        y -= 14
    y -= 6
    # ACTIVITY LOG -----------------------------------------------------------
    log = m.get('log') or []
    p.text(f'ACTIVITY · newest first · {len(log)} in 24h', x, y, width, HEAD, 10)
    y -= 16
    hud.log_offset = max(0, min(getattr(hud, 'log_offset', 0), max(0, len(log) - 1)))
    visible = 0
    for entry in log[hud.log_offset:]:
        color = (LEVEL_RGB['fail'] if entry.get('level') == 'fail' else KIND_RGB.get(entry.get('kind'), (190, 205, 225)))
        lines = textwrap.wrap(f"{clock(entry.get('t'))}  {entry.get('text')}", max(1, int((width - 2) / (8 * .78)))) or ['']
        if y - len(lines) * 13 < bottom + 8:
            break
        top = y
        for line in lines:
            p.text(line, x + 2, y, width - 2, (*color, 255), 8)
            y -= 13
        if entry.get('agent_id'):
            p.hits.append((x0, y + 10, x0 + panel_width, top + 11, 'agent', entry['agent_id']))
        elif entry.get('lane'):
            p.hits.append((x0, y + 10, x0 + panel_width, top + 11, 'lane', entry['lane']))
        visible += 1
    if hud.log_offset + visible < len(log):
        p.text(f'{hud.log_offset + 1}–{hud.log_offset + visible} of {len(log)} · scroll', x, bottom + 4, width, DIM, 7)



# ---- WORKTREES BOARD ----------------------------------------------------------
def card_order(card):
    if card.get('admission'):
        return (-1, card['admission']['order'])
    verdict = card.get('verdict') or {}
    urgent = 0 if verdict.get('word') in ('DO NOT MERGE', 'MERGE AFTER FIXES') or (card.get('handback') or {}).get('asks') else 1
    newest = max([(card.get('last') or {}).get('t') or 0, (card.get('handback') or {}).get('t') or 0,
                  card.get('brief_t') or 0])
    return (urgent, -newest)


def card_lines(card, epoch):
    """Five (text, colour, size) lines for one lane card."""
    if card.get('admission'):
        row = card['admission']
        budget = row.get('budget') or {}
        elapsed = row.get('seconds', 0) + max(0, epoch - (row.get('sampled_at') or epoch))
        running = row['state'] == 'RUN'
        slot = ('slot ' if running else '#') + str(row['position'])
        def resource(key, free):
            available = budget.get(free)
            return f"{row.get(key, 0):g} GB, {available:g} free" if isinstance(available, (int, float)) else f"{row.get(key, 0):g} GB, ? free"
        return [(f"{slot} · {card['name']}", HEAD, 9),
                (f"{row['kind']} · priority {row['prio']}", TEXT, 8),
                (('reserved ' if running else 'needs ') + resource('ram_gb', 'free_ram') + ' RAM', TEXT, 8),
                ('VRAM ' + resource('vram_gb', 'free_vram'), DIM, 8),
                (('running ' if running else 'waited ') + ago(elapsed), TEXT, 8)]
    head = card['id']
    if card.get('ahead'):
        head += f" · +{card['ahead']} ahead"
    if card.get('disk_gb') is not None:
        head += f" · {card['disk_gb']:.1f} GB own"
    agent = card.get('agent')
    if agent:
        who = ' · '.join(b for b in (FAMILY.get(agent.get('family'), agent.get('family')), model_short(agent.get('model'))) if b)
        worker = f"{who}: {agent.get('action') or agent.get('state') or ''}"
        if card.get('workers', 0) > 1:
            worker += f" (+{card['workers'] - 1})"
    else:
        worker = card.get('why') or 'no worker'
    verdict = card.get('verdict')
    if verdict:
        line4 = (verdict['word'] + (f" · {verdict['blockers']} blocker" + ('s' if verdict['blockers'] != 1 else '')
                                    if verdict.get('blockers') else '') + (' · stale' if verdict.get('stale') else '')
                 + (f" · {verdict['reason']}" if verdict.get('reason') else ''))
        color4 = (*VERDICT_RGB.get(verdict['word'], (200, 200, 200)), 255)
    elif card.get('last'):
        line4 = f"last: {card['last']['subject']} · {ago(epoch - card['last']['t'])} ago"
        color4 = DIM
    else:
        line4, color4 = 'no commits', DIM
    hb = card.get('handback')
    if hb and not hb.get('empty'):
        line5 = f"hand-back {ago(epoch - hb['t'])} ago" + (' · LANE_DONE' if hb.get('done') else '') + f" · {hb.get('line') or hb.get('title') or ''}"
        color5 = (220, 200, 255, 255)
    else:
        line5, color5 = 'no hand-back', DIM
    return [(head, HEAD, 9), (card.get('task') or '(no brief)', TEXT, 8), (worker, TEXT, 8),
            (line4, color4, 8), (line5, color5, 8)]


CARD_H = 5 * 13 + 10


def board(hud, panels, x0, x1, bottom, top, now, selected_lane=None):
    m = mission(hud.data)
    p, epoch = panels, panels.epoch
    width = x1 - x0
    worktrees = m.get('worktrees') or []
    trunk = m.get('trunk') or {}
    title = f'WORKTREES · {len(worktrees)}'
    if trunk:
        title += f" · review trunk {trunk.get('ahead_main', 0)} ahead of main"
        if trunk.get('last'):
            title += f" · tip: {trunk['last']['subject']}"
    p.text(title, x0 + 14, top - 20, width - 28, HEAD, 10)
    if not m:
        p.text('waiting for server data', x0 + 14, top - 40, width, DIM, 9)
        return
    # Also handle snapshots from a server started before the board change.
    columns = [dict(id=c, title=c.upper()) for c in ('queued', 'working', 'waiting')]
    worktrees = [dict(c, column='waiting' if c.get('column') == 'review' else c.get('column'))
                 for c in worktrees if c.get('column') not in ('merge-ready', 'merged')]
    if not columns:
        return
    gap = 8
    cw = (width - 16 - gap * (len(columns) - 1)) / len(columns)
    offsets = getattr(hud, 'board_offsets', {})
    hud.board_columns = []
    for i, column in enumerate(columns):
        cx = x0 + 8 + i * (cw + gap)
        cards = sorted((c for c in worktrees if c.get('column') == column['id']), key=card_order)
        rgb = COLUMN_RGB.get(column['id'], (180, 180, 180))
        y = top - 44
        p.rect(cx, y - 5, cw, 1, (*rgb, 160))
        p.text(f"{column['title']} · {len(cards)}", cx + 4, y, cw - 8, (*rgb, 255), 9)
        hud.board_columns.append((cx, bottom, cx + cw, top, column['id']))
        y -= 12
        start = max(0, min(offsets.get(column['id'], 0), max(0, len(cards) - 1)))
        offsets[column['id']] = start
        visible = 0
        for card in cards[start:]:
            lines = [(part, color, size) for value, color, size in card_lines(card, epoch)
                     for part in (textwrap.wrap(str(value), max(1, int((cw - 14) / (size * .78)))) or [''])]
            card_height = max(CARD_H, len(lines) * 13 + 10)
            ctop = y - 4
            if ctop - card_height < bottom + 16:
                break
            sel = card['id'] == selected_lane
            p.rect(cx, ctop - card_height, cw, card_height, (40, 60, 88, 235) if sel else (22, 31, 47, 235))
            family = (card.get('agent') or {}).get('family')
            p.rect(cx, ctop - card_height, 3, card_height, (*FAMILY_RGB.get(family, rgb), 255))
            ly = ctop - 14
            for value, color, size in lines:
                p.text(value, cx + 9, ly, cw - 14, color, size)
                ly -= 13
            p.hits.append((cx, ctop - card_height, cx + cw, ctop, 'lane', card['id']))
            y -= card_height + 6
            visible += 1
        if start + visible < len(cards):
            p.text(f'{start + 1}–{start + visible} of {len(cards)} · scroll', cx + 4, bottom + 3, cw - 8, DIM, 7)
    hud.board_offsets = offsets


def lane_detail_lines(card, epoch):
    if card.get('admission'):
        return [v for v, _c, _s in card_lines(card, epoch)] + [card['admission'].get('reason') or card['admission'].get('command') or '']
    lines = [f"{card['id']} · {card.get('column')} · {card.get('why') or ''}"]
    if card.get('task'):
        lines.append('Task: ' + card['task'] + (f" ({card['brief']})" if card.get('brief') else ''))
    agent = card.get('agent')
    if agent:
        lines.append(f"Worker: {FAMILY.get(agent.get('family'), agent.get('family'))} {agent.get('model') or ''} · "
                     f"{agent.get('state') or ''} · {agent.get('action') or ''}")
    for row in card.get('admit') or []:
        lines.append(f"Gate: {row['state']} {row['kind']} {ago(row.get('seconds'))} " + (row.get('reason') or row.get('command') or ''))
    lines.append(f"Branch {card.get('branch') or '?'} · {card.get('ahead', 0)} commits ahead of review"
                 + (f" · {card['disk_gb']:.1f} GB exclusive" if card.get('disk_gb') is not None else ' · disk: measuring'))
    for c in (card.get('commits') or [])[:3]:
        lines.append(f"  {c['short']} {ago(epoch - c['t'])} ago · {c['subject']}")
    verdict = card.get('verdict')
    if verdict:
        lines.append(f"Review: {verdict['word']}" + (' (older than last commit)' if verdict.get('stale') else '')
                     + (f" · {verdict['reason']}" if verdict.get('reason') else ''))
    hb = card.get('handback')
    if hb and not hb.get('empty'):
        lines.append(f"Hand-back {hb['file']} {ago(epoch - hb['t'])} ago: {hb.get('title') or ''}")
        for ask in hb.get('asks') or []:
            lines.append('  asks: ' + ask)
    return lines


def find_lane(data, lane_id):
    for card in mission(data).get('worktrees') or []:
        if card['id'] == lane_id:
            return card
    return None


def agent_files(data, aid, limit=4):
    """Most recent distinct files this agent touched, newest first (from the event window)."""
    out, seen = [], set()
    for event in reversed(data.get('events') or []):
        if event.get('op') == 'tool' or event.get('agent_id') != aid or event.get('path') in seen:
            continue
        seen.add(event.get('path'))
        out.append(('wrote ' if event.get('op') == 'write' else 'read ') + PurePosixPath(event['path']).name)
        if len(out) >= limit:
            break
    return out


def agent_result(data, aid):
    receipts = [r for r in data.get('receipts') or [] if r.get('agent_id') == aid]
    if receipts:
        r = max(receipts, key=lambda r: r.get('t') or 0)
        return r.get('text')
    return None


def countdown(row, epoch):
    if not row.get('enabled', True):
        return 'paused'
    if row.get('next') is None:
        return 'next ?'
    seconds = max(0, int(row['next'] - epoch))
    return ('~' if row.get('estimated') else '') + f'{seconds // 3600:02}:{seconds % 3600 // 60:02}:{seconds % 60:02}'


def crons(hud, p, left, right, top):
    """Scrollable bottom-right tile; all time arithmetic uses the local HUD epoch."""
    data = mission(hud.data).get('crons') or {}
    rows = data.get('rows') or []
    width = right - left - 24
    p.rect(left + 6, 4, right - left - 6, top - 4, (20, 29, 44, 245))
    p.text(f'CRONS · {len(rows)}', left + 14, top - 18, width, HEAD, 10)
    capacity = max(1, int((top - 52) / 42))
    start = max(0, min(getattr(hud, 'cron_offset', 0), max(0, len(rows) - capacity)))
    hud.cron_offset = start
    hud.cron_top = top
    y = top - 35
    for row in rows[start:start + capacity]:
        who = str(row.get('owner') or '')
        model = row.get('model') or ('system' if who == 'system' else 'gemini?' if row['id'].startswith('agy:') else '?')
        provider = row.get('provider') or '?'
        if provider == 'claude-subscription-directsdk-experimental':
            provider = 'Claude subscription'
        color = (*LEVEL_RGB['ok'], 255) if row.get('running') else TEXT
        p.text(who + ' · ' + (row.get('name') or row['id']), left + 14, y, width, HEAD, 8)
        p.text(f'{model} / {provider}', left + 14, y - 12, width, TEXT, 8)
        last = clock(row.get('last'))
        p.text(f"{row.get('schedule', '?')} · {countdown(row, p.epoch)} · last {last} {row.get('status', 'unknown')}",
               left + 14, y - 24, width, (*LEVEL_RGB['fail'], 255) if row.get('status') in ('failed', 'error') else DIM, 8)
        y -= 42
    footer = f'{start + 1}–{min(start + capacity, len(rows))} of {len(rows)} · scroll · ~ estimated' if rows else 'No schedules found'
    if data.get('errors'):
        footer = 'Unavailable: ' + ', '.join(data['errors'])
    p.text(footer, left + 14, 12, width, DIM, 7)
