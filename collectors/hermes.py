"""Read-only Hermes activity collector. No transcript text leaves this module.

Rows carry the session title, current tool action in words and two clocks.
A delegate_coding_task call is joined to the real coder job only through the
validated job id in its own successful reply ("Coding job <id> started ..."),
and becomes a spawn relationship, never a file write. write_file / patch
results are paired with their calls by (session, outer call id, ordinal).
"""

import json
import os
from pathlib import Path
import re
import shlex
import sqlite3

from collectors.words import clip, hermes_action
from collectors.processes import inventory, bind, placeholders, hermes_gateway_pids

def _is_delegate(name):
    return str(name).rsplit("__", 1)[-1] == "delegate_coding_task"
JOB_STARTED = re.compile(r"\bCoding job (\d{8}-\d{6}) started\b")
ENVELOPE = re.compile(r"^\s*<untrusted_tool_result[^>]*>\s*|\s*</untrusted_tool_result>\s*$")


def _json(value):
    if isinstance(value, (dict, list)):
        return value
    try:
        return json.loads(value or "null")
    except (ValueError, TypeError):
        return None


def _calls(value, depth=0, outer=None, prefix=""):
    """Yield (outer call id, ordinal, name, args); a batch keeps its outer id."""
    if depth > 8:
        return
    value = _json(value)
    for index, call in enumerate(value if isinstance(value, list) else [value]):
        if not isinstance(call, dict):
            continue
        function = call.get("function", call)
        if not isinstance(function, dict):
            continue
        name = function.get("name")
        args = _json(function.get("arguments"))
        if not isinstance(args, dict):
            continue
        cid = outer if depth else call.get("id")
        ordinal = f"{prefix}{index}"
        if name == "tool_call":
            yield from _calls(args.get("calls", args), depth + 1, cid, ordinal + ".")
        else:
            yield cid, ordinal, name, args


def _path(value, cwd, home):
    if not isinstance(value, str) or not value or "\n" in value or "\x00" in value:
        return None
    if value == "~" or value.startswith("~/"):
        value = home + value[1:]
    if not os.path.isabs(value):
        if not cwd or not os.path.isabs(cwd):
            return None
        value = os.path.join(cwd, value)
    return os.path.normpath(value)


def _terminal(command, home=None):
    """Conservative shell token inspection, never execution or expansion."""
    home = str(home or Path.home())
    if not isinstance(command, str):
        return []
    home = str(home).rstrip("/") or "/"

    def is_home_path(token):
        if not token or any(c in token for c in "$`*?\n\x00"):
            return False
        return (token == home or token.startswith(home + "/") or
                token == "~" or token.startswith("~/"))

    try:
        lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|<>()\n")
        lexer.whitespace = " \t\r"
        tokens = list(lexer)
    except ValueError:
        return []
    segments, segment = [], []
    for token in tokens + [";"]:
        if token and all(c in ";&|()\n" for c in token):
            segments.append(segment)
            segment = []
        else:
            segment.append(token)
    found = {}
    for segment in segments:
        if not segment:
            continue
        writes = set()
        operands = []
        for i, token in enumerate(segment):
            if i and ">" in segment[i - 1] and set(segment[i - 1]) <= set("<>&"):
                writes.add(i)
            elif is_home_path(token):
                operands.append(i)
        command_index = 1 if segment[0] in ("sudo", "env", "command") else 0
        if command_index < len(segment):
            name = os.path.basename(segment[command_index])
            if name in ("cp", "mv"):
                # The destination can be relative; don't mistake the last absolute source for it.
                directory_targets = {i + 1 for i, token in enumerate(segment[:-1])
                                     if token in ("-t", "--target-directory")}
                args = [i for i in range(command_index + 1, len(segment))
                        if not segment[i].startswith("-") and segment[i] not in (">", ">>", "<")
                        and i not in writes]
                if directory_targets:
                    writes.update(directory_targets)
                elif args:
                    writes.add(args[-1])
            elif name == "tee" or (name == "sed" and any(
                    t == "--in-place" or t.startswith("--in-place=") or t.startswith("-i")
                    for t in segment[command_index + 1:])):
                writes.update(operands)
        for i, token in enumerate(segment):
            if is_home_path(token):
                path = _path(token, None, home)
                if path:
                    op = "write" if i in writes else "read"
                    if found.get(path) != "write":
                        found[path] = op
    return [(op, path) for path, op in found.items()]


def _result(content):
    """Decode a bounded tool reply: (data dict|None, plain result text)."""
    if not isinstance(content, str):
        return None, ""
    text = ENVELOPE.sub("", content)
    data = _json(text)
    if isinstance(data, dict):
        inner = data.get("result")
        if isinstance(inner, str):
            nested = _json(inner)
            return (nested if isinstance(nested, dict) else data), inner
        return data, text
    return None, text


def _ok(name, data, text):
    short = str(name).rsplit("__", 1)[-1]
    if isinstance(data, dict):
        if data.get("error"):
            return False
        if short == "write_file" and isinstance(data.get("verified"), bool):
            return data["verified"]
        if isinstance(data.get("success"), bool):
            return data["success"]
    if re.match(r"\s*(error|failed)\b", text or "", re.I):
        return False
    return None


class Collector:
    family = "hermes"
    color = "#FFD400"

    def __init__(self, home=None):
        self.home = str(home or Path.home())
        self.proc = Path('/proc')
        self.database = Path(self.home) / ".hermes" / "state.db"
        self._rowid = None
        self._activity = {}
        self._pending = {}     # (sid, outer call id) -> [(ordinal, name, args, t)]
        self._answered = set() # (sid, outer call id) replies already used
        self._spawned = {}     # relationship id -> relationship (kept so late job rows still join)

    def poll(self, now):
        result = {"agents": [], "events": [], "errors": [], "results": [], "relationships": []}
        processes = inventory('hermes', self.proc)
        self._live_processes = processes
        try:
            self._poll(float(now), result)
        except Exception as exc:
            # SQLite errors can contain data: only expose the exception class.
            result["errors"].append({"collector": self.family, "error": type(exc).__name__})
        assigned = bind(processes, {a['id']: dict(cwd=a.get('cwd'), sid=a['id'][7:],
                                                 path=None, mtime=a.get('last_evidence') or 0)
                                    for a in result['agents'] if not a.get('ended_at')})
        for a in result['agents']:
            if a['id'] in assigned:
                a.update(pid=assigned[a['id']]['pid'], alive=True)
        placeholders(processes, result['agents'], 'hermes', now)
        gateways = hermes_gateway_pids(self.proc, self.home)
        active = {pid for p in inventory('claude', self.proc)
                  for pid in p['ancestors'] if pid in gateways}
        for pid in active:
            candidates = [a for a in result['agents'] if not a.get('ended_at')]
            matching = [a for a in candidates if a.get('pid') == pid]
            if matching or candidates:
                agent = max(matching or candidates, key=lambda a: a.get('last_evidence') or 0)
                agent.update(pid=pid, alive=True, state='working', status='working',
                             state_reason=None, last_evidence=now)
                if agent.get('action') == 'Waiting for you':
                    agent['action'] = None
        return result

    @staticmethod
    def _columns(db, table):
        return {r[1] for r in db.execute('PRAGMA table_info("' + table + '")')}

    def live_sessions(self):
        """Read Hermes leases without modifying or reaping the registry."""
        path = Path(self.home) / '.hermes/runtime/active_sessions.json'
        if not path.exists():
            return None  # older Hermes versions have no registry
        entries = json.loads(path.read_text()).get('entries', [])
        live = {}
        for entry in entries:
            pid = entry.get('pid')
            if not isinstance(pid, int) or pid <= 0:
                continue
            proc = self.proc / str(pid)
            try:
                fields = (proc / 'stat').read_text().rsplit(')', 1)[1].split()
                if fields[0] == 'Z':
                    continue
                start = fields[19]
                if entry.get('process_start_time') is not None:
                    boot = next(int(line.split()[1]) for line in (self.proc / 'stat').read_text().splitlines() if line.startswith('btime '))
                    created = boot + int(start) / os.sysconf('SC_CLK_TCK')
                    if abs(float(entry['process_start_time']) - created) > .1:
                        continue
                cwd = os.readlink(proc / 'cwd')
            except OSError:
                continue
            live[entry['session_id']] = dict(pid=pid, cwd=cwd)
        return live

    def _poll(self, now, result):
        if not self.database.exists():
            return
        db = sqlite3.connect(self.database.absolute().as_uri() + "?mode=ro", uri=True,
                             timeout=0.05)
        try:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA query_only=ON")
            sc = self._columns(db, "sessions")
            mc = self._columns(db, "messages")
            if not {"id"} <= sc or not {"session_id", "timestamp"} <= mc:
                result["errors"].append({"collector": self.family, "error": "Unsupported schema"})
                return
            fields = [f for f in ("id", "source", "platform", "parent_session_id", "title", "started_at", "model",
                                  "provider", "billing_provider", "session_key", "ended_at", "end_reason", "cwd",
                                  "git_repo_root", "git_branch", "last_activity_at", "last_activity_description") if f in sc]
            sessions = {str(r["id"]): dict(r) for r in db.execute(
                "SELECT " + ",".join(fields) + " FROM sessions")}
            fields = [f for f in ("session_id", "timestamp", "role", "tool_calls", "tool_call_id", "tool_name",
                                  "arguments", "tool_arguments") if f in mc]
            reply = (",CASE WHEN role='tool' THEN substr(content,1,4096) END AS _reply"
                     if {"role", "content"} <= mc else "")
            # Snapshot the high watermark even when all existing rows are too old.
            db.execute("BEGIN")
            high = db.execute("SELECT max(rowid) FROM messages").fetchone()[0] or 0
            if self._rowid is None:
                where, params = "timestamp >= ? AND rowid <= ?", (now - 7200, high)
            else:
                where, params = "rowid > ? AND rowid <= ?", (self._rowid, high)
            rows = db.execute("SELECT rowid AS _rid," + ",".join(fields) + reply +
                              " FROM messages WHERE " + where + " ORDER BY rowid", params)
            for row in rows:
                self._message(dict(row), sessions, result)
            self._rowid = high
            result["relationships"].extend(self._spawned.values())
            for rid in [r for r, rel in self._spawned.items() if now - rel["t"] > 21600]:
                del self._spawned[rid]
            for key in [k for k, v in self._pending.items() if v and now - v[0][3] > 3600]:
                del self._pending[key]
            live = self.live_sessions()
            if live:
                resolved = dict(live)
                for key, info in live.items():
                    if key in sessions:
                        continue
                    matches = [(sid, s) for sid, s in sessions.items()
                               if not s.get('ended_at') and s.get('session_key') == key]
                    if matches:
                        matched_sid, _ = max(matches, key=lambda item: item[1].get('started_at') or 0)
                        cwd = info.get('cwd')
                        resolved[matched_sid] = dict(
                            pid=info['pid'],
                            cwd=None if cwd and Path(cwd).name == '.hermes' else cwd,
                        )
                live = resolved
            if live is None:
                live = bind(self._live_processes, {
                    sid: dict(cwd=s.get('cwd') or s.get('git_repo_root'), sid=sid, path=None,
                              mtime=s.get('started_at') or 0)
                    for sid, s in sessions.items() if not s.get('ended_at')}) or None
            # Gateway sessions do not necessarily hold a per-session lease (or key it by session_key).
            # Attach the newest open messaging/active session to an unbound gateway so the gateway stays visible.
            gateways = hermes_gateway_pids(self.proc, self.home)
            if gateways:
                bound_pids = {info['pid'] for sid, info in (live or {}).items() if sid in sessions}
                unbound = sorted(gateways - bound_pids)
                if unbound:
                    candidates = [(sid, session) for sid, session in sessions.items()
                                  if not session.get('ended_at') and
                                  (session.get('platform') or session.get('source')) not in (None, 'cli', 'local')]
                    if not candidates:
                        candidates = [(sid, session) for sid, session in sessions.items()
                                      if not session.get('ended_at') and sid in self._activity]
                    if candidates:
                        sid, _ = max(candidates, key=lambda item: (
                            (self._activity.get(item[0]) or {}).get('last', 0),
                            item[1].get('last_activity_at') or 0,
                            item[1].get('started_at') or 0,
                        ))
                        live = dict(live or {})
                        if sid not in live:
                            live[sid] = dict(pid=unbound[0], cwd=None)
            for sid in live or {}:
                if sid not in self._activity and sid in sessions:
                    stamp = db.execute('SELECT max(timestamp) FROM messages WHERE session_id=?', (sid,)).fetchone()[0]
                    self._activity[sid] = dict(last=stamp or sessions[sid].get('started_at') or now,
                        event=0, target=None, tool=None, action=None, action_t=0, user_t=None, open=0, replied=True)
            for sid, activity in list(self._activity.items()):
                if now - activity["last"] >= 1800 and sid not in (live or {}):
                    del self._activity[sid]
                    continue
                session = sessions.get(sid)
                if not session:
                    continue
                if session.get('ended_at') and now - session['ended_at'] >= 1800:
                    continue
                agent = self._agent(sid, session, activity, now)
                if not agent['task'] and 'content' in mc:
                    first = db.execute("SELECT substr(content,1,4096) FROM messages WHERE session_id=? AND role='user' ORDER BY timestamp LIMIT 1", (sid,)).fetchone()
                    if first and first[0]:
                        agent['task'] = clip(first[0].splitlines()[0], 72)
                if session.get('ended_at'):
                    agent.update(state='finished', ended_at=session['ended_at'], alive=False)
                if live is not None:
                    agent['alive'] = sid in live
                    if sid in live:
                        agent['pid'] = live[sid]['pid']
                        agent['cwd'] = agent['cwd'] or live[sid]['cwd']
                    elif session.get('ended_at'):
                        agent['state'] = 'finished'
                        agent['ended_at'] = session['ended_at']
                    else:
                        agent['state'] = 'lost'
                result["agents"].append(agent)
            # Resumes can briefly leave two session records for one process.
            by_process = {}
            for agent in result['agents']:
                key = agent.get('pid') or agent['id']
                old = by_process.get(key)
                if old is None or agent['started'] > old['started']:
                    by_process[key] = agent
            result['agents'] = list(by_process.values())
        finally:
            db.close()

    def _message(self, row, sessions, result):
        sid, t = str(row["session_id"]), row["timestamp"]
        if not isinstance(t, (int, float)):
            return
        activity = self._activity.setdefault(sid, {"last": t, "event": 0, "target": None, "tool": None,
                                                   "action": None, "action_t": 0, "user_t": None,
                                                   "open": 0, "replied": False})
        activity["last"] = max(activity["last"], t)
        session = sessions.get(sid, {})
        cwd = session.get("cwd") or session.get("git_repo_root")
        aid = "hermes:" + sid
        role = row.get("role")
        if role == "user":
            activity["user_t"] = t
            activity["replied"] = False
            return
        if role == "tool":
            self._reply(row, sid, aid, t, activity, result)
            return
        calls = list(_calls(row.get("tool_calls")))
        if not calls and row.get("tool_name") and role != "tool":
            calls = [(None, "0", name, args) for _c, _o, name, args in
                     _calls({"name": row["tool_name"], "arguments": row.get("arguments") or row.get("tool_arguments")})]
        if role == "assistant" and not calls:
            activity["replied"] = True
            return
        for outer, ordinal, name, args in calls:
            short = str(name).rsplit("__", 1)[-1]
            if t >= activity["action_t"]:
                activity.update(action=hermes_action(name, args), action_t=t, tool=name, replied=False)
            call = f"{outer}:{ordinal}" if outer else None
            if outer:
                self._pending.setdefault((sid, outer), []).append((ordinal, name, args, t))
                activity["open"] += 1
            targets = []
            if short in ("read_file", "search_files", "write_file", "patch"):
                path = _path(args.get("path"), cwd, self.home)
                if path:
                    targets = [("read" if short in ("read_file", "search_files") else "write", path)]
            elif short == "terminal":
                targets = _terminal(args.get("command"), self.home)
            # delegate_coding_task: the repo argument is lane evidence, never a write.
            for n, (op, path) in enumerate(targets or [("tool", cwd)]):
                event = {"t": t, "agent_id": aid, "op": op, "path": path,
                         "activity_only": op not in ("read", "write"),
                         "id": f"{aid}:{row['_rid']}:{ordinal}:{n}",
                         "evidence": "attempt" if short in ("write_file", "patch") else "inferred"}
                if call:
                    event["call"] = call
                result["events"].append(event)
                if t >= activity["event"]:
                    activity.update(event=t, target=path)

    def _reply(self, row, sid, aid, t, activity, result):
        outer = row.get("tool_call_id")
        if not outer or (sid, outer) in self._answered:
            return  # duplicate replies are read once
        pending = self._pending.pop((sid, outer), None)
        if pending is None:
            return
        self._answered.add((sid, outer))
        if len(self._answered) > 20000:
            self._answered.clear()
        activity["open"] = max(0, activity["open"] - len(pending))
        data, text = _result(row.get("_reply"))
        delegates = [p for p in pending if _is_delegate(p[1])]
        jobs = list(dict.fromkeys(JOB_STARTED.findall(text or "")))
        if delegates and len(jobs) == len(delegates) and _ok(delegates[0][1], data, text) is not False:
            for (ordinal, _name, args, call_t), job in zip(delegates, jobs):
                target = "gpt:job:" + job
                rel = {"id": f"spawn:{aid}>{target}", "kind": "spawn", "source": aid, "target": target,
                       "t": call_t, "cwd": _path(args.get("repo") or args.get("repo_path"), None, self.home)}
                self._spawned[rel["id"]] = rel
            activity["action"] = clip("Delegated coding job " + jobs[-1], 70)
        for ordinal, name, _args, _t in pending:
            if _is_delegate(name):
                continue
            ok = _ok(name, data, text) if len(pending) == 1 else None
            result["results"].append({"agent_id": aid, "call": f"{outer}:{ordinal}", "ok": ok, "t": t})

    def _agent(self, sid, session, activity, now):
        aid = "hermes:" + sid
        platform = session.get("platform") or session.get("source") or "local"
        parent = session.get("parent_session_id")
        started = session.get("started_at") or activity["last"]
        quiet = now - activity["last"]
        if activity["open"]:
            state, reason = "working", None
        elif activity["replied"]:
            state, reason = "ready", "replied"
        elif quiet > 300:
            state, reason = "quiet", f"no update for {int(quiet // 60)}m"
        else:
            state, reason = "working", None
        action = clip(session.get("last_activity_description"), 70) or activity["action"]
        if state == "ready":
            action = "Waiting for you"
        task_started = activity["user_t"] or started
        return {"id": aid, "family": self.family, "color": self.color,
                "model": session.get("model"),
                "provider": session.get("provider") or session.get("billing_provider"),
                "command": activity["action"],
                "label": "HERMES · " + str(platform) + " " + sid[-8:],
                "parent": "hermes:" + str(parent) if parent else None,
                "status": "working" if state == "working" else "idle",
                "started": started, "elapsed_s": max(0, now - started),
                "target": activity["target"], "last_tool": activity["tool"],
                "task": clip(session.get("title"), 72), "cwd": session.get("cwd") or session.get("git_repo_root"),
                "branch": session.get("git_branch"), "action": action, "task_started": task_started,
                "task_clock": "task" if activity["user_t"] else "session",
                "last_evidence": activity["last"], "state": state, "state_reason": reason,
                "needs_you": False}
