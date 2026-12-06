"""Fixtures use the sessions/messages shape discovered in ~/.hermes/state.db."""
import json
import sqlite3
import tempfile
import time
import unittest
from pathlib import Path

from collectors.hermes import Collector, _terminal


class HermesTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.home = Path(self.temp.name)
        (self.home / ".hermes").mkdir()
        self.path = self.home / ".hermes/state.db"
        self.db = sqlite3.connect(self.path)
        self.addCleanup(self.db.close)
        self.db.executescript('''
            CREATE TABLE sessions (
                id TEXT PRIMARY KEY, source TEXT NOT NULL, parent_session_id TEXT,
                started_at REAL NOT NULL, ended_at REAL, cwd TEXT, title TEXT);
            CREATE TABLE messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL,
                role TEXT NOT NULL, content TEXT, tool_call_id TEXT,
                tool_calls TEXT, tool_name TEXT, timestamp REAL NOT NULL);
        ''')
        self.now = 10000.
        self.session("main-telegram", "telegram")
        self.col = Collector(self.home)

    def session(self, sid, source="cli", parent=None, ended=None):
        self.db.execute("INSERT INTO sessions VALUES (?,?,?,?,?,?,?)",
                        (sid, source, parent, 100., ended, "/workspace/repo",
                         "Assistant identity and model inquiry"))
        self.db.commit()

    def message(self, calls=None, t=None, sid="main-telegram", tool_name=None, role="assistant",
                content="SECRET transcript", call_id=None):
        self.db.execute("INSERT INTO messages(session_id,role,content,tool_calls,tool_name,timestamp,tool_call_id) "
                        "VALUES (?,?,?,?,?,?,?)", (sid, role, content,
                                                    json.dumps(calls) if role != "tool" else None, tool_name,
                                                    self.now if t is None else t, call_id))
        self.db.commit()

    def reply(self, call_id, result, sid="main-telegram", tool="mcp__coding_tools__delegate_coding_task", t=None):
        body = json.dumps(result if isinstance(result, dict) else {"result": result})
        self.message(role="tool", sid=sid, tool_name=tool, call_id=call_id, t=t,
                     content='<untrusted_tool_result source="tool">' + body + '</untrusted_tool_result>')

    @staticmethod
    def call(tool, cid=None, **args):
        call = {"function": {"name": tool, "arguments": json.dumps(args)}}
        if cid:
            call["id"] = cid
        return call

    def test_paths_wrappers_privacy_and_readonly(self):
        self.message([self.call("read_file", path="a.py"),
                      self.call("search_files", path="/workspace/src", pattern="SECRET"),
                      self.call("write_file", path="b.py", content="SECRET"),
                      self.call("patch", path="c.py", new_string="SECRET"),
                      self.call("tool_call", name="read_file", arguments={"path": "d.py"}),
                      self.call("tool_call", calls=[{"name": "write_file", "arguments": {"path": "e.py"}}]),
                      self.call("cronjob", path="ignored"), self.call("kanban", path="ignored")])
        before = self.path.read_bytes()
        out = self.col.poll(self.now)
        self.assertEqual(out["errors"], [])
        self.assertEqual([e["op"] for e in out["events"] if e["op"] != "tool"], ["read", "read", "write", "write", "read", "write"])
        self.assertEqual(out["events"][0]["path"], "/workspace/repo/a.py")
        self.assertNotIn("SECRET", json.dumps(out))
        self.assertEqual(before, self.path.read_bytes())
        agent = out["agents"][0]
        self.assertEqual(agent["family"], "hermes")
        self.assertEqual(agent["color"], "#FFD400")
        self.assertIn("HERMES · telegram", agent["label"])
        self.assertEqual(agent["status"], "working")
        self.assertLessEqual({"id", "family", "color", "label", "parent", "status",
                              "started", "elapsed_s", "target", "last_tool"}, set(agent))
        self.assertEqual(agent["task"], "Assistant identity and model inquiry")
        self.assertEqual(agent["task_clock"], "session")
        self.assertEqual(self.col.poll(self.now + 61)["agents"][0]["status"], "working")
        self.assertEqual(self.col.poll(self.now + 1801)["agents"], [])

    def test_watermark_window_and_activity(self):
        self.message([self.call("read_file", path="old")], t=self.now - 7201)
        self.message([self.call("read_file", path="recent")], t=self.now - 7199)
        self.message(t=self.now - 10)
        out = self.col.poll(self.now)
        self.assertEqual(len(out["events"]), 1)
        self.assertEqual(out["agents"][0]["status"], "idle")
        self.assertEqual(self.col.poll(self.now)["events"], [])
        # A late-arriving row with an equal/older timestamp is still new.
        self.message([self.call("patch", path="new")], t=self.now - 10)
        self.assertEqual(len(self.col.poll(self.now)["events"]), 1)
        self.assertEqual(self.col.poll(self.now + 1800)["agents"], [])

    def test_delegations_and_session_children(self):
        self.session("child", parent="main-telegram")
        self.session("ended", ended=self.now)
        self.session("second")
        self.message(sid="child")
        self.message(sid="ended")
        self.message(role="user", content="SECRET ask", t=self.now - 50)
        # Real shape: outer tool_call wrapper; the reply's tool_call_id is the OUTER id.
        batch = self.call("tool_call", cid="toolu_A", calls=[{"name": "mcp__coding_tools__delegate_coding_task",
                          "arguments": {"repo": "/workspace/repo", "task": "SECRET Update viewer"}}])
        self.message([batch], t=self.now - 40)
        self.reply("toolu_A", "Coding job 20261130-200149 started in /workspace/repo (SECRET)", t=self.now - 39)
        self.reply("toolu_A", "Coding job 20261130-200149 started in /workspace/repo", t=self.now - 38)
        # A second root delegating into the same checkout with the bare tool name.
        self.message([self.call("delegate_coding_task", cid="call_B", repo="/workspace/repo", task="x")],
                     sid="second", t=self.now - 30)
        self.reply("call_B", "Coding job 20261130-203648 started in /workspace/repo", sid="second",
                   tool="delegate_coding_task", t=self.now - 29)
        # An error reply stays unlinked even if it mentions a job id.
        self.message([self.call("delegate_coding_task", cid="call_C", repo="/workspace/repo", task="x")],
                     sid="second", t=self.now - 20)
        self.reply("call_C", {"error": "Coding job 20261130-999999 started? no, queue full"}, sid="second",
                   tool="delegate_coding_task", t=self.now - 19)
        out = self.col.poll(self.now)
        self.assertEqual(out["errors"], [])
        agents = {a["id"]: a for a in out["agents"]}
        self.assertEqual(agents["hermes:child"]["parent"], "hermes:main-telegram")
        self.assertEqual(agents["hermes:ended"]["state"], "finished")
        self.assertFalse([a for a in agents.values() if a["family"] == "gpt"])  # no synthetic children
        self.assertTrue(all(e["op"] == "tool" for e in out["events"]))                                    # a repo is not a write
        self.assertEqual(sorted((r["source"], r["target"], r["kind"]) for r in out["relationships"]),
                         [("hermes:main-telegram", "gpt:job:20261130-200149", "spawn"),
                          ("hermes:second", "gpt:job:20261130-203648", "spawn")])
        main = agents["hermes:main-telegram"]
        self.assertEqual((main["task_started"], main["task_clock"]), (self.now - 50, "task"))
        self.assertEqual(main["action"], "Delegated coding job 20261130-200149")
        self.assertNotIn("SECRET", json.dumps(out))
        later = self.col.poll(self.now + 2)
        self.assertEqual(len(later["relationships"]), 2)  # kept so a later job row still joins
        self.assertEqual(later["events"], [])

    def test_write_results_pair_by_outer_call(self):
        self.message([self.call("write_file", cid="w1", path="b.py", content="SECRET")], t=self.now - 5)
        self.message([self.call("patch", cid="p1", path="c.py", new_string="SECRET")], t=self.now - 4)
        self.reply("w1", {"verified": True, "bytes_written": 5, "resolved_path": "/workspace/repo/b.py"},
                   tool="write_file", t=self.now - 3)
        self.reply("p1", {"success": False, "error": "no match"}, tool="patch", t=self.now - 2)
        out = self.col.poll(self.now)
        calls = {e["path"].rsplit("/", 1)[-1]: e["call"] for e in out["events"]}
        self.assertEqual(sorted((r["call"], r["ok"]) for r in out["results"]),
                         sorted([(calls["b.py"], True), (calls["c.py"], False)]))
        self.assertEqual({e["evidence"] for e in out["events"]}, {"attempt"})

    def test_terminal(self):
        base = "/workspace/"
        cases = [
            ("cat {p}in >{p}out", [("read", "in"), ("write", "out")]),
            ("cp {p}in {p}out", [("read", "in"), ("write", "out")]),
            ("cp -t {p}out {p}in", [("write", "out"), ("read", "in")]),
            ("mv {p}in relative", [("read", "in")]),
            ("sed -i 's/a/b/' {p}in", [("write", "in")]),
            ("cat {p}in | tee -a {p}out", [("read", "in"), ("write", "out")]),
            ("cat '{p}with space' >> {p}out; cat {p}other", [("read", "with space"), ("write", "out"), ("read", "other")]),
            ("cat /etc/passwd\ncat {p}in", [("read", "in")]),
            ("cat ~/in >~/out", [("read", "in"), ("write", "out")]),
        ]
        for command, expected in cases:
            with self.subTest(command=command):
                self.assertEqual(_terminal(command.format(p=base), home="/workspace"), [(op, base + p) for op, p in expected])
        self.assertEqual(_terminal("cat 'unterminated", home="/workspace"), [])
        self.assertEqual(_terminal("cat ~/in/*.py", home="/workspace"), [])

    def test_malformed_and_missing(self):
        self.message([self.call("read_file", path="valid"), {"function": []},
                      {"function": {"name": "terminal", "arguments": "{broken"}}])
        self.assertEqual(len(self.col.poll(self.now)["events"]), 1)
        missing = Collector(self.home / "missing")
        missing_out = missing.poll(self.now)
        self.assertEqual(missing_out["errors"], [])
        self.assertEqual(missing_out["agents"], [])
        self.assertFalse(missing.database.exists())
        self.db.execute("DROP TABLE messages")
        self.db.commit()
        self.assertEqual(self.col.poll(self.now)["errors"][0]["error"], "Unsupported schema")

    def test_discovery_with_direct_arguments(self):
        self.db.execute("ALTER TABLE messages ADD COLUMN tool_arguments TEXT")
        self.message(tool_name="read_file")
        self.db.execute("UPDATE messages SET tool_arguments=?", (json.dumps({"path": "direct"}),))
        self.db.commit()
        self.assertEqual(self.col.poll(self.now)["events"][0]["path"], "/workspace/repo/direct")

    def test_subsequent_poll_budget(self):
        self.message()
        self.col.poll(self.now)
        start = time.monotonic()
        self.assertEqual(self.col.poll(self.now)["events"], [])
        self.assertLess(time.monotonic() - start, .3)


if __name__ == "__main__":
    unittest.main()


def test_live_registry_dedup_and_dead_process(tmp_path):
    import os
    root = tmp_path / '.hermes'
    (root / 'runtime').mkdir(parents=True)
    with sqlite3.connect(root / 'state.db') as db:
        db.executescript('CREATE TABLE sessions (id, started_at, cwd);'
                         'CREATE TABLE messages (session_id, timestamp, role);')
        db.executemany('INSERT INTO sessions VALUES (?,?,?)', [('old', 90, None), ('new', 95, '/vault'), ('dead', 99, None)])
        db.executemany('INSERT INTO messages VALUES (?,100,"assistant")', [('old',), ('new',), ('dead',)])
    registry = root / 'runtime/active_sessions.json'
    registry.write_text(json.dumps(dict(entries=[dict(session_id=sid, pid=pid) for sid, pid in
        [('old', os.getpid()), ('new', os.getpid()), ('dead', 999999999)]])))
    c = Collector(tmp_path)
    rows = c.poll(101)['agents']
    assert [r['id'] for r in rows if r.get('alive')] == ['hermes:new']
    assert next(r for r in rows if r['id'] == 'hermes:dead')['state'] == 'lost'
    registry.write_text('{"entries": []}')
    assert all(not r['alive'] for r in c.poll(102)['agents'])
    assert c.poll(1900)['agents'] == []
