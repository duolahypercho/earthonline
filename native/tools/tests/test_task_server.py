"""The operator, a worker, and a new process see the same board offline."""
from contextlib import closing
from http.client import HTTPConnection
import json
import re
from pathlib import Path
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import engine_tasks
import earth_perf_mcp as mcp
from earth_perf import store, task_server


class Server(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name).resolve()
        http = task_server.server(self.home, 0, engine_tasks.context, engine_tasks.execute)
        self.port = http.server_port
        self.addCleanup(http.server_close)
        self.addCleanup(http.shutdown)
        threading.Thread(target=http.serve_forever, kwargs=dict(poll_interval=.03), daemon=True).start()
        self.headers = {"Content-Type": "application/json", "X-Earth-Task": "1"}

    def request(self, path, cmd=None, expected=200, headers=None):
        with closing(HTTPConnection("127.0.0.1", self.port, timeout=5)) as conn:
            if cmd is None:
                conn.request("GET", path)
            else:
                conn.request("POST", path, json.dumps(cmd), self.headers if headers is None else headers)
            res = conn.getresponse()
            body = res.read()
            self.assertEqual(res.status, expected, body)
            return json.loads(body) if path != "/" else body

    def mcp(self, name, **args):
        with closing(store.connect(self.home)) as db:
            return mcp.call(db, self.home, "alice", name, args)

    def test_editor_pages_use_neutral_controls_and_text(self):
        inspector = Path(task_server.__file__).with_name("inspector.html")
        for page in [self.request("/").decode(), inspector.read_text()]:
            css = page.split("<style>", 1)[1].split("</style>", 1)[0]
            colors = re.findall(r"#([0-9a-fA-F]{3,8})\b", css)
            self.assertTrue(colors)
            for color in colors:
                width = 1 if len(color) <= 4 else 2
                channels = {color[i:i + width] for i in range(0, 3 * width, width)}
                self.assertEqual(len(channels), 1, color)

    def test_offline_agent_to_human_review(self):
        self.assertIn(b"Work queue", self.request("/"))
        row = self.request("/tasks", dict(op="add", id="CHECK", title="Check sky",
                                         goal="Compare poses", actor="lead"))
        self.assertEqual(self.mcp("earth_tasks", state="ready")["tasks"][0]["id"], "CHECK")
        claim = self.mcp("earth_task_update", op="claim", id="CHECK", seq=row["seq"], read_only=True)
        self.request("/tasks", dict(op="assign", id="CHECK", seq=row["seq"], actor="lead", assignee="B"), 409)
        self.assertEqual(self.request("/tasks")[0]["assignee"], "mcp-alice")
        self.mcp("earth_task_update", op="submit", id="CHECK", seq=claim["seq"], note="Frame 5")
        review = self.request("/tasks")[0]
        self.assertEqual(review["state"], "review")
        self.request("/tasks", dict(op="accept", id="CHECK", actor="lead", note="Matched", seq=review["seq"]))
        self.assertEqual(self.mcp("earth_tasks", id="CHECK")["task"]["state"], "accepted")
        self.assertEqual([e["action"] for e in self.request("/history/CHECK")],
                         ["add", "claim", "submit", "accept"])

    def test_foreign_origin_and_path_rejected(self):
        cmd = dict(op="add", id="A", actor="reader", title="x", goal="y")
        for headers in [{}, dict(self.headers, Origin="https://example.org"), dict(self.headers, Host="bad")]:
            self.request("/tasks", cmd, 403, headers)
        self.request("/tasks", dict(cmd, layer="/etc/hosts"), 409)
        self.assertEqual(self.request("/tasks"), [])
