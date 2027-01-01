"""Loopback-only task dashboard. Commands use the CLI's validated transaction path."""
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sqlite3
from urllib.parse import urlsplit

from . import store, tasks, task_feed


def server(home, port, context, execute):
    repo = context()["repo"]
    page = Path(__file__).with_name("tasks.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, value, code=200):
            data = value if isinstance(value, bytes) else json.dumps(value, allow_nan=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "text/html; charset=utf-8" if isinstance(value, bytes) else "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'none'; connect-src 'self'; "
                             "style-src 'unsafe-inline'; script-src 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'")
            self.end_headers()
            self.wfile.write(data)

        def local(self):
            host = f"127.0.0.1:{self.server.server_port}"
            return (self.headers.get("Host") == host and
                    self.headers.get("Origin", "http://" + host) == "http://" + host)

        def do_GET(self):
            if not self.local():
                return self.reply(dict(error="Local access only"), 403)
            path = urlsplit(self.path).path
            if path == "/":
                return self.reply(page)
            if path != "/tasks" and not path.startswith("/history/"):
                return self.reply(dict(error="Unknown path"), 404)
            try:
                with closing(store.connect(home)) as db:
                    if path == "/tasks":
                        return self.reply(tasks.snapshot(db, repo))
                    return self.reply(tasks.history(db, repo, path[9:]))
            except (sqlite3.Error, OSError, ValueError):
                self.reply(dict(error="Task store unavailable"), 503)

        def do_POST(self):
            if (not self.local() or self.path != "/tasks" or
                    self.headers.get("Content-Type") != "application/json" or
                    self.headers.get("X-Earth-Task") != "1"):
                return self.reply(dict(error="Use the local editor"), 403)
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 1 <= size <= 32768:
                    raise ValueError("Expected a small task command")
                data = json.loads(self.rfile.read(size))
                if not isinstance(data, dict) or "layer" in data:
                    raise ValueError("Use the CLI for layer files")
                with closing(store.connect(home)) as db:
                    result = execute(db, context(), data)
                self.reply(result)
            except (ValueError, TypeError) as exc:
                self.reply(dict(error=str(exc)), 409)
            except (sqlite3.Error, OSError):
                self.reply(dict(error="Task store unavailable"), 503)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def serve(home, port, context, execute):
    with server(home, port, context, execute) as http:
        print(f"Engine tasks at http://127.0.0.1:{http.server_port}/", flush=True)
        stop, thread = task_feed.start(home, context()["repo"])
        try:
            http.serve_forever()
        finally:
            stop.set()
            thread.join(timeout=2)
