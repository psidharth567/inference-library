"""Batch reliability on a laptop: no GPU, no model, a few seconds.

    python examples/cpu_demo.py

A stub OpenAI-compatible server misbehaves on purpose: it returns malformed JSON for some
prompts, goes down in the middle of the run, and permanently fails some rows until it is
"repaired". The real `inference batch` command runs against it twice.
"""

from __future__ import annotations

import json
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from inference_lib.cli import main as inference

ROWS, OUTAGE_AT, OUTAGE_SECONDS = 200, 60, 1.5
SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "integer"}},
    "required": ["answer"],
}


class Stub(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), Handler)
        self.lock = threading.Lock()
        self.completions = 0
        self.down_until = 0.0
        self.repaired = False


class Handler(BaseHTTPRequestHandler):
    server: Stub

    def log_message(self, *args) -> None:
        pass

    def reply(self, body: dict, status: int = 200) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        if time.time() < self.server.down_until:
            self.close_connection = True
        elif self.path.endswith("/models"):
            self.reply({"object": "list", "data": [{"id": "stub", "object": "model"}]})
        else:
            self.reply({"version": "stub"})

    def do_POST(self) -> None:
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with self.server.lock:
            self.server.completions += 1
            if self.server.completions == OUTAGE_AT:
                self.server.down_until = time.time() + OUTAGE_SECONDS
        if time.time() < self.server.down_until:
            self.close_connection = True  # drop the connection, as a crashed server would
            return
        messages = request["messages"]
        number = int(messages[0]["content"].split()[-1])
        if number % 50 == 7 and not self.server.repaired:
            self.reply({"error": {"message": "row cannot be processed"}}, status=400)
            return
        asked_before = len(messages) > 1
        text = "Sure! The answer is" if number % 10 == 3 and not asked_before else json.dumps({"answer": number * 2})
        self.reply(
            {
                "id": "x",
                "object": "chat.completion",
                "created": 0,
                "model": "stub",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
            }
        )


def main() -> None:
    server = Stub()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "in.jsonl").write_text("".join(json.dumps({"prompt": f"Double {i}"}) + "\n" for i in range(ROWS)))
        (work / "schema.json").write_text(json.dumps(SCHEMA))
        command = ["batch", "-m", "stub", "-i", str(work / "in.jsonl"), "-o", str(work / "out.jsonl")]
        command += ["--base-url", f"http://127.0.0.1:{server.server_port}/v1", "--no-auto-serve", "--no-tqdm"]
        command += ["--json-schema", str(work / "schema.json"), "--concurrency", "16"]

        for title in ("first run", "same command again, after the repair"):
            before = server.completions
            print(f"\n=== {title} ===", flush=True)
            try:
                inference(command)
            except SystemExit as exit_:
                print(f"exit code {exit_.code}")
            print(f"requests sent: {server.completions - before}")
            server.repaired = True

        rows = [json.loads(line) for line in (work / "out.jsonl").open()]
        answers = {row["_idx"]: row["parsed"]["answer"] for row in rows if not row["error"]}
        assert answers == {i: 2 * i for i in range(ROWS)}
        print(f"\nall {ROWS} rows present once, parsed and correct")


if __name__ == "__main__":
    main()
