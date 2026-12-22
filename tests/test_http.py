import json
import os
import tempfile
import threading
import unittest
import urllib.error
from http.server import HTTPServer
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from videoedit.client import agent
from videoedit.render import save
from videoedit.server import decode_messages, handler


class Chat(unittest.TestCase):
    def test_inline_and_retry(self):
        attempts = []

        def fake(messages, limit):
            self.assertEqual(len(messages), 2)
            self.assertEqual(messages[1]["content"][1]["image"].size, (80, 60))
            attempts.append(messages[0]["content"][0]["text"])
            success = json.dumps(
                {"action": "keep", "diagnosis": "fine", "state": "ok", "branches": []}
            )
            return ("bad" if len(attempts) == 1 else success, 100, 30)

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        pack = root / "packet"
        pack.mkdir()
        Image.new("RGB", (80, 60), "green").save(pack / "one.jpg")
        save(pack / "packet.json", {"role": "plan", "input": {}, "images": ["one.jpg"]})
        (pack / "system.txt").write_text("Return JSON")
        server = HTTPServer(("127.0.0.1", 0), handler(fake, "testing", "demo"))
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        opts = {"model": "demo", "url": f"http://127.0.0.1:{server.server_port}/v1"}
        with self.assertRaises(urllib.error.HTTPError):
            agent(pack, root / "wrong.json", **opts)
        with patch.dict(os.environ, {"EXAMPLE_KEY": "testing", "NO_PROXY": "127.0.0.1"}):
            result = agent(pack, root / "result.json", env="EXAMPLE_KEY", **opts)
        self.assertEqual(result["action"], "keep")
        self.assertIn("validation error", attempts[1])
        self.assertTrue((root / "result.attempt1.json").exists())

    def test_refuse_remote_image(self):
        part = {"type": "image_url", "image_url": {"url": "https://example.org/file"}}
        with self.assertRaises(ValueError):
            decode_messages(
                {
                    "messages": [
                        {"role": "system", "content": "test"},
                        {"role": "user", "content": [part]},
                    ]
                }
            )
