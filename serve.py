#!/usr/bin/env python3
"""Start the walk-around:   python3 serve.py   ->  http://127.0.0.1:8780/

Standard library only. Serves this folder read-only on 127.0.0.1. Ctrl+C to stop.
(Map tiles and the three.js library load from the internet.)
"""
import functools
import sys
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent


class Handler(SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def do_PUT(self):
        self.send_error(405)
    do_POST = do_DELETE = do_PUT


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 8780
    if not (HERE / "assets" / "world.json").exists():
        sys.exit("assets/world.json is missing. Build it first:  ../sheet8_twin/.venv/bin/python build_assets.py")
    srv = ThreadingHTTPServer(("127.0.0.1", port), functools.partial(Handler, directory=str(HERE)))
    url = f"http://127.0.0.1:{port}/"
    print(f"Sheet 8 Walk: {url}  (Ctrl+C to stop)", flush=True)
    if "--no-browser" not in sys.argv:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
