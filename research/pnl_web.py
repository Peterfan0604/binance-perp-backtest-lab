
import json
import os
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pnl_dashboard as pdash

HOST, PORT = "127.0.0.1", 8787
URL = f"http://{HOST}:{PORT}/"


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path in ("/", "/index.html"):
            try:
                body = pdash.build_html(serve=True).encode("utf-8")
            except Exception as e:
                self.send_error(500, f"build_html: {type(e).__name__}")
                print(f"[錯誤] build_html: {e!r}", file=sys.stderr)
                return
            self._send(200, "text/html; charset=utf-8", body)
        elif self.path.split("?")[0] == "/api/stamp":
            body = json.dumps({"stamp": pdash.log_stamp()}).encode("utf-8")
            self._send(200, "application/json", body)
        elif self.path == "/favicon.ico":
            self._send(204, "text/plain", b"")
        else:
            self.send_error(404)

    def _send(self, code, ctype, body):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        pass


def main():
    no_open = "--no-open" in sys.argv
    try:
        ThreadingHTTPServer.allow_reuse_address = False
        srv = ThreadingHTTPServer((HOST, PORT), Handler)
    except OSError:
        print(f"[已在執行] {URL}（連線埠 {PORT} 使用中，直接開頁面）")
        if not no_open:
            webbrowser.open(URL)
        return
    print(f"[Dashboard] {URL}")
    print("  每次整理頁面都是當下最新 log；有新平倉頁面自動刷新。Ctrl+C 停止。")
    if not no_open:
        webbrowser.open(URL)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[停止]")


if __name__ == "__main__":
    main()
