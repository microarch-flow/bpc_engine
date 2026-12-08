"""Serve the local, read-only model structure browser using the standard library."""
import argparse
import json
import socket
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources

from .catalog import MODELS, model_detail, model_index


_ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/static/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/static/graph.js": ("graph.js", "text/javascript; charset=utf-8"),
    "/static/style.css": ("style.css", "text/css; charset=utf-8"),
    "/static/math.woff2": ("math.woff2", "font/woff2"),
    "/static/math-font-license.txt": ("math-font-license.txt", "text/plain; charset=utf-8"),
}


class ViewerHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self._serve(include_body=True)

    def do_HEAD(self):
        self._serve(include_body=False)

    def _serve(self, include_body: bool):
        path = self.path.partition("?")[0]
        if path in _ASSETS:
            name, content_type = _ASSETS[path]
            body = (resources.files(__package__) / "static" / name).read_bytes()
        elif path == "/api/models":
            body = self._json(model_index())
            content_type = "application/json; charset=utf-8"
        elif path.startswith("/api/models/") and (key := path[len("/api/models/"):]) in MODELS:
            body = self._json(model_detail(key))
            content_type = "application/json; charset=utf-8"
        else:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if include_body:
            self.wfile.write(body)

    @staticmethod
    def _json(value: dict) -> bytes:
        return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def create_server(host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    if ":" in host:
        return _IPv6Server((host, port), ViewerHandler)
    return ThreadingHTTPServer((host, port), ViewerHandler)


class _IPv6Server(ThreadingHTTPServer):
    address_family = socket.AF_INET6


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the BPC model structure browser.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="HTTP port (default: 8000)")
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")
    try:
        server = create_server(args.host, args.port)
    except OSError as exc:
        parser.exit(1, f"Cannot start the model browser: {exc}\n")
    with server:
        host, port = server.server_address[:2]
        address = f"[{host}]" if ":" in host else host
        print(f"BPC 模型结构浏览器  http://{address}:{port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
