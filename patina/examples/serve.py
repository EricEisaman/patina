# Dev server with COOP/COEP headers for SharedArrayBuffer / threads.
# Run from repo root: python3 examples/serve.py
# Open http://localhost:8000/examples/
import http.server, functools, pathlib
root = pathlib.Path(__file__).resolve().parent.parent
class H(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(root), **kw)
    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        super().end_headers()
    def guess_type(self, path):
        if path.endswith(".wasm"):
            return "application/wasm"
        return super().guess_type(path)
http.server.ThreadingHTTPServer(("127.0.0.1", 8000), H).serve_forever()
