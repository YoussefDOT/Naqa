"""
Local dev server for Naqāʾ.

Plain `python3 -m http.server` does NOT send the COOP/COEP headers that
FFmpeg.wasm needs for SharedArrayBuffer, so in-browser video assembly fails.
This server is identical but adds those two headers.

Run:  python3 serve.py        (then open http://localhost:8000)
"""
import http.server

PORT = 8000


class COIRequestHandler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        # These two headers make the page "cross-origin isolated",
        # which is what unlocks SharedArrayBuffer for FFmpeg.wasm.
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


if __name__ == "__main__":
    with http.server.ThreadingHTTPServer(("", PORT), COIRequestHandler) as httpd:
        print(f"Serving Naqāʾ at http://localhost:{PORT}")
        httpd.serve_forever()
