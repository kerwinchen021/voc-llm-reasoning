# Serve the zips in this folder on 127.0.0.1:8765 for 10 minutes, with CORS / private-network headers, so the Overleaf tab
# in the built-in browser can fetch them and hand them to Overleaf's own "Upload project" input. Read-only; exits by itself.
import http.server, os, threading
os.chdir(os.path.dirname(os.path.abspath(__file__)))
class H(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "https://www.overleaf.com")
        self.send_header("Access-Control-Allow-Private-Network", "true")
        self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "*")
        super().end_headers()
    def do_OPTIONS(self):
        self.send_response(204); self.end_headers()
    def list_directory(self, path):
        self.send_error(404); return None
s = http.server.ThreadingHTTPServer(("127.0.0.1", 8765), H)
threading.Timer(600, s.shutdown).start()
print("serving for 10 minutes"); s.serve_forever(); print("stopped")
