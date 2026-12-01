"""Live preview of the page: rebuilds index.html whenever the post, the template, the styles or the figures change,
and reloads the open browser tab at the same scroll position.

    python site/serve.py            # then open http://localhost:8000
    python site/serve.py --port 8001

A failed build keeps the last good page and shows the error in a banner until the next build succeeds.
"""
import argparse
import http.server
import importlib
import json
import threading
import time
import traceback
from pathlib import Path

import build

ROOT = build.ROOT
WATCH = [ROOT / "diffusion_rl.md", ROOT / "site", ROOT / "materials"]
STATE = {"version": 0, "error": ""}

RELOAD = """
<script>
(function () {
  var version = %d, key = "preview-scroll";
  var saved = sessionStorage.getItem(key);
  if (saved !== null) {
    sessionStorage.removeItem(key);
    var y = Number(saved), restore = function () { window.scrollTo(0, y); };
    restore();
    window.addEventListener("load", restore);
    // MathJax and the figures change the height of the page after load.
    if (window.MathJax && MathJax.startup) MathJax.startup.promise.then(restore);
    setTimeout(restore, 1500);
  }
  var banner = document.createElement("pre");
  banner.style.cssText = "position:fixed;left:0;right:0;bottom:0;margin:0;max-height:40vh;overflow:auto;" +
    "padding:10px 14px;background:#b71c1c;color:#fff;font-size:12px;z-index:9999;display:none;white-space:pre-wrap";
  document.addEventListener("DOMContentLoaded", function () { document.body.appendChild(banner); });
  setInterval(function () {
    fetch("/__version", {cache: "no-store"}).then(function (r) { return r.json(); }).then(function (s) {
      banner.style.display = s.error ? "block" : "none";
      banner.textContent = s.error ? "build failed, showing the last good page\\n\\n" + s.error : "";
      if (s.version !== version && !s.error) {
        sessionStorage.setItem(key, String(window.scrollY));
        location.reload();
      }
    }).catch(function () {});
  }, 800);
})();
</script>
"""


def snapshot():
    files = []
    for p in WATCH:
        files += [p] if p.is_file() else [f for f in p.rglob("*") if f.is_file()]
    # Reloading build.py writes its bytecode into site/__pycache__, which must not trigger another build.
    skip = lambda f: "__pycache__" in f.parts or f.name in ("serve.py", ".DS_Store")
    out = {}
    for f in files:
        if skip(f):
            continue
        try:
            out[str(f)] = f.stat().st_mtime
        except FileNotFoundError:   # deleted or replaced between the listing and the stat
            pass
    return out


def rebuild():
    global build
    try:
        build = importlib.reload(build)
        build.main()
        STATE["error"] = ""
    except Exception:
        STATE["error"] = traceback.format_exc()
        print(STATE["error"], flush=True)
    STATE["version"] += 1


def watch(interval=0.5):
    seen = snapshot()
    while True:
        time.sleep(interval)
        try:
            now = snapshot()
            if now != seen:
                changed = sorted(set(now) ^ set(seen) | {f for f in now if seen.get(f) != now[f]})
                print("changed:", ", ".join(str(Path(f).relative_to(ROOT)) for f in changed[:5]), flush=True)
                # Editors often write a file in several steps; wait until it settles.
                time.sleep(0.3)
                seen = snapshot()
                rebuild()
        except Exception:
            traceback.print_exc()


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_GET(self):
        path = self.path.split("?")[0].split("#")[0]
        if path == "/__version":
            return self._send(json.dumps(STATE).encode(), "application/json")
        if path in ("/", "/index.html"):
            page = (ROOT / "index.html").read_text()
            page = page.replace("</body>", RELOAD % STATE["version"] + "</body>", 1)
            return self._send(page.encode(), "text/html; charset=utf-8")
        return super().do_GET()

    def _send(self, body, ctype):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    rebuild()
    threading.Thread(target=watch, daemon=True).start()
    server = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"preview at http://localhost:{args.port}  (watching diffusion_rl.md, site/, materials/)", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
