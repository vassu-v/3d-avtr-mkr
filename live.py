"""Live motion capture: python live.py <name>   -> opens http://localhost:8475 with the character and a "Live" row.

The camera picture and videos are worked on inside your own browser. Nothing is sent anywhere.
Needs finished/my-character.glb, `npm install` in viewer/, and the tracking models (python live.py --models downloads them).
"""

import base64
import functools
import glob
import gzip
import http.server
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import webbrowser

ROOT = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
LIVE, VIEW = f"{ROOT}/live", f"{ROOT}/viewer"
MODELS = {  # file: address, size in MB
    "pose_landmarker_full.task": ("pose_landmarker/pose_landmarker_full/float16/latest", 9.4),
    "pose_landmarker_heavy.task": ("pose_landmarker/pose_landmarker_heavy/float16/latest", 30.7),
    "hand_landmarker.task": ("hand_landmarker/hand_landmarker/float16/latest", 7.8),
    "face_landmarker.task": ("face_landmarker/face_landmarker/float16/latest", 3.8),
}


def models():
    os.makedirs(f"{LIVE}/models", exist_ok=True)
    for f, (where, size) in MODELS.items():
        if not os.path.exists(f"{LIVE}/models/{f}"):
            print(f"Downloading {f}, {size} MB, from Google's MediaPipe store")
            urllib.request.urlretrieve(f"https://storage.googleapis.com/mediapipe-models/{where}/{f}", f"{LIVE}/models/{f}.part")
            os.replace(f"{LIVE}/models/{f}.part", f"{LIVE}/models/{f}")


def build(name):
    """viewer/main.js + live/src -> one page with the character inside, and the tracking worker."""
    sys.path.insert(0, f"{ROOT}/pipeline")
    os.environ["CHARACTER"] = name
    from viewer import SRC, page_code  # the same page as the finished one

    esbuild = f"{SRC}/node_modules/esbuild/bin/esbuild"
    env = dict(os.environ, NODE_PATH=f"{SRC}/node_modules")
    with tempfile.TemporaryDirectory(dir=LIVE) as tmp:
        shutil.copytree(f"{LIVE}/src", f"{tmp}/src")
        open(f"{tmp}/src/main.js", "w", encoding="utf8").write(page_code())
        open(f"{tmp}/src/page.js", "w", encoding="utf8").write('import "./live.js";\nimport "./main.js";\n')
        run = lambda src, out: subprocess.run(["node", esbuild, f"{tmp}/src/{src}", "--bundle", "--minify", "--format=iife", f"--outfile={out}", "--log-level=warning"], check=True, env=env)
        run("page.js", f"{tmp}/page.js")
        run("worker.js", f"{LIVE}/worker.js")
        script = open(f"{tmp}/page.js", encoding="utf8").read().replace("</script", "<\\/script")
    model = base64.b64encode(gzip.compress(open(f"{ROOT}/characters/{name}/finished/my-character.glb", "rb").read(), 6)).decode()
    page = open(f"{VIEW}/page.html", encoding="utf8").read().replace("@GLB@", model).replace("@JS@", script)
    os.makedirs(f"{ROOT}/characters/{name}/work", exist_ok=True)
    open(f"{ROOT}/characters/{name}/work/live.html", "w", encoding="utf8").write(page)
    if not os.path.exists(f"{LIVE}/wasm"):
        shutil.copytree(f"{SRC}/node_modules/@mediapipe/tasks-vision/wasm", f"{LIVE}/wasm")


class Server(http.server.SimpleHTTPRequestHandler):
    """Gives out the page and the live folder, only to this computer."""

    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript", ".wasm": "application/wasm"}

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/":
            self.path = f"/characters/{self.server.character}/work/live.html"
        elif not (path.startswith("/live/") or path.startswith("/test/")) or ".." in path:
            return self.send_error(404)
        elif path.startswith("/test/"):
            self.path = f"/characters/{self.server.character}/work{path}"
        super().do_GET()

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")  # always the newest build
        super().end_headers()

    def log_message(self, *a):
        pass


def main():
    names = [os.path.basename(os.path.dirname(os.path.dirname(f))) for f in glob.glob(f"{ROOT}/characters/*/finished/my-character.glb")]
    if "--models" in sys.argv:
        return models()
    name = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else (names[0] if len(names) == 1 else "")
    if name not in names:
        raise SystemExit(f"python live.py <name>. Finished characters: {', '.join(names) or 'none yet'}")
    if any(not os.path.exists(f"{LIVE}/models/{f}") for f in MODELS):
        raise SystemExit("The tracking models are missing. Download them once (52 MB) with: python live.py --models")
    build(name)
    port = 8475
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), functools.partial(Server, directory=ROOT))
    server.character = name
    print(f"Open http://localhost:{port}   (stop with Ctrl+C)", flush=True)
    if "--quiet" not in sys.argv:
        webbrowser.open(f"http://localhost:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
