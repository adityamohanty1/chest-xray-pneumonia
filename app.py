"""
Browser app for the pneumonia X-ray model.   python app.py

Runs only on this computer. Images are never uploaded anywhere.
If accounts are set up, pressing Save sends the score (not the image) to Firebase.
"""
import base64
import io
import json
import tempfile
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
from PIL import Image

import pneumonia_model as pm

HERE = Path(__file__).resolve().parent
PORT = 8765
MAX_BYTES = 80_000_000
VIEW_SIZE = 720
FILES = {"scene.js": "text/javascript", "config.js": "text/javascript", "account.js": "text/javascript", "look.css": "text/css",
         "fonts/archivo.woff2": "font/woff2",
         **{f"firebase/firebase-{x}-compat.js": "text/javascript" for x in ("app", "auth", "firestore")}}
SAMPLES = HERE / "demo" / "sample_images"

device = pm.pick_device()
lock = threading.Lock()      # one image through the model at a time
loaded = {}


def list_models():
    """Best choice first: shared models, your own, the quick trial, then the demo."""
    out = {f"shared-{f.stem}": dict(path=f, kind="shared", label=f.stem.replace("_", " "), order=(0, 0))
           for f in sorted((HERE / "models").glob("*.pt"))}
    for folder, kind in (("work", "full"), ("work/quick", "quick"), ("demo/work", "demo")):
        for f in (HERE / folder).glob("ratio*_seed*.pt"):
            ratio, seed = f.stem.replace("ratio", "").split("_seed")
            label = f"{ratio}:1 training mix, run {int(seed) + 1}"
            if kind == "quick":
                label = "Quick trial model"
            elif kind == "demo":
                label = f"Demo model {ratio}:1 (fake images)"
            out[f"{kind}-{f.stem}"] = dict(path=f, kind=kind, label=label, order=(int(ratio), int(seed)))
    rank = {"shared": 0, "full": 1, "quick": 2, "demo": 3}
    return dict(sorted(out.items(), key=lambda kv: (rank[kv[1]["kind"]], kv[1]["order"])))


def get_model(key):
    path = list_models()[key]["path"]
    stamp = (key, path.stat().st_mtime)
    if stamp not in loaded:
        loaded.clear()
        loaded[stamp] = pm.load_model(path, device)
    return loaded[stamp]


def png(img):
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def heat_layer(cam):
    """Transparent-to-orange picture that sits on top of the X-ray."""
    a = np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize((VIEW_SIZE, VIEW_SIZE), Image.BICUBIC),
                   dtype=np.float32) / 255
    rgba = np.zeros((VIEW_SIZE, VIEW_SIZE, 4), np.uint8)
    rgba[..., 0], rgba[..., 1], rgba[..., 2] = 255, 105, 20
    rgba[..., 3] = (np.clip((a - 0.15) / 0.85, 0, 1) * 235).astype(np.uint8)
    return Image.fromarray(rgba, "RGBA")


def looks_like_photo(img):
    if img.mode not in ("RGB", "RGBA", "P", "CMYK"):
        return False
    a = np.asarray(img.convert("RGB").resize((64, 64)), dtype=np.int16)
    return float((a.max(2) - a.min(2)).mean()) > 12


def score_image(data, name, key):
    suffix = Path(name).suffix.lower()
    if suffix not in pm.IMAGE_TYPES:
        raise ValueError("Use a .png, .jpg, .bmp, .tif or .dcm file")
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / f"image{suffix}"
        f.write_bytes(data)
        img = pm.open_any(f)
    with lock:
        net, info = get_model(key)
        x = pm.to_square_uint8(img, info["size"])
        score = float(pm.predict(net, x[None], device)[0])
        cam = pm.evidence_map(net, x, device)
    return dict(name=name, score=score, cutoff=info["cutoff"], flagged=score > info["cutoff"],
                color=looks_like_photo(img), image=png(Image.fromarray(pm.to_square_uint8(img, VIEW_SIZE))),
                heat=png(heat_layer(cam)) if cam.max() > 0 else None)


def state():
    table = HERE / "work" / "results.csv"
    results = json.loads(pd.read_csv(table).to_json(orient="records")) if table.exists() else []
    return dict(models=[dict(id=k, kind=m["kind"], label=m["label"]) for k, m in list_models().items()],
                results=results, planned=len(pm.RATIOS) * len(pm.SEEDS),
                samples=sorted(p.name for p in SAMPLES.glob("*.png")) if SAMPLES.is_dir() else [])


class Handler(BaseHTTPRequestHandler):
    def send(self, body, kind="application/json", code=200):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def local(self):
        """Ignore requests that other websites try to send to this app."""
        ok = {f"127.0.0.1:{PORT}", f"localhost:{PORT}"}
        origin = self.headers.get("Origin")
        if self.headers.get("Host") in ok and (not origin or urlparse(origin).netloc in ok):
            return True
        self.send(dict(error="Not allowed"), code=403)
        return False

    def do_GET(self):
        if not self.local():
            return
        path = urlparse(self.path).path
        if path == "/":
            self.send((HERE / "app.html").read_bytes(), "text/html; charset=utf-8")
        elif path[1:] in FILES:
            self.send((HERE / "docs" / path[1:]).read_bytes(), FILES[path[1:]] + ("" if "font/" in FILES[path[1:]] else "; charset=utf-8"))
        elif path == "/api/state":
            self.send(state())
        elif path.startswith("/samples/") and path[9:] in state()["samples"]:
            self.send((SAMPLES / path[9:]).read_bytes(), "image/png")
        else:
            self.send(dict(error="Not found"), code=404)

    def do_POST(self):
        if not self.local():
            return
        url = urlparse(self.path)
        size = int(self.headers.get("Content-Length") or 0)
        if url.path != "/api/scan" or size > MAX_BYTES:
            self.close_connection = True
            return self.send(dict(error="File is too large" if size > MAX_BYTES else "Not found"), code=400)
        data, q = self.rfile.read(size), parse_qs(url.query)
        try:
            self.send(score_image(data, q["name"][0], q["model"][0]))
        except KeyError:
            self.send(dict(error="That model is no longer there. Reload the page."), code=400)
        except Exception as e:
            self.send(dict(error=str(e) if isinstance(e, ValueError) else "This file could not be read as an image"), code=400)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    address = f"http://127.0.0.1:{PORT}"
    try:
        server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    except OSError:
        raise SystemExit(f"The app may already be open. Go to {address}, or close the other window first.")
    print(f"App running at {address}\nKeep this window open. Close it to stop the app.")
    threading.Timer(0.5, webbrowser.open, [address]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
