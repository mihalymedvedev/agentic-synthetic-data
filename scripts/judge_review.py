"""Human labels for the judge check (day 4): a local page, one image at a time.

Shows every image pseudo_label kept, with its target-class boxes, in a fixed shuffled order, and
never the judge's score, so the person is not anchored by it. Answers go to <folder>/human.json
after every click, so the page can be closed and reopened at any time.

Usage: uv run python scripts/judge_review.py runs/gen/judge_pool     -> http://127.0.0.1:8765
Keys: G = good, B = bad (then 1-5 for the reason), U = back one image.
"""

from __future__ import annotations

import argparse
import json
import random
import threading
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from agentic_synth.data.splits import TARGETS

REASONS = {
    "object": "nem az a tárgy / nem felismerhető",
    "unreal": "nem valószerű (rajz, render, játék, torz)",
    "box": "rossz doboz (pontatlan, kimaradt vagy fölösleges példány)",
    "text": "rossz felirat",
    "other": "egyéb",
}
HU = {"fire hydrant": "tűzcsap", "stop sign": "stoptábla", "parking meter": "parkolóóra"}

PAGE = """<!doctype html><html lang="hu"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Judge check</title>
<style>
:root { --bg:#f6f5f2; --ink:#1d1d1b; --muted:#6b6a66; --card:#fff; --line:#dddbd5;
        --good:#1f7a4d; --bad:#b3261e; --box:#ffcc00; }
@media (prefers-color-scheme: dark) { :root { --bg:#161615; --ink:#ecebe7; --muted:#a3a19b;
        --card:#222220; --line:#3a3936; --good:#46b37d; --bad:#e5675e; } }
body { margin:0; background:var(--bg); color:var(--ink); font:15px/1.4 system-ui, sans-serif; }
main { max-width:1000px; margin:0 auto; padding:16px; }
header { display:flex; justify-content:space-between; align-items:baseline; gap:12px;
         flex-wrap:wrap; }
h1 { font-size:18px; margin:0; } .muted { color:var(--muted); }
.q { font-size:17px; margin:12px 0; }
.stage { position:relative; width:fit-content; max-width:100%; margin:0 auto;
         background:var(--card); border:1px solid var(--line); border-radius:8px;
         overflow:hidden; }
.stage img { display:block; max-width:100%; max-height:68vh; width:auto; height:auto; }
.stage svg { position:absolute; inset:0; width:100%; height:100%; }
.btns { display:flex; gap:8px; flex-wrap:wrap; margin:12px 0; }
button { font:inherit; padding:10px 16px; border-radius:8px; border:1px solid var(--line);
         background:var(--card); color:var(--ink); cursor:pointer; }
button.good { border-color:var(--good); color:var(--good); font-weight:600; }
button.bad { border-color:var(--bad); color:var(--bad); font-weight:600; }
#reasons { display:none; } #reasons.show { display:flex; }
.bar { height:4px; background:var(--line); border-radius:2px; margin-top:8px; }
.bar > div { height:100%; background:var(--good); border-radius:2px; width:0; }
</style></head><body><main>
<header><h1>Jó tanítókép?</h1><span class="muted" id="count"></span></header>
<div class="bar"><div id="bar"></div></div>
<p class="q" id="q"></p>
<div class="btns"><button class="good" id="good">G – jó</button>
<button class="bad" id="bad">B – rossz…</button><button id="back">U – vissza</button></div>
<div class="btns" id="reasons"></div>
<div class="stage" id="stage"><img id="img" alt="">
<svg id="svg" preserveAspectRatio="none"></svg></div>
<p class="muted">Jó, ha a tárgy felismerhető és valószerű, a sárga doboz(ok) szorosan rajta
vannak, és nincs bekeretezetlen példány. A judge pontszámát szándékosan nem mutatjuk.</p>
</main><script>
let items = [], labels = {}, i = 0, loading = false;
const $ = id => document.getElementById(id);
const REASONS = __REASONS__;
async function load() {
  const r = await (await fetch("items")).json();
  items = r.items; labels = r.labels;
  i = items.findIndex(x => !(x.image_id in labels)); if (i < 0) i = items.length;
  const rs = $("reasons");
  Object.entries(REASONS).forEach(([k, v], n) => {
    const b = document.createElement("button"); b.textContent = `${n + 1} – ${v}`;
    b.onclick = () => answer("bad", k); rs.appendChild(b);
  });
  show();
}
function show() {
  const done = Object.keys(labels).length;
  $("count").textContent = `${done} / ${items.length} kész`;
  $("bar").style.width = `${100 * done / items.length}%`;
  $("reasons").classList.remove("show");
  if (i >= items.length) { $("q").textContent = "Kész, köszönöm! Bezárhatod az oldalt.";
    $("img").removeAttribute("src"); $("svg").innerHTML = ""; return; }
  const it = items[i];
  const prev = labels[it.image_id];
  const was = prev ? `${prev.verdict}${prev.reason ? ", " + prev.reason : ""}` : "";
  $("q").innerHTML = `<b>${it.class_hu}</b> · #${i + 1}` +
    (prev ? ` <span class="muted">(eddig: ${was})</span>` : "");
  // draw the boxes only once this image is on screen, and take no answer before that
  loading = true;
  $("stage").style.visibility = "hidden";
  const img = $("img");
  img.onload = () => {
    const s = $("svg"); s.setAttribute("viewBox", `0 0 ${it.width} ${it.height}`);
    const sw = it.width / 200;
    s.innerHTML = it.boxes.map(b => `<rect x="${b[0]}" y="${b[1]}" width="${b[2] - b[0]}"
      height="${b[3] - b[1]}" fill="none" stroke="var(--box)" stroke-width="${sw}"/>`).join("");
    $("stage").style.visibility = "visible"; loading = false;
  };
  img.src = `img/${it.image_id}`;
  if (i + 1 < items.length) new Image().src = `img/${items[i + 1].image_id}`;
}
async function answer(verdict, reason) {
  if (i >= items.length || loading) return;
  const it = items[i];
  const body = {image_id: it.image_id, verdict, reason: reason || null};
  const r = await fetch("label", {method: "POST", body: JSON.stringify(body)});
  if (!r.ok) { alert("Nem sikerült menteni"); return; }
  labels[it.image_id] = body; i += 1; show();
}
$("good").onclick = () => answer("good");
$("bad").onclick = () => $("reasons").classList.add("show");
$("back").onclick = () => { if (i > 0) { i -= 1; show(); } };
document.addEventListener("keydown", e => {
  const k = e.key.toLowerCase();
  if (k === "g") answer("good");
  else if (k === "b") $("reasons").classList.add("show");
  else if (k === "u") $("back").click();
  else if ($("reasons").classList.contains("show") && "12345".includes(k))
    answer("bad", Object.keys(REASONS)[Number(k) - 1]);
});
load();
</script></body></html>"""


def items_for(folder: Path, seed: int = 0) -> list[dict]:
    from PIL import Image

    out = []
    for d in json.loads((folder / "labels.json").read_text()):
        if not d["kept"]:
            continue
        w, h = Image.open(d["path"]).size
        boxes = [b["box"] for b in d["boxes"] if b["class_name"] in TARGETS]
        out.append(
            {
                "image_id": d["image_id"],
                "class_name": d["class_name"],
                "class_hu": HU[d["class_name"]],
                "mode": d["mode"],
                "path": d["path"],
                "width": w,
                "height": h,
                "boxes": boxes,
            }
        )
    random.Random(seed).shuffle(out)
    return out


def serve(folder: Path, port: int) -> ThreadingHTTPServer:
    items = items_for(folder)
    by_id = {x["image_id"]: x for x in items}
    store = folder / "human.json"
    labels: dict = json.loads(store.read_text()) if store.exists() else {}
    lock = threading.Lock()
    page = PAGE.replace("__REASONS__", json.dumps(REASONS, ensure_ascii=False)).encode()

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/":
                self._send(200, page, "text/html; charset=utf-8")
            elif self.path == "/items":
                public = [{k: v for k, v in x.items() if k != "path"} for x in items]
                body = json.dumps({"items": public, "labels": labels}).encode()
                self._send(200, body, "application/json")
            elif self.path.startswith("/img/") and self.path[5:] in by_id:
                self._send(200, Path(by_id[self.path[5:]]["path"]).read_bytes(), "image/png")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/label":
                return self._send(404, b"not found", "text/plain")
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            ok = (
                data.get("image_id") in by_id
                and data.get("verdict") in ("good", "bad")
                and (data.get("reason") is None or data["reason"] in REASONS)
            )
            if not ok:
                return self._send(400, b"bad label", "text/plain")
            item = by_id[data["image_id"]]
            with lock:
                labels[data["image_id"]] = {
                    "verdict": data["verdict"],
                    "reason": data.get("reason"),
                    "class_name": item["class_name"],
                    "mode": item["mode"],
                    "at": datetime.now(UTC).isoformat(timespec="seconds"),
                }
                tmp = store.with_suffix(".tmp")
                tmp.write_text(json.dumps(labels, indent=1, ensure_ascii=False))
                tmp.replace(store)
            self._send(200, b"ok", "text/plain")

        def log_message(self, *args) -> None:
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("folder", type=Path)
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()
    server = serve(args.folder, args.port)
    n = len(items_for(args.folder))
    print(f"[review] {n} images: http://127.0.0.1:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
