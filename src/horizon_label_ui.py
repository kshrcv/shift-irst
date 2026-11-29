"""
Sea-horizon line labelling UI (2026-11-05): ground truth for a learned horizon
detector. Grounded-SAM (scene_context.py) failed the user's review (sea mask
leaks into the haze band, mountains labelled sea, wrong tilt), and the
gradient horizon (extract_physical_features.horizon) locks onto land / cloud
edges; the horizon is often tilted by ship roll.

Label: the line where the far sea surface ends (sea-sky, or sea-land at the
far shore), clicked at >= 2 points, least-squares line y = a*x + c. No
automatic line is shown (unbiased). "N" = no sea boundary visible.

Images: the 99 test images with tier-B candidates first (evaluation), then
N_TRAIN train/val images (OOF tier-B images, spread over videos).

  python horizon_label_ui.py        serve on PORT; record -> gt/horizon_lines.jsonl
"""
import http.server
import json
import os
import random
import socketserver
import threading
import time
import urllib.parse

import cv2
import numpy as np

from render_context_inputs import IMG_DIR
from scene_context import stretch_rgb

RECORD = "gt/horizon_lines.jsonl"
PORT = 8851
N_TRAIN = 300
_lock = threading.Lock()


def items():
    test = sorted({json.loads(l)["file"][:-4] for l in open("results/tierb_inputs/test_manifest.jsonl")})
    oof = sorted({json.loads(l)["file"][:-4] for l in open("results/tierb_inputs/oof_manifest.jsonl")})
    queue = {json.loads(l)["file"].rsplit(".", 1)[0]: json.loads(l) for l in open("gt/ir1000_queue.jsonl")}
    by_video = {}
    for s in oof:
        by_video.setdefault(queue[s]["video"], []).append(s)
    rng = random.Random(0)
    for v in by_video.values():
        rng.shuffle(v)
    train = []
    while len(train) < min(N_TRAIN, len(oof)):          # round-robin over videos -> spread
        for v in sorted(by_video):
            if by_video[v] and len(train) < N_TRAIN:
                train.append(by_video[v].pop())
    return [{"stem": s, "split": "test"} for s in test] + [{"stem": s, "split": "trainval"} for s in train]


ITEMS = items()


def load_record():
    rec = {}
    if os.path.exists(RECORD):
        for l in open(RECORD):
            r = json.loads(l)
            rec[r["stem"]] = r
    return rec


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>바다 수평선 라벨링</title>
<style>
body{font-family:sans-serif;background:#1e1e1e;color:#ddd;margin:12px}
.row{display:flex;gap:14px;align-items:flex-start}
.panel{background:#2a2a2a;padding:8px;border-radius:6px}
.k{color:#999;font-size:12px}
canvas{display:block;cursor:crosshair}
button{font-size:14px;padding:5px 10px;margin:2px;cursor:pointer}
</style></head><body>
<div><b id="prog"></b> &nbsp; <span class="k">먼 바다 표면이 끝나는 선(바다-하늘 또는 먼 바다-육지)을 2곳 이상 클릭 ·
Backspace 마지막 점 취소 · N 바다 경계 안 보임 · Enter 저장 후 다음 · PgUp/PgDn 이동 · 확대창은 마우스 위치 ×5</span></div>
<div class="row">
 <div class="panel"><canvas id="cv"></canvas></div>
 <div class="panel"><canvas id="zm" width="400" height="300"></canvas>
  <div style="margin-top:8px"><button onclick="undo()">⌫ 점 취소</button><button onclick="none()">N 안 보임</button><button onclick="save()">저장 후 다음 ⏎</button></div>
  <div id="msg" class="k"></div></div>
</div>
<script>
const S=1.5, Z=5;
let items=[], rec={}, i=0, pts=[], status=null, img=new Image(), mx=-1, my=-1, t0=Date.now();
async function init(){items=await (await fetch('/items')).json(); rec=await (await fetch('/record')).json();
  i=items.findIndex(x=>!rec[x.stem]); if(i<0)i=0; show();}
function show(){const it=items[i], r=rec[it.stem]; pts=r?r.points.slice():[]; status=r?r.status:null; t0=Date.now();
  const nt=items.filter(x=>x.split=='test').length, done=Object.keys(rec).length;
  document.getElementById('prog').textContent=`${i+1} / ${items.length} (${it.split}${it.split=='test'?'':' '+(i+1-nt)+'/'+(items.length-nt)})  완료 ${done}  ${it.stem}`+(r?' · 저장됨':'');
  img.onload=()=>{const c=document.getElementById('cv'); c.width=img.width*S; c.height=img.height*S; draw();};
  img.src='/img/'+it.stem; document.getElementById('msg').textContent=status=='none'?'바다 경계 안 보임':'';}
function fit(){if(pts.length<2)return null; const n=pts.length, ax=pts.reduce((s,q)=>s+q[0],0)/n, ay=pts.reduce((s,q)=>s+q[1],0)/n;
  let sxx=0,sxy=0; for(const q of pts){sxx+=(q[0]-ax)**2; sxy+=(q[0]-ax)*(q[1]-ay);} const a=sxx?sxy/sxx:0; return [a,ay-a*ax];}
function line(c,s,ox,oy){const f=fit(); if(!f)return; const W=img.width; c.strokeStyle='#ffd400'; c.lineWidth=1; c.beginPath();
  c.moveTo((0-ox)*s,(f[1]-oy)*s); c.lineTo((W-ox)*s,(f[0]*W+f[1]-oy)*s); c.stroke();}
function draw(){const c=document.getElementById('cv').getContext('2d'); c.imageSmoothingEnabled=false;
  c.drawImage(img,0,0,img.width*S,img.height*S); line(c,S,0,0);
  for(const q of pts){c.fillStyle='#ff3030'; c.fillRect(q[0]*S-2,q[1]*S-2,5,5);}
  const z=document.getElementById('zm').getContext('2d'); z.imageSmoothingEnabled=false; z.fillStyle='#000'; z.fillRect(0,0,400,300);
  if(mx<0)return; const ox=mx-40, oy=my-30; z.drawImage(img,ox,oy,80,60,0,0,400,300); line(z,Z,ox,oy);
  for(const q of pts){z.fillStyle='#ff3030'; z.fillRect((q[0]-ox)*Z-2,(q[1]-oy)*Z-2,5,5);}
  z.strokeStyle='rgba(0,255,255,0.6)'; z.beginPath(); z.moveTo(0,150); z.lineTo(400,150); z.moveTo(200,0); z.lineTo(200,300); z.stroke();}
const cv=document.getElementById('cv');
cv.onmousemove=e=>{const r=cv.getBoundingClientRect(); mx=(e.clientX-r.left)/S; my=(e.clientY-r.top)/S; draw();};
cv.onclick=e=>{const r=cv.getBoundingClientRect(); pts.push([+((e.clientX-r.left)/S).toFixed(1),+((e.clientY-r.top)/S).toFixed(1)]); status='ok';
  document.getElementById('msg').textContent=''; draw();};
function undo(){pts.pop(); if(!pts.length)status=null; draw();}
function none(){pts=[]; status='none'; document.getElementById('msg').textContent='바다 경계 안 보임'; draw();}
async function save(){const it=items[i];
  if(status!='none'&&pts.length<2){document.getElementById('msg').textContent='2곳 이상 클릭하세요';return;}
  const body={stem:it.stem,split:it.split,status:status,points:pts,fit:status=='none'?null:fit(),W:img.width,H:img.height,seconds:(Date.now()-t0)/1000};
  await fetch('/save',{method:'POST',body:JSON.stringify(body)}); rec[it.stem]=body;
  if(i<items.length-1){i++;show();} else {document.getElementById('msg').textContent='모두 완료'; show();}}
document.addEventListener('keydown',e=>{
  if(e.key=='Backspace'){e.preventDefault();undo();} else if(e.key=='n'||e.key=='N')none();
  else if(e.key=='Enter'){e.preventDefault();save();}
  else if(e.key=='PageDown'&&i<items.length-1){i++;show();} else if(e.key=='PageUp'&&i>0){i--;show();}});
init();
</script></body></html>"""


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, body, ctype, code=200):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        if u.path == "/":
            return self._send(PAGE.encode(), "text/html; charset=utf-8")
        if u.path == "/items":
            return self._send(json.dumps(ITEMS).encode(), "application/json")
        if u.path == "/record":
            return self._send(json.dumps(load_record()).encode(), "application/json")
        if u.path.startswith("/img/"):
            stem = os.path.basename(u.path)
            if stem not in {it["stem"] for it in ITEMS}:
                return self._send(b"not found", "text/plain", 404)
            gray = cv2.imread(f"{IMG_DIR}/{stem}.png", cv2.IMREAD_GRAYSCALE)
            ok, buf = cv2.imencode(".png", cv2.cvtColor(np.array(stretch_rgb(gray)), cv2.COLOR_RGB2BGR))
            return self._send(buf.tobytes(), "image/png")
        self._send(b"not found", "text/plain", 404)

    def do_POST(self):
        if self.path == "/save":
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            body["ts"] = time.time()
            with _lock:
                rec = load_record()
                rec[body["stem"]] = body
                with open(RECORD, "w") as f:
                    for r in rec.values():
                        f.write(json.dumps(r) + "\n")
            return self._send(b"ok", "text/plain")
        self._send(b"not found", "text/plain", 404)


class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main():
    print(f"{len(ITEMS)} images; serving on http://0.0.0.0:{PORT}", flush=True)
    Server(("0.0.0.0", PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
