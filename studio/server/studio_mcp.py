# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""SoL-Studio MCP server (stdio, official `mcp` Python SDK low-level Server).

Resident engines behind three tools; every call that asks for a look returns ONE image in the same tool result.
The tool contract has one source of truth, ../schema/studio_tools.json: the listed tools, the argument validation
(jsonschema Draft 2020-12) and the dispatch table all come from that file.

Adapters (one call = action + optional look -> one time-labelled sheet, <= 1600 px):
- blender: ONE resident Blender 4.5 (`blender -b --factory-startup --python blender_server.py`), scene kept between calls.
  Looks render with Workbench, STUDIO light and TEXTURE colour;
  camera = a scene camera (t -> frame_start + t*fps) or a camera_path.json (nearest frame pose, sensor_fit VERTICAL).
- web: ONE resident headless Chromium (Playwright, SwiftShader WebGL). HTML pages (reload on workspace source
  change; look=true screenshot; timed look via window.renderAt).
- mujoco: ONE resident Python process (mujoco_server.py) holding model/data (and world for a world.py). Looks simulate a
  fresh copy; a world.py look replays its inputs/default.json, first model camera.
Environment: STUDIO_WORKSPACE, STUDIO_EVIDENCE_DIR, STUDIO_BLENDER, STUDIO_NODE, STUDIO_MJ_PYTHON (+ the runtime env).
STUDIO_ENGINE_TIMEOUT_S (default 900) bounds one Blender or MuJoCo request; STUDIO_WEB_TIMEOUT_S bounds one web request.
"""
import base64
import hashlib
import io
import json
import math
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from multiprocessing.connection import Client

import anyio
import jsonschema
import mcp.types as types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server
from PIL import Image, ImageDraw, ImageFont

if __package__:
    from .browser_worker import BrowserWorker
    from . import visual_audit as va, measurement, audit_mesh
else:
    from browser_worker import BrowserWorker
    import visual_audit as va, measurement, audit_mesh

HERE = os.path.dirname(os.path.abspath(__file__))
RELEASE = os.path.dirname(HERE)
VISUAL_MODE = os.environ.get('STUDIO_CHAIN') == 'visual'
SCHEMA_PATH = os.path.join(RELEASE, 'schema', 'studio_visual_tools.json' if VISUAL_MODE else 'studio_tools.json')
MAGNIFY_SCRIPT = os.path.join(os.path.dirname(RELEASE), 'src', 'scene', 'magnify.py')
VERSION = open(os.path.join(RELEASE, 'VERSION')).read().strip()
E = os.environ
WS = os.path.realpath(E.get('STUDIO_WORKSPACE') or os.getcwd())
EVDIR = os.path.realpath(E.get('STUDIO_EVIDENCE_DIR') or os.path.join(WS, '.studio'))
os.makedirs(EVDIR, exist_ok=True)
LEDGER = os.path.join(EVDIR, 'server.jsonl')
TMP = tempfile.mkdtemp(prefix='studio_', dir=E.get('TMPDIR'))
SCHEMA_BYTES = open(SCHEMA_PATH, 'rb').read()
SCHEMA = json.loads(SCHEMA_BYTES)
TOOLS = {t['name']: t for t in SCHEMA['tools']}
VALIDATORS = {n: jsonschema.Draft202012Validator(t['inputSchema']) for n, t in TOOLS.items()}
for _v in VALIDATORS.values():
    jsonschema.Draft202012Validator.check_schema(_v.schema)
MAX_SIDE = 1600
LABEL_H = 22
GAP = 6
LOCKS = {name: threading.Lock() for name in TOOLS}  # serialize each resident independently
T0 = time.time()
_bl = {'proc': None, 'conn': None}
_mj = {'proc': None, 'conn': None}


class ToolError(Exception):
    pass


def log(**o):
    try:
        with open(LEDGER, 'a') as f:
            f.write(json.dumps({'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                                'since_start_s': round(time.time() - T0, 3), 'pid': os.getpid(), **o}) + '\n')
    except OSError:
        pass


def wpath(p, must_exist=True):
    if not isinstance(p, str) or not p:
        raise ToolError('a workspace path is required')
    q = os.path.realpath(p if os.path.isabs(p) else os.path.join(WS, p))
    if q != WS and not q.startswith(WS + os.sep):
        raise ToolError(f'path must be inside the workspace {WS}')
    if must_exist and not os.path.exists(q):
        raise ToolError(f'no such file or directory: {p}')
    return q


def engine_env():
    env = {k: v for k, v in os.environ.items() if k not in ('PYTHONPATH', 'PYTHONNOUSERSITE')}
    return env


# ------------------------------------------------------------------------------------------------ image sheets
def _font():
    try:
        return ImageFont.load_default(size=15)
    except Exception:  # noqa
        return ImageFont.load_default()


def _fmt_t(t):
    return f't={t:.2f} s' if abs(t - round(t, 2)) < 1e-9 else f't={t:g} s'


def grid_dims(n):
    cols = n if n <= 4 else (3 if n in (5, 6, 9) else 4)
    return cols, math.ceil(n / cols)


def sheet(items, pixel_art=False):
    """items = [(PIL image, label)] -> ONE grid image (<= 4 columns, label band above each tile), <= MAX_SIDE px."""
    ims = [(i.convert('RGB'), lab) for i, lab in items]
    cols, rows = grid_dims(len(ims))
    fw, fh = max(i.width for i, _ in ims), max(i.height for i, _ in ims)
    tile_w = (MAX_SIDE - (cols - 1) * GAP) // cols
    tile_h = (MAX_SIDE - (rows - 1) * GAP) // rows - LABEL_H
    s = min(1.0, tile_w / fw, tile_h / fh)
    if s < 1:
        ims = [(i.resize((max(1, round(i.width * s)), max(1, round(i.height * s))),
                         Image.NEAREST if pixel_art else Image.LANCZOS), lab) for i, lab in ims]
        fw, fh = max(i.width for i, _ in ims), max(i.height for i, _ in ims)
    W, H = cols * fw + (cols - 1) * GAP, rows * (fh + LABEL_H) + (rows - 1) * GAP
    out = Image.new('RGB', (W, H), (255, 255, 255))
    dr, font = ImageDraw.Draw(out), _font()
    for k, (im, lab) in enumerate(ims):
        x, y = (k % cols) * (fw + GAP), (k // cols) * (fh + LABEL_H + GAP)
        dr.rectangle([x, y, x + fw - 1, y + LABEL_H - 1], fill=(30, 30, 30))
        dr.text((x + 6, y + 3), lab, fill=(255, 255, 255), font=font)
        out.paste(im, (x, y + LABEL_H))
    buf = io.BytesIO()
    out.save(buf, 'PNG')
    data = buf.getvalue()
    return types.ImageContent(type='image', mimeType='image/png', data=base64.b64encode(data).decode()), \
        {'w': out.width, 'h': out.height, 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}


def text(s):
    return types.TextContent(type='text', text=s)


# ------------------------------------------------------------------------------------------------ resident engines
ENGINE_TIMEOUT_S = float(E.get('STUDIO_ENGINE_TIMEOUT_S') or 900)   # one Blender or MuJoCo request (w01 also uses 900 s)


def stop_engine(st):
    """Stop a resident engine and forget it: the next call starts a fresh one and shutdown() has nothing left over."""
    p, c = st['proc'], st['conn']
    st['proc'] = st['conn'] = None
    if c is not None:
        try:
            c.close()
        except Exception:  # noqa
            pass
    if p is not None and p.poll() is None:
        p.kill()
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass


def engine_call(st, name, connect, req):
    """One request to a resident engine, waiting at most ENGINE_TIMEOUT_S. A timeout or a broken connection stops the
    engine, so a runaway script can neither hold the tool's lock forever nor leave a process behind."""
    try:
        c = connect()
        c.send(req)
        if not c.poll(ENGINE_TIMEOUT_S):
            raise TimeoutError(f'no reply in {ENGINE_TIMEOUT_S:g} s (STUDIO_ENGINE_TIMEOUT_S); the {name} session was '
                               f'stopped and its scene state is lost; the next call starts a fresh session')
        return c.recv()
    except ToolError:
        raise
    except Exception as e:  # noqa
        stop_engine(st)
        raise ToolError(f'resident {name} error: {e!r}')


# ------------------------------------------------------------------------------------------------ blender
def blender_conn():
    p = _bl['proc']
    if p is None or p.poll() is not None:
        addr_file = os.path.join(TMP, 'blender.addr')
        if os.path.exists(addr_file):
            os.unlink(addr_file)
        key = secrets.token_hex(16)
        with open(os.path.join(EVDIR, 'blender_resident.log'), 'a') as logf:
            _bl['proc'] = subprocess.Popen([E.get('STUDIO_BLENDER') or 'blender', '-b', '--factory-startup', '--python',
                                            os.path.join(HERE, 'blender_server.py'), '--', addr_file, key],
                                           stdout=logf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=WS,
                                           env=engine_env())
        log(event='engine_start', engine='blender', pid=_bl['proc'].pid)
        for _ in range(1800):
            if os.path.exists(addr_file):
                break
            if _bl['proc'].poll() is not None:
                raise ToolError('resident Blender exited during start (see blender_resident.log in the evidence dir)')
            time.sleep(0.05)
        else:
            stop_engine(_bl)
            raise ToolError('resident Blender did not start in 90 s (see blender_resident.log in the evidence dir)')
        host, port = open(addr_file).read().split(':')
        _bl['conn'] = Client((host, int(port)), authkey=bytes.fromhex(key))
    return _bl['conn']


def t_blender(a):
    code, file, look = a.get('code') or '', a.get('file'), a.get('look')
    req = {'cwd': WS, 'code': code or None}
    if file:
        req['open'] = wpath(file)
    pngs = []
    if look:
        cam = look.get('camera')
        if cam and cam.lower().endswith('.json'):
            req['camera_path'] = wpath(cam)
        else:
            req['camera'] = cam
        stamp = time.time_ns()
        pngs = [os.path.join(TMP, f'bl_{stamp}_{i}.png') for i in range(len(look['times']))]
        req['shots'] = [{'t': float(t), 'png': p} for t, p in zip(look['times'], pngs)]
        req['res'] = look.get('size')
        if look.get('engine'):
            req['engine'] = look.get('engine')
        if look.get('samples') is not None:
            req['samples'] = int(look.get('samples'))
    r = engine_call(_bl, 'Blender', blender_conn, req)
    info = r.get('info') or {}
    lines = list(r.get('notes') or []) + ([r['text'].rstrip()] if r.get('text') else []) + ([] if r.get('ok') else ['[error]'])
    lines.append(json.dumps({k: info.get(k) for k in ('file', 'unsaved_changes', 'cameras', 'camera', 'resolution', 'frames', 'exposure_audit')
                             if k in info}))
    blocks = [text('\n'.join(lines))]
    meta = {'ok': bool(r.get('ok')), 'engine_secs': r.get('secs'), 'camera': info.get('camera')}
    if r.get('ok') and look:
        tiles = [(Image.open(p), f"{_fmt_t(s['t'])} | {info.get('camera')}") for s, p in zip(req['shots'], pngs) if os.path.exists(p)]
        if tiles:
            img, im = sheet(tiles)
            last_look_path = os.path.join(EVDIR, 'last_blender_look.png')
            try:
                with open(last_look_path, 'wb') as lf:
                    lf.write(base64.b64decode(img.data))
                if VISUAL_MODE:
                    rel_look = os.path.relpath(last_look_path, WS) if last_look_path.startswith(WS + os.sep) else last_look_path
                    blocks.append(text(json.dumps({'last_blender_look': rel_look})))
            except OSError:
                pass
            blocks.append(img)
            meta['image'] = im
            meta['frames'] = len(tiles)
    return blocks, meta


# ------------------------------------------------------------------------------------------------ web
browser = BrowserWorker(WS, TMP, EVDIR, engine_env(),
                        on_start=lambda pid: log(event='engine_start', engine='chromium', pid=pid))


def web_call(req):
    try:
        return browser.call(req)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ToolError(str(exc)) from exc


def t_web(a):
    path, look, size = a['path'], a.get('look', True), a.get('size')
    # html page
    times = crop = cam = None
    if isinstance(look, dict):
        times = [float(t) for t in look.get('times') or []]
        if not times:
            raise ToolError('look.times is required for a timed look (or pass look=true for a screenshot)')
        cam, crop = look.get('camera'), look.get('crop')
        if crop is not None and not (crop[2] > 0 and crop[3] > 0):
            raise ToolError('crop must be [x, y, w, h] with w, h > 0')
    req = {'id': time.time_ns() // 1000000, 'path': os.path.relpath(wpath(path), WS),
           'size': size or [960, 600], 'wait_for': a.get('wait_for'), 'js': a.get('js'),
           'look': ({'times': times, 'camera': cam} if times else bool(look)), 'timeout_s': 30}
    r = web_call(req)
    changed = r.get('changed', [])
    txt = {k: r.get(k) for k in ('ok', 'errors', 'console', 'js_result', 'camera_used', 'canvas') if r.get(k) not in (None, [], '')}
    txt['page'] = ('reloaded' + (f" (changed: {', '.join(changed[:6])}{' ...' if len(changed) > 6 else ''})" if changed else '')) \
        if r.get('reloaded') else 'kept (no source change)'
    tiles = []
    camlab = (r.get('camera_used') or '').split(' ')[0]
    items = [(f['png'], _fmt_t(f['t']) + (f' | {camlab}' if camlab else '')) for f in (r.get('frames') or [])] if times \
        else ([(r['png'], 'screenshot')] if r.get('png') else [])
    for p, lab in (items if r.get('ok') else []):
        im = Image.open(p).convert('RGB')
        if crop:
            x, y, w, h = (int(v) for v in crop)
            im = im.crop((x, y, x + w, y + h))
            k = max(1, math.ceil(240 / max(w, h)))
            if k > 1:
                im = im.resize((im.width * k, im.height * k), Image.NEAREST)
                lab += f' | crop x{k}'
        tiles.append((im, lab))
    blocks = [text(json.dumps(txt, ensure_ascii=False)[:6000])]
    meta = {'ok': bool(r.get('ok')), 'reloaded': bool(r.get('reloaded')), 'frames': len(tiles)}
    if tiles:
        img, im = sheet(tiles, pixel_art=bool(crop))
        last_web_path = os.path.join(EVDIR, 'last_web_look.png')
        try:
            with open(last_web_path, 'wb') as lf:
                lf.write(base64.b64decode(img.data))
            if VISUAL_MODE:
                rel_web = os.path.relpath(last_web_path, WS) if last_web_path.startswith(WS + os.sep) else last_web_path
                blocks.append(text(json.dumps({'last_web_look': rel_web})))
        except OSError:
            pass
        blocks.append(img)
        meta['image'] = im
    return blocks, meta


# ------------------------------------------------------------------------------------------------ mujoco
def mj_conn():
    p = _mj['proc']
    if p is None or p.poll() is not None:
        addr_file = os.path.join(TMP, 'mujoco.addr')
        if os.path.exists(addr_file):
            os.unlink(addr_file)
        key = secrets.token_hex(16)
        with open(os.path.join(EVDIR, 'mujoco_resident.log'), 'a') as logf:
            _mj['proc'] = subprocess.Popen([E.get('STUDIO_MJ_PYTHON') or sys.executable, '-u', os.path.join(HERE, 'mujoco_server.py'), addr_file, key],
                                           stdout=logf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=WS, env=engine_env())
        log(event='engine_start', engine='mujoco', pid=_mj['proc'].pid)
        for _ in range(1800):
            if os.path.exists(addr_file):
                break
            if _mj['proc'].poll() is not None:
                raise ToolError('resident MuJoCo process exited during start (see mujoco_resident.log in the evidence dir)')
            time.sleep(0.05)
        else:
            stop_engine(_mj)
            raise ToolError('resident MuJoCo process did not start in 90 s (see mujoco_resident.log in the evidence dir)')
        host, port = open(addr_file).read().split(':')
        _mj['conn'] = Client((host, int(port)), authkey=bytes.fromhex(key))
    return _mj['conn']


def t_mujoco(a):
    model, code, look = a.get('model'), a.get('code'), a.get('look')
    if model:
        wpath(model)
    r = engine_call(_mj, 'MuJoCo', mj_conn, {'cwd': WS, 'model': model, 'code': code, 'look': look, 'tmp': TMP})
    lines = []
    if r.get('loaded'):
        lines.append(r['loaded'] + ' ' + json.dumps(r.get('model_info')))
    elif model:
        lines.append(f'model unchanged ({model})')
    if r.get('text'):
        lines.append(r['text'].rstrip())
    if not r['ok']:
        lines.append(f"[error] {r.get('error')}")
    meta = {'ok': bool(r['ok']), 'engine_secs': r.get('secs'), 'camera': r.get('camera_used'), 'reloaded': bool(r.get('loaded')),
            'world': r.get('world_mode')}
    blocks = []
    if r['ok'] and r.get('frames'):
        lines.append(f"camera: {r['camera_used']}" + (' (default free camera)' if r['camera_used'] == 'free' else ''))
        if r.get('replay'):
            lines.append(r['replay'])
        lines += [f['line'] for f in r['frames']]
        shown = [(Image.open(f['file']), f"{_fmt_t(f['t'])} | {r['camera_used']}") for f in r['frames'] if f.get('file')]
        if shown:
            img, im = sheet(shown)
            blocks.append(img)
            meta['image'] = im
            meta['frames'] = len(shown)
    blocks.insert(0, text('\n'.join(lines) or 'ok'))
    return blocks, meta


def t_magnify(a):
    if not os.path.isfile(MAGNIFY_SCRIPT):
        raise ToolError(f'magnify script not found at {MAGNIFY_SCRIPT}')
    image_path = wpath(a['image'])
    ref = a.get('reference')
    ref_bbox = a.get('referenceBbox')
    if bool(ref) != bool(ref_bbox):
        raise ToolError('reference and referenceBbox must be supplied together; framing may differ')
    compare_mode = a.get('compareMode') or 'separate'
    if compare_mode != 'separate' and not ref:
        raise ToolError(f'compareMode {compare_mode!r} requires both reference and referenceBbox')
    args = [
        sys.executable, MAGNIFY_SCRIPT,
        '--image', image_path,
        '--bbox', *[str(v) for v in a['bbox']],
        '--bbox-mode', a.get('bboxMode') or 'pixel',
        '--scale', str(a.get('scale', 2)),
        '--interpolation', a.get('interpolation') or 'bicubic',
        '--max-side', str(a.get('maxSide', 1024)),
        '--format', a.get('format') or 'png',
        '--quality', str(a.get('quality', 88)),
        '--compare-mode', compare_mode,
        '--output-root', os.path.join(EVDIR, 'magnify'),
    ]
    if ref and ref_bbox:
        args.extend(['--reference', wpath(ref), '--reference-bbox', *[str(v) for v in ref_bbox]])
    proc = subprocess.run(args, cwd=WS, capture_output=True, text=True, timeout=30)
    if proc.returncode != 0:
        raise ToolError((proc.stderr or proc.stdout or f'magnify exited {proc.returncode}').strip()[:1000])
    receipt = json.loads(proc.stdout)
    blocks = [text(proc.stdout.strip())]
    for name, item in (receipt.get('images') or {}).items():
        with open(item['output_path'], 'rb') as f:
            raw = f.read()
        metrics = item.get('metrics')
        suffix = f" (MAE={metrics['mae_norm']}, PSNR={metrics['psnr_db']}dB)" if metrics else ''
        blocks.append(text(f'{name}: deterministic crop/comparison from existing pixels{suffix}; see receipt for coordinates.'))
        blocks.append(types.ImageContent(type='image', mimeType=item.get('mime_type', 'image/png'),
                                         data=base64.b64encode(raw).decode()))
    return blocks, {'ok': True, 'compare_mode': compare_mode, 'cached': bool(receipt.get('cached'))}


def _write_glb_viewer_html(viewer_dir, glb_rel, bg_hex='#1c2026'):
    os.makedirs(viewer_dir, exist_ok=True)
    html_path = os.path.join(viewer_dir, 'three_glb_viewer.html')
    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><style>html,body,canvas{{margin:0;width:100%;height:100%;overflow:hidden;background:{bg_hex};}}</style>
<script type="importmap">{{"imports":{{"three":"/_studio/three/build/three.module.js","three/addons/":"/_studio/three/examples/jsm/"}}}}</script>
</head><body><canvas id="c"></canvas><script type="module">
import * as THREE from 'three';
import {{ GLTFLoader }} from 'three/addons/loaders/GLTFLoader.js';
const canvas = document.getElementById('c');
const renderer = new THREE.WebGLRenderer({{ canvas, antialias: true, preserveDrawingBuffer: true }});
renderer.setSize(window.innerWidth, window.innerHeight, false);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
const scene = new THREE.Scene();
scene.background = new THREE.Color({json.dumps(bg_hex)});
scene.add(new THREE.HemisphereLight(0xf2f6ff, 0x3b4048, 1.0));
const sun = new THREE.DirectionalLight(0xffffff, 1.4); sun.position.set(6, 10, 8); scene.add(sun);
const camera = new THREE.PerspectiveCamera(45, window.innerWidth / window.innerHeight, 0.05, 5000);
const box = new THREE.Box3();
const center = new THREE.Vector3();
let radius = 2.0;
const loader = new GLTFLoader();
loader.load({json.dumps('/' + glb_rel.lstrip('/'))}, (gltf) => {{
  scene.add(gltf.scene);
  box.setFromObject(gltf.scene);
  if (!box.isEmpty()) {{
    box.getCenter(center);
    const sz = box.getSize(new THREE.Vector3());
    radius = Math.max(0.5, sz.length() * 0.65);
  }}
  window.renderAt = (t = 0) => {{
    const ang = Number(t) * Math.PI * 2;
    const dist = radius * 2.1;
    camera.position.set(center.x + Math.cos(ang) * dist, center.y + radius * 0.65, center.z + Math.sin(ang) * dist);
    camera.lookAt(center);
    renderer.render(scene, camera);
  }};
  window.renderAt(0);
  window.__STUDIO_GLB_READY = true;
}}, undefined, (err) => {{ window.__STUDIO_GLB_ERR = String(err); }});
</script></body></html>"""
    if os.path.isfile(html_path):
        try:
            with open(html_path, 'r', encoding='utf-8') as f:
                if f.read() == html:
                    return html_path
        except OSError:
            pass
    with open(html_path, 'w', encoding='utf-8') as f:
        f.write(html)
    return html_path


def _summarize_tkit_report(report_path):
    try:
        raw = json.loads(open(report_path, encoding='utf-8').read())
    except Exception:
        return None
    keep = ('verdict', 'edge_f1_4px', 'mae_rgb', 'delta_sat_pct', 'floating_count', 'anchor_errors', 'gates', 'summary')
    compact = {k: raw[k] for k in keep if k in raw}
    return compact if compact else raw


def t_three(a):
    """Run Three.js reconstruction/inspection via tkit (RTX GPU + BVH gates) or built-in Three.js GLB/HTML preview."""
    script = a.get('script')
    glb = a.get('glb')
    html = a.get('html')
    if sum(bool(x) for x in (script, glb, html)) != 1:
        raise ToolError('specify exactly one of: script (tkit build.mjs), glb (.glb/.gltf preview), or html (Three.js page)')

    if html:
        web_args = {'path': html, 'look': a.get('look', True), 'size': a.get('size'), 'wait_for': a.get('wait_for'), 'js': a.get('js')}
        blocks, meta = t_web(web_args)
        last_web = os.path.join(EVDIR, 'last_web_look.png')
        last_three = os.path.join(EVDIR, 'last_three_look.png')
        if os.path.exists(last_web):
            shutil.copy2(last_web, last_three)
            rel_three = os.path.relpath(last_three, WS) if last_three.startswith(WS + os.sep) else last_three
            blocks.insert(1, text(json.dumps({'last_three_look': rel_three})))
        return blocks, meta

    if glb:
        glb_abs = wpath(glb)
        glb_rel = os.path.relpath(glb_abs, WS).replace(os.sep, '/')
        viewer_dir = os.path.join(WS, '.studio', 'three_viewer')
        html_abs = _write_glb_viewer_html(viewer_dir, glb_rel, a.get('background') or '#1c2026')
        html_rel = os.path.relpath(html_abs, WS).replace(os.sep, '/')
        angles = a.get('orbitAngles') or [0.0, 0.25, 0.5, 0.75]
        times = [float(x) for x in angles]
        blocks, meta = t_web({
            'path': html_rel,
            'size': a.get('size') or [640, 480],
            'wait_for': 'window.__STUDIO_GLB_READY === true || Boolean(window.__STUDIO_GLB_ERR)',
            'js': 'window.__STUDIO_GLB_ERR || "ok"',
            'look': {'times': times},
        })
        last_web = os.path.join(EVDIR, 'last_web_look.png')
        last_three = os.path.join(EVDIR, 'last_three_look.png')
        if os.path.exists(last_web):
            shutil.copy2(last_web, last_three)
            rel_three = os.path.relpath(last_three, WS) if last_three.startswith(WS + os.sep) else last_three
            blocks.insert(1, text(json.dumps({'last_three_look': rel_three, 'glb': glb_rel})))
        return blocks, meta

    # tkit mode (ThreeKnife Z-up metric Three.js + BVH spatial gates + RTX GPU daemon)
    tkit_bin = E.get('STUDIO_TKIT') or shutil.which('tkit')
    if not tkit_bin:
        raise ToolError('tkit binary not found on PATH (set STUDIO_TKIT or use html/glb mode instead)')
    script_abs = wpath(script)
    cam = a.get('cam')
    if not cam:
        raise ToolError('cam (camera.json workspace path) is required when running a tkit build.mjs script')
    cam_abs = wpath(cam)
    out_dir = wpath(a.get('outDir') or '.studio/tkit_out', must_exist=False)
    os.makedirs(out_dir, exist_ok=True)
    cmd = [tkit_bin, 'check', script_abs, '--cam', cam_abs, '-o', out_dir]
    if a.get('camId'):
        cmd.extend(['--cam-id', str(a['camId'])])
    if a.get('ref'):
        cmd.extend(['--ref', wpath(a['ref'])])
    if a.get('pathtrace') is not None:
        cmd.extend(['--pathtrace', str(int(a['pathtrace']))])
    proc = subprocess.run(cmd, cwd=WS, capture_output=True, text=True, timeout=int(ENGINE_TIMEOUT_S))
    report_path = os.path.join(out_dir, 'check_report.json')
    render_path = os.path.join(out_dir, 'render.png')
    board_path = os.path.join(out_dir, 'board.jpg')
    last_three = os.path.join(EVDIR, 'last_three_look.png')
    if os.path.isfile(render_path):
        shutil.copy2(render_path, last_three)
    summary = _summarize_tkit_report(report_path)
    rel_three = os.path.relpath(last_three, WS) if last_three.startswith(WS + os.sep) else last_three
    payload = {
        'ok': proc.returncode == 0,
        'returncode': proc.returncode,
        'out_dir': os.path.relpath(out_dir, WS) if out_dir.startswith(WS + os.sep) else out_dir,
        'last_three_look': rel_three if os.path.isfile(last_three) else None,
        'report': summary,
        'stdout_tail': (proc.stdout or '').strip()[-2000:],
        'stderr_tail': (proc.stderr or '').strip()[-1000:],
    }
    blocks = [text(json.dumps(payload, ensure_ascii=False, indent=2))]
    view = a.get('view') or 'board'
    shown_paths = []
    if view in ('board', 'both') and os.path.isfile(board_path):
        shown_paths.append(('board', board_path, 'image/jpeg'))
    if view in ('render', 'both') and os.path.isfile(render_path):
        shown_paths.append(('render', render_path, 'image/png'))
    if not shown_paths and os.path.isfile(render_path):
        shown_paths.append(('render', render_path, 'image/png'))
    for label, p, mime in shown_paths:
        with open(p, 'rb') as f:
            raw = f.read()
        blocks.append(text(f'{label}: {os.path.relpath(p, WS) if p.startswith(WS + os.sep) else p}'))
        blocks.append(types.ImageContent(type='image', mimeType=mime, data=base64.b64encode(raw).decode()))
    if proc.returncode != 0 and summary is None:
        raise ToolError((proc.stderr or proc.stdout or f'tkit exited {proc.returncode}').strip()[-1500:])
    return blocks, {'ok': True, 'tkit_rc': proc.returncode, 'verdict': (summary or {}).get('verdict')}


def _resolve_ref_image(cp_abs: str, img_field: str) -> str:
    if not isinstance(img_field, str) or not img_field:
        raise ToolError('camera_path frame is missing an "image" reference path')
    cand_ws = os.path.join(WS, img_field) if not os.path.isabs(img_field) else img_field
    if os.path.exists(cand_ws):
        return wpath(cand_ws)
    cand_cp = os.path.join(os.path.dirname(cp_abs), img_field)
    if os.path.exists(cand_cp):
        return wpath(cand_cp)
    raise ToolError(f'reference image not found in workspace: {img_field}')


def _find_existing_render(renders_dir_abs: str, t_val: float, render_paths: dict | None) -> str:
    if render_paths:
        for k in (str(t_val), str(int(round(t_val))), f'{int(round(t_val)):02d}', f'view_{int(round(t_val)):02d}'):
            if k in render_paths:
                return wpath(render_paths[k])
    t_int = int(round(t_val))
    candidates = [
        f'view_{t_int:02d}.png', f'view_{t_int:02d}.jpg', f'view_{t_int:02d}.webp',
        f'view_{t_val:g}.png', f'{t_int:02d}.png', f'{t_int:02d}.jpg',
    ]
    for name in candidates:
        p = os.path.join(renders_dir_abs, name)
        if os.path.isfile(p):
            return wpath(p)
    raise ToolError(f'rendered image for t={t_val:g} not found in {renders_dir_abs}')


def _geometry_request(request):
    result = engine_call(_bl, 'Blender', blender_conn, dict(cwd=WS,**request))
    if not result["ok"]:
        raise ToolError(result["text"])
    return result["info"]


def t_probe_pixel(a):
    path = wpath(a["camera_path"])
    with open(path,encoding="utf8") as src:
        cp = json.load(src)
    result = measurement.probe(a, cp, lambda name:_resolve_ref_image(path,name))
    return [text(json.dumps(result,allow_nan=False))], {"ok":True}


def t_autofit(a):
    path = wpath(a["camera_path"])
    with open(path,encoding="utf8") as src:
        cp = json.load(src)
    req = {"snapshot":True}
    if a.get("file"):
        req["open"] = wpath(a["file"])
    with LOCKS["blender"]:
        mesh = audit_mesh.Mesh(_geometry_request(req)["mesh"])
        result = audit_mesh.autofit(mesh,cp,a,lambda name:_resolve_ref_image(path,name))
        if a.get("apply") and not result["warnings"]:
            obj = next(o for o in mesh.objects if o["name"]==a["object"])
            _geometry_request({"adopt":{"object":a["object"],"before":obj["matrix"],"after":result["matrix_world"]}})
            result.update(applied=True,previous_matrix_world=obj["matrix"])
    return [text(json.dumps(result,allow_nan=False))], {"ok":True,"applied":result["applied"]}


# A resident service belongs to one workspace. Avoid cross-workspace and stale on-disk history.
_AUDIT_HISTORY = {}


def t_visual_audit(a):
    """Fused multi-view render + PSNR/SSIM/MAE/luma/RGB audit + automatic top-K worst diff_heatmap hotspots."""
    cp_abs = wpath(a['camera_path'])
    with open(cp_abs, encoding='utf-8') as src:
        cp = json.load(src)
    frames = sorted(cp.get('frames') or [], key=lambda x: float(x['t']))
    if not frames:
        raise ToolError('camera_path.json contains no frames')

    raw_times = a.get('times')
    if raw_times:
        target_times = [float(x) for x in raw_times]
    elif cp.get('eval_views'):
        target_times = [float(x) for x in cp['eval_views']]
    else:
        step = max(1, len(frames) // 6)
        target_times = [float(f['t']) for f in frames[::step][:6]]

    matched_frames = [min(frames, key=lambda f: abs(float(f['t']) - tv)) for tv in target_times]
    mode = (a.get('mode') or 'blender').lower()
    fmt = (a.get('format') or 'jpeg').lower()
    quality = int(a.get('quality') or 88)
    top_k = int(a['top_hotspots']) if a.get('top_hotspots') is not None else 2
    grid = a.get("grid")
    side = a.get("window_px",96)
    if grid and "window_px" in a:
        raise ToolError("use grid or window_px, not both")
    if len({f["t"] for f in matched_frames}) != len(matched_frames):
        raise ToolError("requested times resolve to duplicate frames")
    roi = a.get("roi_norm")
    size = a.get("size") or [int(cp.get("width",960)),int(cp.get("height",640))]
    if len(matched_frames)>12 or min(size)<1:
        raise ToolError("expected at most 12 views and positive image dimensions")
    if mode=="existing" and a.get("size"):
        raise ToolError("existing mode uses the reference size")
    if roi and mode=="blender" and a.get("engine")=="workbench":
        raise ToolError("roi_norm requires Cycles or existing mode")
    rect = measurement.box_pixels(roi,*size) if roi else None
    snapshot = mode=="blender" and top_k>0 and a.get("geometry",True)
    mesh = None
    cameras = {}
    if snapshot:
        for f in matched_frames:
            cam = measurement.camera(cp,f).scaled(*size)
            cameras[float(f["t"])] = cam.crop(rect) if rect else cam
    regions = {}
    signature = hashlib.sha256(json.dumps(cp,sort_keys=True).encode())
    include_overview = True if a.get('include_overview') is None else bool(a['include_overview'])

    audit_dir = os.path.join(EVDIR, 'visual_audit')
    os.makedirs(audit_dir, exist_ok=True)
    stamp = time.time_ns()

    bl_info = None
    bl_secs = None
    bl_notes = []
    bl_text = ''
    render_files: list[str] = []

    if mode == 'blender':
        save_dir_rel = a.get('save_renders_dir')
        if save_dir_rel:
            render_out_dir = wpath(save_dir_rel, must_exist=False)
        else:
            render_out_dir = os.path.join(audit_dir, 'renders')
        os.makedirs(render_out_dir, exist_ok=True)

        shots_req = []
        for f in matched_frames:
            t_num = float(f['t'])
            t_tag = f'{int(round(t_num)):02d}' if abs(t_num - round(t_num)) < 1e-6 else f'{t_num:g}'
            suffix = ("_roi_"+"_".join(map(str,rect))) if rect else ""
            out_png = os.path.join(render_out_dir, f'view_{t_tag}{suffix}.png')
            if save_dir_rel:
                out_png = wpath(out_png,must_exist=False)
            render_files.append(out_png)
            shots_req.append({'t': t_num, 'png': out_png})

        req = {
            'cwd': WS,
            'code': (a.get('code') or None),
            'camera_path': cp_abs,
            'shots': shots_req,
            'res': size, 'rect':rect, 'audit':True, 'snapshot':snapshot,
            'engine': (a.get('engine') or 'cycles').lower(),
            'samples': int(a.get('samples') or 96),
        }
        if a.get('file'):
            req['open'] = wpath(a['file'])

        with LOCKS['blender']:
            r = engine_call(_bl, 'Blender', blender_conn, req)
        bl_secs = r.get('secs')
        bl_info = r.get('info') or {}
        bl_notes = list(r.get('notes') or [])
        bl_text = (r.get('text') or '').strip()
        if not r.get('ok'):
            raise ToolError('\n'.join(bl_notes + ([bl_text] if bl_text else []) + ['[blender error]']))
        if snapshot:
            mesh = audit_mesh.Mesh(bl_info.pop("mesh"))
    elif mode == 'existing':
        rpaths = a.get('render_paths')
        renders_dir_abs = wpath(a.get('renders_dir') or 'outputs/renders', must_exist=not rpaths)
        for f in matched_frames:
            render_files.append(_find_existing_render(renders_dir_abs, float(f['t']), rpaths))
    else:
        raise ToolError(f'unsupported visual_audit mode: {mode!r}')

    pairs = []
    per_view_internal = []
    for f, rpath in zip(matched_frames, render_files):
        ref_abs = _resolve_ref_image(cp_abs, f.get('image') or '')
        if not os.path.isfile(rpath):
            raise ToolError(f'expected render missing: {rpath}')
        with Image.open(ref_abs) as image:
            ref_im = image.convert("RGB")
        with Image.open(rpath) as image:
            pred_im = image.convert("RGB")
        signature.update(ref_im.tobytes())
        full = tuple(size) if mode=="blender" else ref_im.size
        if ref_im.size != full:
            ref_im = ref_im.resize(full,Image.Resampling.LANCZOS)
        area = measurement.box_pixels(roi,*full) if roi else [0,0,*full]
        if mode=="existing":
            if pred_im.size != full:
                pred_im = pred_im.resize(full,Image.Resampling.LANCZOS)
            pred_im = pred_im.crop(area)
        ref_im = ref_im.crop(area)
        if pred_im.size != ref_im.size:
            raise ToolError(f"rendered region size {pred_im.size} does not match expected {ref_im.size}")
        regions[float(f["t"])] = (area,full)
        m = va.compute_view_metrics(ref_im,pred_im,grid=grid,side=side,count=top_k)
        m["region_px"] = area
        m["full_size"] = list(full)
        m["worst_hotspot_bbox_norm"] = [(v+area[i%2])/full[i%2] for i,v in enumerate(m["_cells"][0]["bbox_px"])]
        m['t'] = float(f['t']) if abs(float(f['t']) - round(float(f['t']))) > 1e-6 else int(round(float(f['t'])))
        m['orig_name'] = f.get('orig_name') or os.path.basename(ref_abs)
        m['render_path'] = os.path.relpath(rpath, WS) if rpath.startswith(WS + os.sep) else rpath
        per_view_internal.append(m)
        pairs.append((m, pred_im, ref_im))

    n = len(per_view_internal)
    mean_psnr = round(sum(v['psnr_db'] for v in per_view_internal) / n, 2)
    mean_psnr_g = round(sum(v['psnr_gain_norm_db'] for v in per_view_internal) / n, 2)
    mean_ssim = round(sum(v['ssim'] for v in per_view_internal) / n, 4)
    mean_mae = round(sum(v['mae'] for v in per_view_internal) / n, 4)
    mean_dluma = round(sum(v['delta_luma'] for v in per_view_internal) / n, 4)
    mean_drgb = [round(sum(v['delta_rgb'][c] for v in per_view_internal) / n, 4) for c in range(3)]

    hotspots = va.select_top_hotspots(per_view_internal, top_k=top_k)
    exposure_audit = va.build_exposure_guidance(
        mean_dluma, mean_drgb, (bl_info or {}).get('exposure_audit'), regional=bool(roi)
    )

    pair_by_t = {rec['t']: (pred_im, ref_im) for rec, pred_im, ref_im in pairs}
    saved_hotspots = []
    hotspot_blocks = []
    for h in hotspots:
        pred_im, ref_im = pair_by_t[h['t']]
        area, full = regions[h["t"]]
        local = h["local_bbox_px"] = h["bbox_px"]
        h["local_bbox_norm"] = h["bbox_norm"]
        h["bbox_px"] = [v+area[i%2] for i,v in enumerate(local)]
        h["bbox_norm"] = [v/full[i%2] for i,v in enumerate(h["bbox_px"])]
        h["delta_sat"] = va.saturation_delta(pred_im.crop(local),ref_im.crop(local))
        h["warnings"] = ["OVERSATURATED"] if h["delta_sat"]>8 else []
        if mesh is not None:
            geo = audit_mesh.hotspot_geometry(mesh,cameras[h["t"]],ref_im,pred_im,local)
            if "pixel" in geo:
                geo["pixel"] = [v+area[i] for i,v in enumerate(geo["pixel"])]
            h["geometry"] = geo
        raw, mime, ext, sz = va.render_hotspot_card(h, pred_im, ref_im, fmt=fmt, quality=quality)
        hs_path = os.path.join(audit_dir, f'hotspot_{stamp}_r{h["rank"]}_t{h["t"]}{ext}')
        with open(hs_path, 'wb') as outf:
            outf.write(raw)
        rel_hs = os.path.relpath(hs_path, WS) if hs_path.startswith(WS + os.sep) else hs_path
        h['saved_path'] = rel_hs
        h['card_size'] = sz
        saved_hotspots.append(rel_hs)
        hotspot_blocks.append(text(
            f"Hotspot #{h['rank']} (t={h['t']}, {h['orig_name']}, bbox={h['bbox_norm']}, "
            f"cell_MAE={h['cell_mae']}, crop_PSNR={h['crop_psnr_db']}dB): [Render | Real Ref | Diff x3 | Canny: cyan ref, amber render, white both]"
        ))
        hotspot_blocks.append(types.ImageContent(type='image', mimeType=mime, data=base64.b64encode(raw).decode()))

    overview_rel = None
    overview_blocks = []
    if include_overview and pairs:
        ov_raw, ov_mime, ov_ext, ov_sz = va.render_overview_sheet(pairs, hotspots, fmt=fmt, quality=quality)
        ov_path = os.path.join(audit_dir, f'overview_{stamp}{ov_ext}')
        with open(ov_path, 'wb') as outf:
            outf.write(ov_raw)
        # Also update latest overview pointer for easy follow-up magnify
        latest_ov = os.path.join(EVDIR, f'last_visual_audit{ov_ext}')
        shutil.copy2(ov_path, latest_ov)
        overview_rel = os.path.relpath(latest_ov, WS) if latest_ov.startswith(WS + os.sep) else latest_ov
        overview_blocks.append(text(f'Overview ({n} views, [Render | Real Ref] pairs with top-{len(hotspots)} hotspot boxes): {overview_rel}'))
        overview_blocks.append(types.ImageContent(type='image', mimeType=ov_mime, data=base64.b64encode(ov_raw).decode()))

    progress = None
    if top_k:
        key = (cp_abs,signature.digest(),mode,(bl_info or {}).get("file") or a.get("renders_dir"),a.get("engine","cycles"),
               a.get("samples",96),str(regions),side,str(grid),a.get("track_id","default"))
        previous = None if a.get("reset_stall") else _AUDIT_HISTORY.get(key)
        if hotspots:
            progress = va.progress(previous,hotspots[0])
        if len(_AUDIT_HISTORY)>=128 and key not in _AUDIT_HISTORY:
            _AUDIT_HISTORY.pop(next(iter(_AUDIT_HISTORY)))
        _AUDIT_HISTORY[key] = progress
    per_view_clean = [{k: v for k, v in rec.items() if not k.startswith('_')} for rec in per_view_internal]
    worst_view = max(per_view_clean, key=lambda x: x['mae'])
    payload = {
        'ok': True,
        'mode': mode,
        'n_views': n,
        'mean': {
            'psnr_db': mean_psnr,
            'psnr_gain_norm_db': mean_psnr_g,
            'ssim': mean_ssim,
            'mae': mean_mae,
            'delta_luma': mean_dluma,
            'delta_rgb': mean_drgb,
            'delta_sat': round(sum(v['delta_sat'] for v in per_view_internal)/n,1),
        },
        'scope':'roi' if roi else 'full',
        'progress': progress,
        'worst_view': {'t': worst_view['t'], 'orig_name': worst_view['orig_name'], 'psnr_db': worst_view['psnr_db'], 'mae': worst_view['mae']},
        'exposure_audit': exposure_audit,
        'per_view': per_view_clean,
        'top_hotspots': hotspots,
        'saved_artifacts': {
            'overview': overview_rel,
            'hotspots': saved_hotspots,
        },
    }
    if mode == 'blender':
        payload['blender'] = {
            'engine': (a.get('engine') or 'cycles').lower(),
            'samples': int(a.get('samples') or 96) if bl_info.get("engine")=="cycles" else None,
            'secs': bl_secs,
            'file': (bl_info or {}).get('file'),
            'notes': bl_notes,
            'stdout_tail': bl_text[-1500:] if bl_text else '',
        }

    for hotspot in hotspots:
        hotspot.pop("local_bbox_px")
        hotspot.pop("local_bbox_norm")
    blocks = [text(json.dumps(payload, ensure_ascii=False, separators=(",",":"),allow_nan=False))] + overview_blocks + hotspot_blocks
    meta = {
        'ok': True,
        'mode': mode,
        'n_views': n,
        'mean_psnr_db': mean_psnr,
        'mean_ssim': mean_ssim,
        'mean_mae': mean_mae,
        'hotspots': len(hotspots),
        'exposure_animated': bool(exposure_audit.get('exposure_animated')),
        'engine_secs': bl_secs,
    }
    return blocks, meta


DISPATCH = {'blender': t_blender, 'web': t_web, 'mujoco': t_mujoco}
if VISUAL_MODE:
    DISPATCH['magnify'] = t_magnify
    DISPATCH['three'] = t_three
    DISPATCH['visual_audit'] = t_visual_audit
    DISPATCH['probe_pixel'] = t_probe_pixel
    DISPATCH['autofit'] = t_autofit
assert set(DISPATCH) == set(TOOLS), 'dispatch table must equal the schema tools'
server = Server(SCHEMA.get('server', 'sol-studio'), version=VERSION)
SEQ = {'n': 0}


@server.list_tools()
async def list_tools() -> list[types.Tool]:
    return [types.Tool(name=t['name'], description=t['description'], inputSchema=t['inputSchema']) for t in SCHEMA['tools']]


def _run(name, a):
    with LOCKS[name]:
        return DISPATCH[name](a)


@server.call_tool(validate_input=False)   # validated below against the same schema file (one source of truth)
async def call_tool(name: str, arguments: dict):
    SEQ['n'] += 1
    n = SEQ['n']
    t0 = time.time()
    a = arguments or {}
    if name not in TOOLS:
        log(event='call_error', n=n, tool=name, error='unknown tool')
        raise ToolError(f'unknown tool {name}')
    errs = sorted(VALIDATORS[name].iter_errors(a), key=lambda e: list(e.path))
    if errs:
        msg = '; '.join(f"{'/'.join(map(str, e.path)) or '(arguments)'}: {e.message}" for e in errs[:4])
        log(event='call_rejected', n=n, tool=name, error=msg[:500])
        raise ToolError('invalid arguments: ' + msg)
    try:
        blocks, meta = await anyio.to_thread.run_sync(_run, name, a)
    except ToolError as e:
        log(event='call_error', n=n, tool=name, error=str(e)[:500], secs=round(time.time() - t0, 3))
        raise
    except Exception as e:  # noqa
        log(event='call_error', n=n, tool=name, error=repr(e)[:500], secs=round(time.time() - t0, 3))
        raise ToolError(f'{name} failed: {e!r}')
    n_img = sum(1 for b in blocks if getattr(b, 'type', None) == 'image')
    log(event='call_end', n=n, tool=name, secs=round(time.time() - t0, 3), n_images=n_img,
        look=bool(a.get('look')), args_keys=sorted(a), **{k: v for k, v in meta.items()})
    if not meta.get('ok'):
        raise ToolError('\n'.join(b.text for b in blocks if b.type == 'text'))
    return blocks


async def main():
    log(event='server_start', version=VERSION, workspace=WS, python=sys.executable, tools=list(TOOLS),
        schema_sha256=hashlib.sha256(SCHEMA_BYTES).hexdigest(), tmp=TMP)
    async with stdio_server() as (r, w):
        await server.run(r, w, server.create_initialization_options())


def shutdown():
    for st in (_bl, _mj):
        try:
            if st['conn'] is not None:
                st['conn'].send({'op': 'quit'})
        except Exception:  # noqa
            pass
    browser.close()
    for p in (_bl['proc'], _mj['proc']):
        if p is not None and p.poll() is None:
            try:
                p.terminate()
                p.wait(timeout=5)
            except Exception:  # noqa
                try:
                    p.kill()
                except Exception:  # noqa
                    pass
    shutil.rmtree(TMP, ignore_errors=True)


if __name__ == '__main__':
    import signal

    def _on_term(signum, frame):
        shutdown()
        log(event='server_exit', reason=f'signal_{signum}')
        os._exit(0)
    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGHUP, _on_term)
    try:
        anyio.run(main)
    finally:
        shutdown()
        log(event='server_exit', reason='stdin_closed_or_returned')
