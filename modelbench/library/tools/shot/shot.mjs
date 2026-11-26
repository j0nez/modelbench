// Harness tool: load index.html in headless Edge/Chrome, save a screenshot, report console errors.
// It serves the workspace itself (no python needed, correct JS mime types, quiet favicon) and also records
// every request for a file that does not exist, so a wrong import path always shows up.
//
//   node shot.mjs [label] [query]    writes screens/<label>.png (default label: latest); query e.g. "?debug=1"
//   node shot.mjs --serve [port]     only serve the workspace on http://127.0.0.1:<port>/ (default 8765), to play it
//   add --json for one machine-readable line at the end (the harness does this)
//
// Exit code: 0 page loaded cleanly, 1 console errors / empty screenshot / timeout, 2 no browser or no index.html.
// Env: BROWSER=<path to msedge/chrome>, SHOT_SIZE=1024,768, SHOT_BUDGET=8000 (virtual ms the page may run).
import http from 'node:http';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import zlib from 'node:zlib';
import { spawn } from 'node:child_process';

const root = process.cwd();
const argv = process.argv.slice(2);
const asJson = argv.includes('--json');
const serveOnly = argv.includes('--serve');
const positional = argv.filter((a) => !a.startsWith('--'));
const BLANK_SHARE = 0.002; // less than 0.2 % of the pixels differ from the dominant colour: nothing was drawn
const [width, height] = (process.env.SHOT_SIZE ?? '1024,768').split(',').map(Number);
const budget = Number(process.env.SHOT_BUDGET ?? 8000);

// ---- read the screenshot as text, so a model without image input can still "see" it ----

function decodePng(buf) {
  let pos = 8, w = 0, h = 0, ct = 0, bd = 0;
  const idat = [];
  while (pos < buf.length) {
    const len = buf.readUInt32BE(pos);
    const type = buf.toString('latin1', pos + 4, pos + 8);
    const data = buf.subarray(pos + 8, pos + 8 + len);
    if (type === 'IHDR') { w = data.readUInt32BE(0); h = data.readUInt32BE(4); bd = data[8]; ct = data[9]; if (data[12]) return null; }
    else if (type === 'IDAT') idat.push(data);
    else if (type === 'IEND') break;
    pos += 12 + len;
  }
  if (bd !== 8 || (ct !== 2 && ct !== 6)) return null; // only 8-bit RGB / RGBA, which is what the browser writes
  const bpp = ct === 6 ? 4 : 3;
  const stride = w * bpp;
  const raw = zlib.inflateSync(Buffer.concat(idat));
  const px = Buffer.alloc(h * stride);
  for (let y = 0; y < h; y++) {
    const f = raw[y * (stride + 1)], src = y * (stride + 1) + 1, dst = y * stride;
    for (let x = 0; x < stride; x++) {
      const a = x >= bpp ? px[dst + x - bpp] : 0;
      const b = y ? px[dst - stride + x] : 0;
      const c = x >= bpp && y ? px[dst - stride + x - bpp] : 0;
      let v = raw[src + x];
      if (f === 1) v += a;
      else if (f === 2) v += b;
      else if (f === 3) v += (a + b) >> 1;
      else if (f === 4) { const p = a + b - c, pa = Math.abs(p - a), pb = Math.abs(p - b), pc = Math.abs(p - c); v += pa <= pb && pa <= pc ? a : pb <= pc ? b : c; }
      px[dst + x] = v & 255;
    }
  }
  return { w, h, bpp, px };
}

const NAMES = { white: [255, 255, 255], black: [0, 0, 0], grey: [128, 128, 128], red: [220, 40, 40], green: [50, 160, 50],
  'dark green': [30, 90, 30], blue: [40, 70, 220], 'sky blue': [135, 206, 235], yellow: [240, 220, 50], orange: [240, 140, 40],
  brown: [120, 80, 40], purple: [140, 60, 180] };
function colourName(r, g, b) {
  let best = '', bd = Infinity;
  for (const [n, [R, G, B]] of Object.entries(NAMES)) { const d = (r - R) ** 2 + (g - G) ** 2 + (b - B) ** 2; if (d < bd) { bd = d; best = n; } }
  return best;
}

// Returns { nonBackground, lines } or null when the PNG cannot be decoded.
function describePng(file) {
  let img;
  try { img = decodePng(fs.readFileSync(file)); } catch { return null; }
  if (!img) return null;
  const { w, h, bpp, px } = img;
  const key = (i) => ((px[i] >> 4) << 8) | ((px[i + 1] >> 4) << 4) | (px[i + 2] >> 4);
  const counts = new Map();
  for (let i = 0; i < px.length; i += bpp) { const k = key(i); counts.set(k, (counts.get(k) ?? 0) + 1); }
  const total = w * h;
  const ranked = [...counts.entries()].sort((x, y) => y[1] - x[1]);
  const background = ranked[0][0];
  const nonBackground = 1 - ranked[0][1] / total;
  const rgb = (k) => [((k >> 8) & 15) * 17, ((k >> 4) & 15) * 17, (k & 15) * 17];
  const symbols = 'ABCDEFGH';
  const top = ranked.slice(0, symbols.length);
  const sym = new Map(top.map(([k], i) => [k, i === 0 ? '.' : symbols[i]]));
  const lines = ['picture, as text (' + w + 'x' + h + ' px; colours, share of the picture):'];
  top.forEach(([k, n], i) => { const [r, g, b] = rgb(k); lines.push(`  ${i === 0 ? '. (background)' : symbols[i]}: ${colourName(r, g, b)} #${[r, g, b].map((v) => v.toString(16).padStart(2, '0')).join('')} ${(100 * n / total).toFixed(1)} %`); });
  const cols = 40, rows = 16;
  for (let gy = 0; gy < rows; gy++) {
    let line = '';
    for (let gx = 0; gx < cols; gx++) {
      const cell = new Map();
      let n = 0;
      for (let y = Math.floor(gy * h / rows); y < Math.floor((gy + 1) * h / rows); y += 2) {
        for (let x = Math.floor(gx * w / cols); x < Math.floor((gx + 1) * w / cols); x += 2) {
          const k = key((y * w + x) * bpp); n++;
          cell.set(k, (cell.get(k) ?? 0) + 1);
        }
      }
      // a cell shows its most common colour that is not the background if that covers >= 15 % of it
      const other = [...cell.entries()].filter(([k]) => k !== background).sort((x, y) => y[1] - x[1])[0];
      const k = other && other[1] >= 0.15 * n ? other[0] : background;
      line += sym.get(k) ?? '?';
    }
    lines.push('  ' + line);
  }
  return { nonBackground, lines };
}

const MIME = {
  '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8', '.json': 'application/json', '.png': 'image/png', '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg', '.gif': 'image/gif', '.svg': 'image/svg+xml', '.wav': 'audio/wav', '.mp3': 'audio/mpeg',
  '.ogg': 'audio/ogg', '.wasm': 'application/wasm', '.glb': 'model/gltf-binary', '.txt': 'text/plain; charset=utf-8',
};

const missing = new Set();

// ---- scene check: the HUD (text strip, hotbar, crosshair) is masked, so it cannot make an empty world look drawn (B96, F075) ----
// The scene area is the picture without the HUD: top text strip, bottom hotbar band, and a box around the crosshair.
const SCENE = { top: 0.07, bottom: 0.87, crossHalf: 24 };

function sceneMetrics({ w, h, bpp, px }) {
  const y0 = Math.floor(h * SCENE.top), y1 = Math.floor(h * SCENE.bottom);
  const cx = w >> 1, cy = h >> 1, ch = SCENE.crossHalf;
  const counts = new Map();
  let total = 0, world = 0, lumSum = 0, dark = 0, white = 0;
  for (let y = y0; y < y1; y++) {
    for (let x = 0; x < w; x++) {
      if (Math.abs(x - cx) < ch && Math.abs(y - cy) < ch) continue;
      const i = (y * w + x) * bpp;
      const k = ((px[i] >> 4) << 8) | ((px[i + 1] >> 4) << 4) | (px[i + 2] >> 4);
      counts.set(k, (counts.get(k) ?? 0) + 1); total++;
      const r = px[i], g = px[i + 1], b = px[i + 2]; // lit-colour check: pixels that are not sky-blue are the world
      if (!(b > 150 && b >= r + 30 && g >= r)) { world++; const l = 0.2126 * r + 0.7152 * g + 0.0722 * b; lumSum += l; if (l < 24) dark++; if (Math.min(r, g, b) >= 235) white++; }
    }
  }
  const ranked = [...counts.entries()].sort((a, b) => b[1] - a[1]).map(([k, n]) => [k, n / total]);
  const clusters = ranked.filter(([, s]) => s >= 0.05).length; // colours that cover at least 5 % of the scene
  return { whiteFrac: world ? white / world : 0, worldFrac: world / total, meanLum: world ? lumSum / world : 0, darkFrac: world ? dark / world : 0, largest: ranked[0][1], clusters, top: ranked.slice(0, 4).map(([k, s]) => `#${k.toString(16).padStart(3, '0')} ${(100 * s).toFixed(1)}%`) };
}

// FAIL: one colour covers >= 98 % of the scene area (all sky or a flat fill; the HUD is masked out, so it cannot rescue the frame).
// WARN: one colour covers >= 70 % (camera against or inside a block). The 0.70 is read off one frame (F075, attempt 2) and must be
// calibrated on healthy frames before it is allowed to fail a run; the 0.98 is not sensitive (the two empty frames are exactly 1.000).
const EMPTY = 0.98, FLAT = 0.70;
// Lit-colour check (B124, F099): SLIVER = less than 5 % of the view is anything but sky; BLACK = at least 90 % of the non-sky pixels have
// brightness under 24/255 (run 2116: 97 %, mean 2; healthy frames from the cloud build: 11-79 % dark, mean 33-124). Calibrated on 12 frames: tune with more.
const SLIVER = 0.05, BLACK = 0.90, WHITE = 0.80;
// WHITE = at least 80 % of the non-sky pixels are near-white (all channels >= 235): overexposed. Run 0126: 91 %, brightness 247; healthy frames 0-6 % (clouds).
function sceneVerdict(m) {
  if (m.largest >= EMPTY || m.clusters < 2) return { ok: false, why: `only one colour in the scene area (${(100 * m.largest).toFixed(1)} %): nothing but sky or a flat fill is drawn` };
  if (m.worldFrac < SLIVER) return { ok: false, why: `only ${(100 * m.worldFrac).toFixed(1)} % of the view is anything but sky: at most a few slivers are drawn`, hint: 'Likely causes, check in this order: (1) the camera looks at the sky: pitch down or lower the spawn; (2) the faces are drawn as thin slivers: check the index order and that the positions are block units, not raw noise values; (3) most chunks are not built or not added to the scene.' };
  if (m.darkFrac >= BLACK) return { ok: false, why: `the terrain is drawn but black: ${(100 * m.darkFrac).toFixed(0)} % of the non-sky pixels are near-black (mean brightness ${m.meanLum.toFixed(0)}/255)`, hint: 'Likely causes, check in this order: (1) vertexColors is true but the geometry has no color attribute (or colours are 0-255 where 0-1 is expected); (2) a lit material (Lambert, Standard) without normals or without any light; (3) texture or atlas not loaded.' };
  if (m.whiteFrac >= WHITE) return { ok: false, why: `the terrain is drawn white: ${(100 * m.whiteFrac).toFixed(0)} % of the non-sky pixels are near-white (mean brightness ${m.meanLum.toFixed(0)}/255)`, hint: 'Likely causes, check in this order: (1) a light with an intensity far above 1, or an emissive or unlit white material; (2) vertex colours above 1 (0-255 values in a 0-1 field); (3) the texture or atlas is missing so every face is plain white.' };
  if (m.largest >= FLAT) return { ok: true, warn: `one colour fills ${(100 * m.largest).toFixed(1)} % of the view: camera against or inside a block?` };
  return { ok: true };
}

function startServer(port) {
  const server = http.createServer((req, res) => {
    let rel;
    try { rel = decodeURIComponent(new URL(req.url, 'http://x').pathname); } catch { res.writeHead(400).end(); return; }
    let file = path.join(root, rel);
    const inside = path.relative(root, file);
    if (inside.startsWith('..') || path.isAbsolute(inside)) { res.writeHead(403).end(); return; }
    if (fs.existsSync(file) && fs.statSync(file).isDirectory()) file = path.join(file, 'index.html');
    if (!fs.existsSync(file)) {
      if (rel === '/favicon.ico') { res.writeHead(204).end(); return; }
      missing.add(rel);
      res.writeHead(404, { 'Content-Type': 'text/plain' }).end('not found: ' + rel);
      return;
    }
    res.writeHead(200, { 'Content-Type': MIME[path.extname(file).toLowerCase()] ?? 'application/octet-stream', 'Cache-Control': 'no-store' });
    fs.createReadStream(file).pipe(res);
  });
  return new Promise((resolve) => server.listen(port, '127.0.0.1', () => resolve(server)));
}

function findBrowser() {
  return [
    process.env.BROWSER,
    'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
    'C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe',
    'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
    'C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe',
    '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    '/usr/bin/google-chrome', '/usr/bin/chromium', '/usr/bin/chromium-browser',
  ].filter(Boolean).find((p) => fs.existsSync(p));
}

async function main() {
  if (serveOnly) {
    const port = Number(positional[0]) || 8765;
    await startServer(port);
    console.log(`serving ${root} on http://127.0.0.1:${port}/  (Ctrl+C to stop)`);
    return;
  }

  const label = (positional[0] ?? 'latest').replace(/[^\w.-]/g, '_');
  const query = positional[1] ?? '';
  const pngRel = `screens/${label}.png`;
  const result = {
    ok: false, noBrowser: false, noIndex: false, timedOut: false,
    png: pngRel, bytes: 0, blank: false, errorCount: 0, errors: [], log: [],
  };
  const finish = (code) => {
    if (asJson) console.log(JSON.stringify(result));
    process.exitCode = code;
  };

  if (!fs.existsSync(path.join(root, 'index.html'))) {
    result.noIndex = true;
    console.log('index.html does not exist yet, nothing to load.');
    return finish(2);
  }
  const browser = findBrowser();
  if (!browser) {
    result.noBrowser = true;
    console.log('no Edge/Chrome found (set BROWSER=<path to msedge.exe or chrome.exe>), cannot load the page.');
    return finish(2);
  }

  fs.mkdirSync(path.join(root, 'screens'), { recursive: true });
  const pngAbs = path.join(root, pngRel);
  fs.rmSync(pngAbs, { force: true }); // never mistake an old screenshot for a new one
  const server = await startServer(0);
  const url = `http://127.0.0.1:${server.address().port}/${query}`;
  const profile = fs.mkdtempSync(path.join(os.tmpdir(), 'shot-'));
  const args = [
    '--headless=new', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist',
    `--window-size=${width},${height}`, `--virtual-time-budget=${budget}`, '--enable-logging=stderr', '--v=0',
    `--user-data-dir=${profile}`, `--screenshot=${pngAbs}`, url,
  ];

  let stderr = '';
  const child = spawn(browser, args, { stdio: ['ignore', 'ignore', 'pipe'] });
  child.stderr.on('data', (d) => { stderr += d; });
  const timer = setTimeout(() => { result.timedOut = true; child.kill(); }, 60000);
  await new Promise((resolve) => { child.on('exit', resolve); child.on('error', resolve); });
  clearTimeout(timer);
  await new Promise((r) => setTimeout(r, 300)); // let the last stderr chunk arrive

  server.close();
  server.closeAllConnections?.();
  try { fs.rmSync(profile, { recursive: true, force: true }); } catch { /* browser may still hold files */ }

  // Console output of the page: one line per message, errors and uncaught exceptions are what we report.
  const errors = [];
  const log = [];
  for (const raw of stderr.split(/\r?\n/)) {
    if (!raw.includes('CONSOLE')) continue;
    const msg = raw.replace(/^.*?\]\s*/, '').replace(/"/g, "'").slice(0, 220);
    if (/ERROR:CONSOLE|Uncaught/.test(raw)) {
      if (/Failed to load resource.*404/.test(msg)) continue; // reported below from the server's own list
      if (!errors.includes(msg)) errors.push(msg);
    } else if (log.length < 5 && !log.includes(msg)) {
      log.push(msg);
    }
  }
  for (const m of missing) errors.push(`file not found (404): ${m}`);

  if (fs.existsSync(pngAbs)) result.bytes = fs.statSync(pngAbs).size;
  const picture = result.bytes ? describePng(pngAbs) : null;
  result.blank = picture ? picture.nonBackground < BLANK_SHARE : result.bytes < 1500;
  result.errorCount = errors.length;
  result.errors = errors.slice(0, 5);
  result.log = log;
  let scene = null;
  let repeated = false;
  if (result.bytes) {
    const buf = fs.readFileSync(pngAbs);
    try { const img = decodePng(buf); if (img) scene = sceneVerdict(sceneMetrics(img)); } catch { /* unreadable picture: the blank check above still applies */ }
    // Every screenshot is kept: screens/history/NNN-<label>.png. latest.png is only the newest copy.
    try {
      const histDir = path.join(root, 'screens', 'history');
      fs.mkdirSync(histDir, { recursive: true });
      const all = fs.readdirSync(histDir).filter((f) => /^\d+-.*\.png$/.test(f)).sort();
      const mine = all.filter((f) => f.endsWith(`-${label}.png`));
      if (mine.length) repeated = fs.readFileSync(path.join(histDir, mine[mine.length - 1])).equals(buf);
      const next = (all.length ? Number(all[all.length - 1].split('-')[0]) : 0) + 1;
      result.history = `screens/history/${String(next).padStart(3, '0')}-${label}.png`;
      fs.writeFileSync(path.join(root, result.history), buf);
      result.previous = mine.length ? `screens/history/${mine[mine.length - 1]}` : null;
    } catch { /* read-only folder: no history, no repeat hint */ }
  }
  result.emptyScene = !!scene && !scene.ok;
  result.repeatedFrame = repeated;
  result.ok = errors.length === 0 && !result.blank && !result.emptyScene && !result.timedOut;

  console.log(`page: ${url}`);
  console.log(`console errors: ${errors.length}`);
  for (const e of errors.slice(0, 5)) console.log(`  - ${e}`);
  if (log.length) console.log(`page log: ${log.join(' | ')}`);
  if (result.timedOut) console.log('WARNING: the browser did not finish within 60 s (page stuck in a loop?).');
  if (!result.bytes) console.log('WARNING: no screenshot was written.');
  else {
    console.log(`screenshot: ${pngRel} (${result.bytes} bytes)`);
    if (picture) for (const l of picture.lines) console.log(l);
  }
  if (result.bytes && result.blank) console.log('WARNING: the screenshot is almost empty, so nothing visible is being drawn.');
  if (scene && !scene.ok) console.log(`WARNING: ${scene.why}. ${scene.hint ?? 'Likely causes, check in this order: (1) geometry that is built but never added to the scene (scene.add / group.add on every mesh); (2) the camera inside terrain or looking only at sky: test with ?x=&y=&z=&yaw=&pitch=; (3) the spawn height.'}`);
  else if (scene && scene.warn) console.log(`WARNING: ${scene.warn}`);
  if (repeated) console.log('WARNING: this screenshot is pixel-identical to the previous one, so your last change did not change what is drawn. Do not repeat the same kind of edit; read the screenshot and find the cause.');
  if (result.history) console.log(`history: ${result.history}` + (result.previous ? ` (previous: ${result.previous})` : ' (first)'));
  if (result.bytes) console.log(`NEXT: open ${pngRel} with the read tool and compare it with what the task asks for before you change anything else.`);
  console.log(result.ok ? 'RESULT: page loads cleanly.' : 'RESULT: problems found, the task is not done.');
  finish(result.ok ? 0 : 1);
}

main();
