// Evidence for the web-game gate (ticket 21): serve a workspace, load index.html in headless Edge/Chrome over the
// DevTools protocol, and write <out>/evidence.json plus frames: whether the page loaded, console errors and missing
// files, the WebGL draw calls issued (counted on the GL context, so it works for any engine; B100), the frame after
// `--wait` ms ("start"), then the frame after pressing `--keys` ("after_input").
//
//   node gate_web.mjs <workspace> <out> [--keys KeyW,ArrowLeft] [--wait 4000] [--size 1024,768] [--query ?x=1]
// Exit 0 when evidence was written (the gate decides the verdict), 2 when no browser or no index.html.
import http from 'node:http';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawn } from 'node:child_process';

const [wsArg, outArg, ...rest] = process.argv.slice(2);
const opt = (name, dflt) => { const i = rest.indexOf(`--${name}`); return i >= 0 ? rest[i + 1] : dflt; };
const root = path.resolve(wsArg ?? '.');
const out = path.resolve(outArg ?? 'gate');
const keys = (opt('keys', '') || '').split(',').filter(Boolean);
const wait = Number(opt('wait', 4000));
const [width, height] = opt('size', '1024,768').split(',').map(Number);
const query = opt('query', '');
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const evidence = { loaded: false, console_errors: [], draw_calls: null, frames: {}, keys };
fs.mkdirSync(path.join(out, 'frames'), { recursive: true });
const write = (code) => { fs.writeFileSync(path.join(out, 'evidence.json'), JSON.stringify(evidence, null, 2)); process.exit(code); };

if (!fs.existsSync(path.join(root, 'index.html'))) { evidence.load_error = 'index.html does not exist'; write(2); }
const browser = [process.env.BROWSER,
  'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
  'C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe',
  'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe'].filter(Boolean).find((p) => fs.existsSync(p));
if (!browser) { evidence.load_error = 'no Edge or Chrome found (set BROWSER)'; write(2); }

const MIME = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.mjs': 'text/javascript',
  '.css': 'text/css', '.json': 'application/json', '.png': 'image/png', '.jpg': 'image/jpeg', '.svg': 'image/svg+xml',
  '.wasm': 'application/wasm', '.glb': 'model/gltf-binary' };
const missing = new Set();
const server = http.createServer((req, res) => {
  let rel;
  try { rel = decodeURIComponent(new URL(req.url, 'http://x').pathname); } catch { res.writeHead(400).end(); return; }
  let file = path.join(root, rel);
  const inside = path.relative(root, file);
  if (inside.startsWith('..') || path.isAbsolute(inside)) { res.writeHead(403).end(); return; }
  if (fs.existsSync(file) && fs.statSync(file).isDirectory()) file = path.join(file, 'index.html');
  if (!fs.existsSync(file)) {
    if (rel !== '/favicon.ico') missing.add(rel);
    res.writeHead(rel === '/favicon.ico' ? 204 : 404).end();
    return;
  }
  res.writeHead(200, { 'Content-Type': MIME[path.extname(file).toLowerCase()] ?? 'application/octet-stream', 'Cache-Control': 'no-store' });
  fs.createReadStream(file).pipe(res);
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));

// Count draw calls on every WebGL context the page makes, before any page script runs.
const COUNTER = `(() => { window.__drawCalls = 0;
  for (const C of [window.WebGLRenderingContext, window.WebGL2RenderingContext]) { if (!C) continue;
    for (const m of ['drawArrays', 'drawElements', 'drawArraysInstanced', 'drawElementsInstanced', 'drawRangeElements']) {
      const f = C.prototype[m]; if (!f) continue;
      C.prototype[m] = function (...a) { window.__drawCalls++; return f.apply(this, a); }; } } })();`;

const profile = fs.mkdtempSync(path.join(os.tmpdir(), 'gate-web-'));
const port = 9300 + Math.floor(Math.random() * 600);
const child = spawn(browser, ['--headless=new', '--use-angle=swiftshader', '--enable-unsafe-swiftshader',
  '--ignore-gpu-blocklist', `--window-size=${width},${height}`, `--remote-debugging-port=${port}`,
  `--user-data-dir=${profile}`, 'about:blank'], { stdio: 'ignore' });
const cleanup = () => { try { child.kill(); } catch { /* gone */ } server.close(); server.closeAllConnections?.(); };

try {
  let target;
  for (let i = 0; i < 50 && !target; i++) {
    await sleep(200);
    try { target = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find((t) => t.type === 'page'); } catch { /* not up yet */ }
  }
  if (!target) throw new Error('the browser did not open its debugging port');
  const ws = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((r, j) => { ws.addEventListener('open', r); ws.addEventListener('error', j); });
  let id = 0;
  const pending = new Map();
  ws.addEventListener('message', (m) => {
    const d = JSON.parse(m.data);
    if (d.id && pending.has(d.id)) { pending.get(d.id)(d); pending.delete(d.id); return; }
    if (d.method === 'Runtime.consoleAPICalled' && d.params.type === 'error') {
      evidence.console_errors.push(d.params.args.map((a) => a.value ?? a.description ?? '').join(' ').slice(0, 300));
    } else if (d.method === 'Runtime.exceptionThrown') {
      const e = d.params.exceptionDetails;
      evidence.console_errors.push(((e.exception && e.exception.description) || e.text).split('\n')[0].slice(0, 300));
    } else if (d.method === 'Page.loadEventFired') {
      evidence.loaded = true;
    }
  });
  const send = (method, params = {}) => new Promise((r) => { const i = ++id; pending.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); });
  const shot = async (name) => {
    const r = await send('Page.captureScreenshot', { format: 'png' });
    const rel = `frames/${name}.png`;
    fs.writeFileSync(path.join(out, rel), Buffer.from(r.result.data, 'base64'));
    evidence.frames[name] = rel;
  };
  await send('Page.enable');
  await send('Runtime.enable');
  await send('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor: 1, mobile: false });
  await send('Page.addScriptToEvaluateOnNewDocument', { source: COUNTER });
  await send('Page.navigate', { url: `http://127.0.0.1:${server.address().port}/${query}` });
  await sleep(wait);
  await shot('start');
  if (keys.length) {
    for (const code of keys) {
      const key = code.replace(/^Key/, '').toLowerCase();
      await send('Input.dispatchKeyEvent', { type: 'keyDown', code, key });
      await sleep(250);
      await send('Input.dispatchKeyEvent', { type: 'keyUp', code, key });
    }
    await sleep(500);
    await shot('after_input');
  }
  const calls = await send('Runtime.evaluate', { expression: 'window.__drawCalls', returnByValue: true });
  evidence.draw_calls = calls.result?.result?.value ?? null;
  for (const m of missing) evidence.console_errors.push(`file not found (404): ${m}`);
  ws.close();
} catch (e) {
  evidence.load_error = String(e.message ?? e);
}
cleanup();
try { fs.rmSync(profile, { recursive: true, force: true }); } catch { /* browser may still hold files */ }
write(0);
