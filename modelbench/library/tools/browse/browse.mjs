// Harness tool: a persistent headless browser you can look at and act on. Works for any web page in this folder.
//
//   node browse.mjs open [path-or-query]   start the browser (first call), load the page, print console errors
//   node browse.mjs shot [label]           screenshot -> screens/<label>.png (default: latest); open it with `read`
//   node browse.mjs click x y [button]     click at pixel x,y of the screenshot; button left (default), right or middle
//   node browse.mjs press key [ms]         press a key and hold it for ms (default 50). Keys: w a s d 1 2 ... Space Shift
//                                          Enter Escape Tab ArrowUp ArrowDown ArrowLeft ArrowRight. Holding is real time.
//   node browse.mjs move dx dy             move the mouse by dx,dy pixels (mouse look when the page has the pointer locked)
//   node browse.mjs wheel dy               scroll the mouse wheel (dy > 0 is down)
//   node browse.mjs type text              type text into the focused element
//   node browse.mjs js "expression"        evaluate JavaScript in the page and print the result as JSON
//   node browse.mjs console [n]            the last n (default 20) console messages, errors and missing files
//   node browse.mjs close                  stop the browser
//
// The page keeps running between calls, so what you click or press stays done. Every call prints the new console
// errors since the previous call. Screenshot size: 1024x768 (env BROWSE_SIZE=w,h). Needs Edge or Chrome (env BROWSER).
// The page is served from this folder on a random free port, never on 8080 (the brain's model server uses that).
import http from 'node:http';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const root = process.cwd();
const dir = path.join(root, '.browse');
const stateFile = path.join(dir, 'state.json');
const logFile = path.join(dir, 'console.log');
const usedFile = path.join(dir, 'used');
const [width, height] = (process.env.BROWSE_SIZE ?? '1024,768').split(',').map(Number);
const IDLE_MS = 20 * 60 * 1000; // the daemon stops itself after this long without a command

const MIME = {
  '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8', '.json': 'application/json', '.png': 'image/png', '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg', '.gif': 'image/gif', '.svg': 'image/svg+xml', '.wav': 'audio/wav', '.mp3': 'audio/mpeg',
  '.ogg': 'audio/ogg', '.wasm': 'application/wasm', '.glb': 'model/gltf-binary', '.txt': 'text/plain; charset=utf-8',
};

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const readState = () => { try { return JSON.parse(fs.readFileSync(stateFile, 'utf8')); } catch { return null; } };
const alive = (pid) => { try { process.kill(pid, 0); return true; } catch { return false; } };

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

// ---- Chrome DevTools Protocol over the WebSocket that Node ships ----

function connect(url) {
  const ws = new WebSocket(url);
  let id = 0;
  const pending = new Map();
  const listeners = [];
  ws.addEventListener('message', (ev) => {
    const m = JSON.parse(ev.data);
    if (m.id && pending.has(m.id)) {
      const { resolve, reject } = pending.get(m.id);
      pending.delete(m.id);
      m.error ? reject(new Error(m.error.message)) : resolve(m.result);
    } else if (m.method) for (const l of listeners) l(m.method, m.params);
  });
  const opened = new Promise((resolve, reject) => { ws.addEventListener('open', resolve); ws.addEventListener('error', () => reject(new Error('cannot reach the browser'))); });
  return opened.then(() => ({
    send: (method, params = {}) => new Promise((resolve, reject) => { const i = ++id; pending.set(i, { resolve, reject }); ws.send(JSON.stringify({ id: i, method, params })); }),
    on: (fn) => listeners.push(fn),
    close: () => ws.close(),
  }));
}

async function pageSocket(cdpPort) {
  const list = await (await fetch(`http://127.0.0.1:${cdpPort}/json/list`)).json();
  const page = list.find((t) => t.type === 'page');
  if (!page) throw new Error('the browser has no page');
  return page.webSocketDebuggerUrl;
}

// Headless Chrome refuses pointer lock (WrongDocumentError), so a game with mouse look would ignore every click. This shim
// gives pages a working lock: requestPointerLock sets document.pointerLockElement and fires pointerlockchange, Escape and
// exitPointerLock release it. Mouse moves still arrive as real mousemove events with movementX/Y.
const POINTER_LOCK_SHIM = `(() => {
  let locked = null;
  const change = () => document.dispatchEvent(new Event('pointerlockchange'));
  Object.defineProperty(Document.prototype, 'pointerLockElement', { configurable: true, get: () => locked });
  Element.prototype.requestPointerLock = function () { if (locked !== this) { locked = this; setTimeout(change, 0); } };
  Document.prototype.exitPointerLock = function () { if (locked) { locked = null; setTimeout(change, 0); } };
  addEventListener('keydown', (e) => { if (e.key === 'Escape') document.exitPointerLock(); }, true);
})();`;

// ---- daemon: serves the folder, runs the browser, records the console ----

async function daemon() {
  fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(logFile, '');
  const log = (line) => fs.appendFileSync(logFile, line.replace(/\s+/g, ' ').slice(0, 300) + '\n');
  const token = crypto.randomBytes(8).toString('hex');
  let browserProc = null;
  const stop = () => { try { browserProc?.kill(); } catch { /* already gone */ } setTimeout(() => process.exit(0), 200); };

  const server = http.createServer((req, res) => {
    let rel;
    try { rel = decodeURIComponent(new URL(req.url, 'http://x').pathname); } catch { res.writeHead(400).end(); return; }
    if (rel === '/__browse/close' && new URL(req.url, 'http://x').searchParams.get('t') === token) { res.writeHead(200).end('bye'); stop(); return; }
    let file = path.join(root, rel);
    const inside = path.relative(root, file);
    if (inside.startsWith('..') || path.isAbsolute(inside) || inside.split(path.sep)[0] === '.browse') { res.writeHead(403).end(); return; }
    if (fs.existsSync(file) && fs.statSync(file).isDirectory()) file = path.join(file, 'index.html');
    if (!fs.existsSync(file)) {
      if (rel === '/favicon.ico') { res.writeHead(204).end(); return; }
      log(`[error] file not found (404): ${rel}`);
      res.writeHead(404, { 'Content-Type': 'text/plain' }).end('not found: ' + rel);
      return;
    }
    res.writeHead(200, { 'Content-Type': MIME[path.extname(file).toLowerCase()] ?? 'application/octet-stream', 'Cache-Control': 'no-store' });
    fs.createReadStream(file).pipe(res);
  });
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const httpPort = server.address().port;

  const profile = fs.mkdtempSync(path.join(os.tmpdir(), 'browse-'));
  browserProc = spawn(findBrowser(), [
    '--headless=new', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist',
    `--window-size=${width},${height}`, '--remote-debugging-port=0', `--user-data-dir=${profile}`, 'about:blank',
  ], { stdio: 'ignore' });
  browserProc.on('exit', () => process.exit(0));
  let cdpPort = 0;
  for (let i = 0; i < 100 && !cdpPort; i++) {
    await sleep(100);
    try { cdpPort = Number(fs.readFileSync(path.join(profile, 'DevToolsActivePort'), 'utf8').split('\n')[0]); } catch { /* not written yet */ }
  }
  if (!cdpPort) { log('[error] the browser did not start'); stop(); return; }

  const cdp = await connect(await pageSocket(cdpPort));
  cdp.on((method, p) => {
    if (method === 'Runtime.consoleAPICalled') {
      const text = p.args.map((a) => a.value ?? a.description ?? a.type).join(' ');
      log(`[${p.type === 'error' ? 'error' : p.type}] ${text}`);
    } else if (method === 'Runtime.exceptionThrown') {
      const d = p.exceptionDetails;
      log(`[error] Uncaught ${d.exception?.description ?? d.text} (line ${d.lineNumber + 1})`);
    } else if (method === 'Log.entryAdded' && p.entry.level === 'error' && !/404/.test(p.entry.text)) {
      log(`[error] ${p.entry.text} ${p.entry.url ?? ''}`);
    }
  });
  await cdp.send('Runtime.enable'); await cdp.send('Log.enable'); await cdp.send('Page.enable');
  await cdp.send('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor: 1, mobile: false });
  await cdp.send('Page.addScriptToEvaluateOnNewDocument', { source: POINTER_LOCK_SHIM });
  await cdp.send('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor: 1, mobile: false });
  await cdp.send('Emulation.setFocusEmulationEnabled', { enabled: true }); // a headless page counts as focused, so pointer lock and key events work

  fs.writeFileSync(usedFile, '');
  fs.writeFileSync(stateFile, JSON.stringify({ pid: process.pid, httpPort, cdpPort, token }));
  setInterval(() => { try { if (Date.now() - fs.statSync(usedFile).mtimeMs > IDLE_MS) stop(); } catch { stop(); } }, 30000);
}

// ---- client commands ----

const KEYS = {
  space: [' ', 'Space', 32], shift: ['Shift', 'ShiftLeft', 16], enter: ['Enter', 'Enter', 13], escape: ['Escape', 'Escape', 27],
  esc: ['Escape', 'Escape', 27], tab: ['Tab', 'Tab', 9], arrowup: ['ArrowUp', 'ArrowUp', 38], arrowdown: ['ArrowDown', 'ArrowDown', 40],
  arrowleft: ['ArrowLeft', 'ArrowLeft', 37], arrowright: ['ArrowRight', 'ArrowRight', 39], backspace: ['Backspace', 'Backspace', 8],
  control: ['Control', 'ControlLeft', 17], ctrl: ['Control', 'ControlLeft', 17], alt: ['Alt', 'AltLeft', 18],
};
function keyInfo(name) {
  const k = KEYS[name.toLowerCase()];
  if (k) return { key: k[0], code: k[1], windowsVirtualKeyCode: k[2] };
  if (/^[a-z]$/i.test(name)) return { key: name.toLowerCase(), code: 'Key' + name.toUpperCase(), windowsVirtualKeyCode: name.toUpperCase().charCodeAt(0), text: name.toLowerCase() };
  if (/^[0-9]$/.test(name)) return { key: name, code: 'Digit' + name, windowsVirtualKeyCode: 48 + Number(name), text: name };
  throw new Error(`unknown key "${name}"; use a letter, a digit, Space, Shift, Enter, Escape, Tab or an Arrow key`);
}

function readLog() { try { return fs.readFileSync(logFile, 'utf8').split('\n').filter(Boolean); } catch { return []; } }

// Print the console lines written since the last command (errors always, other messages only for `console`).
function reportNew() {
  const seenFile = path.join(dir, 'seen');
  let seen = 0;
  try { seen = Number(fs.readFileSync(seenFile, 'utf8')); } catch { /* first call */ }
  const lines = readLog();
  const fresh = lines.slice(seen).filter((l) => l.startsWith('[error]'));
  fs.writeFileSync(seenFile, String(lines.length));
  console.log(`console errors since the last call: ${fresh.length}`);
  for (const l of fresh.slice(0, 8)) console.log('  ' + l);
}

async function start() {
  const st = readState();
  if (st && alive(st.pid)) return st;
  fs.rmSync(dir, { recursive: true, force: true });
  fs.mkdirSync(dir, { recursive: true });
  if (!findBrowser()) throw new Error('no Edge/Chrome found (set BROWSER=<path to msedge.exe or chrome.exe>)');
  const out = fs.openSync(path.join(dir, 'daemon.log'), 'a');
  spawn(process.execPath, [fileURLToPath(import.meta.url), '--daemon'], { cwd: root, detached: true, stdio: ['ignore', out, out], windowsHide: true }).unref();
  for (let i = 0; i < 150; i++) { await sleep(100); const s = readState(); if (s && alive(s.pid)) return s; }
  throw new Error('the browser did not start; see .browse/daemon.log');
}

async function main() {
  const [cmd, ...args] = process.argv.slice(2);
  if (cmd === '--daemon') return daemon();
  if (!cmd) { console.log('usage: node browse.mjs open|shot|click|press|move|wheel|type|js|console|close ...  (see the top of browse.mjs)'); return; }

  if (cmd === 'close') {
    const st = readState();
    if (st && alive(st.pid)) { try { await fetch(`http://127.0.0.1:${st.httpPort}/__browse/close?t=${st.token}`); } catch { /* exiting */ } }
    console.log('browser closed');
    return;
  }

  const st = cmd === 'open' ? await start() : readState();
  if (!st || !alive(st.pid)) { console.log('no browser is running: start it with `node browse.mjs open`'); process.exitCode = 2; return; }
  fs.writeFileSync(usedFile, '');
  const cdp = await connect(await pageSocket(st.cdpPort));
  // Software WebGL runs on the CPU: an idle page that keeps rendering uses about half the cores. So the window is
  // minimized between commands (the page is hidden, requestAnimationFrame stops) and restored for one command.
  const windowState = async (windowState) => {
    try {
      const { windowId } = await cdp.send('Browser.getWindowForTarget');
      await cdp.send('Browser.setWindowBounds', { windowId, bounds: { windowState } });
    } catch { /* no window control: the page just keeps running */ }
  };
  await windowState('normal');
  const mouse = (type, x, y, extra = {}) => cdp.send('Input.dispatchMouseEvent', { type, x, y, ...extra });
  const BTN = { left: 'left', right: 'right', middle: 'middle' };

  try {
    if (cmd === 'open') {
      const target = args[0] ?? '';
      const url = `http://127.0.0.1:${st.httpPort}/` + target.replace(/^\//, '');
      fs.writeFileSync(path.join(dir, 'seen'), String(readLog().length));
      await cdp.send('Page.navigate', { url });
      await sleep(1500); // let the page load and draw its first frames
      console.log(`page: ${url}`);
      reportNew();
    } else if (cmd === 'shot') {
      const label = (args[0] ?? 'latest').replace(/[^\w.-]/g, '_');
      await sleep(200);
      const { data } = await cdp.send('Page.captureScreenshot', { format: 'png' });
      fs.mkdirSync(path.join(root, 'screens'), { recursive: true });
      const file = path.join(root, 'screens', `${label}.png`);
      fs.writeFileSync(file, Buffer.from(data, 'base64'));
      console.log(`screenshot: screens/${label}.png (${fs.statSync(file).size} bytes, ${width}x${height})`);
      reportNew();
      console.log(`NEXT: open screens/${label}.png with the read tool.`);
    } else if (cmd === 'click') {
      const [xs, ys, b = 'left'] = args;
      const x = xs === 'center' ? width / 2 : Number(xs), y = xs === 'center' ? height / 2 : Number(ys);
      const button = BTN[xs === 'center' ? (ys ?? 'left') : b];
      if (!Number.isFinite(x) || !Number.isFinite(y) || !button) throw new Error('usage: click x y [left|right|middle]  (or: click center [button])');
      await mouse('mouseMoved', x, y);
      await mouse('mousePressed', x, y, { button, buttons: button === 'left' ? 1 : button === 'right' ? 2 : 4, clickCount: 1 });
      await sleep(40);
      await mouse('mouseReleased', x, y, { button, buttons: 0, clickCount: 1 });
      await sleep(250);
      console.log(`clicked ${button} at ${x},${y}`);
      reportNew();
    } else if (cmd === 'press') {
      const info = keyInfo(args[0] ?? '');
      const ms = Math.min(Number(args[1] ?? 50), 10000);
      await cdp.send('Input.dispatchKeyEvent', { type: info.text ? 'keyDown' : 'rawKeyDown', ...info });
      await sleep(ms);
      await cdp.send('Input.dispatchKeyEvent', { type: 'keyUp', key: info.key, code: info.code, windowsVirtualKeyCode: info.windowsVirtualKeyCode });
      await sleep(150);
      console.log(`pressed ${args[0]} for ${ms} ms`);
      reportNew();
    } else if (cmd === 'move') {
      const dx = Number(args[0]), dy = Number(args[1]);
      if (!Number.isFinite(dx) || !Number.isFinite(dy)) throw new Error('usage: move dx dy');
      const mouseFile = path.join(dir, 'mouse');
      let cur = { x: width / 2, y: height / 2 };
      try { cur = JSON.parse(fs.readFileSync(mouseFile, 'utf8')); } catch { /* first move: start at the centre */ }
      const steps = Math.max(1, Math.ceil(Math.max(Math.abs(dx), Math.abs(dy)) / 40)); // small steps, like a real mouse
      for (let i = 1; i <= steps; i++) await mouse('mouseMoved', cur.x + dx * i / steps, cur.y + dy * i / steps);
      fs.writeFileSync(mouseFile, JSON.stringify({ x: cur.x + dx, y: cur.y + dy }));
      await sleep(150);
      console.log(`moved the mouse by ${dx},${dy}`);
      reportNew();
    } else if (cmd === 'wheel') {
      await cdp.send('Input.dispatchMouseEvent', { type: 'mouseWheel', x: width / 2, y: height / 2, deltaX: 0, deltaY: Number(args[0] ?? 100) });
      await sleep(150);
      console.log(`scrolled ${args[0] ?? 100}`);
      reportNew();
    } else if (cmd === 'type') {
      await cdp.send('Input.insertText', { text: args.join(' ') });
      console.log('typed');
      reportNew();
    } else if (cmd === 'js') {
      const r = await cdp.send('Runtime.evaluate', { expression: args.join(' '), returnByValue: true, awaitPromise: true });
      if (r.exceptionDetails) console.log('error: ' + (r.exceptionDetails.exception?.description ?? r.exceptionDetails.text));
      else console.log(JSON.stringify(r.result.value) ?? String(r.result.description ?? r.result.type));
      reportNew();
    } else if (cmd === 'console') {
      const n = Number(args[0] ?? 20);
      const lines = readLog();
      console.log(lines.slice(-n).join('\n') || '(nothing logged)');
    } else {
      console.log(`unknown command "${cmd}"`);
      process.exitCode = 2;
    }
  } catch (e) {
    console.log('error: ' + e.message);
    process.exitCode = 1;
  } finally {
    if (cmd !== 'close') await windowState('minimized');
    cdp.close();
  }
}

main().catch((e) => { console.log('error: ' + e.message); process.exitCode = 1; });
