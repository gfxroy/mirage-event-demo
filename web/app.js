// Mirage sEMG live UI - vanilla JS + canvas, no build step, offline.
// Talks to ws://<host>/ws (see INTERFACE.md / WS contract). Tolerates null fields everywhere.

const GESTURES = ['rest', 'pinch', 'hold', 'fist', 'drag'];
const EMG_WIN_S = 1.5;   // visible EMG window (short enough that 50 Hz hum is visibly a sine)
const IMU_WIN_S = 5;
const $ = (id) => document.getElementById(id);
const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const COL = {
  ch: [css('--ch0'), css('--ch1')], xyz: [css('--x'), css('--y'), css('--z')],
  grid: css('--grid'), text3: css('--text-3'), g: Object.fromEntries(GESTURES.map((g) => [g, css('--g-' + g)])),
  accent: css('--accent'),
};

// ---------- ring buffers + smooth scroller ----------
class Ring {
  constructor(cap) { this.cap = cap; this.buf = new Float32Array(cap); this.w = 0; }
  push(arr) { for (let i = 0; i < arr.length; i++) this.buf[(this.w + i) % this.cap] = arr[i]; this.w += arr.length; }
  pad(n) { for (let i = 0; i < n; i++) this.buf[(this.w + i) % this.cap] = 0; this.w += n; }
  clear() { this.buf.fill(0); this.w = 0; }
  valid(s) { return s >= 0 && s < this.w && s >= this.w - this.cap; }
  at(s) { return this.buf[s % this.cap]; }
}
class Scroller {
  constructor(nch, fs, win) { this.win = win; this.rings = []; this.setFs(fs, nch); this.lastData = 0; this.gap = 0; this.chunk = 0; this.scale = 0; this.scaleShown = 0; this.lowSince = 0; }
  setFs(fs, nch = this.rings.length) {
    this.fs = fs; this.rings = Array.from({ length: nch }, () => new Ring(Math.ceil(fs * (this.win + 3)))); this.p = 0;
  }
  push(chunks, now) {
    const n = Math.max(0, ...chunks.map((c) => (c ? c.length : 0)));
    if (!n) return;
    this.rings.forEach((r, i) => (chunks[i] && chunks[i].length === n ? r.push(chunks[i]) : r.pad(n)));
    if (this.lastData) { const gap = now - this.lastData; this.gap = this.gap ? this.gap * 0.8 + gap * 0.2 : gap; }
    this.chunk = this.chunk ? this.chunk * 0.8 + n * 0.2 : n; this.lastData = now;
  }
  get written() { return this.rings[0].w; }
  advance(dt, now) {
    // jitter buffer: stay about one chunk behind the newest sample (chunks are ~50 ms normally, longer if the server is slow)
    const lag = Math.max(0.06 * this.fs, (this.chunk || 0) * 1.15);
    if (now - this.lastData > Math.max(250, 2.5 * (this.gap || 0))) { this.p = Math.min(this.p, this.written); return; }  // source stopped: freeze
    this.p += dt * this.fs;
    const err = this.written - lag - this.p;
    if (Math.abs(err) > 0.3 * this.fs) this.p = this.written - lag;
    else this.p += err * Math.min(1, dt * 4);
    this.p = Math.min(this.p, this.written);
  }
  clear() { this.rings.forEach((r) => r.clear()); this.p = 0; }
}
const NICE = [1, 2, 5];
function niceUp(v) { if (!(v > 0)) return 1; const e = Math.pow(10, Math.floor(Math.log10(v))); for (const m of NICE) if (m * e >= v) return m * e; return 10 * e; }

// ---------- canvas helpers ----------
const canvases = new Map();
function setupCanvas(cv) {
  const st = { cv, ctx: cv.getContext('2d'), w: 0, h: 0, dpr: 1 };
  const fit = () => {
    const r = cv.getBoundingClientRect(); st.dpr = Math.min(window.devicePixelRatio || 1, 2);
    st.w = Math.max(1, Math.round(r.width)); st.h = Math.max(1, Math.round(r.height));
    cv.width = Math.round(st.w * st.dpr); cv.height = Math.round(st.h * st.dpr);
  };
  new ResizeObserver(fit).observe(cv); fit(); canvases.set(cv.id, st); return st;
}
function plotTraces(st, sc, colors, floor, labelEl, unit, fmtDigits = 0) {
  if (!st || !sc) return;
  const { ctx, w, h, dpr } = st; if (!w) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, w, h);
  const n = sc.win * sc.fs, start = sc.p - n, mid = h / 2 + 6, amp = h * 0.40;
  ctx.lineWidth = 1; ctx.strokeStyle = COL.grid; ctx.beginPath();
  for (const f of [-1, -0.5, 0.5, 1]) { const y = Math.round(mid - f * amp) + 0.5; ctx.moveTo(0, y); ctx.lineTo(w, y); }
  ctx.stroke(); ctx.strokeStyle = '#34373d'; ctx.beginPath(); ctx.moveTo(0, Math.round(mid) + 0.5); ctx.lineTo(w, Math.round(mid) + 0.5); ctx.stroke();
  const k = Math.max(1, Math.floor(n / w));
  const b0 = Math.floor(Math.max(0, start) / k), b1 = Math.floor(sc.p / k);
  let peak = 0; const sca = sc.scaleShown || Math.max(floor, 1e-6);
  ctx.lineWidth = 1.5; ctx.lineJoin = 'round'; ctx.lineCap = 'round';
  sc.rings.forEach((r, ci) => {
    ctx.strokeStyle = colors[ci % colors.length]; ctx.beginPath(); let started = false;
    for (let b = b0; b <= b1; b++) {
      let mn = Infinity, mx = -Infinity, imn = 0, imx = 0;
      for (let j = 0; j < k; j++) { const s = b * k + j; if (s > sc.p || !r.valid(s)) continue; const v = r.at(s); if (v < mn) { mn = v; imn = j; } if (v > mx) { mx = v; imx = j; } }
      if (mn === Infinity) continue;
      const x = ((b * k + k / 2 - start) / n) * w;
      const pts = k === 1 || mn === mx ? [mn] : imn < imx ? [mn, mx] : [mx, mn];
      for (const v of pts) { const y = mid - (v / sca) * amp; if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y); }
      peak = Math.max(peak, Math.abs(mn), Math.abs(mx));
    }
    ctx.stroke();
  });
  // autoscale: rise at once, fall slowly (1-2-5 steps so the label does not jitter)
  const now = performance.now(), want = niceUp(Math.max(peak * 1.1, floor));
  if (!sc.scaleShown) { sc.scale = want; sc.scaleShown = want; }
  if (want > sc.scale) { sc.scale = want; sc.lowSince = 0; }
  else if (want < sc.scale) { if (!sc.lowSince) sc.lowSince = now; else if (now - sc.lowSince > 1200) { sc.scale = want; sc.lowSince = 0; } }
  else sc.lowSince = 0;
  sc.scaleShown += (sc.scale - sc.scaleShown) * 0.12;
  if (labelEl) { const t = '±' + sc.scale.toFixed(fmtDigits) + ' ' + unit; if (labelEl.textContent !== t) labelEl.textContent = t; }
}

// ---------- state ----------
const S = {
  ws: null, connected: false, sel: 'auto', running: false, gestures: GESTURES.slice(), view: 'both',
  aiEnabled: false, aiBusy: false, aiText: '', lastFrame: null, humLock: 0, lastLabel: null, lastPose: 0, frames: 0,
  hand: null, handFallback: null, joints: null,
};
const emg = { raw: new Scroller(2, 2000, EMG_WIN_S), filt: new Scroller(2, 2000, EMG_WIN_S) };
const imu = { acc: new Scroller(3, 100, IMU_WIN_S), gyr: new Scroller(3, 100, IMU_WIN_S) };
window.__mirage = { fps: 0, frames: 0, errors: [], state: S };

// ---------- websocket ----------
let retry = 500;
function send(o) { if (S.ws && S.ws.readyState === 1) S.ws.send(JSON.stringify(o)); }
function connect() {
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  const ws = new WebSocket(`${proto}://${location.host}/ws`); S.ws = ws;
  ws.onopen = () => { S.connected = true; retry = 500; renderChips(); };
  ws.onclose = () => { S.connected = false; renderChips(); setTimeout(connect, retry); retry = Math.min(retry * 1.6, 5000); };
  ws.onerror = () => { try { ws.close(); } catch (e) { /* ignore */ } };
  ws.onmessage = (ev) => {
    let m; try { m = JSON.parse(ev.data); } catch (e) { return; }
    try { if (m.type === 'frame') onFrame(m); else if (m.type === 'ai') onAI(m); else if (m.type === 'hello') onHello(m); }
    catch (e) { window.__mirage.errors.push(String((e && e.stack) || e)); console.error(e); }
  };
}
function onHello(m) {
  S.aiEnabled = !!m.ai_enabled;
  if (Array.isArray(m.gestures) && m.gestures.length) { const g = m.gestures.filter((x) => GESTURES.includes(x)); if (g.length) S.gestures = g; }
  buildPicker(); buildProbs(); renderAI(); renderChips();
}
function onAI(m) { S.aiEnabled = !!m.enabled; S.aiBusy = !!m.busy; S.aiText = m.text || ''; renderAI(); renderChips(); }

// ---------- frame ----------
function onFrame(f) {
  const now = performance.now(); S.lastFrame = f; S.frames++; window.__mirage.frames = S.frames;
  if (f.fs && f.fs !== emg.raw.fs) { emg.raw.setFs(f.fs); emg.filt.setFs(f.fs); }
  emg.raw.push(f.raw || [], now); emg.filt.push(f.filt || [], now);
  const im = f.imu;
  if (im && Array.isArray(im.acc) && im.acc.length) {
    if (im.fs && im.fs !== imu.acc.fs) { imu.acc.setFs(im.fs); imu.gyr.setFs(im.fs); }
    const col = (a, i) => a.map((r) => r[i]);
    imu.acc.push([0, 1, 2].map((i) => col(im.acc, i)), now);
    if (Array.isArray(im.gyr)) imu.gyr.push([0, 1, 2].map((i) => col(im.gyr, i)), now);
  }
  S.running = !!(f.sim && f.sim.running);
  renderControls(f); renderChips(); renderGesture(f); renderMetrics(f.metrics); renderOrient(f.orient); renderHum(f); renderLatency(f.latency);
  updateHand(f);
}

// ---------- controls ----------
function buildPicker() {
  const el = $('gesture-pick'); el.textContent = '';
  for (const v of ['auto', ...S.gestures]) {
    const b = document.createElement('button'); b.type = 'button'; b.dataset.v = v;
    if (v !== 'auto') { const d = document.createElement('i'); d.className = 'dot'; d.style.setProperty('--c', COL.g[v]); b.append(d); }
    b.append(v === 'auto' ? 'Auto-cycle' : v);
    b.onclick = () => { S.sel = v; markPicker(v); if (S.running) send({ cmd: 'sim_gesture', gesture: v }); };
    el.append(b);
  }
  markPicker(S.sel);
}
function markPicker(v) { document.querySelectorAll('#gesture-pick button').forEach((b) => b.classList.toggle('on', b.dataset.v === v)); }
$('btn-sim').onclick = () => send(S.running ? { cmd: 'sim_stop' } : { cmd: 'sim_start', gesture: S.sel });
$('btn-reset').onclick = () => { send({ cmd: 'sim_reset' }); [...Object.values(emg), ...Object.values(imu)].forEach((s) => s.clear()); };
$('btn-cal').onclick = () => send({ cmd: 'calibrate' });
$('btn-ai').onclick = () => { send({ cmd: 'ai' }); S.aiBusy = true; renderAI(); renderChips(); };
$('chk-hum').onchange = (e) => { S.humLock = performance.now() + 800; send({ cmd: 'hum', on: e.target.checked }); };
document.querySelectorAll('#view-pick button').forEach((b) => (b.onclick = () => { S.view = b.dataset.v; renderView(); }));
function renderView() {
  document.querySelectorAll('#view-pick button').forEach((b) => b.classList.toggle('on', b.dataset.v === S.view));
  $('plot-raw').hidden = S.view === 'filt'; $('plot-filt').hidden = S.view === 'raw';
}
function renderControls(f) {
  const b = $('btn-sim'), t = S.running ? 'Stop' : 'Simulate'; if (b.textContent !== t) b.textContent = t; b.classList.toggle('running', S.running);
  if (f.sim && f.sim.gesture && S.running) { S.sel = f.sim.gesture; markPicker(S.sel); }
  if (performance.now() > S.humLock && typeof f.hum_filter === 'boolean') $('chk-hum').checked = f.hum_filter;
  const c = f.cal || {}, busy = c.state === 'rest' || c.state === 'pinch';
  $('btn-cal').disabled = busy; $('cal-bar').style.width = (Math.max(0, Math.min(1, c.progress || 0)) * 100).toFixed(0) + '%';
  $('cal-msg').textContent = c.msg || (c.state === 'done' ? 'Calibrated' : 'Rest, then pinch x3');
}
function setChip(id, state, text, title) {
  const c = $(id); if (c.dataset.s !== state) c.dataset.s = state;
  const t = $(id + '-t'); if (t.textContent !== text) t.textContent = text; c.title = title || '';
}
function renderChips() {
  const f = S.lastFrame;
  if (!S.connected) setChip('chip-dev', 'busy', 'Reconnecting', 'WebSocket closed');
  else if (!f) setChip('chip-dev', 'busy', 'Connected', 'waiting for frames');
  else {
    const d = f.device || {}, mode = d.mode || 'none';
    const label = { sim: 'Simulator', serial: 'Serial' + (d.port ? ' ' + String(d.port).split('/').pop() : ''), udp: 'UDP', none: 'No device' }[mode] || mode;
    setChip('chip-dev', mode === 'none' ? 'off' : 'ok', label, d.status || '');
  }
  const c = (f && f.cal) || {};
  if (c.state === 'rest' || c.state === 'pinch') setChip('chip-cal', 'busy', 'Calibrating: ' + c.state);
  else if (c.state === 'done') setChip('chip-cal', 'ok', 'Calibrated'); else setChip('chip-cal', 'off', 'Not calibrated');
  setChip('chip-ai', S.aiBusy ? 'busy' : S.aiEnabled ? 'ok' : 'off', S.aiEnabled ? 'AI on' : 'AI off', S.aiEnabled ? '' : 'add ANTHROPIC_API_KEY to enable');
}
function renderAI() {
  $('btn-ai').disabled = !S.aiEnabled || S.aiBusy;
  const t = $('ai-text');
  if (!S.aiEnabled) { t.textContent = 'AI is off - add key to enable.'; t.className = 'ai-text muted'; }
  else if (S.aiBusy) { t.textContent = 'Thinking...'; t.className = 'ai-text muted'; }
  else if (S.aiText) { t.textContent = S.aiText; t.className = 'ai-text'; }
  else { t.textContent = 'Press Insight for a live health summary.'; t.className = 'ai-text muted'; }
}

// ---------- gesture ----------
function buildProbs() {
  const el = $('probs'); el.textContent = '';
  for (const g of S.gestures) {
    const r = document.createElement('div'); r.className = 'pr'; r.dataset.g = g; r.id = 'pr-' + g;
    r.innerHTML = '<span class="n"></span><div class="t"><div class="f"></div></div><em>0%</em>'; r.firstChild.textContent = g; el.append(r);
  }
}
function renderGesture(f) {
  const g = f.gesture || {}, label = GESTURES.includes(g.label) ? g.label : 'rest', has = g.conf != null && !isNaN(g.conf) && g.conf > 0;
  const gb = $('gest-badge'); gb.dataset.g = label; $('gest-label').textContent = label; $('gest-conf').textContent = has ? Math.round(g.conf * 100) + '%' : '-';
  const probs = g.probs || {};
  for (const k of S.gestures) {
    const r = $('pr-' + k); if (!r) continue; const p = probs[k] || 0;
    r.classList.toggle('top', k === label && has); r.querySelector('.f').style.width = (p * 100).toFixed(0) + '%'; r.querySelector('em').textContent = Math.round(p * 100) + '%';
  }
  const tb = $('truth-badge');
  if (f.truth && GESTURES.includes(f.truth)) {
    const ok = f.truth === label; tb.hidden = false; tb.dataset.g = f.truth; tb.className = 'pill' + (ok ? ' match' : '');
    tb.innerHTML = '<i class="dot"></i>'; tb.append('Truth: ' + f.truth + (ok ? ' ✓' : ' ✗'));
    tb.title = 'ground truth from the simulator';
  } else tb.hidden = true;
}
function renderOrient(o) { $('pitch').textContent = o && o.pitch != null ? o.pitch.toFixed(0) + '°' : '-'; $('roll').textContent = o && o.roll != null ? o.roll.toFixed(0) + '°' : '-'; }
const num = (v) => (Array.isArray(v) ? v : v == null ? [] : [v]).filter((x) => typeof x === 'number' && isFinite(x));
const fx = (x, d = 1) => (x == null || !isFinite(x) ? '-' : x.toFixed(d));
const mean = (a) => (a.length ? a.reduce((s, x) => s + x, 0) / a.length : null);
function renderHum(f) { const h = num(f.metrics && f.metrics.hum_uV); $('hum-val').textContent = h.length ? h.map((x) => x.toFixed(0)).join(' / ') + ' µV' : '-'; }

// ---------- latency (sim truth -> detected) ----------
function renderLatency(l) {
  l = l || {};
  const ms = (v) => (typeof v === 'number' && isFinite(v) ? Math.round(v) : null);
  const last = ms(l.last_ms), med = ms(l.median_ms), p90 = ms(l.p90_ms);
  $('m-lat').textContent = last == null ? '-' : String(last);
  $('m-lat-sub').textContent = 'median ' + (med == null ? '-' : med) + ' · p90 ' + (p90 == null ? '-' : p90);
  $('card-lat').title = 'Simulator truth window start -> first detected label (includes the 1.5 s classifier window + smoothing)' +
    (l.n != null ? '\ndetected ' + l.n + ', missed ' + (l.missed || 0) + (l.last_gesture ? ', last: ' + l.last_gesture : '') : '\nsim only');
  $('m-lat-cap').textContent = l.n != null ? '(sim truth -> detected) ' + l.n + '/' + (l.n + (l.missed || 0)) : '(sim truth -> detected)';
}

// ---------- model accuracy modal ----------
const EV = { data: null, model: 'model_full', open: false };
const pct = (v, d = 1) => (typeof v === 'number' && isFinite(v) ? (v * 100).toFixed(d) + '%' : '-');
function el(tag, cls, text) { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; }
function closeEval() { EV.open = false; $('eval-modal').hidden = true; $('btn-eval').focus(); }
async function openEval() {
  EV.open = true; $('eval-modal').hidden = false; $('eval-close').focus();
  const body = $('eval-body'); body.textContent = 'Loading...';
  try { const r = await fetch('/api/eval', { cache: 'no-store' }); EV.data = await r.json(); } catch (e) { EV.data = null; }
  renderEval();
}
$('btn-eval').onclick = openEval;
$('eval-close').onclick = closeEval;
document.querySelector('#eval-modal .modal-bg').onclick = closeEval;
document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && EV.open) closeEval(); });
document.querySelectorAll('#eval-pick button').forEach((b) => (b.onclick = () => { EV.model = b.dataset.m; renderEval(); }));
function renderEval() {
  document.querySelectorAll('#eval-pick button').forEach((b) => b.classList.toggle('on', b.dataset.m === EV.model));
  const body = $('eval-body'); body.textContent = ''; const d = EV.data;
  if (!d || d.available === false) { body.append(el('p', 'muted', d ? 'No evaluation file yet (models/eval.json missing).' : 'Could not load /api/eval.')); return; }
  const cur = (d.clip_level || {})[EV.model], bef = d.before && d.before.clip_level ? d.before.clip_level[EV.model] : null;
  const labels = (cur && cur.labels) || d.labels || GESTURES;
  if (!cur) { body.append(el('p', 'muted', 'No clip-level results for this model.')); return; }
  const top = el('div', 'ev-top');
  const stat = (h, v, sub) => { const w = el('div', 'ev-stat'); w.append(el('h3', null, h)); const b = el('div', 'big'); b.append(el('b', null, v)); w.append(b); if (sub) w.append(el('p', 'note', sub)); return w; };
  const win = (d.window_level || {})[EV.model === 'model_full' ? 'full' : 'emg_only'] || {};
  top.append(stat('Clip accuracy', pct(cur.accuracy), cur.n != null ? cur.n + ' held-out clips' : null), stat('Balanced accuracy', pct(cur.balanced_accuracy), 'mean per-class recall'),
    stat('Window accuracy', pct(win.accuracy), 'balanced ' + pct(win.balanced_accuracy)));
  if (d.n_test_subjects != null) top.append(stat('Subjects', d.n_train_subjects + ' / ' + d.n_test_subjects, 'train / held-out test'));
  body.append(top);

  const sec = el('div', 'ev-sec'); sec.append(el('h3', null, 'Per-class recall' + (bef ? ' (bar = now, tick = before round 2)' : '')));
  const bars = el('div', 'ev-bars'), rec = cur.per_class_recall || {}, brec = (bef && bef.per_class_recall) || {};
  for (const g of labels) {
    const v = rec[g], row = el('div', 'ev-bar'); row.dataset.g = g; row.append(el('span', null, g));
    const t = el('div', 't'), f = el('div', 'f'); f.style.width = typeof v === 'number' ? (v * 100).toFixed(1) + '%' : '0%'; t.append(f);
    if (typeof brec[g] === 'number') { const b = el('div', 'b'); b.style.width = (brec[g] * 100).toFixed(1) + '%'; t.append(b); }
    const em = el('em'); if (typeof brec[g] === 'number' && typeof v === 'number') em.append(el('s', null, pct(brec[g], 0) + ' →'));
    em.append(pct(v, 0));
    if (typeof brec[g] === 'number' && typeof v === 'number') { const dl = Math.round((v - brec[g]) * 100); em.append(el('i', dl > 0 ? 'up' : dl < 0 ? 'dn' : 'muted', (dl > 0 ? '+' : '') + dl)); }
    row.append(t, em); bars.append(row);
  }
  sec.append(bars);
  if (bef) {
    const bm = bef.clip_level && bef.clip_level[EV.model];
    if (bm) sec.append(el('p', 'note', 'Clip accuracy before ' + pct(bm.accuracy) + ' → now ' + pct(cur.accuracy) + ' · balanced ' + pct(bm.balanced_accuracy) + ' → ' + pct(cur.balanced_accuracy)));
  }
  body.append(sec);

  const cm = cur.confusion, sec2 = el('div', 'ev-sec'); sec2.append(el('h3', null, 'Held-out confusion (row = true, column = predicted, % of row)'));
  if (Array.isArray(cm) && cm.length === labels.length) {
    const tb = el('table', 'cm'); const hr = el('tr'); hr.append(el('th')); labels.forEach((g) => hr.append(el('th', null, g))); tb.append(hr);
    cm.forEach((r, i) => {
      const tot = r.reduce((a, b) => a + b, 0) || 1, tr = el('tr'); tr.append(el('th', 'rl', labels[i]));
      r.forEach((c, j) => { const td = el('td', i === j ? 'diag' : '', Math.round((c / tot) * 100) + '%'); td.style.setProperty('--p', (c / tot).toFixed(3)); td.title = 'true ' + labels[i] + ' → predicted ' + labels[j] + ': ' + c + ' of ' + tot; tr.append(td); });
      tb.append(tr);
    });
    sec2.append(tb);
  } else sec2.append(el('p', 'muted', 'No confusion matrix available.'));
  body.append(sec2);
  body.append(el('p', 'ev-note', d.note || 'SIMULATED data, subject-held-out; not real-hardware accuracy'));
}

// ---------- metrics ----------
function renderMetrics(m) {
  m = m || {};
  const act = m.activation, a = act == null ? 0 : Math.max(0, Math.min(1, act));
  $('g-fg').setAttribute('stroke-dasharray', (a * 100).toFixed(1) + ' 100'); $('m-act').textContent = act == null ? '-' : Math.round(a * 100);
  const rms = num(m.rms_uV); $('m-rms').textContent = rms.length ? 'RMS ' + rms.map((x) => x.toFixed(1)).join(' / ') + ' µV' : 'RMS -';
  const snr = num(m.snr_db); $('m-snr').textContent = fx(mean(snr)); $('m-snr-sub').textContent = snr.length > 1 ? 'CH1 ' + fx(snr[0]) + ' · CH2 ' + fx(snr[1]) : 'per channel';
  const mdf = num(m.median_freq_hz); $('m-mdf').textContent = fx(mean(mdf), 0); $('m-mdf-sub').textContent = mdf.length > 1 ? 'CH1 ' + fx(mdf[0], 0) + ' · CH2 ' + fx(mdf[1], 0) : 'per channel';
  const q = m.quality ? String(m.quality).toUpperCase() : null, qe = $('m-q');
  qe.dataset.q = q === 'GOOD' ? 'good' : q === 'CHECK' ? 'check' : q === 'BAD' ? 'bad' : 'na'; qe.lastChild.textContent = q || '-';
  const ft = m.fatigue || {}, fe = $('m-fat'), tr = ft.trend;
  fe.dataset.q = tr === 'stable' ? 'good' : tr === 'falling' ? 'check' : 'na';
  fe.lastChild.textContent = tr === 'stable' ? 'Stable' : tr === 'falling' ? 'Falling ↓' : tr ? 'Collecting' : '-';
  $('m-fat-sub').textContent = ft.slope_hz_per_min != null && tr !== 'insufficient_data' ? fx(ft.slope_hz_per_min, 1) + ' Hz/min' : 'median freq over time';
  drawSpark(Array.isArray(ft.mdf_history) ? ft.mdf_history : []);
}
function drawSpark(hist) {
  const st = canvases.get('cv-spark'); if (!st || !st.w) return; const { ctx, w, h: H, dpr } = st;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, w, H);
  const pts = hist.filter((p) => Array.isArray(p) && isFinite(p[1]));
  if (pts.length < 2) { ctx.strokeStyle = '#33363d'; ctx.lineWidth = 1; ctx.setLineDash([3, 4]); ctx.beginPath(); ctx.moveTo(2, H / 2); ctx.lineTo(w - 2, H / 2); ctx.stroke(); ctx.setLineDash([]); return; }
  const t0 = pts[0][0], t1 = pts[pts.length - 1][0], ys = pts.map((p) => p[1]); let lo = Math.min(...ys), hi = Math.max(...ys);
  if (hi - lo < 4) { const c = (hi + lo) / 2; lo = c - 2; hi = c + 2; }
  const X = (t) => 4 + ((t - t0) / Math.max(1e-6, t1 - t0)) * (w - 10), Y = (v) => H - 5 - ((v - lo) / (hi - lo)) * (H - 10);
  ctx.strokeStyle = COL.accent; ctx.lineWidth = 2; ctx.lineJoin = 'round'; ctx.beginPath(); pts.forEach((p, i) => (i ? ctx.lineTo(X(p[0]), Y(p[1])) : ctx.moveTo(X(p[0]), Y(p[1])))); ctx.stroke();
  const l = pts[pts.length - 1]; ctx.fillStyle = COL.accent; ctx.strokeStyle = '#191a1d'; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(X(l[0]), Y(l[1]), 3.5, 0, 7); ctx.stroke(); ctx.fill();
}

// ---------- 3D hand (hand3d.js from another agent; optional, falls back to a 2D skeleton) ----------
async function initHand() {
  const el = $('hand');
  try {
    const mod = await import('./hand3d.js'); S.hand = mod.createHand(el, {background: '#15161a'});
    new ResizeObserver(() => { if (S.hand && S.hand.resize) S.hand.resize(); }).observe(el);
  } catch (e) {
    console.warn('hand3d.js unavailable, using 2D fallback:', e && e.message);
    S.handFallback = document.createElement('canvas'); S.handFallback.id = 'cv-hand'; el.append(S.handFallback); setupCanvas(S.handFallback);
  }
}
function updateHand(f) {
  const p = f.pose, now = performance.now();
  if (p && Array.isArray(p.joints)) {
    S.lastPose = now; S.joints = p.joints;
    if (S.hand) { try { S.hand.setPose(p.joints, p.rot); } catch (e) { /* hand not ready */ } }
  }
  const label = f.gesture && GESTURES.includes(f.gesture.label) ? f.gesture.label : 'rest';
  S.lastLabel = label;
  if (S.hand && label !== S.handLabel) { S.handLabel = label; try { S.hand.setGesture(label); } catch (e) { /* ignore */ } }
  const live = now - S.lastPose < 1000, ph = $('hand-ph');
  ph.classList.toggle('hide', live);
  if (!live) {
    const mode = f.device && f.device.mode;
    ph.innerHTML = S.running ? 'No pose in this stream' : mode && mode !== 'none' && mode !== 'sim' ? 'Live device: no 3D pose available' : 'Press <b>Simulate</b> to bring the hand to life';
  }
}
function drawFallbackHand() {
  const st = S.handFallback && canvases.get('cv-hand'); if (!st || !st.w) return; const { ctx, w, h, dpr } = st;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, w, h); const J = S.joints; if (!J || J.length < 21) return;
  const sc = Math.min(w, h) / 0.3, cx = w / 2, cy = h * 0.85, P = (j) => [cx + J[j][0] * sc, cy - J[j][1] * sc + J[j][2] * sc * 0.3];
  const col = COL.g[S.lastLabel || 'rest']; ctx.strokeStyle = col; ctx.fillStyle = col; ctx.lineWidth = 4; ctx.lineCap = 'round';
  for (const base of [1, 5, 9, 13, 17]) { ctx.beginPath(); ctx.moveTo(...P(0)); for (let j = base; j < base + 4; j++) ctx.lineTo(...P(j)); ctx.stroke(); }
  for (let j = 0; j < 21; j++) { const [x, y] = P(j); ctx.beginPath(); ctx.arc(x, y, 4, 0, 7); ctx.fill(); }
}

// ---------- render loop ----------
let last = performance.now(), fpsN = 0, fpsT = last;
function loop(now) {
  const dt = Math.min(0.1, (now - last) / 1000); last = now;
  [...Object.values(emg), ...Object.values(imu)].forEach((s) => s.advance(dt, now));
  if (!$('plot-raw').hidden) plotTraces(canvases.get('cv-raw'), emg.raw, COL.ch, 60, $('sc-raw'), 'µV');
  if (!$('plot-filt').hidden) plotTraces(canvases.get('cv-filt'), emg.filt, COL.ch, 10, $('sc-filt'), 'µV');
  plotTraces(canvases.get('cv-acc'), imu.acc, COL.xyz, 1.2, $('sc-acc'), 'g', 1);
  plotTraces(canvases.get('cv-gyr'), imu.gyr, COL.xyz, 50, $('sc-gyr'), '°/s');
  drawFallbackHand();
  fpsN++; if (now - fpsT > 1000) { window.__mirage.fps = Math.round((fpsN * 1000) / (now - fpsT)); fpsN = 0; fpsT = now; }
  requestAnimationFrame(loop);
}
window.addEventListener('error', (e) => window.__mirage.errors.push(String(e.message)));
['cv-raw', 'cv-filt', 'cv-acc', 'cv-gyr', 'cv-spark'].forEach((id) => setupCanvas($(id)));
buildPicker(); buildProbs(); renderView(); renderAI(); renderChips(); renderMetrics(null);
initHand(); connect(); requestAnimationFrame(loop);
