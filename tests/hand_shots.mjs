// [AGENT B] Chrome-headless test of web/hand_test.html: loads real cached poses, snaps to frames of each gesture, screenshots.
// usage: node tests/hand_shots.mjs <port>   (static server rooted at event_demo/)
import { createRequire } from 'module';
const require = createRequire('/Users/aaditya/mirage/work/idea-sim/package.json');
const { chromium } = require('playwright-core');
const port = process.argv[2] || '8841';
const out = new URL('./shots_hand/', import.meta.url).pathname;
const browser = await chromium.launch({ executablePath: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', args: ['--use-angle=metal', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
const page = await browser.newPage({ viewport: { width: 1100, height: 640 } });
const errs = [];
page.on('console', m => { if (['error', 'warning'].includes(m.type())) errs.push(m.type() + ': ' + m.text()); });
page.on('pageerror', e => errs.push('pageerror: ' + e.message));
await page.goto(`http://127.0.0.1:${port}/web/hand_test.html?freeze=1`);
await page.evaluate(() => window.__ready);
const n = await page.evaluate(() => window.__frames.length);
// first frame index of each label (first frame well inside it) + last rest
const idx = await page.evaluate(() => {
  const F = window.__frames, pick = {};
  F.forEach((f, i) => { (pick[f.label] ||= []).push(i); });
  const ti = i => { const j = F[i].joints; return Math.hypot(j[4][0]-j[8][0], j[4][1]-j[8][1], j[4][2]-j[8][2]); };
  const fw = i => { const j = F[i].joints, w = j[0]; return [8, 12, 16, 20].reduce((s, k) => s + Math.hypot(j[k][0]-w[0], j[k][1]-w[1], j[k][2]-w[2]), 0); };
  const best = (a, f) => a.reduce((b, i) => (f(i) < f(b) ? i : b), a[0]);
  const mid = a => a[Math.floor(a.length / 2)];
  const sel = { rest: a => mid(a), pinch: a => best(a, ti), hold: a => best(a, ti), fist: a => best(a, fw), drag: a => mid(a) };
  return Object.fromEntries(Object.entries(pick).map(([k, a]) => [k, [sel[k](a), a.length]]));
});
console.log('frames', n, 'label -> [frame, count]', JSON.stringify(idx));
for (const [lab, [i]] of Object.entries(idx)) {
  await page.evaluate(k => window.__show(k), i);
  await page.waitForTimeout(150);
  await page.screenshot({ path: `${out}hand_${lab}.png` });
}
// moves between rest -> pinch -> fist: stats on finger tip positions as seen by the page (setPose targets)
const dist = await page.evaluate(idx => {
  const F = window.__frames, d = i => { const j = F[i].joints; const a = j[4], b = j[8]; return Math.hypot(a[0]-b[0], a[1]-b[1], a[2]-b[2]) * 100; };
  const f = i => { const j = F[i].joints; const w = j[0]; return [8, 12, 16, 20].map(k => Math.hypot(j[k][0]-w[0], j[k][1]-w[1], j[k][2]-w[2]) * 100).reduce((a, b) => a + b) / 4; };
  return Object.fromEntries(Object.entries(idx).map(([k, [i]]) => [k, { thumb_index_cm: +d(i).toFixed(2), mean_fingertip_to_wrist_cm: +f(i).toFixed(2) }]));
}, idx);
console.log('pose metrics from data:', JSON.stringify(dist));
// animation: real-time playback, take 3 screenshots 0.5 s apart without freeze
const p2 = await browser.newPage({ viewport: { width: 1100, height: 640 } });
p2.on('pageerror', e => errs.push('pageerror2: ' + e.message));
await p2.goto(`http://127.0.0.1:${port}/web/hand_test.html`);
await p2.evaluate(() => window.__ready);
for (let k = 0; k < 3; k++) { await p2.waitForTimeout(1500); await p2.screenshot({ path: `${out}play_${k}.png` }); }
console.log('console errors/warnings:', errs.length ? errs.slice(0, 8) : 'none');
await browser.close();
