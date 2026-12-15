import { createRequire } from 'module'; import path from 'path'; import os from 'os'; import fs from 'fs';
const require = createRequire(import.meta.url);
const { chromium } = require(path.join(os.homedir(), 'mirage/work/idea-sim/node_modules/playwright-core'));
const out = path.join(path.dirname(new URL(import.meta.url).pathname), 'shots_final'); fs.mkdirSync(out, { recursive: true });
const b = await chromium.launch({ executablePath: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', headless: true, args: ['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--ignore-gpu-blocklist'] });
const p = await b.newPage({ viewport: { width: 1440, height: 900 } });
const errs = []; p.on('console', m => { if (m.type()==='error') errs.push(m.text()); }); p.on('pageerror', e => errs.push(e.message));
await p.goto('http://127.0.0.1:8800'); await p.waitForTimeout(1500);
await p.click('#btn-sim');
const log = [];
for (let i = 0; i < 6; i++) {
  if (i === 4) { await p.click('button:has-text("Insight")'); await p.waitForTimeout(8000); }
  await p.waitForTimeout(5000); await p.screenshot({ path: path.join(out, `s${i}.png`) });
  log.push(await p.evaluate(() => document.body.innerText.replace(/\s+/g,' ').slice(0, 1200))); }
console.log(JSON.stringify({ errs }, null, 1)); console.log(log[2]); console.log(log[5]);
await b.close();
