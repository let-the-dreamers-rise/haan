// Haan live decoder: raw EEG -> causal filter -> per-flash window -> ONNX decoder -> evidence -> yes/no.
// Everything runs in this tab. All assets are fetched once at load; after that the page makes no requests.

const $ = (s) => document.querySelector(s);
const ASSETS = 'assets/';
const MAX_ROUNDS = 10;
const MIN_ROUNDS = 2;

const RESULTS = {
  mi: [
    { label: 'No calibration', value: 81.2, sd: 3.5, color: 'var(--yes)' },
    { label: 'Calibrated', value: 78.9, sd: 5.5, color: 'var(--no)' },
  ],
  p300: [
    { label: 'No calibration', value: 0.805, sd: 0.033, color: 'var(--yes)' },
    { label: 'Calibrated', value: 0.870, sd: 0.041, color: 'var(--no)' },
  ],
};

const YESNO = {
  sec: [8.5, 9.0, 9.5, 10.0, 10.5, 11.0, 11.5, 12.0, 12.5, 13.0],
  zero: [78.1, 88.6, 91.6, 94.0, 94.5, 96.2, 96.7, 97.4, 98.0, 98.2],
  cal: [83.2, 92.7, 95.1, 96.7, 97.3, 98.5, 98.8, 99.2, 99.2, 99.3],
};

const state = {
  manifest: null,
  patients: new Map(), // n -> {meta, filt, session, targets, nontargets, soa}
  current: 1,
  intent: 'yes',
  speed: 1,
  running: false,
  runs: 0,
  correct: 0,
  netCount: 0,
};

/* ---------- signal processing ---------- */

function sosfiltCausal(x, sos) {
  // Direct form II transposed, one biquad per SOS row, zero initial state (as on a chip).
  const n = x.length;
  let y = Float64Array.from(x);
  for (const [b0, b1, b2, a0, a1, a2] of sos) {
    const nb0 = b0 / a0, nb1 = b1 / a0, nb2 = b2 / a0, na1 = a1 / a0, na2 = a2 / a0;
    let z1 = 0, z2 = 0;
    for (let i = 0; i < n; i++) {
      const xi = y[i];
      const yi = nb0 * xi + z1;
      z1 = nb1 * xi - na1 * yi + z2;
      z2 = nb2 * xi - na2 * yi;
      y[i] = yi;
    }
  }
  return y;
}

function epochAt(p, s) {
  const { meta, filt } = p;
  const C = meta.channels.length;
  const T = Math.ceil(meta.epoch_len / meta.decim);
  const out = new Float32Array(C * T);
  for (let c = 0; c < C; c++) {
    const ch = filt[c];
    for (let k = 0; k < T; k++) out[c * T + k] = ch[s + k * meta.decim] * meta.scale;
  }
  return { data: out, C, T };
}

async function scoreEpoch(p, ep) {
  const shape = p.meta.input_shape || (state.manifest && state.manifest.input_shape) || [1, ep.C, ep.T];
  const t0 = performance.now();
  const feeds = { [p.session.inputNames[0]]: new ort.Tensor('float32', ep.data, shape) };
  const out = await p.session.run(feeds);
  const ms = performance.now() - t0;
  const v = out[p.session.outputNames[0]].data;
  const logit = v.length >= 2 ? v[1] - v[0] : v[0];
  return { logit, ms };
}

/* ---------- loading ---------- */

async function fetchBuf(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  return r.arrayBuffer();
}

async function loadPatient(n) {
  const [metaBuf, rawBuf, modelBuf] = await Promise.all([
    fetchBuf(`${ASSETS}raw_S${n}.json`),
    fetchBuf(`${ASSETS}raw_S${n}.bin`),
    fetchBuf(`${ASSETS}p300_S${n}.onnx`),
  ]);
  const meta = JSON.parse(new TextDecoder().decode(metaBuf));
  const C = meta.channels.length;
  const Ns = meta.n_samples;
  const raw = new Float32Array(rawBuf);
  if (raw.length !== C * Ns) throw new Error(`patient ${n}: expected ${C * Ns} samples, got ${raw.length}`);
  const filt = [];
  for (let c = 0; c < C; c++) filt.push(sosfiltCausal(raw.subarray(c * Ns, (c + 1) * Ns), meta.sos));
  const usable = meta.events.filter((e) => e.s + meta.epoch_len <= Ns);
  const onsets = usable.map((e) => e.s).sort((a, b) => a - b);
  const gaps = onsets.slice(1).map((s, i) => s - onsets[i]).filter((g) => g > 0).sort((a, b) => a - b);
  const soa = (gaps[Math.floor(gaps.length / 2)] || meta.fs / 4) / meta.fs;
  const session = await ort.InferenceSession.create(modelBuf, { executionProviders: ['wasm'] });
  return {
    meta, filt, session, soa,
    targets: usable.filter((e) => e.target === 1),
    nontargets: usable.filter((e) => e.target === 0),
    bytes: metaBuf.byteLength + rawBuf.byteLength + modelBuf.byteLength,
    modelBytes: modelBuf.byteLength,
  };
}

async function init() {
  ort.env.wasm.wasmPaths = new URL('vendor/', location.href).href;
  ort.env.wasm.numThreads = 1;
  const runBtn = $('#run');
  try {
    state.manifest = JSON.parse(new TextDecoder().decode(await fetchBuf(`${ASSETS}manifest.json`)));
    const ns = (state.manifest.patients || []).map((p) => p.subject);
    buildPatientChips(ns);
    let total = 0;
    for (const n of ns) {
      runBtn.textContent = `Loading patient ${n} of ${ns.length}…`;
      const p = await loadPatient(n);
      state.patients.set(n, p);
      total += p.bytes;
    }
    const p1 = state.patients.get(state.current);
    $('#loadNote').textContent = `All data loaded once (${(total / 1e6).toFixed(1)} MB). Decoder: ${(p1.modelBytes / 1024).toFixed(0)} KB per patient.`;
    startNetworkWatch();
    runBtn.disabled = false;
    runBtn.textContent = 'Run';
  } catch (err) {
    console.error(err);
    runBtn.textContent = 'Could not load the decoder';
    $('#loadNote').textContent = String(err.message || err);
  }
}

function startNetworkWatch() {
  const t0 = performance.now();
  const po = new PerformanceObserver((list) => {
    for (const e of list.getEntries()) if (e.startTime > t0) state.netCount++;
    $('#tNet').textContent = state.netCount;
    $('#tNet').style.color = state.netCount ? 'var(--bad)' : '';
  });
  po.observe({ type: 'resource', buffered: false });
}

/* ---------- UI: controls ---------- */

function buildPatientChips(ns) {
  const box = $('#patients');
  box.innerHTML = '';
  for (const n of ns) {
    const b = document.createElement('button');
    b.className = 'chip' + (n === state.current ? ' on' : '');
    b.textContent = `P${n}`;
    b.setAttribute('role', 'radio');
    b.setAttribute('aria-checked', String(n === state.current));
    b.title = `Patient ${n}: the decoder was trained without this person`;
    b.onclick = () => {
      if (state.running) return;
      state.current = n;
      for (const c of box.children) { c.classList.toggle('on', c === b); c.setAttribute('aria-checked', String(c === b)); }
      resetStage();
    };
    box.appendChild(b);
  }
}

function bindSeg(selector, key, parse) {
  const btns = document.querySelectorAll(selector);
  btns.forEach((b) => (b.onclick = () => {
    if (state.running) return;
    btns.forEach((x) => { x.classList.toggle('on', x === b); x.setAttribute('aria-checked', String(x === b)); });
    state[key] = parse(b);
  }));
}
bindSeg('[data-intent]', 'intent', (b) => b.dataset.intent);
bindSeg('[data-speed]', 'speed', (b) => Number(b.dataset.speed));
$('#question').onchange = (e) => { $('#qText').textContent = e.target.value; };

/* ---------- UI: stage ---------- */

const eegCanvas = $('#eeg');
const eegCtx = eegCanvas.getContext('2d');
let strip = []; // recent windows {data, C, T, tile}

function fitCanvas(cv) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const r = cv.getBoundingClientRect();
  cv.width = Math.max(1, Math.round(r.width * dpr));
  cv.height = Math.max(1, Math.round(r.height * dpr));
}

function drawStrip() {
  fitCanvas(eegCanvas);
  const W = eegCanvas.width, H = eegCanvas.height, ctx = eegCtx;
  ctx.clearRect(0, 0, W, H);
  const slots = 12, sw = W / slots;
  const items = strip.slice(-slots);
  const amps = items.flatMap((w) => Array.from(w.data, Math.abs)).sort((a, b) => a - b);
  const gain = Math.max(1e-6, amps[Math.floor(amps.length * 0.98)] || 1);
  items.forEach((w, i) => {
    const x0 = W - (items.length - i) * sw;
    const col = w.tile === 'yes' ? '255,181,71' : '122,167,255';
    ctx.fillStyle = `rgba(${col},0.05)`;
    ctx.fillRect(x0 + 2, 0, sw - 4, H);
    ctx.fillStyle = `rgba(${col},0.9)`;
    ctx.fillRect(x0 + 2, 0, sw - 4, 2);
    const rowH = (H - 26) / w.C;
    for (let c = 0; c < w.C; c++) {
      ctx.beginPath();
      for (let k = 0; k < w.T; k++) {
        const x = x0 + 4 + (k / (w.T - 1)) * (sw - 8);
        const y = 8 + rowH * (c + 0.5) - (w.data[c * w.T + k] / gain) * rowH * 0.42;
        k ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
      }
      ctx.strokeStyle = `rgba(${col},${i === items.length - 1 ? 0.95 : 0.45})`;
      ctx.lineWidth = Math.max(1, W / 900);
      ctx.stroke();
    }
  });
  ctx.fillStyle = 'rgba(169,178,189,.55)';
  ctx.font = `${Math.round(H / 16)}px ui-monospace, monospace`;
  ctx.fillText('each window the decoder reads · 0.8 s after a flash · 8 channels, filtered on device', 12, H - 10);
}

const erp = { yes: null, no: null, nYes: 0, nNo: 0 };
function addErp(tile, ep) {
  const key = tile === 'yes' ? 'yes' : 'no';
  const cnt = key === 'yes' ? 'nYes' : 'nNo';
  const mean = new Float32Array(ep.T);
  for (let k = 0; k < ep.T; k++) { let s = 0; for (let c = 0; c < ep.C; c++) s += ep.data[c * ep.T + k]; mean[k] = s / ep.C; }
  if (!erp[key]) erp[key] = new Float32Array(ep.T);
  erp[cnt]++;
  for (let k = 0; k < ep.T; k++) erp[key][k] += (mean[k] - erp[key][k]) / erp[cnt];
  drawErp();
}
function drawErp() {
  const lim = Math.max(1e-3, ...['yes', 'no'].flatMap((k) => (erp[k] ? Array.from(erp[k], Math.abs) : [0])));
  for (const [key, id, col] of [['yes', '#erpYes', '255,181,71'], ['no', '#erpNo', '122,167,255']]) {
    const cv = $(id); fitCanvas(cv);
    const ctx = cv.getContext('2d'), W = cv.width, H = cv.height;
    ctx.clearRect(0, 0, W, H);
    const a = erp[key]; if (!a) continue;
    ctx.beginPath();
    for (let k = 0; k < a.length; k++) {
      const x = (k / (a.length - 1)) * W, y = H * 0.55 - (a[k] / lim) * H * 0.42;
      k ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
    }
    ctx.strokeStyle = `rgba(${col},.9)`; ctx.lineWidth = Math.max(1.5, W / 220); ctx.stroke();
    ctx.lineTo(W, H); ctx.lineTo(0, H); ctx.closePath();
    const g = ctx.createLinearGradient(0, 0, 0, H); g.addColorStop(0, `rgba(${col},.22)`); g.addColorStop(1, `rgba(${col},0)`);
    ctx.fillStyle = g; ctx.fill();
  }
}

function setNeedle(D, theta) {
  const r = Math.max(-1.15, Math.min(1.15, D / theta));
  $('#needle').style.left = `${50 + 40 * r}%`;
}

function resetStage() {
  strip = []; erp.yes = erp.no = null; erp.nYes = erp.nNo = 0;
  drawStrip(); drawErp(); setNeedle(0, 1);
  for (const t of ['#tileYes', '#tileNo']) $(t).classList.remove('win', 'dim', 'flash');
  $('#verdict').innerHTML = '';
  $('#tFlash').textContent = '0'; $('#tSec').textContent = '0.0 s'; $('#tMs').textContent = '–';
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
function shuffled(a) { const b = a.slice(); for (let i = b.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [b[i], b[j]] = [b[j], b[i]]; } return b; }

async function flashTile(tile, p, ev, timing) {
  const el = tile === 'yes' ? $('#tileYes') : $('#tileNo');
  el.classList.add('flash');
  const ep = epochAt(p, ev.s);
  const res = await scoreEpoch(p, ep);
  await sleep(timing.on);
  el.classList.remove('flash');
  strip.push({ ...ep, tile }); drawStrip(); addErp(tile, ep);
  await sleep(timing.off);
  return res;
}

async function run() {
  if (state.running) return;
  const p = state.patients.get(state.current);
  if (!p) return;
  state.running = true;
  resetStage();
  const btn = $('#run'); btn.disabled = true; btn.textContent = 'Decoding…';
  const intent = state.intent === 'random' ? (Math.random() < 0.5 ? 'yes' : 'no') : state.intent;
  const theta = p.meta.evidence_threshold || 4;
  const tPool = shuffled(p.targets), nPool = shuffled(p.nontargets);
  const flashMs = (p.soa * 1000) / state.speed;
  const timing = { on: flashMs * 0.5, off: flashMs * 0.5 };
  let D = 0, flashes = 0, msSum = 0;
  for (let r = 1; r <= MAX_ROUNDS; r++) {
    const evYes = intent === 'yes' ? tPool.pop() : nPool.pop();
    const evNo = intent === 'no' ? tPool.pop() : nPool.pop();
    if (!evYes || !evNo) break;
    const order = Math.random() < 0.5 ? ['yes', 'no'] : ['no', 'yes'];
    const scores = {};
    for (const tile of order) {
      const res = await flashTile(tile, p, tile === 'yes' ? evYes : evNo, timing);
      scores[tile] = res.logit; msSum += res.ms; flashes++;
      $('#tFlash').textContent = flashes;
      $('#tSec').textContent = `${(flashes * p.soa).toFixed(1)} s`;
      $('#tMs').textContent = `${(msSum / flashes).toFixed(2)} ms`;
    }
    D += scores.yes - scores.no;
    setNeedle(D, theta);
    if (r >= MIN_ROUNDS && Math.abs(D) >= theta) break;
  }
  const decided = D >= 0 ? 'yes' : 'no';
  const ok = decided === intent;
  state.runs++; if (ok) state.correct++;
  $('#tAcc').textContent = `${state.correct}/${state.runs}`;
  $(decided === 'yes' ? '#tileYes' : '#tileNo').classList.add('win');
  $(decided === 'yes' ? '#tileNo' : '#tileYes').classList.add('dim');
  const word = decided === 'yes' ? 'Yes' : 'No';
  $('#verdict').innerHTML = `<strong>${word}.</strong> Decoded in ${(flashes * p.soa).toFixed(1)} s of flashes · ` +
    (ok ? `<span class="ok">matches what the patient meant</span>` : `<span class="bad">wrong: the patient meant ${intent}</span>`) +
    (state.intent === 'random' ? ` (hidden pick: ${intent})` : '');
  btn.disabled = false; btn.textContent = 'Run again';
  state.running = false;
}
$('#run').onclick = run;

/* ---------- results charts ---------- */

function bars(el, rows, fmt, max, chance) {
  el.innerHTML = rows.map((r) => `<div class="row"><span>${r.label}</span><div class="bar"><i data-w="${(r.value / max) * 100}" style="background:${r.color}"></i></div><span class="val">${fmt(r.value)}</span></div>`).join('') +
    `<p class="chance">± sd ${rows.map((r) => fmt(r.sd)).join(' / ')} · chance ${fmt(chance)}</p>`;
}
function dots(el, aucs) {
  const x = (v) => ((v - 0.45) / 0.55) * 100;
  el.innerHTML = `<div class="axis"></div><div class="ch" style="left:${x(0.5)}%"></div><span class="chl" style="left:${x(0.5)}%">chance</span>` +
    [0.5, 0.6, 0.7, 0.8, 0.9, 1.0].map((v) => `<span class="tick" style="left:${x(v)}%">${v.toFixed(1)}</span>`).join('') +
    aucs.map((a, i) => [a, i]).sort((p, q) => p[0] - q[0]).map(([a, i], r) => `<span class="pt" data-l="${x(a)}" style="left:${x(0.5)}%;bottom:${30 + r * 15}px"><b>P${i + 1} ${a.toFixed(2)}</b></span>`).join('');
}
function lines(el) {
  const W = 1000, H = 300, L = 54, R = 150, T = 16, B = 40;
  const x = (s) => L + ((s - 8.5) / 4.5) * (W - L - R);
  const y = (a) => T + (1 - (a - 75) / 25) * (H - T - B);
  const path = (arr) => arr.map((a, i) => `${i ? 'L' : 'M'}${x(YESNO.sec[i]).toFixed(1)},${y(a).toFixed(1)}`).join('');
  const gy = [75, 80, 85, 90, 95, 100].map((a) => `<line x1="${L}" x2="${W - R}" y1="${y(a)}" y2="${y(a)}"/><text x="${L - 10}" y="${y(a) + 4}" text-anchor="end">${a}%</text>`).join('');
  const gx = [9, 10, 11, 12, 13].map((s) => `<text x="${x(s)}" y="${H - 14}" text-anchor="middle">${s} s</text>`).join('');
  const last = YESNO.sec.length - 1;
  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Yes/no accuracy for 8 people with ALS rises from 78% at 8.5 s to 98% at 13 s with no calibration, close to calibrated">
    <g class="grid">${gy}</g>${gx}
    <path class="s" d="${path(YESNO.cal)}" stroke="var(--no)"/>
    <path class="s" d="${path(YESNO.zero)}" stroke="var(--yes)"/>
    <text class="lg" x="${x(YESNO.sec[last]) + 12}" y="${y(YESNO.cal[last]) - 4}" fill="var(--no)" style="fill:var(--no)">Calibrated ${YESNO.cal[last]}%</text>
    <text class="lg" x="${x(YESNO.sec[last]) + 12}" y="${y(YESNO.zero[last]) + 14}" style="fill:var(--yes)">No calibration ${YESNO.zero[last]}%</text>
    <circle cx="${x(10)}" cy="${y(94)}" r="5" fill="var(--yes)"/><text x="${x(10) + 10}" y="${y(94) + 18}" style="fill:var(--ink2)">94% at 10 s</text>
  </svg>`;
}

function renderResults() {
  lines($('#chartYN'));
  bars($('#chartMI'), RESULTS.mi, (v) => `${v.toFixed(1)}%`, 100, 50);
  bars($('#chartP300'), RESULTS.p300, (v) => v.toFixed(2), 1, 0.5);
  const aucs = [0.773, 0.762, 0.849, 0.832, 0.807, 0.770, 0.815, 0.830];
  dots($('#chartPatients'), aucs);
}

/* ---------- motion ---------- */

function countUp(el) {
  const target = Number(el.dataset.count), dec = Number(el.dataset.dec || 0), suf = el.dataset.suffix || '';
  const t0 = performance.now(), dur = 1400;
  const step = (t) => {
    const k = Math.min(1, (t - t0) / dur), e = 1 - Math.pow(1 - k, 3);
    el.textContent = (target * e).toFixed(dec) + suf;
    if (k < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}
const io = new IntersectionObserver((entries) => {
  for (const en of entries) {
    if (!en.isIntersecting) continue;
    en.target.classList.add('in');
    en.target.querySelectorAll('[data-count]').forEach(countUp);
    en.target.querySelectorAll('.bar i').forEach((i) => (i.style.width = i.dataset.w + '%'));
    en.target.querySelectorAll('.pt').forEach((p, k) => setTimeout(() => { p.style.left = p.dataset.l + '%'; p.style.opacity = 1; }, 120 * k));
    io.unobserve(en.target);
  }
}, { threshold: 0.2 });

renderResults();
document.querySelectorAll('.reveal').forEach((el) => io.observe(el));
window.addEventListener('resize', () => { drawStrip(); drawErp(); });
resetStage();
init();
