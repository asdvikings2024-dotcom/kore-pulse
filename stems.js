/* Separazione voce / batteria / basso / melodia nel browser.
   Rete: Spleeter 4 stems, Copyright (c) 2019-present Deezer SA, licenza MIT
   (github.com/deezer/spleeter). Pesi in net0-3.bin, ridotti a 8 bit.
   Gira in un Worker; se lì manca la grafica 3D, la pagina lo carica direttamente. */
const TFJS = 'tf.min.js';
const HOP = 1024, WIN = 4096, KEEP = 448, BLOCK = KEEP * HOP, MARG = 30; // un blocco = circa 10 secondi

/* Qualità alta: KUIELab-MDX-Net (Minseok Kim, Woosung Choi, Jaehwa Chung, Daewon Lee, Soonyoung Jung), modelli "A" per voce,
   batteria e basso, zenodo.org/record/5717356, licenza CC BY 4.0. Modifica: pesi ridotti a 8 bit (hq_*.bin). La melodia è ciò che resta.
   Voce migliore: UVR-MDX-NET-Voc_FT, di Ultimate Vocal Remover e dei suoi autori (Anjok07, aufr33, Kimberley Jensen),
   github.com/Anjok07/ultimatevocalremovergui, licenza MIT. Modifica: pesi ridotti a 8 bit (hq_best.bin). */
const HQ = [['vocals', 6144], ['drums', 4096], ['bass', 16384]], HQT = 192;
function fftN(n) { // FFT complessa diretta per n = 2^a * 3^b * 5^c
  const r = n % 3 === 0 ? 3 : n % 5 === 0 ? 5 : 1;
  if (r > 1) { // r trasformate più corte, poi ricomposte
    const m = n / r, sub = fftN(m), S = Array.from({ length: r }, () => [new Float64Array(m), new Float64Array(m)]), C = new Float64Array(n), D = new Float64Array(n), xr = new Float64Array(r), xi = new Float64Array(r); for (let i = 0; i < n; i++) { C[i] = Math.cos(2 * Math.PI * i / n); D[i] = -Math.sin(2 * Math.PI * i / n); }
    return (re, im) => { for (let q = 0; q < r; q++) { const [a, b] = S[q]; for (let i = 0, k = q; i < m; i++, k += r) { a[i] = re[k]; b[i] = im[k]; } sub(a, b); }
      for (let i = 0; i < m; i++) { for (let q = 0; q < r; q++) { const a = S[q][0][i], b = S[q][1][i], c = C[q * i], d = D[q * i]; xr[q] = a * c - b * d; xi[q] = a * d + b * c; } for (let p = 0; p < r; p++) { let x = xr[0], y = xi[0]; for (let q = 1; q < r; q++) { const w = p * q % r * m, c = C[w], d = D[w]; x += xr[q] * c - xi[q] * d; y += xr[q] * d + xi[q] * c; } re[i + p * m] = x; im[i + p * m] = y; } } };
  }
  const m = n, bits = Math.log2(m), c = new Float64Array(m / 2), d = new Float64Array(m / 2), rev = new Uint32Array(m); for (let i = 0; i < m / 2; i++) { c[i] = Math.cos(2 * Math.PI * i / m); d[i] = Math.sin(2 * Math.PI * i / m); } for (let i = 0; i < m; i++) { let r = 0; for (let b = 0; b < bits; b++) r |= (i >> b & 1) << bits - 1 - b; rev[i] = r; }
  return (re, im) => { for (let i = 0; i < m; i++) { const j = rev[i]; if (j > i) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; } } for (let s = 2; s <= m; s *= 2) { const h = s / 2, st = m / s; for (let j = 0, k = 0; j < h; j++, k += st) { const C = c[k], D = d[k]; for (let a = j; a < m; a += s) { const b = a + h, x = re[b] * C + im[b] * D, y = im[b] * C - re[b] * D; re[b] = re[a] - x; im[b] = im[a] - y; re[a] += x; im[a] += y; } } } };
}
function hqNet(buf, NF, c0 = 32, f0 = 2048) { // NF numeri reali, poi i pesi a 8 bit, nell'ordine della rete
  const F = new Float32Array(buf, 0, NF), Q = new Int8Array(buf, NF * 4); let f = 0, q = 0; const v = n => F.slice(f, f += n);
  const conv = (h, w, i, o) => { const s = v(o), n = h * w * i * o, d = new Float32Array(n); for (let k = 0; k < n; k++) d[k] = Q[q + k] * s[k % o]; q += n; return { k: tf.tensor4d(d, [h, w, i, o]), b: tf.tensor1d(v(o)) }; };
  const up = (o, i) => { const s = v(o), n = 4 * o * i, d = new Float32Array(n); for (let k = 0; k < n; k++) d[k] = Q[q + k] * s[(k / i | 0) % o]; q += n; return { k: tf.tensor4d(d, [2, 2, o, i]), b: tf.tensor1d(v(o)), o }; };
  const mat = (a, b) => { const s = v(b), n = a * b, d = new Float32Array(n); for (let k = 0; k < n; k++) d[k] = Q[q + k] * s[k % b]; q += n; return tf.tensor2d(d, [a, b]); }, bn = c => ({ s: tf.tensor1d(v(c)), o: tf.tensor1d(v(c)) });
  const tdf = (c, fr) => { const h = [conv(3, 3, c, c), conv(3, 3, c, c), conv(3, 3, c, c)], a = mat(fr, fr / 8), n1 = bn(c), b = mat(fr / 8, fr), n2 = bn(c); return { h, a, n1, b, n2 }; };
  const N = { fr: f0, first: conv(1, 1, 4, c0), enc: [], ds: [], us: [], un: [], dec: [] }; let c = c0, fr = f0; for (let i = 0; i < 5; i++) { N.enc.push(tdf(c, fr)); N.ds.push(conv(2, 2, c, c + c0)); c += c0; fr /= 2; } N.mid = tdf(c, fr);
  for (let i = 0; i < 5; i++) { N.us.push(up(c - c0, c)); c -= c0; fr *= 2; N.un.push(bn(c)); N.dec.push(tdf(c, fr)); } N.last = conv(1, 1, c0, 4); if (f !== NF || q !== Q.length) throw Error('pesi'); return N;
}
const PACE = { ms: 10, hold: false, at: {}, pri: [], gpu: 0 };
const breath = async (y, ms = PACE.ms) => { const z = tf.tidy(() => y.slice(y.shape.map(() => 0), y.shape.map(() => 1))); await z.data(); z.dispose(); await new Promise(r => setTimeout(r, ms)); for (let i = 0; PACE.hold && y.shape[3] > 2 && i < 600; i++) await new Promise(r => setTimeout(r, 250)); }; // lascia respirare la scheda grafica, che disegna anche la pagina
const rest = async y => { const t0 = performance.now(), z = tf.tidy(() => y.slice(y.shape.map(() => 0), y.shape.map(() => 1))); await z.data(); z.dispose(); const n = performance.now(), dt = n - Math.max(t0, rest.t || 0); PACE.gpu += dt; await new Promise(r => setTimeout(r, Math.max(4, Math.min(1500, dt * (PACE.ms > 100 ? 2.5 : PACE.ms > 20 ? 1 : .3))))); rest.t = performance.now(); };
async function hqRun(N, x) { // x: [1, tempo, frequenza, 4]. Un livello alla volta, liberando la memoria
  const cv = (y, w, s = 1) => tf.conv2d(y, w.k, s, s === 1 ? 'same' : 'valid').add(w.b), nb = (y, n) => y.mul(n.s).add(n.o);
  const lin = (y, m, n) => { const [, t, fr, c] = y.shape; return nb(y.transpose([0, 1, 3, 2]).reshape([t * c, fr]).matMul(m).reshape([1, t, c, m.shape[1]]).transpose([0, 1, 3, 2]), n).relu(); };
  const st = (y, f) => { const z = tf.tidy(() => f(y)); y.dispose(); return z; }, block = async (y, w) => { for (const h of w.h) { y = st(y, a => cv(a, h).relu()); await rest(y); } return st(y, a => a.add(lin(lin(a, w.a, w.n1), w.b, w.n2))); };
  let y = st(x, a => cv(a, N.first).relu()); const sk = []; for (let i = 0; i < 5; i++) { y = await block(y, N.enc[i]); sk.push(y); await breath(y); y = tf.tidy(() => cv(y, N.ds[i], 2).relu()); } y = await block(y, N.mid);
  for (let i = 0; i < 5; i++) { const k = sk.pop(); y = st(y, a => nb(tf.conv2dTranspose(a, N.us[i].k, [1, a.shape[1] * 2, a.shape[2] * 2, N.us[i].o], 2, 'valid').add(N.us[i].b), N.un[i]).relu().mul(k)); k.dispose(); y = await block(y, N.dec[i]); await breath(y); }
  y = st(y, a => cv(a, N.last)); const d = await y.data(); y.dispose(); return d;
}
const hqFFT = {};
async function hqStem(N, nf, L, R, b, gain = 1) { // un blocco di una traccia: due Int16Array
  const FR = N.fr, fft = hqFFT[nf] ||= fftN(nf), H = nf / 2, n = L.length, B = BLOCK, win = Float32Array.from({ length: nf }, (_, i) => .5 - .5 * Math.cos(2 * Math.PI * i / nf)), k0 = -Math.floor(H / HOP), cnt = KEEP + 2 * Math.floor(H / HOP) + 1, tiles = Math.ceil(cnt / (HQT - 8)), mar = Math.floor((HQT * tiles - cnt) / (2 * tiles)), step = HQT - 2 * mar;
  const ol = new Float32Array(B), or = new Float32Array(B), re = new Float64Array(nf), im = new Float64Array(nf), g = gain / (nf * .375 * nf / HOP);
  for (let t = 0; t < tiles; t++) {
    const X = new Float32Array(HQT * FR * 4), from = k0 + t * step - mar;
    for (let j = 0; j < HQT; j++) {
      const s = b * B + (from + j) * HOP - H; if (s >= n || s + nf <= 0) continue; re.fill(0); im.fill(0); for (let i = Math.max(0, -s), e = Math.min(nf, n - s); i < e; i++) { re[i] = L[s + i] * win[i]; im[i] = R[s + i] * win[i]; } fft(re, im);
      for (let k = 0; k < FR; k++) { const m = (nf - k) % nf, o = (j * FR + k) * 4; X[o] = (re[k] + re[m]) / 2; X[o + 1] = (im[k] - im[m]) / 2; X[o + 2] = (im[k] + im[m]) / 2; X[o + 3] = (re[m] - re[k]) / 2; }
    }
    const Y = await hqRun(N, tf.tensor4d(X, [1, HQT, FR, 4]));
    for (let j = mar; j < mar + step; j++) {
      const q = from + j; if (q >= k0 + cnt) break; re.fill(0); im.fill(0);
      for (let k = 0; k < FR; k++) { const o = (j * FR + k) * 4, a = Y[o], c = k ? Y[o + 1] : 0, d = Y[o + 2], e = k ? Y[o + 3] : 0, m = (nf - k) % nf; re[k] = a - e; im[k] = -(c + d); re[m] = a + e; im[m] = c - d; } // coniugata: la FFT diretta fa da inversa
      fft(re, im); const s = q * HOP - H; for (let i = Math.max(0, -s), e = Math.min(nf, B - s); i < e; i++) { ol[s + i] += re[i] * win[i] * g; or[s + i] -= im[i] * win[i] * g; }
    }
  }
  const z = x => Int16Array.from(x, v => Math.max(-32767, Math.min(32767, v * 16384))); return [z(ol), z(or)];
}

function stemEngine(post) {
  const conv = [[5, 5, 2, 16], [5, 5, 16, 32], [5, 5, 32, 64], [5, 5, 64, 128], [5, 5, 128, 256], [5, 5, 256, 512], [4, 4, 1, 2]];
  const deco = [[5, 5, 256, 512], [5, 5, 128, 512], [5, 5, 64, 256], [5, 5, 32, 128], [5, 5, 16, 64], [5, 5, 1, 32]], norm = [16, 32, 64, 128, 256, 512, 256, 128, 64, 32, 16, 1], NF = 6024;
  let nets = null, loading = null; const jobs = new Map(); let running = false, wall = 0;

  // i pesi restano salvati nel browser, così dopo la prima volta non serve internet
  let db = null; const idb = () => db ||= new Promise((ok, no) => { const r = indexedDB.open('kp-net', 1); r.onupgradeneeded = () => r.result.createObjectStore('n'); r.onsuccess = () => ok(r.result); r.onerror = no; });
  let got = 0, total = 1; const SIZE = 9843328, HQF = 23792, HQS = 7499968, sizeOf = k => typeof k === 'number' ? SIZE : k === 'best' ? 16803344 : HQS;
  async function bin(k) {
    const SIZE = sizeOf(k);
    try { const o = (await idb()).transaction('n').objectStore('n').get('v1-' + k), b = await new Promise((ok, no) => { o.onsuccess = () => ok(o.result); o.onerror = no; }); if (b?.byteLength === SIZE) { got += SIZE; return b; } } catch { }
    const r = await fetch((typeof k === 'number' ? 'net' : 'hq_') + k + '.bin'); if (!r.ok) throw Error('rete ' + r.status); const rd = r.body.getReader(), parts = []; for (;;) { const { done, value } = await rd.read(); if (done) break; parts.push(value); got += value.length; post({ t: 'net', p: Math.min(1, got / total) }); }
    const b = await new Blob(parts).arrayBuffer(); if (b.byteLength === SIZE) try { (await idb()).transaction('n', 'readwrite').objectStore('n').put(b, 'v1-' + k); } catch { } return b;
  }
  async function cache(hq) { const l = hq === 'auto' ? [0, 1, 2, 3, 'best', ...HQ.map(x => x[0])] : hq ? ['best', ...HQ.map(x => x[0])] : [0, 1, 2, 3]; got = 0; total = l.reduce((a, k) => a + sizeOf(k), 0); try { for (const k of l) await bin(k); post({ t: 'cached', ok: true }); } catch { post({ t: 'cached', ok: false }); } }
  let hqn = null, hqBad = false;
  let gpuNo = false, gpuOn = false; const useGPU = async () => { // WebGPU usa la scheda grafica molto meglio; prima di fidarsi confronta un conto con il processore
    if (gpuNo || !self.navigator?.gpu || typeof importScripts !== 'function') return false; if (gpuOn) return true;
    try { if (!await navigator.gpu.requestAdapter()) throw 0; if (!tf.findBackendFactory('webgpu')) importScripts('tf-webgpu.min.js'); const go = async b => { if (!await tf.setBackend(b) || tf.getBackend() !== b) throw 0; const y = tf.tidy(() => { const x = tf.tensor4d(Float32Array.from({ length: 512 }, (_, i) => Math.sin(i * 1.7)), [1, 8, 16, 4]), k = tf.tensor4d(Float32Array.from({ length: 144 }, (_, i) => Math.cos(i * 2.3)), [3, 3, 4, 4]), u = tf.tensor4d(Float32Array.from({ length: 64 }, (_, i) => Math.cos(i * 1.1)), [2, 2, 4, 4]), a = tf.conv2d(x, k, 1, 'same').relu(), z = a.transpose([0, 1, 3, 2]).reshape([32, 16]).matMul(tf.tensor2d(Float32Array.from({ length: 128 }, (_, i) => Math.sin(i)), [16, 8])); return tf.concat([tf.conv2dTranspose(a, u, [1, 16, 32, 4], 2, 'valid').reshape([-1]), z.reshape([-1])]); }); const d = await y.data(); y.dispose(); return d; };
      const a = await go('webgpu'), b = await go('cpu'); if (a.length !== b.length || a.some((v, i) => !(Math.abs(v - b[i]) < 1e-2))) throw 0; if (!await tf.setBackend('webgpu')) throw 0; return gpuOn = true; } catch { gpuNo = true; return false; } };
  const gl = async () => { await tf.ready(); if (await useGPU()) return; if (!(await tf.setBackend('webgl').catch(() => false)) || tf.getBackend() !== 'webgl') throw Error('gpu'); };
  let best = null, bestNo = false, vocMs = 0; // tempo della voce per blocco, senza le pause
  async function hqBlock(d, j, b, stop) {
    const deck = d !== 'prep', want = !bestNo && (deck ? vocMs > 0 && vocMs < 1000 : vocMs < 6000);
    if (want && !best) try { got = 0; total = sizeOf('best'); best = hqNet(await bin('best'), 35684, 48, 3072); } catch { bestNo = true; }
    const [V, D, B] = hqn, t0 = PACE.gpu, big = want && best, v = await hqStem(big ? best : V.N, big ? 7680 : V.nf, j.L, j.R, b, big ? 1.021 : 1.035), w = PACE.gpu - t0; vocMs = big ? w / 3.4 : w; if (stop()) return null;
    const cut = (x, y) => { const o = x.slice(), a = b * BLOCK; for (let i = 0, n = Math.min(BLOCK, x.length - a); i < n; i++) o[a + i] -= y[i] / 16384; return o; }; /* la batteria si trova meglio nella base già senza voce */
    const k = await hqStem(D.N, D.nf, cut(j.L, v[0]), cut(j.R, v[1]), b); if (stop()) return null; const e = await hqStem(B.N, B.nf, j.L, j.R, b, 1.035); return stop() ? null : [...v, ...k, ...e];
  }
  async function loadHQ() { await gl(); got = 0; total = 3 * HQS; const o = []; for (const [k, nf] of HQ) o.push({ nf, N: hqNet(await bin(k), HQF) }); return o; }
  async function load() { got = 0; total = 4 * SIZE;
    await gl();
    const out = []; for (let k = 0; k < 4; k++) out.push(unpack(await bin(k))); return out;
  }
  function unpack(buf) {
    const F = new Float32Array(buf, 0, NF), Q = new Int8Array(buf, NF * 4); let f = 0, q = 0; const v = n => F.slice(f, f += n), t1 = n => tf.tensor1d(v(n));
    const ker = (s, ax) => { const no = s[ax], sc = v(no), n = s[0] * s[1] * s[2] * s[3], d = new Float32Array(n), last = s[3]; for (let i = 0; i < n; i++) d[i] = Q[q + i] * sc[ax === 3 ? i % last : (i / last | 0) % no]; q += n; return tf.tensor4d(d, s); };
    return { c: conv.map(s => ({ k: ker(s, 3), b: t1(s[3]) })), d: deco.map(s => ({ k: ker(s, 2), b: t1(s[2]), o: s[2] })), n: norm.map(n => ({ s: t1(n), o: t1(n) })) };
  }
  const unet = async (w, x) => {
    const bn = (i, y) => y.mul(w.n[i].s).add(w.n[i].o), up = (i, y) => tf.conv2dTranspose(y, w.d[i].k, [1, y.shape[1] * 2, y.shape[2] * 2, w.d[i].o], 2, 'same').add(w.d[i].b).elu(), c = [], go = async f => { const y = tf.tidy(f); await rest(y); return y; };
    let y = x; const next = async f => { const z = await go(f); if (y !== x) y.dispose(); y = z; };
    for (let i = 0; i < 6; i++) { c.push(await go(() => tf.conv2d(y, w.c[i].k, 2, 'same').add(w.c[i].b))); await next(() => bn(i, c[i]).elu()); }
    await next(() => bn(6, up(0, c[5]))); c[5].dispose(); for (let i = 1; i < 6; i++) { await next(() => bn(6 + i, up(i, tf.concat([c[5 - i], y], 3)))); c[5 - i].dispose(); }
    await next(() => tf.conv2d(y, w.c[6].k, 1, 'same', 'NHWC', 2).add(w.c[6].b).sigmoid().mul(x).square()); return y;
  };

  /* FFT complessa da 4096: sinistro nella parte reale, destro in quella immaginaria */
  const co = new Float32Array(WIN / 2), si = new Float32Array(WIN / 2), rev = new Uint16Array(WIN), win = new Float32Array(WIN);
  for (let i = 0; i < WIN / 2; i++) { co[i] = Math.cos(2 * Math.PI * i / WIN); si[i] = Math.sin(2 * Math.PI * i / WIN); }
  for (let i = 0; i < WIN; i++) { let r = 0; for (let b = 0; b < 12; b++) r |= (i >> b & 1) << 11 - b; rev[i] = r; win[i] = .5 - .5 * Math.cos(2 * Math.PI * i / WIN); }
  function fft(re, im) {
    for (let i = 0; i < WIN; i++) { const j = rev[i]; if (j > i) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; } }
    for (let s = 2; s <= WIN; s *= 2) { const h = s / 2, st = WIN / s; for (let i = 0; i < WIN; i += s) for (let j = 0, k = 0; j < h; j++, k += st) { const a = i + j, b = a + h, c = co[k], d = si[k], x = re[b] * c + im[b] * d, y = im[b] * c - re[b] * d; re[b] = re[a] - x; im[b] = im[a] - y; re[a] += x; im[a] += y; } }
  }

  async function block(L, R, b) {
    const T = 512, t0 = b * BLOCK - 3072 - MARG * HOP, RE = new Float32Array(T * WIN), IM = new Float32Array(T * WIN), mag = new Float32Array(T * 1024 * 2), n = L.length;
    for (let f = 0; f < T; f++) {
      const re = RE.subarray(f * WIN, (f + 1) * WIN), im = IM.subarray(f * WIN, (f + 1) * WIN), s = t0 + f * HOP; if (s >= n || s + WIN <= 0) continue;
      for (let i = Math.max(0, -s), e = Math.min(WIN, n - s); i < e; i++) { re[i] = L[s + i] * win[i]; im[i] = R[s + i] * win[i]; } fft(re, im);
      for (let k = 0; k < 1024; k++) { const m = (WIN - k) % WIN, a = re[k], c = im[k], d = re[m], g = im[m], o = (f * 1024 + k) * 2; mag[o] = Math.hypot(a + d, c - g) / 2; mag[o + 1] = Math.hypot(c + g, d - a) / 2; }
    }
    const x = tf.tensor4d(mag, [1, T, 1024, 2]), e = []; for (const w of nets) e.push(await unet(w, x));
    const res = tf.tidy(() => { const sum = tf.addN(e).add(1e-10); return tf.stack(e.slice(0, 3).map(y => y.add(2.5e-11).div(sum).slice([0, MARG, 0, 0], [1, KEEP + 3, 1024, 2]).reshape([KEEP + 3, 1024, 2]))); });
    const M = await res.data(); res.dispose(); x.dispose(); e.forEach(y => y.dispose()); const out = [];
    for (let s = 0; s < 3; s++) {
      const ol = new Float32Array(BLOCK), or = new Float32Array(BLOCK), re = new Float32Array(WIN), im = new Float32Array(WIN), base = s * (KEEP + 3) * 2048;
      for (let f = 0; f < KEEP + 3; f++) {
        const A = (f + MARG) * WIN, o = base + f * 2048; let hl = 0, hr = 0; for (let k = 960; k < 1024; k++) { hl += M[o + 2 * k]; hr += M[o + 2 * k + 1]; } hl /= 64; hr /= 64;
        for (let k = 0; k <= WIN / 2; k++) { // separa L e R, applica le due maschere, ricompone; im coniugata per la FFT inversa
          const m = (WIN - k) % WIN, a = RE[A + k], c = IM[A + k], d = RE[A + m], g = IM[A + m], gl = (k < 1024 ? M[o + 2 * k] : hl) / 2, gr = (k < 1024 ? M[o + 2 * k + 1] : hr) / 2;
          const lr = (a + d) * gl, li = (c - g) * gl, rr = (c + g) * gr, ri = (d - a) * gr; re[k] = lr - ri; im[k] = -(li + rr); re[m] = lr + ri; im[m] = -(rr - li);
        }
        fft(re, im); const st = (f - 3) * HOP, z = 2 / 3 / WIN;
        for (let i = Math.max(0, -st), e = Math.min(WIN, BLOCK - st); i < e; i++) { ol[st + i] += re[i] * win[i] * z; or[st + i] -= im[i] * win[i] * z; }
      }
      const q = x => Int16Array.from(x, v => Math.max(-32767, Math.min(32767, v * 16384))); out.push(q(ol), q(or));
    }
    return out;
  }

  async function loop() {
    if (running) return; running = true;
    try {
      while (jobs.size) { const all = [...jobs], dk = all.filter(([d]) => d !== 'prep'), quick = dk.filter(([, j]) => !j.up), f0 = quick.length ? quick : dk, hot = f0.filter(([d]) => PACE.pri.includes(d)), first = hot.length ? hot : f0; for (const [d, j] of first.length ? first : all) { /* i deck passano sempre davanti ai brani in preparazione */
        if (jobs.get(d) !== j) continue; let hiq = false; const n = Math.ceil(j.L.length / BLOCK); let b = j.from; { const p = PACE.at[d]; if (j.up && p != null) b = Math.min(n - 1, Math.floor((p + Math.max(3e5, Math.min(wall, 3e4) * 44.1)) / BLOCK)); } for (let k = 0; k < n && j.set.has(b); k++) b = (b + 1) % n; let s = null; // prima i blocchi che stanno per suonare
        if ((j.hq === true || j.up) && !hqBad) try { hqn ||= await loadHQ(); const t0 = performance.now(); s = await hqBlock(d, j, b, () => jobs.get(d) !== j || j.up && [...jobs].some(([k, x]) => k !== 'prep' && !x.up) || d === 'prep' && [...jobs.keys()].some(k => k !== 'prep')); if (s) wall = performance.now() - t0; if (j.up && s && !PACE.hold && performance.now() - t0 > (PACE.ms < 20 ? 9e4 : 4e5)) hqBad = true; hiq = !!s; } catch (e) { if (String(e?.message) === 'gpu' || gpuOn) throw e; hqBad = true; s = null; hqn = null; try { tf.disposeVariables(); } catch { } if (!j.up) post({ t: 'lowq' }); }
        if (jobs.get(d) !== j) continue; if (j.up) { if (hqBad) { jobs.delete(d); post({ t: 'lowq' }); continue; } if (!s) break; } else if (!s && d === 'prep' && [...jobs.keys()].some(k => k !== 'prep')) break; else if (!s) { nets ||= await (loading ||= load()); s = await block(j.L, j.R, b); } if (jobs.get(d) !== j) continue;
        j.set.add(b); const p = j.set.size / n; post({ t: 'block', d, id: j.id, b, s, p, up: !!j.up, q: hiq }, s.map(x => x.buffer)); if (p >= 1) { if (j.hq === 'auto' && !j.up && !hqBad) { j.up = true; j.set = new Set(); } else jobs.delete(d); } await new Promise(r => setTimeout(r, 60));
      } }
    } catch (e) { if (gpuOn && !gpuNo) { gpuNo = true; gpuOn = false; nets = hqn = best = loading = null; vocMs = 0; running = false; return loop(); } loading = null; jobs.clear(); post({ t: 'fail', why: String(e && e.message || e) }); }
    running = false;
  }
  return m => { if (m.t === 'pace') Object.assign(PACE, { ms: m.ms, hold: m.hold, at: m.at, pri: m.pri || [] }); else if (m.t === 'cache') cache(m.hq); else if (m.t === 'sep') { jobs.set(m.d, { id: m.id, hq: m.hq, L: m.L, R: m.R, from: Math.min(Math.floor(m.at / BLOCK), Math.ceil(m.L.length / BLOCK) - 1), set: new Set(m.done || []), up: !!m.up }); loop(); } else if (m.t === 'stop') jobs.delete(m.d); };
}
if (typeof WorkerGlobalScope !== 'undefined' && self instanceof WorkerGlobalScope) {
  let ok = true; try { importScripts(TFJS); } catch { ok = false; }
  const h = ok && stemEngine((m, t) => postMessage(m, t || [])); onmessage = e => h ? h(e.data) : postMessage({ t: 'fail', why: 'tf' });
}
