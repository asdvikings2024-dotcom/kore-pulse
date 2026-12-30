/* Motore audio. Lo stesso file gira in tre posti:
   - AudioWorklet: riproduce un deck (velocità, scratch, loop, blocco tonalità)
   - Worker: analizza i brani (BPM, griglia, tonalità, onda) e sintetizza demo e campioni
   - pagina: riserva, se i primi due non partono */

const SLICE = [0, 0, 2, 2, 4, 3, 2, 7], GRID = [1, 0, 1, 1, 0, 1, 1, 0];
const BLK = 448 * 1024; // campioni per blocco di stem, come in stems.js
const TAP = 32, PHS = 4096, SINC = (() => { // lettura a banda intera: 32 punti per campione, finestra di Kaiser
  const t = new Float32Array((PHS + 1) * TAP), I0 = x => { let s = 1, k = 1; for (let n = 1; n < 30; n++) { k *= (x / 2 / n) ** 2; s += k; } return s; }, B = 8.5, d = I0(B); for (let p = 0; p <= PHS; p++) { const f = p / PHS; let sum = 0; for (let j = 0; j < TAP; j++) { const x = j - TAP / 2 + 1 - f, w = Math.abs(x) >= TAP / 2 ? 0 : I0(B * Math.sqrt(1 - (x / (TAP / 2)) ** 2)) / d, y = (Math.abs(x) < 1e-9 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x)) * w; t[p * TAP + j] = y; sum += y; } for (let j = 0; j < TAP; j++) t[p * TAP + j] /= sum; } return t;
})();
class DeckCore {
  constructor(sr, post) {
    this.sr = sr; this.post = post;
    this.L = this.R = null; this.len = 0;
    this.pos = 0; this.v = 0; this.rate = 1; this.bend = 0;
    this.playing = false; this.scr = false; this.tgt = 0; this.key = false;
    this.lp = { on: false, a: 0, b: 0 };
    this.gate = { amt: 0, beat: 22050, b1: 22050, off: 0 }; this.gg = 1;
    this.rb = 0; this.ra = 0; this.rv = 0; this.fade = 0; this.wasKey = false;
    // stem: voce, melodia, basso, cassa, piatti. S = tracce separate dalla rete (Int16), ok = blocchi pronti
    this.g = { v: 1, m: 1, b: 1, k: 1, h: 1 }; this.gs = { v: 1, m: 1, b: 1, k: 1, h: 1 }; this.tap = false; this.ig = false; this.igg = 1; this.mute = false; this.mg = 1;
    this.S = null; this.ok = null; this.sm = 0; this.f1 = this.f2 = this.f3 = 0; this.kl = [0, 0, 0, 0];
    this.k1 = 1 - Math.exp(-2 * Math.PI * 190 / sr); this.k2 = 1 - Math.exp(-2 * Math.PI * 8000 / sr); this.k3 = 1 - Math.exp(-2 * Math.PI * 160 / sr);
    this.jb = []; this.pt = []; // lavori a piccoli passi e battute incollate da altri brani
    this.semi = 1; this.pr = 1; this.sli = this.bgr = 0; this.so = 0; this.slip = false; this.sl = 0; this.dir = 1; this.stopK = .0012; this.o1 = new Float64Array(8); this.o2 = new Float64Array(8);
  }
  msg(m) {
    switch (m.t) {
      case 'load': this.tail = m.x && this.L && Math.abs(this.v) > .05 ? { L: this.L, R: this.R, p: this.rb + this.so, v: this.wasKey ? this.pr : this.v, n: m.x, k: 0, a: this.gg * this.mg } : null; /* il brano di prima sfuma mentre entra il nuovo */ this.L = m.L; this.R = m.R; this.len = m.L.length; this.pos = this.rb = m.pos || 0; this.v = 0; this.fade = 0;
        this.playing = false; this.scr = false; this.lp.on = false; this.S = this.ok = null; this.jb = []; this.pt = []; this.slip = false; this.dir = 1; this.mute = false; break;
      case 'play': if (m.on && !this.playing && !this.scr) this.v = this.rate; this.playing = m.on; this.stopK = m.k || .0012; if (m.v != null) this.v = m.v; break;
      case 'rate': this.rate = m.v; break;
      case 'bend': this.bend = m.v; break;
      case 'key': this.key = m.on; break;
      case 'seek': this.jump(m.pos); break;
      case 'nudge': this.jump(this.pos + m.d); break;
      case 'scratch': this.scr = m.on; if (m.on) this.tgt = this.pos; break;
      case 'move': this.tgt = Math.max(0, Math.min(this.len - 1, this.tgt + m.d)); break;
      case 'stem': this.g = m.g; this.tap = m.tap; this.ig = m.ig; break;
      case 'block': if (this.L) { if (this.jb.length || this.pt.length) this.jb.push({ k: 'bl', m }); else this.block(m); } break;
      case 'patch': if (this.L) this.jb.push({ k: 'ap', P: { ...m, n: Math.min(m.L.length, this.len - m.at) } }); break;
      case 'unpatch': this.jb.push({ k: 'un', id: m.id }); break;
      case 'grab': this.jb.push({ k: 'gr', m }); break;
      case 'slip': if (m.on && !this.slip) { this.slip = true; this.sl = this.pos; } else if (!m.on && this.slip) { this.slip = false; this.jump(this.sl); } break;
      case 'semi': this.semi = 2 ** (m.v / 12); break;
      case 'fx': this.sli = m.sli; this.bgr = m.bgr; break;
      case 'dir': this.dir = m.v; break;
      case 'mute': this.mute = m.on; break;
      case 'gate': this.gate = m.g; break;
      case 'loop': this.lp = { on: m.on, a: m.a, b: m.b };
        if (m.on && m.fold && this.pos >= m.b) this.jump(m.a + (this.pos - m.a) % (m.b - m.a)); break;
    }
  }
  block(m) {
    if (!this.S) { this.S = [0, 1, 2, 3, 4, 5].map(() => new Int16Array(this.len)); this.ok = new Uint8Array(Math.ceil(this.len / BLK)); }
    m.s.forEach((x, i) => { const o = m.b * BLK; this.S[i].set(o + BLK > this.len ? x.subarray(0, this.len - o) : x, o); }); if (this.ok[m.b] && (this.rb / BLK | 0) === m.b) this.sm = 0; /* cambio di qualità senza scatti */ this.ok[m.b] = 1;
  }
  work(n) { // incolla, toglie e legge un po' alla volta, così l'audio non salta. I lavori restano in ordine
    while (n > 0 && this.jb.length) {
      const j = this.jb[0];
      if (j.k === 'bl') { this.jb.shift(); this.block(j.m); const a = j.m.b * BLK, b = Math.min(this.len, a + BLK), l = this.pt.filter(P => P.at < b && P.at + P.n > a).map(P => ({ k: 'as', P, a: Math.max(a, P.at), b: Math.min(b, P.at + P.n) })); this.jb.unshift(...l); n -= 40000; continue; }
      if (j.k === 'gr') { this.jb.shift(); const { a, n: c, id } = j.m, b = Math.min(this.len, a + c); let ok = !!this.S; if (ok) for (let q = a / BLK | 0; q * BLK < b; q++) if (!this.ok[q]) ok = false; this.post({ t: 'grab', id, L: this.L.slice(a, b), R: this.R.slice(a, b), S: ok ? this.S.map(x => x.slice(a, b)) : null, ok }); n -= 20000; continue; }
      if (j.k === 'un') { this.jb.shift(); const i = this.pt.findIndex(P => P.id === j.id); if (i < 0) continue; const l = this.pt.splice(i); this.jb.unshift(...[...l].reverse().map(P => ({ k: 'rv', P })), ...l.slice(1).map(P => ({ k: 'ap', P }))); continue; }
      const P = j.P; if (j.a == null) { j.a = P.at; j.b = P.at + P.n; } const e = Math.min(j.b, j.a + n); this.seg(P, j.a, e, j.k); n -= e - j.a; j.a = e; if (e >= j.b) { this.jb.shift(); if (j.k === 'ap') this.pt.push(P); }
    }
  }
  seg(P, a, b, k) { // un tratto: ap incolla, as solo gli stem, rv rimette l'originale
    const F = 220, at = P.at, N = P.n, w = i => Math.min(1, (i + 1) / F, (N - i) / F), z = P.add; P.o ||= [new Float32Array(N), new Float32Array(N)]; if (this.S) P.oS ||= [0, 1, 2, 3, 4, 5].map(() => new Int16Array(N));
    if (k !== 'as') for (let c = 0; c < 2; c++) { const x = c ? this.R : this.L, o = P.o[c], y = c ? P.R : P.L; if (c && this.R === this.L) break; for (let i = a; i < b; i++) { const q = i - at; if (k === 'rv') x[i] = o[q]; else { const f = w(q); o[q] = x[i]; x[i] = x[i] * (z ? 1 : 1 - f) + y[q] * f; } } }
    if (this.S) for (let c = 0; c < 6; c++) { const x = this.S[c], o = P.oS[c], y = P.S?.[c]; for (let i = a; i < b; i++) { const q = i - at; if (k === 'rv') x[i] = o[q]; else { const f = w(q); o[q] = x[i]; const v = x[i] * (z ? 1 : 1 - f) + (y ? y[q] * f : 0); x[i] = v > 32767 ? 32767 : v < -32768 ? -32768 : v; } } }
  }
  ghost(v, n = 300, c = 1) { this.ra = this.rb + this.so; this.rv = v; this.fade = this.fl = n; this.fc = c; }
  jump(p) {
    this.ghost(this.wasKey ? this.pr : this.v);
    this.pos = Math.max(0, Math.min(this.len - 1, p)); this.rb = this.pos;
  }
  // blocco tonalità: cerca il punto in cui il suono si ricuce meglio, evitando i colpi
  match(dr, force) {
    const x = this.L, y = this.R, r = this.rb | 0, p = this.pos | 0, N = 1024, sg = dr > 0 ? -1 : 1; if (p < 1400 || p + 2600 > this.len || r < 0 || r + N + 8 > this.len) return force ? [this.pos, 0] : null;
    let e0 = 1e-7, e1 = 1e-7; for (let j = 0; j < N; j += 4) { const a = x[r + j] + y[r + j]; if (j < N / 2) e0 += a * a; else e1 += a * a; } if (!force && e1 > 5 * e0) return null; const er = e0 + e1;
    const cor = (o, st) => { let c = 0, e = 1e-7, q = 0; for (let j = 0; j < N; j += st) { const a = x[o + j] + y[o + j], b = x[r + j] + y[r + j]; c += a * b; e += a * a; if (st !== 4) q += b * b; } return c / Math.sqrt(e * (st === 4 ? er : q + 1e-7)); };
    let bs = -9, bo = 0; for (let t = -720; t <= 720; t += 6) { if (t * sg < 60 - Math.abs(dr) * .5) continue; const c = cor(p + t, 4) - Math.abs(t - sg * 420) * 5e-5; if (c > bs) { bs = c; bo = t; } }
    let b2 = -9, o2 = bo; for (let t = bo - 6; t <= bo + 6; t++) { const c = cor(p + t, 2); if (c > b2) { b2 = c; o2 = t; } }
    return force || b2 > .985 - (Math.abs(dr) - 300) / 450 * .3 ? [this.pos + o2, Math.max(0, Math.min(1, b2))] : null;
  }
  // legge mix e stem in un punto: 0-1 mix, 2-3 voce, 4-5 batteria, 6-7 basso
  read(q, o, st) {
    const k = Math.floor(q), n = st ? 8 : 2; if (k < 1 || k >= this.len - 2) { o.fill(0); return; } const f = q - k;
    if (f < 1e-7) { for (let j = 0; j < n; j++) o[j] = j < 2 ? (j ? this.R : this.L)[k] : this.S[j - 2][k] / 16384; return; }
    if (k < TAP || k >= this.len - TAP || Math.abs(this.v) > 2.2) { for (let j = 0; j < n; j++) { const x = j === 0 ? this.L : j === 1 ? this.R : this.S[j - 2], a = x[k - 1], b = x[k], c = x[k + 1], d = x[k + 2]; o[j] = (b + .5 * f * (c - a + f * (2 * a - 5 * b + 4 * c - d + f * (3 * (b - c) + d - a)))) * (j > 1 ? 1 / 16384 : 1); } return; }
    const h = Math.round(f * PHS) * TAP, z = k - TAP / 2 + 1; let l = 0, r = 0; { const L = this.L, R = this.R; for (let i = 0; i < TAP; i++) { const w = SINC[h + i]; l += L[z + i] * w; r += R[z + i] * w; } } o[0] = l; o[1] = r;
    for (let j = 2; j < n; j += 2) { const A = this.S[j - 2], B = this.S[j - 1]; l = r = 0; for (let i = 0; i < TAP; i++) { const w = SINC[h + i]; l += A[z + i] * w; r += B[z + i] * w; } o[j] = l / 16384; o[j + 1] = r / 16384; }
  }
  render(oL, oR, n, vL, vR) {
    if (!this.L) { oL.fill(0); oR.fill(0); if (vL) { vL.fill(0); vR.fill(0); } return; }
    if (this.jb.length) this.work(this.v ? 2048 : 32768);
    const len = this.len, o = this.o1, gh = this.o2, t = this.g, u = this.gs, K = this.kl;
    for (let i = 0; i < n; i++) {
      if (this.scr) {
        const w = Math.max(-12, Math.min(12, (this.tgt - this.pos) / 900));
        this.v += (w - this.v) * .012;
      } else {
        const w = this.playing ? this.rate * (1 + this.bend) * this.dir : 0;
        this.v += (w - this.v) * (this.playing ? .003 : this.stopK);
        if (Math.abs(w - this.v) < 1e-5) this.v = w;
      }
      const v = this.v; this.pos += v; if (this.slip && this.playing) this.sl += this.rate;
      const lp = this.lp;
      if (lp.on && !this.scr && this.pos >= lp.b && this.pos - v < lp.b) {
        const d = lp.b - lp.a, k = this.rb - this.pos; this.ghost(this.wasKey ? this.pr : v);
        this.pos -= d; this.rb = this.wasKey ? this.pos + k : this.pos;
      }
      if (this.pos < 0) { this.pos = 0; if (!this.scr) this.v = 0; }
      if (this.pos >= len - 1) { this.pos = len - 1; this.v = 0; if (this.playing && !this.scr) { this.playing = false; this.post({ t: 'end' }); } }
      const pr = (this.key ? 1 : v) * this.semi, kl = !this.scr && v > .4 && Math.abs(v - pr) > .0004;
      if (kl) {
        if (!this.wasKey) this.rb = this.pos; else this.rb += pr;
        const dr = this.rb - this.pos, ad = Math.abs(dr); if (ad > 300 && !this.fade && (this.ck = (this.ck | 0) + 1 & 255) === 0) { const m = ad > 4000 ? [this.pos, 0] : this.match(dr, ad > 750); if (m) { this.ghost(pr, 900, m[1]); this.rb = m[0]; } }
      } else { if (this.wasKey) this.ghost(this.pr); this.rb = this.pos; }
      this.wasKey = kl; this.pr = pr;
      { // Slicer: otto fette da mezzo battito, alcune ripetute
        let so = 0; if (this.sli) { const h = this.gate.b1 / 2, k = Math.floor((this.pos - this.gate.off) / h), i = ((k % 8) + 8) % 8; so = (SLICE[i] - i) * h; if (this.pos + so < 1) so = 0; }
        if (so !== this.so) { this.ghost(kl ? pr : v); this.so = so; }
      }
      const need = this.tap || this.ig || t.v + t.m + t.b + t.k + t.h < 5 || u.v + u.m + u.b + u.k + u.h < 4.999;
      const st = need && this.S !== null && this.ok[(this.rb + this.so) / BLK | 0] === 1;
      this.read(this.rb + this.so, o, st);
      if (this.fade > 0) {
        const q = this.fade / this.fl, z = this.fl > 300 ? .5 - .5 * Math.cos(Math.PI * q) : q, y = 1 - z, cg = 1 / Math.sqrt(z * z + y * y + 2 * z * y * this.fc); this.read(this.ra, gh, st);
        for (let j = 0; j < (st ? 8 : 2); j++) o[j] = (o[j] * y + gh[j] * z) * cg; this.ra += this.rv; this.fade--;
      }
      let l = o[0], r = o[1], xl = 0, xr = 0;
      if (need) {
        for (const k in u) { u[k] += (t[k] - u[k]) * .002; if (Math.abs(t[k] - u[k]) < 1e-4) u[k] = t[k]; }
        const G = this.gate; let w = 1; if (this.ig) { let ph = (this.pos - G.off) / G.beat; ph -= Math.floor(ph); if (ph >= .5) w = 0; } this.igg += (w - this.igg) * .02; const ig = this.igg;
        // finché la rete non ha finito: voce = centro del mix, basso e cassa = sotto 190 Hz, piatti = sopra 8 kHz
        const m = (l + r) * .5; this.f1 += (m - this.f1) * this.k1; this.f2 += (this.f1 - this.f2) * this.k1; this.f3 += (m - this.f2 - this.f3) * this.k2;
        const lo = this.f2 * Math.min(u.b, u.k), hi = (m - this.f2 - this.f3) * u.h, sd = (l - m) * u.m, vo = this.f3 * u.v; let al = (lo + hi + sd) * ig, ar = (lo + hi - sd) * ig; xl = xr = vo;
        if (st) {
          if (this.sm < 1) this.sm = Math.min(1, this.sm + .002); const s = this.sm;
          K[0] += (o[4] - K[0]) * this.k3; K[1] += (K[0] - K[1]) * this.k3; K[2] += (o[5] - K[2]) * this.k3; K[3] += (K[2] - K[3]) * this.k3;
          const tl = (l - o[2] - o[4] - o[6]) * u.m + o[6] * u.b + K[1] * u.k + (o[4] - K[1]) * u.h, tr = (r - o[3] - o[5] - o[7]) * u.m + o[7] * u.b + K[3] * u.k + (o[5] - K[3]) * u.h;
          al += (tl * ig - al) * s; ar += (tr * ig - ar) * s; xl += (o[2] * u.v - xl) * s; xr += (o[3] * u.v - xr) * s;
        } else this.sm = 0;
        l = al; r = ar;
      }
      const G = this.gate; let w = 1;
      if (G.amt > 0) { let ph = (this.pos - G.off) / G.beat; ph -= Math.floor(ph); if (ph >= .5) w = 1 - G.amt; }
      if (this.bgr > 0) { const i = Math.floor((this.pos - G.off) / G.b1 * 4) & 7; if (!GRID[i]) w = Math.min(w, 1 - this.bgr); }
      this.gg += (w - this.gg) * .02;
      this.mg += ((this.mute ? 0 : 1) - this.mg) * .01;
      const amp = Math.min(1, Math.abs(v) * 6) * this.gg * this.mg;
      if (vL) { oL[i] = l * amp; oR[i] = r * amp; vL[i] = xl * amp; vR[i] = xr * amp; } else { oL[i] = (l + xl) * amp; oR[i] = (r + xr) * amp; }
      const T = this.tail; if (T) { const k = T.p | 0, f = T.p - k; if (T.k >= T.n || k < 0 || k + 1 >= T.L.length) this.tail = null; else { const z = T.a * Math.cos(T.k / T.n * Math.PI / 2); oL[i] += (T.L[k] + f * (T.L[k + 1] - T.L[k])) * z; oR[i] += (T.R[k] + f * (T.R[k + 1] - T.R[k])) * z; T.p += T.v; T.k++; } }
    }
  }
}

/* ---------- analisi ---------- */
const WR = 150; // colonne d'onda al secondo

function analyze(L, R, sr) {
  const hop = sr / WR, N = Math.floor(L.length / hop);
  const lo = new Float32Array(N), mi = new Float32Array(N), hi = new Float32Array(N);
  const k1 = 1 - Math.exp(-2 * Math.PI * 180 / sr), k2 = 1 - Math.exp(-2 * Math.PI * 2500 / sr);
  let a = 0, a2 = 0, b = 0, sum = 0;
  const dec = Math.max(1, Math.round(sr / 5500)), D = new Float32Array(Math.floor(L.length / dec) + 1);
  let acc = 0, ac = 0, di = 0;
  for (let n = 0; n < N; n++) {
    let p = 0, q = 0, s = 0; const e = Math.floor((n + 1) * hop);
    for (let i = Math.floor(n * hop); i < e; i++) {
      const x = (L[i] + R[i]) * .5; sum += x * x;
      a += (x - a) * k1; a2 += (a - a2) * k1; b += (x - b) * k2;
      const h = x - b, m = b - a2; p += a2 * a2; q += m * m; s += h * h;
      acc += b; if (++ac === dec) { D[di++] = acc / dec; acc = 0; ac = 0; }
    }
    lo[n] = Math.sqrt(p / hop); mi[n] = Math.sqrt(q / hop); hi[n] = Math.sqrt(s / hop);
  }
  const E = new Float32Array(N), EL = new Float32Array(N), c = x => Math.log(1 + 60 * x);
  for (let n = 1; n < N; n++) {
    EL[n] = Math.max(0, c(lo[n]) - c(lo[n - 1]));
    E[n] = EL[n] * 1.5 + Math.max(0, c(mi[n]) - c(mi[n - 1])) + .6 * Math.max(0, c(hi[n]) - c(hi[n - 1]));
  }
  const mag = (f, s, e) => { // ampiezza della componente a f Hz
    const w = 2 * Math.PI * f / WR, cw = Math.cos(w), sw = Math.sin(w); let x = 1, y = 0, re = 0, im = 0;
    for (let n = s; n < e; n++) { re += E[n] * x; im += E[n] * y; const t = x * cw - y * sw; y = x * sw + y * cw; x = t; }
    return Math.hypot(re, im) / (e - s);
  };
  let bpm = 120, off = 0;
  if (N > WR * 4) {
    const w = Math.min(N, WR * 30), s = (N - w) >> 1; let best = -1;
    for (let t = 70; t <= 182; t += .5) {
      const f = t / 60, pr = Math.exp(-.5 * (Math.log2(t / 124) / .55) ** 2);
      const g = (mag(f, s, s + w) + .6 * mag(2 * f, s, s + w) + .3 * mag(4 * f, s, s + w)) * pr;
      if (g > best) { best = g; bpm = t; }
    }
    const step = .02; let c0 = bpm; best = -1;
    const top = Math.min(N, WR * 240);
    for (let t = c0 - 1.2; t <= c0 + 1.2; t += step) { const g = mag(t / 60, 0, top) + .6 * mag(t / 30, 0, top); if (g > best) { best = g; bpm = t; } }
    if (Math.abs(bpm - Math.round(bpm)) < Math.max(.06, 5 / (N / WR))) bpm = Math.round(bpm);
    bpm = Math.round(bpm * 100) / 100;
    const P = 60 / bpm * WR, H = new Float32Array(100);
    for (let n = 1; n < N; n++) H[Math.floor((n % P) / P * 100) % 100] += EL[n] + .25 * E[n];
    let bi = 0, bv = -1;
    for (let i = 0; i < 100; i++) { const x = H[(i + 99) % 100] * .6 + H[i] + H[(i + 1) % 100] * .6; if (x > bv) { bv = x; bi = i; } }
    const ph = (bi + .5) / 100 * P, B = [0, 0, 0, 0];
    for (let j = 0; ph + j * P < N - 4; j++) { const z = Math.round(ph + j * P); let m = 0; for (let q = -2; q < 3; q++) m = Math.max(m, E[z + q] || 0); B[j % 4] += m; }
    let d = 0; B.forEach((x, i) => { if (x > B[d] * 1.03) d = i; });
    off = (ph + d * P) / WR * sr;
  }
  // tonalità: energia delle 12 note, confrontata con i profili di Krumhansl
  const ds = sr / dec, ch = new Float32Array(12);
  for (let m = 45; m < 81; m++) {
    const w = 2 * Math.PI * 440 * 2 ** ((m - 69) / 12) / ds, co = 2 * Math.cos(w), blk = 4096;
    for (let s = 0; s + blk < di; s += blk * 2) {
      let p = 0, q = 0; for (let i = s; i < s + blk; i++) { const t = D[i] + co * p - q; q = p; p = t; }
      ch[m % 12] += Math.sqrt(Math.max(0, p * p + q * q - co * p * q));
    }
  }
  const MA = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], MI = [6.33, 2.68, 3.52, 5.38, 2.6, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17];
  const cor = (p, r) => { const mp = p.reduce((x, y) => x + y) / 12, mc = ch.reduce((x, y) => x + y) / 12; let s = 0, u = 0, v = 0; for (let i = 0; i < 12; i++) { const x = p[i] - mp, y = ch[(i + r) % 12] - mc; s += x * y; u += x * x; v += y * y; } return s / Math.sqrt(u * v + 1e-9); };
  let kb = -9, key = '';
  for (let r = 0; r < 12; r++) {
    const x = cor(MA, r), y = cor(MI, r);
    if (x > kb) { kb = x; key = ((r * 7 + 7) % 12 + 1) + 'B'; }
    if (y > kb) { kb = y; key = (((r + 3) * 7 + 7) % 12 + 1) + 'A'; }
  }
  let mx = 1e-6; for (let n = 0; n < N; n++) mx = Math.max(mx, lo[n] * 1.2, mi[n], hi[n]);
  const u8 = (x, g) => Uint8Array.from(x, y => Math.min(255, 255 * Math.pow(y / mx * g, .7)));
  // accordi nel tempo: le 12 note, un valore ogni 2048 campioni ridotti
  const cb = 2048, cn = Math.floor(di / cb), cs = new Uint8Array(cn * 12), row = new Float32Array(12);
  for (let f = 0; f < cn; f++) { row.fill(0); let mxv = 1e-6; for (let m = 48; m < 84; m++) { const co = 2 * Math.cos(2 * Math.PI * 440 * 2 ** ((m - 69) / 12) / ds); let p = 0, q = 0; for (let i = f * cb, z = i + cb; i < z; i++) { const t = D[i] + co * p - q; q = p; p = t; } row[m % 12] += Math.sqrt(Math.max(0, p * p + q * q - co * p * q)); } for (const v of row) mxv = Math.max(mxv, v); for (let i = 0; i < 12; i++) cs[f * 12 + i] = 255 * row[i] / mxv; }
  return { cs, cr: ds / cb, bpm, off, key, rms: Math.sqrt(sum / L.length), lo: u8(lo, 1), mi: u8(mi, 1), hi: u8(hi, 1.3), n: N };
}

/* ---------- brani dimostrativi e campioni, tutti sintetizzati ---------- */
function synth(sr) {
  let seed = 7; const rnd = () => (seed = (seed * 16807) % 2147483647) / 1073741823.5 - 1;
  const mk = (sec, f) => { const o = new Float32Array(sec * sr | 0); for (let i = 0; i < o.length; i++) o[i] = f(i / sr, i); return o; };
  const T = 2 * Math.PI, hz = m => 440 * 2 ** ((m - 69) / 12);
  const kick = (d = .34, f = 48) => mk(d, t => Math.tanh(1.6 * Math.sin(T * (f * t + 5.5 * (1 - Math.exp(-t * 34)))) * Math.exp(-t * 7)) * Math.min(1, (d - t) * 60));
  const hat = d => { let p = 0; return mk(d * 5, t => { const x = rnd(), y = x - p; p = x; return y * .5 * Math.exp(-t / d); }); };
  const clap = () => { let l = 0, b = 0; return mk(.3, t => { const x = rnd(); l += (x - l) * .35; b += (l - b) * .08; return (l - b) * 1.6 * (t < .03 ? Math.exp(-(t % .01) * 260) : Math.exp(-(t - .03) * 17)); }); };
  const snare = () => mk(.24, t => (rnd() * .55 * Math.exp(-t * 17) + Math.sin(T * 190 * t) * .6 * Math.exp(-t * 26)));
  const saw = (m, d, cut, env, det = 0) => { // sega filtrata
    const f = hz(m); let l1 = 0, l2 = 0;
    return mk(d, t => { let x = 0; for (const e of det ? [-det, 0, det] : [0]) { const p = f * (1 + e) * t % 1; x += 2 * p - 1; } x /= det ? 2 : 1; const k = 1 - Math.exp(-T * (cut * (.25 + Math.exp(-t * env))) / sr); l1 += (x - l1) * k; l2 += (l1 - l2) * k; return l2 * Math.min(1, t * 300, (d - t) * 80); });
  };
  const ep = (m, d) => { const f = hz(m); return mk(d, t => Math.sin(T * f * t + 1.4 * Math.exp(-t * 5) * Math.sin(T * f * 2 * t)) * Math.exp(-t * 2.2) * Math.min(1, t * 400, (d - t) * 60)); };
  return { mk, rnd, kick, hat, clap, snare, saw, ep, hz, T };
}

const DEMOS = [
  { title: 'Lungomare alle due', bpm: 122, root: 45, prog: [0, -4, 3, -2], kind: 'house' },
  { title: 'Capannone 9', bpm: 128, root: 40, prog: [0, 0, 1, 0], kind: 'techno' },
  { title: 'Gelato al limone', bpm: 118, root: 43, prog: [0, 5, -4, -2], kind: 'disco' },
  { title: 'Tangenziale Est', bpm: 172, root: 41, prog: [0, -4, -2, 3], kind: 'dnb' }
];

function genTrack(k, sr) {
  const d = DEMOS[k], S = synth(sr), beat = 60 / d.bpm * sr, bars = d.kind === 'dnb' ? 72 : 56;
  const L = new Float32Array(Math.ceil(bars * 4 * beat + sr * 1.5)), R = new Float32Array(L.length), duck = new Float32Array(L.length).fill(1);
  const put = (s, at, g, pan = 0, dk = false) => { const o = Math.round(at * beat), gl = g * (1 - Math.max(0, pan)), gr = g * (1 + Math.min(0, pan)); const e = Math.min(s.length, L.length - o); for (let i = 0; i < e; i++) { const z = dk ? duck[o + i] : 1; L[o + i] += s[i] * gl * z; R[o + i] += s[i] * gr * z; } };
  const kick = d.kind === 'techno' ? S.kick(.42, 43) : S.kick(), ch = S.hat(.018), oh = S.hat(.07), clap = S.clap(), sn = S.snare(), rim = S.hat(.006);
  const cache = {}, C = (n, f) => cache[n] || (cache[n] = f());
  const s = b => { const x = b / bars; return { k: !(x >= .5 && x < .64), h: b >= 4, c: b >= 8 && !(x >= .5 && x < .6), b: b >= 8 && b < bars - 8 && !(x >= .5 && x < .57), m: b >= 16 && b < bars - 8, top: x >= .64 && b < bars - 8 }; };
  const kp = d.kind === 'dnb' ? [0, 2.5] : [0, 1, 2, 3];
  const min7 = [0, 3, 7, 10], maj7 = [0, 4, 7, 11];
  for (let b = 0; b < bars; b++) if (s(b).k) for (const q of kp) { const o = Math.round((b * 4 + q) * beat), w = beat * .7 | 0; for (let i = 0; i < w && o + i < L.length; i++) duck[o + i] = Math.min(duck[o + i], .25 + .75 * (i / w)); }
  for (let b = 0; b < bars; b++) {
    const z = s(b), t = b * 4, r = d.root + d.prog[(b >> (d.kind === 'techno' ? 2 : 1)) % 4], mj = [-4, 3, -2].includes(d.prog[(b >> 1) % 4]);
    if (z.k) for (const q of kp) put(kick, t + q, .8);
    if (d.kind === 'dnb') { put(sn, t + 1, .55); put(sn, t + 3, .55); if (z.h) for (let q = 0; q < 8; q++) put(ch, t + q / 2, q % 2 ? .3 : .42, .2); }
    else {
      if (z.c) { put(clap, t + 1, .5); put(clap, t + 3, .5); }
      if (z.h) { for (let q = 0; q < 4; q++) put(oh, t + q + .5, .32, .15); for (let q = 0; q < 16; q++) put(q % 3 ? rim : ch, t + q / 4 + (q % 2 ? .02 : 0), .2 + .1 * S.rnd(), -.25); }
    }
    if (b % 8 === 7 && z.k) for (let q = 0; q < 4; q++) put(sn, t + 3 + q / 4, .2 + q * .07);
    if (z.b) {
      const pat = { house: [[.5, 0], [1.5, 0], [2.25, 12], [2.5, 0], [3.5, 7]], techno: [[.25, 0], [.5, 0], [.75, 0], [1.25, 0], [1.5, 0], [1.75, 12], [2.25, 0], [2.5, 0], [2.75, 0], [3.25, 0], [3.5, 3], [3.75, 0]], disco: [[0, 0], [.5, 12], [1, 0], [1.5, 12], [2, 0], [2.5, 12], [3, 7], [3.5, 12]], dnb: [[0, 0], [.75, 0], [1.5, 3], [2.5, 0], [3.25, -2]] }[d.kind];
      for (const [q, n] of pat) put(C('b' + (r + n), () => S.saw(r + n - (d.kind === 'dnb' ? 0 : 0), d.kind === 'dnb' ? .42 : .24, d.kind === 'techno' ? 500 : 750, 9)), t + q, .62, 0, true);
    }
    if (z.m) {
      const c = (mj ? maj7 : min7).map(x => r + 24 + x);
      if (d.kind === 'house' || d.kind === 'disco') for (const q of d.kind === 'house' ? [.75, 1.5, 3.25] : [.5, 1.5, 2.5, 3.5]) c.forEach((n, i) => put(C('e' + n, () => S.ep(n, .7)), t + q, .13, i % 2 ? .4 : -.4));
      else if (b % 2 === 0) c.forEach((n, i) => put(C('p' + n, () => S.saw(n, 8 * 60 / d.bpm, d.kind === 'techno' ? 700 : 1100, .8, .006)), t, .1, i % 2 ? .5 : -.5, true));
    }
    if (z.top) for (const [q, i] of [[0, 0], [.75, 2], [1.5, 3], [2.25, 1], [3, 2], [3.5, 3]]) { const n = r + 36 + (mj ? maj7 : min7)[i]; const x = C('l' + n, () => S.saw(n, .3, 2600, 8, .004)); put(x, t + q, .15, .2); put(x, t + q + .75, .06, -.6); }
  }
  // salita di rumore prima del rientro
  const rs = Math.round(bars * .58) * 4 * beat | 0, re = Math.ceil(bars * .64) * 4 * beat | 0; let lp = 0;
  for (let i = rs; i < re; i++) { const x = (i - rs) / (re - rs); lp += (S.rnd() - lp) * (.02 + x * .5); const g = lp * x * x * .28; L[i] += g; R[i] -= g * .7; }
  for (let i = 0; i < L.length; i++) { L[i] = Math.tanh(L[i] * .9); R[i] = Math.tanh(R[i] * .9); }
  return { L, R };
}

function genPads(sr) {
  const { mk, rnd, kick, clap, T } = synth(sr);
  const saw = p => 2 * (p % 1) - 1; let lp = 0, ph = 0;
  return [
    mk(1.1, t => { const f = 466 * (t < .08 ? .94 + t * .75 : 1), g = [0, .16, .32].some(s => t > s && t < s + .11) || t > .48 ? 1 : 0; let x = 0; for (const m of [1, 1.007, 1.26, 1.5]) x += saw(f * m * t); lp += (x / 4 - lp) * .4; return lp * g * .8 * Math.min(1, (1.1 - t) * 5); }),
    mk(2, t => { ph += (700 + 450 * Math.sin(T * 1.5 * t)) / sr; return Math.tanh(2 * Math.sin(T * ph)) * .4 * Math.min(1, (2 - t) * 6); }),
    mk(4, (t, i) => { if (!i) lp = 0; const x = t / 4; lp += (rnd() - lp) * (.01 + x * x * .7); return lp * x * .8 * Math.min(1, (4 - t) * 40); }),
    mk(1.8, (t, i) => { if (!i) ph = 0; ph += (32 + 90 * Math.exp(-t * 5)) / sr; return Math.tanh(1.8 * Math.sin(T * ph)) * Math.exp(-t * 1.8) * .95; }),
    mk(.5, (t, i) => { if (!i) ph = 0; ph += (180 + 3200 * Math.exp(-t * 11)) / sr; return saw(ph) * .4 * Math.exp(-t * 6); }),
    clap().map(x => x * 1.1),
    mk(1.6, t => { const n = Math.floor(t * (8 + t * 9)), z = (t * (8 + t * 9)) % 1; return (rnd() * .5 + Math.sin(T * 200 * t) * .4) * Math.exp(-z * 5) * (.35 + t * .4) * (n >= 0 ? 1 : 0); }),
    mk(.6, (t, i) => { if (!i) lp = 0; const w = Math.abs(Math.sin(T * 2.6 * t)); lp += (rnd() - lp) * (.03 + w * .35); return lp * w * 1.1 * Math.min(1, (.6 - t) * 12); })
  ];
}

function job(m) {
  if (m.t === 'analyze') { const a = analyze(m.L, m.R, m.sr); return { a, L: m.L, R: m.R, tr: [m.L.buffer, ...(m.R === m.L || m.R.buffer === m.L.buffer ? [] : [m.R.buffer])] }; }
  if (m.t === 'demo') { const x = genTrack(m.k, m.sr), a = analyze(x.L, x.R, m.sr); a.bpm = DEMOS[m.k].bpm; a.off = 0; return { a, ...x, tr: [x.L.buffer, x.R.buffer] }; }
  if (m.t === 'shift') { // stesso lettore del deck, a velocità 1; esce in PCM a 24 bit
    const c = new DeckCore(m.sr, () => { }), n = m.L.length; c.msg({ t: 'load', L: m.L, R: m.R }); c.msg({ t: 'semi', v: m.semi }); c.msg({ t: 'play', on: true }); const B = m.sr, l = new Float32Array(B), r = new Float32Array(B), all = []; let pk = 1;
    for (let p = 0; p < n; p += B) { const k = Math.min(B, n - p); c.render(l, r, k); all.push(l.slice(0, k), r.slice(0, k)); for (let i = 0; i < k; i++) pk = Math.max(pk, Math.abs(l[i]), Math.abs(r[i])); }
    const parts = []; for (let j = 0; j < all.length; j += 2) { const x = all[j], y = all[j + 1], u = new Uint8Array(x.length * 6); let o = 0; for (let i = 0; i < x.length; i++) for (const s of [x[i], y[i]]) { const v = Math.round(s / pk * 8388607); u[o++] = v; u[o++] = v >> 8; u[o++] = v >> 16; } parts.push(u); }
    return { parts, tr: parts.map(u => u.buffer) };
  }
  if (m.t === 'pads') { const p = genPads(m.sr); return { p, tr: p.map(x => x.buffer) }; }
}

if (typeof registerProcessor === 'function') {
  registerProcessor('deck', class extends AudioWorkletProcessor {
    constructor() {
      super(); this.c = new DeckCore(sampleRate, m => this.port.postMessage(m)); this.k = 0;
      this.port.onmessage = e => { this.c.msg(e.data); this.say(); };
    }
    say() { this.port.postMessage({ t: 'pos', pos: this.c.pos, v: this.c.v, at: currentTime }); }
    process(_, [o, x]) { if ((this.k++ & 7) === 0) this.say(); this.c.render(o[0], o[1], o[0].length, x[0], x[1]); return true; }
  });
} else if (typeof WorkerGlobalScope !== 'undefined' && self instanceof WorkerGlobalScope) {
  onmessage = e => { try { const { tr, ...r } = job(e.data); postMessage({ id: e.data.id, r }, tr); } catch (x) { postMessage({ id: e.data.id, err: String(x) }); } };
}
if (typeof module !== 'undefined') module.exports = { DeckCore, analyze, genTrack, genPads, DEMOS };
