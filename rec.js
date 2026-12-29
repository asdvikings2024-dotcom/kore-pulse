/* Uscita: limiter a soglia esatta, misura del volume (ITU-R BS.1770) e cattura senza perdita */
const LA = 128; // campioni di anticipo del limiter
class LimCore { // la riduzione è pronta prima che arrivi il picco: l'uscita non supera mai la soglia
  constructor(sr) { this.on = true; this.ceil = 10 ** (-1 / 20); this.rel = 1 - Math.exp(-1 / (.12 * sr)); this.dl = new Float32Array(LA); this.dr = new Float32Array(LA); this.g = new Float32Array(LA).fill(1); this.a = new Float32Array(LA).fill(1); this.sum = LA; this.i = 0; this.e = 1; this.red = 1; }
  run(L, R, oL, oR, n) {
    for (let k = 0; k < n; k++) {
      const i = this.i, l = L ? L[k] : 0, r = R ? R[k] : l, p = Math.max(Math.abs(l), Math.abs(r)); this.g[i] = this.on && p > this.ceil ? this.ceil / p : 1;
      let m = 1; for (let j = 0; j < LA; j++) if (this.g[j] < m) m = this.g[j]; // minimo nella finestra
      this.e = m < this.e ? m : this.e + (m - this.e) * this.rel; this.sum += this.e - this.a[i]; this.a[i] = this.e;
      const o = (i + 1) % LA, xl = this.dl[o], xr = this.dr[o]; this.dl[i] = l; this.dr[i] = r; this.i = o; let g = Math.min(1, this.sum / LA); if (g < this.red) this.red = g;
      let y = xl * g, z = xr * g; if (this.on) { const c = this.ceil; y = y > c ? c : y < -c ? -c : y; z = z > c ? c : z < -c ? -c : z; } oL[k] = y; oR[k] = z;
    }
    if ((this.cnt = (this.cnt || 0) + 1) % 512 === 0) { let s = 0; for (const x of this.a) s += x; this.sum = s; }
  }
}
class LufsCore { // filtro K e blocchi da 100 ms
  constructor(sr) {
    const bq = (f, q, g) => { // g != null: scaffale alto; altrimenti passa alto
      const K = Math.tan(Math.PI * f / sr); if (g != null) { const V = 10 ** (g / 20), Vb = V ** .4996667741545416, a0 = 1 + K / q + K * K; return [(V + Vb * K / q + K * K) / a0, 2 * (K * K - V) / a0, (V - Vb * K / q + K * K) / a0, 2 * (K * K - 1) / a0, (1 - K / q + K * K) / a0]; }
      const a0 = 1 + K / q + K * K; return [1, -2, 1, 2 * (K * K - 1) / a0, (1 - K / q + K * K) / a0];
    };
    this.f = [bq(1681.974450955533, .7071752369554196, 3.999843853973347), bq(38.13547087602444, .5003270373238773)]; this.z = [0, 1].map(() => new Float64Array(8)); this.n = 0; this.s = 0; this.len = Math.round(sr / 10);
  }
  run(ch, n, out) {
    for (let k = 0; k < n; k++) {
      for (let c = 0; c < 2; c++) { let x = (ch[c] || ch[0])?.[k] || 0; const z = this.z[c]; for (let b = 0; b < 2; b++) { const f = this.f[b], o = b * 4, y = f[0] * x + f[1] * z[o] + f[2] * z[o + 1] - f[3] * z[o + 2] - f[4] * z[o + 3]; z[o + 1] = z[o]; z[o] = x; z[o + 3] = z[o + 2]; z[o + 2] = y; x = y; } this.s += x * x; }
      if (++this.n === this.len) { out(this.s / this.len); this.s = 0; this.n = 0; }
    }
  }
}
if (typeof registerProcessor === 'function') {
  registerProcessor('kp-lim', class extends AudioWorkletProcessor {
    constructor() { super(); this.c = new LimCore(sampleRate); this.m = new LufsCore(sampleRate); this.port.onmessage = e => { this.c.on = e.data.on; this.c.ceil = 10 ** (e.data.db / 20); }; }
    process([i], [o]) { const n = o[0].length; this.c.run(i[0], i[1], o[0], o[1], n); this.m.run(o, n, v => { this.port.postMessage({ ms: v, g: this.c.red }); this.c.red = 1; }); return true; }
  });
  registerProcessor('kp-rec', class extends AudioWorkletProcessor { // blocchi da circa un secondo in PCM a 24 bit
    constructor() { super(); this.N = Math.round(sampleRate); this.new(); this.on = true; this.port.onmessage = () => { this.flush(); this.on = false; this.port.postMessage({ end: 1 }); }; }
    new() { this.b = new Uint8Array(this.N * 6); this.k = 0; }
    flush() { if (this.k) { const u = this.k === this.N ? this.b : this.b.slice(0, this.k * 6); this.port.postMessage({ u }, [u.buffer]); this.new(); } }
    process([i]) {
      if (!this.on) return false; const L = i[0], R = i[1] || L;
      for (let j = 0; j < 128; j++) { let o = this.k * 6; for (const c of [L, R]) { let v = c ? c[j] : 0; v = Math.round((v > 1 ? 1 : v < -1 ? -1 : v) * 8388607); this.b[o++] = v; this.b[o++] = v >> 8; this.b[o++] = v >> 16; } if (++this.k === this.N) this.flush(); }
      return true;
    }
  });
}
/* contenitori: WAV e ZIP senza compressione, costruiti a pezzi per non riempire la memoria */
const wavHead = (bytes, sr) => { const d = new DataView(new ArrayBuffer(44)), s = (o, t) => [...t].forEach((c, i) => d.setUint8(o + i, c.charCodeAt(0))); s(0, 'RIFF'); d.setUint32(4, 36 + bytes, true); s(8, 'WAVEfmt '); d.setUint32(16, 16, true); d.setUint16(20, 1, true); d.setUint16(22, 2, true); d.setUint32(24, sr, true); d.setUint32(28, sr * 6, true); d.setUint16(32, 6, true); d.setUint16(34, 24, true); s(36, 'data'); d.setUint32(40, bytes, true); return new Uint8Array(d.buffer); };
const CRCT = Array.from({ length: 256 }, (_, n) => { for (let k = 0; k < 8; k++) n = n & 1 ? n >>> 1 ^ 0xedb88320 : n >>> 1; return n >>> 0; });
const crc = (u, c = 0) => { c = ~c; for (let i = 0; i < u.length; i++) c = CRCT[(c ^ u[i]) & 255] ^ c >>> 8; return ~c >>> 0; };
async function zip(files) { // files: { name, parts: [Uint8Array | Blob] }
  const out = [], dir = []; let at = 0; const t = new Date(), tm = t.getHours() << 11 | t.getMinutes() << 5 | t.getSeconds() >> 1, dt = t.getFullYear() - 1980 << 9 | t.getMonth() + 1 << 5 | t.getDate();
  for (const f of files) {
    let c = 0, n = 0; for (const p of f.parts) { const u = p instanceof Blob ? new Uint8Array(await p.arrayBuffer()) : p; c = crc(u, c); n += u.length; } const nm = new TextEncoder().encode(f.name);
    const h = cd => { const d = new DataView(new ArrayBuffer(cd ? 46 : 30)); let o = 0; const w = (v, s) => { s === 4 ? d.setUint32(o, v, true) : d.setUint16(o, v, true); o += s; }; w(cd ? 0x02014b50 : 0x04034b50, 4); if (cd) w(20, 2); w(20, 2); w(0x800, 2); w(0, 2); w(tm, 2); w(dt, 2); w(c, 4); w(n, 4); w(n, 4); w(nm.length, 2); w(0, 2); if (cd) { w(0, 2); w(0, 2); w(0, 2); w(0, 4); w(at, 4); } return new Uint8Array(d.buffer); };
    dir.push(h(true), nm); out.push(h(false), nm, ...f.parts); at += 30 + nm.length + n;
  }
  const sz = dir.reduce((a, x) => a + x.length, 0), e = new DataView(new ArrayBuffer(22)); e.setUint32(0, 0x06054b50, true); e.setUint16(8, files.length, true); e.setUint16(10, files.length, true); e.setUint32(12, sz, true); e.setUint32(16, at, true);
  return new Blob([...out, ...dir, new Uint8Array(e.buffer)], { type: 'application/zip' });
}
if (typeof module !== 'undefined') module.exports = { LimCore, LufsCore, wavHead, zip };
