/* MP3 a 320 kbps con lamejs 1.2.1 (LGPL-3.0, github.com/zhuker/lamejs), file lame.min.js non modificato */
importScripts('lame.min.js');
onmessage = async e => {
  try {
    const { parts, sr } = e.data, enc = new lamejs.Mp3Encoder(2, sr, 320), out = [];
    for (let p = 0; p < parts.length; p++) {
      const u = new Uint8Array(await parts[p].arrayBuffer()), n = u.length / 6, L = new Int16Array(n), R = new Int16Array(n);
      const rd = o => { const v = (u[o] | u[o + 1] << 8 | u[o + 2] << 16) << 8 >> 8, d = v / 256 + Math.random() - Math.random(); return Math.max(-32768, Math.min(32767, Math.round(d))); };
      for (let i = 0; i < n; i++) { L[i] = rd(i * 6); R[i] = rd(i * 6 + 3); }
      for (let i = 0; i < n; i += 1152) { const b = enc.encodeBuffer(L.subarray(i, i + 1152), R.subarray(i, i + 1152)); if (b.length) out.push(new Uint8Array(b)); }
      if (p % 4 === 0) postMessage({ p: (p + 1) / parts.length });
    }
    const b = enc.flush(); if (b.length) out.push(new Uint8Array(b)); postMessage({ blob: new Blob(out, { type: 'audio/mpeg' }) });
  } catch (x) { postMessage({ err: String(x) }); }
};
