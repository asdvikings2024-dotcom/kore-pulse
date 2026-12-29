/* Legge titolo, artista, album, genere, anno e copertina da MP3 (ID3v2), M4A/MP4 e FLAC, senza caricare tutto il file */
async function readTags(blob, wantCover) {
  const by = async (a, b) => new Uint8Array(await blob.slice(a, b).arrayBuffer()), out = {}, h = await by(0, 16), str = (u, a, n) => String.fromCharCode(...u.subarray(a, a + n));
  const u32 = (u, i) => ((u[i] << 24) | (u[i + 1] << 16) | (u[i + 2] << 8) | u[i + 3]) >>> 0, syn = (u, i) => (u[i] << 21) | (u[i + 1] << 14) | (u[i + 2] << 7) | u[i + 3], le = (u, i) => (u[i] | u[i + 1] << 8 | u[i + 2] << 16 | u[i + 3] << 24) >>> 0;
  const put = (k, v) => { v = String(v).replace(/\0[\s\S]*$/, '').trim(); if (v && !out[k]) out[k] = k === 'year' ? (v.match(/\d{4}/) || [''])[0] : k === 'genre' ? v.replace(/^\(\d+\)(?=\S)/, '') : v; };
  const dec = (u, e) => { if (e === 1) { const be = u[0] === 254; return new TextDecoder(be ? 'utf-16be' : 'utf-16le').decode(u); } return new TextDecoder(e === 2 ? 'utf-16be' : e === 3 ? 'utf-8' : 'windows-1252').decode(u).replace(/^\ufeff/, ''); };
  if (str(h, 0, 3) === 'ID3') {
    const v = h[3], end = 10 + syn(h, 6), u = await by(0, Math.min(end, 12e6)), K = { TIT2: 'title', TPE1: 'artist', TALB: 'album', TCON: 'genre', TDRC: 'year', TYER: 'year', TT2: 'title', TP1: 'artist', TAL: 'album', TCO: 'genre', TYE: 'year' };
    let p = 10; if (h[5] & 64) p += v === 4 ? syn(u, 10) : u32(u, 10) + 4; const n = v === 2 ? 3 : 4, hd = v === 2 ? 6 : 10;
    while (p + hd < u.length && u[p]) {
      const id = str(u, p, n), sz = v === 2 ? u[p + 3] << 16 | u[p + 4] << 8 | u[p + 5] : v === 4 ? syn(u, p + 4) : u32(u, p + 4), d = u.subarray(p + hd, p + hd + sz); p += hd + sz; if (sz < 1) continue;
      if (K[id]) put(K[id], dec(d.subarray(1), d[0]));
      else if (wantCover && !out.cover && (id === 'APIC' || id === 'PIC')) { let i = 1, mime = 'image/jpeg'; if (id === 'PIC') { mime = str(d, 1, 3) === 'PNG' ? 'image/png' : mime; i = 4; } else { while (d[i] && i < d.length) i++; mime = str(d, 1, i - 1); i++; } i++; const w = d[0] === 1 || d[0] === 2 ? 2 : 1; while (i < d.length && (d[i] || w === 2 && d[i + 1])) i += w; out.cover = new Blob([d.slice(i + w)], { type: mime }); }
    }
  } else if (str(h, 0, 4) === 'fLaC') {
    let p = 4; for (let k = 0; k < 40; k++) {
      const b = await by(p, p + 4), t = b[0] & 127, sz = b[1] << 16 | b[2] << 8 | b[3];
      if (t === 4) { const u = await by(p + 4, p + 4 + sz), K = { TITLE: 'title', ARTIST: 'artist', ALBUM: 'album', GENRE: 'genre', DATE: 'year' }; let i = 4 + le(u, 0), n = le(u, i); i += 4; while (n-- > 0 && i < u.length) { const l = le(u, i), s = new TextDecoder().decode(u.subarray(i + 4, i + 4 + l)), q = s.indexOf('='); i += 4 + l; const f = K[s.slice(0, q).toUpperCase()]; if (f) put(f, s.slice(q + 1)); } }
      if (t === 6 && wantCover && !out.cover) { const u = await by(p + 4, p + 4 + sz), ml = u32(u, 4), dl = u32(u, 8 + ml), o = 8 + ml + 4 + dl + 16; out.cover = new Blob([u.slice(o + 4, o + 4 + u32(u, o))], { type: str(u, 8, ml) }); }
      p += 4 + sz; if (b[0] & 128 || p >= blob.size) break;
    }
  } else if (str(h, 4, 4) === 'ftyp') {
    const find = async (a, b, name) => { while (a + 8 <= b) { const x = await by(a, a + 16); let sz = u32(x, 0), hd = 8; if (sz === 1) { sz = u32(x, 8) * 4294967296 + u32(x, 12); hd = 16; } if (!sz) sz = b - a; if (sz < 8) return null; if (str(x, 4, 4) === name) return [a + hd, a + sz]; a += sz; } return null; };
    let r = [0, blob.size]; for (const n of ['moov', 'udta', 'meta', 'ilst']) { r = await find(r[0], r[1], n); if (!r) break; if (n === 'meta') r[0] += 4; }
    if (r) { const u = await by(r[0], Math.min(r[1], r[0] + 12e6)), K = { '\xa9nam': 'title', '\xa9ART': 'artist', '\xa9alb': 'album', '\xa9gen': 'genre', '\xa9day': 'year' }; let i = 0; while (i + 24 < u.length) { const sz = u32(u, i), n = str(u, i + 4, 4); if (sz < 8) break; const l = u32(u, i + 8), d = u.subarray(i + 24, i + 8 + l); if (K[n]) put(K[n], new TextDecoder().decode(d)); else if (n === 'covr' && wantCover) out.cover = new Blob([d.slice()], { type: u[i + 19] === 14 ? 'image/png' : 'image/jpeg' }); i += sz; } }
  }
  return out;
}
if (typeof module !== 'undefined') module.exports = { readTags };
