// Compression audio SANS PERTE (FLAC, RFC 9639) dans le navigateur : le son décompressé est identique
// au son du micro, pour environ trois fois moins de données à envoyer.
// encodeFlac(Int16Array mono, fréquence) -> Uint8Array
(function (root) {
  const BLOCK = 4096, PARTS = 3;                    // 2^3 = 8 réglages par bloc
  const CRC8 = new Uint8Array(256), CRC16 = new Uint16Array(256);
  for (let i = 0; i < 256; i++) {
    let a = i, b = i << 8;
    for (let j = 0; j < 8; j++) { a = a & 128 ? (a << 1) ^ 0x07 : a << 1; b = b & 0x8000 ? (b << 1) ^ 0x8005 : b << 1; }
    CRC8[i] = a; CRC16[i] = b;
  }
  class Bits {
    constructor(size) { this.b = new Uint8Array(size); this.n = 0; this.acc = 0; this.k = 0; }
    byte(v) {
      if (this.n === this.b.length) { const c = new Uint8Array(this.n * 2); c.set(this.b); this.b = c; }
      this.b[this.n++] = v;
    }
    put(v, bits) {                                  // 24 bits au plus
      this.acc = (this.acc << bits) | (v & ((1 << bits) - 1)); this.k += bits;
      while (this.k >= 8) { this.k -= 8; this.byte((this.acc >>> this.k) & 255); }
      this.acc &= (1 << this.k) - 1;
    }
    unary(q) { while (q > 16) { this.put(0, 16); q -= 16; } this.put(1, q + 1); }
    align() { if (this.k) this.put(0, 8 - this.k); }
  }
  // Réglage de Rice le plus court pour une suite de résidus « pliés » (zigzag)
  function rice(z, from, to) {
    let sum = 0;
    for (let i = from; i < to; i++) sum += z[i];
    const guess = Math.max(0, Math.floor(Math.log2(sum / Math.max(1, to - from) + 1)));
    let best = [Infinity, 0];
    for (let k = Math.max(0, guess - 1); k <= Math.min(14, guess + 1); k++) {
      let bits = (to - from) * (k + 1);
      for (let i = from; i < to; i++) bits += z[i] >>> k;
      if (bits < best[0]) best = [bits, k];
    }
    return best[0] === Infinity ? rice14(z, from, to) : best;
  }
  function rice14(z, from, to) { let bits = (to - from) * 15; for (let i = from; i < to; i++) bits += z[i] >>> 14; return [bits, 14]; }

  function frame(out, x, start, n, index) {
    const at = out.n;
    out.put(0xfff8, 16);                            // synchronisation, blocs de taille fixe
    out.put(7, 4); out.put(0, 4);                   // taille sur 16 bits ; fréquence : voir l'en-tête
    out.put(0, 4); out.put(4, 3); out.put(0, 1);    // mono, 16 bits
    if (index < 0x80) out.put(index, 8);            // numéro du bloc, codé comme en UTF-8
    else if (index < 0x800) { out.put(0xc0 | (index >> 6), 8); out.put(0x80 | (index & 63), 8); }
    else { out.put(0xe0 | (index >> 12), 8); out.put(0x80 | ((index >> 6) & 63), 8); out.put(0x80 | (index & 63), 8); }
    out.put(n - 1, 16);
    let c = 0;
    for (let i = at; i < out.n; i++) c = CRC8[c ^ out.b[i]];
    out.put(c, 8);

    // prédiction : on ne garde que l'écart avec les échantillons précédents (ordres 0 à 4)
    const parts = n % (1 << PARTS) || n >> PARTS <= 4 ? 0 : PARTS, size = n >> parts;
    let best = null, d = Int32Array.from(x.subarray(start, start + n));
    for (let order = 0; order <= Math.min(4, n - 1); order++) {
      if (order) { const e = new Int32Array(n); for (let i = order; i < n; i++) e[i] = d[i] - d[i - 1]; d = e; }
      const z = new Uint32Array(n);
      for (let i = order; i < n; i++) z[i] = (d[i] << 1) ^ (d[i] >> 31);
      let bits = order * 16; const ks = [];
      for (let p = 0; p < 1 << parts; p++) { const [b, k] = rice(z, p ? p * size : order, (p + 1) * size); bits += b + 4; ks.push(k); }
      if (!best || bits < best.bits) best = { bits, order, z, ks };
    }
    out.put(0, 1);
    if (best.bits >= n * 16) {                      // bruit pur : échantillons tels quels
      out.put(1, 6); out.put(0, 1);
      for (let i = 0; i < n; i++) out.put(x[start + i], 16);
    } else {
      out.put(8 + best.order, 6); out.put(0, 1);
      for (let i = 0; i < best.order; i++) out.put(x[start + i], 16);
      out.put(0, 2); out.put(parts, 4);
      best.ks.forEach((k, p) => {
        out.put(k, 4);
        for (let i = p ? p * size : best.order; i < (p + 1) * size; i++) { out.unary(best.z[i] >>> k); if (k) out.put(best.z[i], k); }
      });
    }
    out.align();
    c = 0;
    for (let i = at; i < out.n; i++) c = ((c << 8) & 0xffff) ^ CRC16[(c >> 8) ^ out.b[i]];
    out.put(c, 16);
  }

  function encodeFlac(x, rate) {
    const out = new Bits(x.length + 1024);
    for (const c of "fLaC") out.byte(c.charCodeAt(0));
    out.put(0x80, 8); out.put(34, 24);              // un seul bloc d'information
    out.put(BLOCK, 16); out.put(BLOCK, 16); out.put(0, 24); out.put(0, 24);
    out.put(rate, 20); out.put(0, 3); out.put(15, 5);
    out.put(0, 4); out.put(x.length >>> 16, 16); out.put(x.length & 0xffff, 16);
    for (let i = 0; i < 16; i++) out.byte(0);       // empreinte MD5 : non calculée
    for (let i = 0, f = 0; i < x.length; i += BLOCK, f++) frame(out, x, i, Math.min(BLOCK, x.length - i), f);
    return out.b.slice(0, out.n);
  }
  root.encodeFlac = encodeFlac;
})(typeof module === "object" ? module.exports : window);
