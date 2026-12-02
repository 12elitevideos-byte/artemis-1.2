/* Artemis 30M inference engine in plain JavaScript (no dependencies). Works in a browser (worker) and in Node.
   Tokenizer = byte-level BPE (GPT-2 style pre-tokenisation), model = 7-layer RMSNorm/RoPE/SwiGLU decoder with tied embeddings. */
(function (root) {
  "use strict";

  // ---------- fp16 -> fp32 ----------
  function halfToFloat(h) {
    const s = (h & 0x8000) >> 15, e = (h & 0x7c00) >> 10, f = h & 0x03ff;
    if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
    if (e === 31) return f ? NaN : (s ? -Infinity : Infinity);
    return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
  }
  let HALF_TABLE = null;
  function halfTable() {
    if (!HALF_TABLE) { HALF_TABLE = new Float32Array(65536); for (let i = 0; i < 65536; i++) HALF_TABLE[i] = halfToFloat(i); }
    return HALF_TABLE;
  }

  // ---------- tokenizer ----------
  function bytesToUnicode() {
    const bs = [];
    for (let i = 33; i <= 126; i++) bs.push(i);
    for (let i = 161; i <= 172; i++) bs.push(i);
    for (let i = 174; i <= 255; i++) bs.push(i);
    const cs = bs.slice();
    let n = 0;
    for (let b = 0; b < 256; b++) if (!bs.includes(b)) { bs.push(b); cs.push(256 + n); n++; }
    const map = new Array(256);
    for (let i = 0; i < bs.length; i++) map[bs[i]] = String.fromCharCode(cs[i]);
    return map;
  }
  const PAT = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;

  class Tokenizer {
    constructor(tj) {
      this.b2u = bytesToUnicode();
      this.u2b = new Map(); this.b2u.forEach((u, b) => this.u2b.set(u, b));
      this.vocab = new Map(Object.entries(tj.model.vocab));
      this.id2tok = []; for (const [t, i] of this.vocab) this.id2tok[i] = t;
      this.ranks = new Map(); tj.model.merges.forEach((m, i) => this.ranks.set(Array.isArray(m) ? m[0] + " " + m[1] : m, i));
      this.cache = new Map();
      this.eos = this.vocab.get("<|endoftext|>");
      this.enc = new TextEncoder(); this.dec = new TextDecoder("utf-8");
    }
    bpe(word) {
      if (this.cache.has(word)) return this.cache.get(word);
      let parts = Array.from(word);
      while (parts.length > 1) {
        let best = Infinity, bi = -1;
        for (let i = 0; i < parts.length - 1; i++) {
          const r = this.ranks.get(parts[i] + " " + parts[i + 1]);
          if (r !== undefined && r < best) { best = r; bi = i; }
        }
        if (bi < 0) break;
        parts.splice(bi, 2, parts[bi] + parts[bi + 1]);
      }
      this.cache.set(word, parts);
      return parts;
    }
    encode(text) {
      const ids = [];
      for (const m of text.matchAll(PAT)) {
        const w = Array.from(this.enc.encode(m[0])).map((b) => this.b2u[b]).join("");
        for (const p of this.bpe(w)) ids.push(this.vocab.get(p));
      }
      return ids;
    }
    decode(ids) {
      const bytes = [];
      for (const id of ids) { const t = this.id2tok[id]; if (t === undefined || t === "<|endoftext|>") continue; for (const ch of t) bytes.push(this.u2b.get(ch)); }
      return this.dec.decode(new Uint8Array(bytes));
    }
  }

  // ---------- model ----------
  function matvec(W, rows, cols, x, out) {
    for (let r = 0, o = 0; r < rows; r++, o += cols) {
      let s0 = 0, s1 = 0, s2 = 0, s3 = 0;
      for (let c = 0; c < cols; c += 4) {
        s0 += W[o + c] * x[c]; s1 += W[o + c + 1] * x[c + 1]; s2 += W[o + c + 2] * x[c + 2]; s3 += W[o + c + 3] * x[c + 3];
      }
      out[r] = s0 + s1 + s2 + s3;
    }
  }
  function rmsnorm(x, w, out, eps) {
    let ss = 0; for (let i = 0; i < x.length; i++) ss += x[i] * x[i];
    const k = 1 / Math.sqrt(ss / x.length + eps);
    for (let i = 0; i < x.length; i++) out[i] = x[i] * k * w[i];
  }

  class Model {
    constructor(buf, layout) {
      const cfg = (this.cfg = layout.config);
      const T = halfTable(), W = {};
      for (const t of layout.tensors) {
        if (t.dtype === "f16") {
          const h = new Uint16Array(buf, t.offset, t.bytes / 2), f = new Float32Array(h.length);
          for (let i = 0; i < h.length; i++) f[i] = T[h[i]];
          W[t.name] = f;
        } else W[t.name] = new Float32Array(buf.slice(t.offset, t.offset + t.bytes));
      }
      this.W = W;
      const hd = (this.hd = cfg.n_embd / cfg.n_head), half = hd / 2;
      this.cos = new Float32Array(cfg.block_size * half); this.sin = new Float32Array(cfg.block_size * half);
      for (let p = 0; p < cfg.block_size; p++) for (let j = 0; j < half; j++) {
        const a = p * (1 / Math.pow(cfg.rope_theta, (2 * j) / hd));
        this.cos[p * half + j] = Math.cos(a); this.sin[p * half + j] = Math.sin(a);
      }
      const C = cfg.n_embd;
      this.x = new Float32Array(C); this.xn = new Float32Array(C); this.qkv = new Float32Array(3 * C); this.att = new Float32Array(C);
      this.tmp = new Float32Array(C); this.g = new Float32Array(cfg.ffn_hidden); this.u = new Float32Array(cfg.ffn_hidden);
      this.scores = new Float32Array(cfg.block_size); this.logits = new Float32Array(cfg.vocab_size);
      this.kc = []; this.vc = [];
      for (let l = 0; l < cfg.n_layer; l++) { this.kc.push(new Float32Array(cfg.block_size * C)); this.vc.push(new Float32Array(cfg.block_size * C)); }
      this.pos = 0;
    }
    reset() { this.pos = 0; }
    /** feed one token, return logits for the next token (Float32Array, reused between calls) */
    step(token) {
      const { cfg, W, hd } = this, C = cfg.n_embd, H = cfg.n_head, half = hd / 2, pos = this.pos;
      if (pos >= cfg.block_size) throw new Error("context full");
      const x = this.x, xn = this.xn, qkv = this.qkv;
      x.set(W.tok.subarray(token * C, (token + 1) * C));
      for (let l = 0; l < cfg.n_layer; l++) {
        rmsnorm(x, W["n1." + l], xn, 1e-6);
        matvec(W["qkv." + l], 3 * C, C, xn, qkv);
        const kc = this.kc[l], vc = this.vc[l], base = pos * C;
        for (let h = 0; h < H; h++) {
          const o = h * hd;
          for (let j = 0; j < half; j++) {
            const c = this.cos[pos * half + j], s = this.sin[pos * half + j];
            const q1 = qkv[o + 2 * j], q2 = qkv[o + 2 * j + 1];
            qkv[o + 2 * j] = q1 * c - q2 * s; qkv[o + 2 * j + 1] = q1 * s + q2 * c;
            const k1 = qkv[C + o + 2 * j], k2 = qkv[C + o + 2 * j + 1];
            kc[base + o + 2 * j] = k1 * c - k2 * s; kc[base + o + 2 * j + 1] = k1 * s + k2 * c;
          }
          for (let d = 0; d < hd; d++) vc[base + o + d] = qkv[2 * C + o + d];
        }
        const scale = 1 / Math.sqrt(hd), sc = this.scores, att = this.att;
        for (let h = 0; h < H; h++) {
          const o = h * hd; let mx = -Infinity;
          for (let t = 0; t <= pos; t++) {
            let s = 0; const kb = t * C + o;
            for (let d = 0; d < hd; d++) s += qkv[o + d] * kc[kb + d];
            s *= scale; sc[t] = s; if (s > mx) mx = s;
          }
          let sum = 0; for (let t = 0; t <= pos; t++) { sc[t] = Math.exp(sc[t] - mx); sum += sc[t]; }
          for (let d = 0; d < hd; d++) att[o + d] = 0;
          for (let t = 0; t <= pos; t++) { const p = sc[t] / sum, vb = t * C + o; for (let d = 0; d < hd; d++) att[o + d] += p * vc[vb + d]; }
        }
        matvec(W["proj." + l], C, C, att, this.tmp);
        for (let i = 0; i < C; i++) x[i] += this.tmp[i];
        rmsnorm(x, W["n2." + l], xn, 1e-6);
        matvec(W["gate." + l], cfg.ffn_hidden, C, xn, this.g);
        matvec(W["up." + l], cfg.ffn_hidden, C, xn, this.u);
        for (let i = 0; i < cfg.ffn_hidden; i++) { const g = this.g[i]; this.g[i] = (g / (1 + Math.exp(-g))) * this.u[i]; }
        matvec(W["down." + l], C, cfg.ffn_hidden, this.g, this.tmp);
        for (let i = 0; i < C; i++) x[i] += this.tmp[i];
      }
      rmsnorm(x, W.norm, xn, 1e-6);
      matvec(W.tok, cfg.vocab_size, C, xn, this.logits);
      this.pos++;
      return this.logits;
    }
  }

  // ---------- sampling ----------
  function sample(logits, temperature, topK, topP, rnd) {
    if (temperature <= 0) { let b = 0; for (let i = 1; i < logits.length; i++) if (logits[i] > logits[b]) b = i; return b; }
    const n = logits.length, idx = Array.from({ length: n }, (_, i) => i);
    idx.sort((a, b) => logits[b] - logits[a]);
    const k = topK > 0 ? Math.min(topK, n) : n, cand = idx.slice(0, k);
    const mx = logits[cand[0]], pr = cand.map((i) => Math.exp((logits[i] - mx) / temperature));
    let sum = pr.reduce((a, b) => a + b, 0); for (let i = 0; i < pr.length; i++) pr[i] /= sum;
    let cum = 0, keep = pr.length;
    if (topP < 1) { for (let i = 0; i < pr.length; i++) { if (cum > topP) { keep = i; break; } cum += pr[i]; } }
    sum = 0; for (let i = 0; i < keep; i++) sum += pr[i];
    let r = (rnd ? rnd() : Math.random()) * sum;
    for (let i = 0; i < keep; i++) { r -= pr[i]; if (r <= 0) return cand[i]; }
    return cand[keep - 1];
  }

  const api = { Tokenizer, Model, sample };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.Artemis = api;
})(typeof self !== "undefined" ? self : globalThis);
