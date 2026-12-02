/* Background worker: downloads the weights, runs Artemis, streams tokens back to the page. */
importScripts("engine.js");
const { Tokenizer, Model, sample } = self.Artemis;
let tok = null, model = null, cached = [], stopFlag = false;
const STOPS = ["\nUser:", "\nAssistant:", "\n\n"];

async function load() {
  const base = self.location.href.replace(/[^/]*$/, "");
  const [tj, layout] = await Promise.all([fetch(base + "tokenizer.json").then((r) => r.json()), fetch(base + "weights.json").then((r) => r.json())]);
  tok = new Tokenizer(tj);
  const res = await fetch(base + "weights.bin");
  const total = +res.headers.get("content-length") || layout.tensors.reduce((a, t) => Math.max(a, t.offset + t.bytes), 0);
  const reader = res.body.getReader(), chunks = []; let got = 0;
  for (;;) {
    const { done, value } = await reader.read(); if (done) break;
    chunks.push(value); got += value.length; self.postMessage({ type: "progress", got, total });
  }
  const all = new Uint8Array(got); let o = 0; for (const c of chunks) { all.set(c, o); o += c.length; }
  self.postMessage({ type: "status", text: "Unpacking model..." });
  model = new Model(all.buffer, layout);
  self.postMessage({ type: "ready" });
}

function generate(msg) {
  stopFlag = false;
  const { prompt, temperature, maxNew } = msg;
  let ids = tok.encode(prompt);
  const room = model.cfg.block_size - maxNew;
  if (ids.length > room) ids = ids.slice(ids.length - room);            // the page already trims whole turns; this is a safety net
  let p = 0; while (p < cached.length && p < ids.length && cached[p] === ids[p]) p++;
  if (p === ids.length) p--;                                              // always recompute the last prompt token to get logits
  model.pos = p; cached = ids.slice(0, p);
  let lg;
  for (let i = p; i < ids.length; i++) { lg = model.step(ids[i]); cached.push(ids[i]); }
  const out = []; let shown = 0, text = "", finish = "length";
  for (let n = 0; n < maxNew; n++) {
    if (stopFlag) { finish = "stopped"; break; }
    const t = sample(lg, temperature, 40, 0.9);
    if (t === tok.eos) { finish = "eos"; break; }
    out.push(t);
    text = tok.decode(out);
    let cut = -1; for (const s of STOPS) { const k = text.indexOf(s); if (k >= 0 && (cut < 0 || k < cut)) cut = k; }
    if (cut >= 0) { text = text.slice(0, cut); finish = "stop"; break; }
    const safeEnd = text.endsWith("�") ? text.length - 1 : text.length;
    // hold back a possible start of a stop string
    let hold = 0; for (const s of STOPS) for (let k = 1; k < s.length; k++) if (text.endsWith(s.slice(0, k))) hold = Math.max(hold, k);
    const upto = Math.max(shown, safeEnd - hold);
    if (upto > shown) { self.postMessage({ type: "token", text: text.slice(shown, upto) }); shown = upto; }
    lg = model.step(t); cached.push(t);
    if (model.pos >= model.cfg.block_size - 1) { finish = "context"; break; }
  }
  if (text.length > shown) self.postMessage({ type: "token", text: text.slice(shown) });
  cached = cached.slice(0, model.pos);
  self.postMessage({ type: "done", finish });
}

self.onmessage = (e) => {
  const m = e.data;
  if (m.type === "load") load().catch((err) => self.postMessage({ type: "error", text: String(err) }));
  else if (m.type === "generate") { try { generate(m); } catch (err) { self.postMessage({ type: "error", text: String(err) }); } }
  else if (m.type === "stop") stopFlag = true;
};
