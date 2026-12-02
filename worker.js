/* Background worker: downloads a model's weights, runs it, streams tokens back to the page. One model is held in memory at a time. */
importScripts("engine.js");
const { Tokenizer, Model, sample } = self.Artemis;
const base = self.location.href.replace(/[^/]*$/, "");
let tok = null, model = null, cached = [], stopFlag = false, loadToken = 0;
const STOPS = ["\nUser:", "\nAssistant:", "\n\n"];

async function load(id) {
  const my = ++loadToken;
  model = null; cached = [];
  if (!tok) tok = new Tokenizer(await fetch(base + "tokenizer.json").then((r) => r.json()));
  const dir = base + "models/" + id + "/";
  const layout = await fetch(dir + "weights.json").then((r) => r.json());
  const res = await fetch(dir + "weights.bin");
  const total = +res.headers.get("content-length") || layout.tensors.reduce((a, t) => Math.max(a, t.offset + t.bytes), 0);
  const reader = res.body.getReader(), chunks = []; let got = 0;
  for (;;) {
    const { done, value } = await reader.read(); if (done) break;
    chunks.push(value); got += value.length; self.postMessage({ type: "progress", id, got, total });
    if (my !== loadToken) { reader.cancel(); return; }       // user picked another model meanwhile
  }
  const all = new Uint8Array(got); let o = 0; for (const c of chunks) { all.set(c, o); o += c.length; }
  self.postMessage({ type: "status", id });
  if (my !== loadToken) return;
  model = new Model(all.buffer, layout);
  self.postMessage({ type: "ready", id });
}

function generate(msg) {
  stopFlag = false;
  const { prompt, temperature, maxNew, raw } = msg;
  let ids = tok.encode(prompt);
  const room = model.cfg.block_size - maxNew;
  if (ids.length > room) ids = ids.slice(ids.length - room);
  let p = 0; while (p < cached.length && p < ids.length && cached[p] === ids[p]) p++;
  if (p === ids.length) p--;
  model.pos = p; cached = ids.slice(0, p);
  let lg;
  for (let i = p; i < ids.length; i++) { lg = model.step(ids[i]); cached.push(ids[i]); }
  const stops = raw ? [] : STOPS;
  const out = []; let shown = 0, text = "", finish = "length";
  for (let n = 0; n < maxNew; n++) {
    if (stopFlag) { finish = "stopped"; break; }
    const t = sample(lg, temperature, 40, 0.9);
    if (t === tok.eos) { finish = "eos"; break; }
    out.push(t);
    text = tok.decode(out);
    let cut = -1; for (const s of stops) { const k = text.indexOf(s); if (k >= 0 && (cut < 0 || k < cut)) cut = k; }
    if (cut >= 0) { text = text.slice(0, cut); finish = "stop"; break; }
    const safeEnd = text.endsWith("�") ? text.length - 1 : text.length;
    let hold = 0; for (const s of stops) for (let k = 1; k < s.length; k++) if (text.endsWith(s.slice(0, k))) hold = Math.max(hold, k);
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
  if (m.type === "load") load(m.id).catch((err) => self.postMessage({ type: "error", text: String(err) }));
  else if (m.type === "generate") { try { if (!model) throw new Error("model not loaded"); generate(m); } catch (err) { self.postMessage({ type: "error", text: String(err) }); } }
  else if (m.type === "stop") stopFlag = true;
};
