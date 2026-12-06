/* Background worker: downloads a model's weights, runs it, streams tokens back to the page. One model is held in memory at a time. */
importScripts("engine.js");
const { Tokenizer, Model, sample } = self.Artemis;
const base = self.location.href.replace(/[^/]*$/, "");
let tok = null, model = null, cached = [], stopFlag = false, loadToken = 0;
const STOPS = ["\nUser:", "\nAssistant:", "\n\n"];

async function getJSON(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error("Could not load " + url.split("/").slice(-2).join("/") + " (HTTP " + r.status + ")");
  return r.json();
}

/** Download the weights (one file, or several parts joined together) into one pre-sized buffer, verifying the exact byte count; retries if the connection drops. */
let layout_parts = false;
async function download(urls, expected, id, my) {
  for (let attempt = 1; attempt <= 3; attempt++) {
    try {
      const all = new Uint8Array(expected); let got = 0;
      for (const url of urls) {
        const store = self.caches ? await caches.open("neumann-llm-v1") : null;   // kept in Cache Storage so More AI can show and delete it
        const hit = attempt === 1 && store ? await store.match(url) : null;
        const res = hit || await fetch(url, { cache: attempt === 1 ? "default" : "reload" });
        if (!res.ok) throw new Error("HTTP " + res.status);
        if (!hit && store && layout_parts) store.put(url, res.clone()).catch(() => {});
        const reader = res.body.getReader();
        for (;;) {
          const { done, value } = await reader.read(); if (done) break;
          if (got + value.length > expected) throw new Error("file is larger than expected");
          all.set(value, got); got += value.length;
          self.postMessage({ type: "progress", id, got, total: expected });
          if (my !== loadToken) { reader.cancel(); return null; }  // user picked another model meanwhile
        }
      }
      if (got !== expected) throw new Error("download incomplete (" + got + " of " + expected + " bytes)");
      return all;
    } catch (err) {
      if (my !== loadToken) return null;
      if (attempt === 3) throw new Error("The model download failed after 3 tries (" + err.message + "). Check your connection and reload the page.");
      self.postMessage({ type: "retry", id, attempt: attempt + 1 });
      await new Promise((r) => setTimeout(r, 800 * attempt));
    }
  }
}

async function load(id) {
  const my = ++loadToken;
  model = null; cached = [];
  const dir = base + "models/" + id + "/";
  const layout = await getJSON(dir + "weights.json");
  tok = new Tokenizer(await getJSON(layout.parts ? dir + "tokenizer.json" : base + "tokenizer.json"));   // models with their own vocabulary ship their own tokenizer
  const expected = layout.tensors.reduce((a, t) => Math.max(a, t.offset + t.bytes), 0);
  layout_parts = !!layout.parts;
  const all = await download((layout.parts || ["weights.bin"]).map((p) => dir + p), expected, id, my);
  if (!all || my !== loadToken) return;
  self.postMessage({ type: "status", id });
  model = new Model(all.buffer, layout);
  self.postMessage({ type: "ready", id });
}

function generate(msg) {
  stopFlag = false;
  const { prompt, temperature, maxNew, raw } = msg, repPen = msg.repPen || 1;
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
    if (repPen > 1) for (const id of new Set(cached.slice(-200).concat(out))) lg[id] = lg[id] > 0 ? lg[id] / repPen : lg[id] * repPen;   // discourage loops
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
