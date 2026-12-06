/* Background worker for the bigger chat models (Vesta 2.2). Same messages as worker.js: load / generate / stop  ->  progress / ready / token / done / error.
   Runs transformers.js (ONNX Runtime) on the graphics card when the browser has WebGPU, otherwise on the CPU. The weights are served as <100 MB parts
   (GitHub's file limit), glued back together here and kept in the browser's cache so they are only downloaded once. */
import * as T from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1";

const root = new URL("models/", self.location.href).href, CACHE = "neumann-llm-v1";
let tok = null, model = null, curId = null, stopper = null, loadToken = 0;

T.env.backends.onnx.logLevel = "warning"; T.env.allowLocalModels = false; T.env.allowRemoteModels = true;
T.env.remoteHost = root; T.env.remotePathTemplate = "{model}/";
T.env.useBrowserCache = false; T.env.useCustomCache = true;

let progressFor = () => {};
const store = async () => caches.open(CACHE);
const CH = 200e6;   // big files are stored in 200 MB pieces: the browser refuses to cache one 1.7 GB response in a single entry
async function storeStream(c, key, stream, total) {
  const rd = stream.getReader(); let buf = [], size = 0, n = 0, all = 0;
  const flush = async () => { if (size) { await c.put(key + "?p=" + n++, new Response(new Blob(buf))); buf = []; size = 0; } };
  for (;;) { const { done, value } = await rd.read(); if (done) break; for (let o = 0; o < value.length; o += 50e6) { const piece = value.subarray(o, o + 50e6); buf.push(piece); size += piece.length; all += piece.length; if (size >= CH) await flush(); } }   // a single read can be the whole 1.7 GB: cut it up so no cache entry gets too big
  await flush(); await c.put(key + "?p=meta", new Response(JSON.stringify({ total: all, n })));
}
function chunkedResponse(c, key, meta) {
  let i = 0, rd = null;
  const stream = new ReadableStream({
    async pull(ctl) {
      for (;;) {
        if (!rd) { if (i >= meta.n) { ctl.close(); return; } const part = await c.match(key + "?p=" + i++); if (!part) { ctl.error(new Error("cached model is incomplete")); return; } rd = part.body.getReader(); }
        const { done, value } = await rd.read(); if (done) { rd = null; continue; } ctl.enqueue(value); return;
      }
    },
  });
  return new Response(stream, { headers: { "Content-Length": String(meta.total), "Content-Type": "application/octet-stream" } });
}
T.env.customCache = {
  async match(key) {
    const c = await store(), hit = await c.match(key); if (hit) return hit;
    const mm = await c.match(key + "?p=meta"); if (mm) return chunkedResponse(c, key, await mm.json());
    const m = /^(.*\/)([^/]*_data)$/.exec(key); if (!m) return undefined;
    let info; try { const r = await fetch(m[1] + "data_parts.json"); if (!r.ok) return undefined; info = await r.json(); } catch { return undefined; }   // no parts file: the model is stored whole (Hugging Face), let the library fetch it
    const parts = info.parts, total = info.size;
    const stream = new ReadableStream({
      async start(ctl) {
        for (const p of parts) { const r = await fetch(m[1] + p); if (!r.ok) { ctl.error(new Error("HTTP " + r.status + " for " + p)); return; }
          const rd = r.body.getReader(); for (;;) { const { done, value } = await rd.read(); if (done) break; ctl.enqueue(value); } }
        ctl.close();
      },
    });
    const headers = { "Content-Length": String(total), "Content-Type": "application/octet-stream" };
    const [a, b] = stream.tee(); storeStream(c, key, b, total).catch(() => {});
    return new Response(a, { headers });
  },
  async put(key, res) {
    try {
      const c = await store(), len = +(res.headers.get("content-length") || 0);
      if ((len > 400e6 || /_data$/.test(key)) && res.body) storeStream(c, key, res.body, len).catch((e) => console.warn("could not cache", key, e)); else c.put(key, res).catch(() => {});
    } catch {}
  },
};

async function load(id, device, hf) {
  if (hf) { T.env.remoteHost = "https://huggingface.co/"; T.env.remotePathTemplate = "{model}/resolve/{revision}/"; } else { T.env.remoteHost = root; T.env.remotePathTemplate = "{model}/"; }
  const my = ++loadToken, repo = hf || id;
  if (model) { try { await model.dispose(); } catch {} model = null; }
  const files = {}, cb = (p) => {
    if (p.status === "progress" && p.total) files[p.file] = [p.loaded, p.total]; else if (p.status === "done" && files[p.file]) files[p.file][0] = files[p.file][1];
    const tot = Object.values(files).reduce((s, v) => s + v[1], 0), got = Object.values(files).reduce((s, v) => s + v[0], 0);
    if (tot) self.postMessage({ type: "progress", id, got, total: tot });
  };
  tok = await T.AutoTokenizer.from_pretrained(repo, { progress_callback: cb });
  const m = await T.AutoModelForCausalLM.from_pretrained(repo, { dtype: "q4", device, progress_callback: cb });
  if (my !== loadToken) return;
  model = m; curId = id;
  self.postMessage({ type: "ready", id });
}

async function generate(msg) {
  const inputs = tok.apply_chat_template(msg.messages, { add_generation_prompt: true, return_dict: true, enable_thinking: false });
  stopper = new T.InterruptableStoppingCriteria(); let finish = "eos";
  const streamer = new T.TextStreamer(tok, { skip_prompt: true, skip_special_tokens: true, callback_function: (t) => self.postMessage({ type: "token", text: t }) });
  try {
    await model.generate({ ...inputs, max_new_tokens: msg.maxNew || 400, do_sample: msg.temperature > 0, temperature: msg.temperature || 0.5, top_p: 0.9, repetition_penalty: msg.repPen || 1.1, streamer, stopping_criteria: stopper });
  } catch (e) { self.postMessage({ type: "error", text: String(e.message || e) }); return; }
  self.postMessage({ type: "done", finish });
}

self.onmessage = (e) => {
  const m = e.data;
  if (m.type === "load") load(m.id, m.device || "wasm", m.hf).catch((err) => self.postMessage({ type: "error", text: String(err && err.message || err) }));
  else if (m.type === "generate") { if (!model) self.postMessage({ type: "error", text: "model not loaded" }); else generate(m); }
  else if (m.type === "stop") stopper?.interrupt();
};
