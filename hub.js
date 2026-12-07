// Neumann AI "More AI": browse open models, download them into this browser, run them locally, delete them.
// Models come straight from Hugging Face (public ONNX files); inference runs through transformers.js on WebGPU (or WASM).
const TJS = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1";
const CACHE = "transformers-cache";
const $ = (s, r = document) => r.querySelector(s);
const el = (t, p = {}, ...kids) => { const e = Object.assign(document.createElement(t), p); for (const k of kids.flat()) if (k != null) e.append(k.nodeType ? k : document.createTextNode(k)); return e; };

const TASKS = {
  ours: ["Made by Neumann AI", "Artemis and Vesta, our own models", "Our own small models. They open on the chat page."],
  chat: ["Chat", "Text", "Talk to a language model that never leaves your machine."],
  translation: ["Translation", "Text", "Translate text between languages."],
  summarization: ["Summarization", "Text", "Boil a long text down to a few sentences."],
  sentiment: ["Sentiment", "Text", "Positive, negative, toxic or something else: score any text."],
  ner: ["Entity Recognition", "Text", "Tag names, places and organisations."],
  "zero-shot-text": ["Zero-Shot Text Labels", "Text", "Sort text into categories you make up on the spot."],
  qa: ["Question Answering", "Text", "Paste a passage and get the answer span back."],
  embeddings: ["Embeddings", "Text", "Turn sentences into vectors and compare them."],
  "fill-mask": ["Fill-Mask", "Text", "Hide a word behind the mask token and see what the model expects."],
  "speech-to-text": ["Speech to Text", "Speech and audio", "Transcribe a file or your microphone."],
  "text-to-speech": ["Text to Speech", "Speech and audio", "Make natural speech from text."],
  "text-to-audio": ["Text to Sound", "Speech and audio", "Generate sound and music from a description."],
  "audio-classification": ["Audio Classification", "Speech and audio", "Name sounds, emotions or languages."],
  "background-removal": ["Remove Background", "Images", "Cut the subject out of a photo."],
  "object-detection": ["Object Detection", "Images", "Draw a box around every object in a photo."],
  depth: ["Depth Estimation", "Images", "Turn a flat photo into a depth map."],
  segmentation: ["Image Segmentation", "Images", "Label every pixel of a photo."],
  "image-classification": ["Image Classification", "Images", "Say what is in a picture."],
  upscale: ["Image Upscaler", "Images", "Enlarge a photo."],
  "zero-shot-image": ["Zero-Shot Image Labels", "Vision plus language", "Score a photo against any labels you type."],
  "find-anything": ["Find Anything", "Vision plus language", "Describe what to find and get a box around it."],
  caption: ["Image Captioning", "Vision plus language", "Write a sentence describing a picture."],
};
const OURS = [
  { id: "athena-1.5", name: "Athena 1.5", author: "Neumann AI", task: "ours", size: 1698000000, license: "Apache-2.0", downloads: 0, desc: "Our biggest and smartest model (1.7 billion parameters, built on Qwen3). Writes HTML, CSS and JavaScript, explains code, and chats. Can still be wrong. Needs WebGPU (Chrome or Edge).", href: "index.html?model=athena-1.5" },
  { id: "vesta-2.2", name: "Vesta 2.2", author: "Neumann AI", task: "ours", size: 496172544, license: "Apache-2.0", downloads: 0, desc: "A smaller, faster smart model (0.5 billion parameters, built on Qwen2.5). Good for everyday chat, simple math and short stories. Needs WebGPU (Chrome or Edge).", href: "index.html?model=vesta-2.2" },
  { id: "vesta-1.1", name: "Vesta 1.1", author: "Neumann AI", task: "ours", size: 302421504, license: "CC BY-NC-ND 4.0", downloads: 0, desc: "Friendly casual chat. 151 million parameters, trained from scratch by us. Runs on any computer, no graphics card needed.", href: "index.html?model=vesta-1.1" },
  { id: "artemis-1.3", name: "Artemis 1.3", author: "Neumann AI", task: "ours", size: 61765632, license: "CC BY-NC-ND 4.0", downloads: 0, desc: "Our tiniest chat model: 30.9 million parameters, trained from scratch, and very fast. Handles simple chat and often gets facts wrong. Scored 11 out of 20 on our test.", href: "index.html" },
  { id: "artemis-1.2", name: "Artemis 1.2", author: "Neumann AI", task: "ours", size: 61765632, license: "CC BY-NC-ND 4.0", downloads: 0, desc: "The first chat-tuned Artemis: greets you and answers short simple questions, often wrongly. Scored 8 out of 20 on our test.", href: "index.html" },
  { id: "artemis-base", name: "Artemis Base", author: "Neumann AI", task: "ours", size: 61765632, license: "CC BY-NC-ND 4.0", downloads: 0, desc: "The raw model before chat training. It can't hold a conversation: type the start of some text and it continues it.", href: "index.html" },
];

const DESC = [
  [/qwen3/i, "Alibaba's Qwen3. Strong for its size, answers in many languages."], [/qwen2\.5.*coder/i, "Qwen2.5 tuned for writing code."], [/qwen2\.5/i, "Alibaba's Qwen2.5, a solid all-round small chat model."],
  [/smollm/i, "Hugging Face's SmolLM, tiny and fast."], [/llama-3\.2/i, "Meta's Llama 3.2 small model."], [/tinyllama/i, "A 1.1B model trained on 3 trillion tokens."],
  [/phi-?3|phi-?4/i, "Microsoft Phi, strong at reasoning for its size."], [/gemma/i, "Google's Gemma."], [/deepseek-r1/i, "DeepSeek R1 distilled into a small model; it thinks step by step before answering."],
  [/whisper/i, "OpenAI Whisper speech recognition."], [/kokoro/i, "Natural-sounding voices, very small."], [/depth/i, "Estimates how far away every pixel is."],
  [/rmbg|modnet|birefnet|isnet/i, "Cuts the subject out of a photo."], [/detr|yolo|rtdetr/i, "Finds and boxes objects."], [/clip/i, "Matches pictures to any words you type."],
  [/minilm|bge|gte|e5/i, "Sentence embeddings for search and similarity."], [/bert/i, "A BERT-family language model."], [/nllb|m2m|opus-mt|madlad/i, "Translation model."],
  [/t5|bart|distilbart/i, "Text-to-text model."], [/segformer|mask2former/i, "Labels every pixel by what it is."], [/swin2sr|upscal|esrgan/i, "Enlarges photos."],
];
const describe = m => { for (const [re, t] of DESC) if (re.test(m.name)) return t; return (TASKS[m.task] || [])[2] || ""; };
const RUNNABLE_CHAT = /(qwen|smollm|llama|phi|gemma|tinyllama|deepseek|gpt2|pythia|opt-|lfm|granite|olmo|stablelm|mobilellm|exaone|ministral|mistral|danube|bloom|codegen|nanochat|tiny-?stories|cerebras|falcon)/i;
const BAD_CHAT = /(heretic|vl|vision|-it-\d?b?-?mm|gemma-?3n|gemma-3-4b|audio|omni|moe|a3b|embed|reward|guard|safety|pixtral|janus|whisper|clip|lora|mlx)/i;

const fmtB = b => b >= 1e9 ? (b / 1e9).toFixed(1) + " GB" : b >= 1e6 ? (b / 1e6).toFixed(b >= 1e8 ? 0 : 1) + " MB" : Math.max(1, Math.round(b / 1e3)) + " KB";
const fmtN = n => n >= 1e6 ? (n / 1e6).toFixed(1) + "M" : n >= 1e3 ? Math.round(n / 1e3) + "K" : String(n);

let CAT = [], cached = new Map(), hw = { webgpu: false, f16: false }, pageSize = 48, task = "all", T = null;
const F = { q: "", sort: "pop", maxsz: 0, onlydl: false };

/* ---------- cache index (what is already downloaded) ---------- */
const VCACHE = "neumann-llm-v1";
async function scanCache() {
  cached = new Map();
  if (!("caches" in window)) return;
  try {
    const c = (await caches.has(CACHE)) ? await caches.open(CACHE) : null;
    for (const req of c ? await c.keys() : []) {
      const m = req.url.match(/^https:\/\/huggingface\.co\/(.+?)\/resolve\//);
      if (!m) continue;
      let sz = 0;
      try { const r = await c.match(req); sz = +(r.headers.get("content-length") || 0); if (!sz) sz = (await r.clone().blob()).size; } catch {}
      const e = cached.get(m[1]) || { bytes: 0, files: 0 };
      e.bytes += sz; e.files++; cached.set(m[1], e);
    }
    if (await caches.has(VCACHE)) {   // our own Vesta models live in their own cache
      const v = await caches.open(VCACHE);
      for (const req of await v.keys()) {
        const m = req.url.match(/(?:\/(?:models|ai)\/|huggingface\.co\/[^/]+\/)((?:vesta|athena)-[0-9.]+)\//); if (!m) continue;
        let sz = 0; try { const r = await v.match(req); sz = +(r.headers.get("content-length") || 0); if (!sz) sz = (await r.clone().blob()).size; } catch {}
        const e = cached.get(m[1]) || { bytes: 0, files: 0 }; e.bytes += sz; e.files++; cached.set(m[1], e);
      }
    }
  } catch (e) { console.warn("cache scan failed", e); }
}
async function deleteModel(id) {
  if (/^(vesta|athena)-/.test(id)) { const v = await caches.open(VCACHE); for (const req of await v.keys()) if (req.url.includes("/" + id + "/")) await v.delete(req); return; }
  const c = await caches.open(CACHE);
  for (const req of await c.keys()) if (req.url.startsWith(`https://huggingface.co/${id}/resolve/`)) await c.delete(req);
  if (loaded && loaded.id === id) { try { await loaded.pipe?.dispose?.(); } catch {} loaded = null; }
}

/* ---------- hardware ---------- */
async function probeHW() {
  const box = $("#hw"); let txt = [];
  if (navigator.gpu) {
    try {
      const a = await navigator.gpu.requestAdapter();
      if (a) { hw.webgpu = true; hw.f16 = a.features.has("shader-f16"); const i = a.info || {}; txt.push(el("span", { className: "ok" }, "WebGPU ready"), el("span", {}, "Graphics: ", el("b", {}, [i.vendor, i.architecture].filter(Boolean).join(" ") || "detected")), el("span", {}, "Fast 16-bit math: ", el("b", {}, hw.f16 ? "yes" : "no"))); }
    } catch {}
  }
  if (!hw.webgpu) txt.push(el("span", { className: "no" }, "No WebGPU in this browser: models fall back to your CPU, which is much slower, and the large 4-bit/16-bit models will not run. Chrome or Edge is recommended."));
  try { const e = await navigator.storage.estimate(); txt.push(el("span", {}, "Free storage: ", el("b", {}, fmtB(e.quota - e.usage)))); } catch {}
  box.replaceChildren(...txt);
}

/* ---------- catalog + list ---------- */
async function boot() {
  const r = await fetch("hub-catalog.json"); const d = await r.json();
  const seenTask = new Set(Object.keys(TASKS));
  CAT = d.models.filter(m => seenTask.has(m.task) && m.task !== "ours").map(m => {
    if (m.task === "segmentation" && /rmbg|modnet|birefnet|isnet|background/i.test(m.name)) m.task = "background-removal";
    return m;
  }).filter(m => !/(tiny-random|random|dummy|test-|-test|ONNX-MHA|ONNX-GQA|onnx-web|conversational|-optimized)/i.test(m.name) && m.size > 5e5)
    // speech/audio models that need their own runtime are hidden: only these families run here
    .filter(m => !["text-to-speech", "text-to-audio"].includes(m.task) || /^kokoro-82m(-v1\.0)?-onnx$|^mms-tts|speecht5|musicgen/i.test(m.name))
    .filter(m => m.task !== "chat" || (RUNNABLE_CHAT.test(m.name) && !BAD_CHAT.test(m.name)));
  for (const m of CAT) { m.desc = describe(m); if (/musicgen/i.test(m.name)) { m.size = 657e6; m.dtype = "q8"; m.desc = "Makes short music clips from a text description. It runs on your CPU, so a 10-second clip takes a minute or two."; } }
  CAT = [...OURS.map(o => ({ ...o })), ...CAT];
  await probeHW(); await scanCache(); renderAll();
  const p = new URLSearchParams(location.search); if (p.get("task") && TASKS[p.get("task")]) setTask(p.get("task"));
}

function visible() {
  let L = CAT.filter(m => task === "all" || m.task === task);
  if (F.q) { const q = F.q.toLowerCase(); L = L.filter(m => (m.name + " " + m.author + " " + (TASKS[m.task] || [])[0] + " " + (m.desc || "")).toLowerCase().includes(q)); }
  if (F.maxsz) L = L.filter(m => m.size <= F.maxsz * 1e6);
  if (F.onlydl) L = L.filter(m => cached.has(m.id));
  const s = F.sort;
  L.sort((a, b) => ((b.task === "ours") - (a.task === "ours")) || (s === "small" ? a.size - b.size : s === "big" ? b.size - a.size : s === "az" ? a.name.localeCompare(b.name) : (b.downloads - a.downloads)));
  return L;
}

function renderSide() {
  const side = $("#side"); side.replaceChildren();
  const counts = {}; for (const m of CAT) counts[m.task] = (counts[m.task] || 0) + 1;
  const mk = (k, label, n) => { const b = el("button", { className: "tk" + (task === k ? " on" : ""), type: "button" }, label, el("span", {}, n)); b.onclick = () => setTask(k); return b; };
  side.append(mk("all", "All models", CAT.length));
  let g = null;
  for (const [k, [label, group]] of Object.entries(TASKS)) {
    if (!counts[k]) continue;
    if (group !== g) { g = group; side.append(el("h4", {}, g)); }
    side.append(mk(k, label, counts[k]));
  }
}
function setTask(k) { task = k; pageSize = 48; renderSide(); renderList(); window.scrollTo({ top: 0 }); }

function card(m) {
  const dl = cached.get(m.id), ours = m.task === "ours";
  const c = el("div", { className: "mc" + (ours ? " ours" : "") });
  c.append(el("div", { className: "nm" }, m.name), el("div", { className: "au" }, ours ? "Neumann AI" : m.author), el("div", { className: "ds" }, ours ? m.desc : m.desc || ""));
  const meta = el("div", { className: "meta" }, el("span", { className: "tag" }, (TASKS[m.task] || [m.task])[0]), el("span", { className: "tag" }, fmtB(m.size)));
  if (!ours) meta.append(el("span", { className: "tag" }, m.dtype));
  if (m.downloads) meta.append(el("span", { className: "tag", title: "Hugging Face downloads, last 30 days" }, fmtN(m.downloads) + " dl"));
  if (m.license) meta.append(el("span", { className: "tag" }, m.license));
  if (m.multilingual) meta.append(el("span", { className: "tag" }, "multilingual"));
  if (dl) meta.append(el("span", { className: "tag on" }, "Downloaded " + fmtB(dl.bytes)));
  c.append(meta);
  const acts = el("div", { className: "acts" });
  if (ours) {
    acts.append(el("a", { className: "sm", href: m.href, style: "text-decoration:none" }, "Chat with it"));
    if (dl && /^(vesta|athena)-/.test(m.id)) { const del = el("button", { className: "sm ghost danger", type: "button" }, "Delete download"); del.onclick = async () => { del.disabled = true; await deleteModel(m.id); await scanCache(); renderAll(); }; acts.append(del); }
  }
  else {
    const run = el("button", { className: "sm", type: "button" }, dl ? "Run" : "Download and run"); run.onclick = () => openPanel(m); acts.append(run);
    if (dl) { const del = el("button", { className: "sm ghost danger", type: "button" }, "Delete"); del.onclick = async () => { del.disabled = true; await deleteModel(m.id); await scanCache(); renderAll(); }; acts.append(del); }
    acts.append(el("a", { className: "sm ghost", href: "https://huggingface.co/" + m.id, target: "_blank", rel: "noopener", style: "text-decoration:none" }, "Source"));
  }
  c.append(acts); return c;
}

function renderList() {
  const L = visible(), list = $("#list"); list.replaceChildren();
  if (!L.length) { list.append(el("div", { className: "empty" }, F.onlydl ? "Nothing downloaded yet. Pick a model and press Download and run." : "No models match.")); return; }
  const g = el("div", { className: "grid" }); for (const m of L.slice(0, pageSize)) g.append(card(m)); list.append(g);
  if (L.length > pageSize) { const b = el("button", { className: "sm ghost more", type: "button" }, `Show more (${L.length - pageSize} left)`); b.onclick = () => { pageSize += 48; renderList(); }; list.append(b); }
}
function renderStorage() {
  const box = $("#storage"); box.replaceChildren();
  if (!cached.size) return;
  const total = [...cached.values()].reduce((a, b) => a + b.bytes, 0);
  const s = el("div", { className: "stor" });
  const head = el("div", { className: "row" }, el("div", { className: "n" }, el("b", {}, "On this device: "), `${cached.size} model${cached.size > 1 ? "s" : ""}, ${fmtB(total)}`));
  const all = el("button", { className: "sm ghost danger", type: "button" }, "Delete all"); all.onclick = async () => { if (!confirm("Delete every downloaded model from this browser?")) return; await caches.delete(CACHE); await caches.delete(VCACHE); loaded = null; await scanCache(); renderAll(); }; head.append(all);
  const pers = el("button", { className: "sm ghost", type: "button" }, "Keep my models"); pers.title = "Ask the browser not to evict downloaded models"; pers.onclick = async () => { const ok = navigator.storage?.persist ? await navigator.storage.persist() : false; pers.textContent = ok ? "Models are kept" : "Browser declined"; }; head.append(pers);
  s.append(head);
  for (const [id, e] of [...cached].sort((a, b) => b[1].bytes - a[1].bytes)) {
    const r = el("div", { className: "row" }, el("div", { className: "n" }, id), el("div", { className: "s" }, fmtB(e.bytes)));
    const del = el("button", { className: "sm ghost danger", type: "button" }, "Delete"); del.onclick = async () => { del.disabled = true; await deleteModel(id); await scanCache(); renderAll(); }; r.append(del); s.append(r);
  }
  box.append(s);
}
function renderAll() {
  renderSide(); renderStorage(); renderList();
  const dls = CAT.filter(m => m.task !== "ours");
  $("#stats").replaceChildren(el("span", {}, el("b", {}, dls.length), "models"), el("span", {}, el("b", {}, new Set(dls.map(m => m.task)).size), "tasks"), el("span", {}, el("b", {}, fmtB(Math.min(...dls.map(m => m.size)))), "smallest"), el("span", {}, el("b", {}, "0"), "API keys"));
}
$("#q").oninput = e => { F.q = e.target.value.trim(); pageSize = 48; renderList(); };
$("#sort").onchange = e => { F.sort = e.target.value; renderList(); };
$("#maxsz").onchange = e => { F.maxsz = +e.target.value; pageSize = 48; renderList(); };
$("#onlydl").onchange = e => { F.onlydl = e.target.checked; renderList(); };

/* ---------- run panel ---------- */
let loaded = null; // { id, pipe, extra }
async function lib() { if (!T) { T = await import(TJS); T.env.allowLocalModels = false; T.env.useBrowserCache = true; } return T; }
const ov = $("#ov"), pn = $("#pn");
ov.addEventListener("mousedown", e => { if (e.target === ov) closePanel(); });
document.addEventListener("keydown", e => { if (e.key === "Escape") closePanel(); });
let runtimeBroken = false; // after a failed load the in-page runtime can stay in a bad state, so a reload gives the next model a clean start
function closePanel() { const was = ov.classList.contains("open"); ov.classList.remove("open"); pn.replaceChildren(); gen.stop = true; if (was && runtimeBroken) location.reload(); }
const gen = { stop: false };

async function openPanel(m) {
  pn.replaceChildren(); pn.classList.toggle("chatwin", m.task === "chat"); ov.classList.add("open");
  const st = el("div", { className: "st" }), bars = el("div"), body = el("div");
  const x = el("button", { className: "x", type: "button", title: "Close" }, "×"); x.onclick = closePanel;
  pn.append(el("div", { className: "hd" }, el("div", {}, el("h2", {}, m.name), el("small", {}, `${m.id}  ·  ${fmtB(m.size)}  ·  ${m.dtype}${m.license ? "  ·  " + m.license : ""}`)), x), st, bars, body);
  if (!hw.webgpu && /q4|fp16|bnb4/.test(m.dtype)) { st.textContent = "This model needs WebGPU, which this browser does not have. Try Chrome or Edge on a computer with a graphics card."; return; }
  try {
    await ensureLoaded(m, st, bars); bars.replaceChildren();
    st.textContent = (hw.webgpu && loaded?.device !== "wasm" ? "Running on your graphics card (WebGPU)." : "Running on your CPU (WebAssembly), so expect it to be slow.") + " Nothing leaves this tab.";
    await scanCache(); renderStorage(); renderList(); buildUI(m, body);
  } catch (e) {
    console.error(e); bars.replaceChildren(); loaded = null; runtimeBroken = true;
    const raw = String(e.message || e);
    st.textContent = /^\d+$/.test(raw)
      ? "This model could not start. Usually that means it needs more graphics memory than is free right now, or it is a conversion that this browser runtime cannot run. Close other tabs or apps that use the graphics card, or try a smaller model. (Closing this window reloads the page so the next model starts clean.)"
      : "Could not load this model: " + raw + ". Some models need a newer browser or more graphics memory. Try a smaller one. (Closing this window reloads the page so the next model starts clean.)";
  }
}

async function ensureLoaded(m, st, bars) {
  if (loaded && loaded.id === m.id) return;
  if (loaded) { try { await loaded.pipe?.dispose?.(); } catch {} loaded = null; }
  const lb = await lib(); const files = {};
  const prog = p => {
    if (p.status === "progress" && p.total) { files[p.file] = [p.loaded, p.total]; }
    else if (p.status === "done" && files[p.file]) files[p.file][0] = files[p.file][1];
    const rows = Object.entries(files).filter(([, v]) => v[1] > 2e5);
    bars.replaceChildren(...rows.slice(-4).map(([f, [a, b]]) => el("div", { className: "barrow" }, el("span", {}, f.split("/").pop().slice(0, 22)), el("i", { style: `width:${Math.max(2, 220 * a / b)}px` }), `${fmtB(a)} / ${fmtB(b)}`)));
    const tot = Object.values(files).reduce((s, v) => s + v[1], 0), got = Object.values(files).reduce((s, v) => s + v[0], 0);
    if (tot) st.textContent = got >= tot ? "Starting the model..." : `Downloading ${m.name}: ${Math.round(100 * got / tot)}%  (${fmtB(got)} of ${fmtB(tot)})`;
  };
  st.textContent = "Preparing " + m.name + "...";
  const device = hw.webgpu && !/speecht5/i.test(m.name) ? "webgpu" : "wasm";   // SpeechT5 fails on the GPU ("Can't use matmul on the given tensors"), so it runs on the CPU
  const dtype = !hw.webgpu && (m.dtype === "fp32" || m.dtype === "q8") ? m.dtype : m.dtype;
  const opt = { device, dtype: dtype === "fp32" ? undefined : dtype, progress_callback: prog };
  const T_ = { chat: "text-generation", translation: "translation", summarization: "summarization", sentiment: "text-classification", ner: "token-classification", "zero-shot-text": "zero-shot-classification", qa: "question-answering", embeddings: "feature-extraction", "fill-mask": "fill-mask", "speech-to-text": "automatic-speech-recognition", "audio-classification": "audio-classification", "object-detection": "object-detection", depth: "depth-estimation", segmentation: "image-segmentation", "image-classification": "image-classification", upscale: "image-to-image", "zero-shot-image": "zero-shot-image-classification", "find-anything": "zero-shot-object-detection", caption: "image-to-text", "background-removal": "background-removal" };
  if (m.task === "text-to-speech" && /kokoro/i.test(m.name)) {
    const { KokoroTTS } = await import("https://cdn.jsdelivr.net/npm/kokoro-js@1.2.1");
    const tts = await KokoroTTS.from_pretrained(m.id, { dtype: m.dtype === "fp32" ? "fp32" : m.dtype, device, progress_callback: prog });
    loaded = { id: m.id, pipe: tts, kokoro: true }; return;
  }
  if (/musicgen/i.test(m.name)) {   // MusicGen is not a pipeline: load tokenizer + model with the documented per-part precisions (about 660 MB), on the CPU
    const tokenizer = await lb.AutoTokenizer.from_pretrained(m.id, { progress_callback: prog });
    const model = await lb.MusicgenForConditionalGeneration.from_pretrained(m.id, { dtype: { text_encoder: "q8", decoder_model_merged: "q8", encodec_decode: "fp32" }, device: "wasm", progress_callback: prog });
    loaded = { id: m.id, pipe: model, tokenizer, music: true }; return;
  }
  const name = m.task === "text-to-speech" || m.task === "text-to-audio" ? m.task : T_[m.task];
  if (!name) throw new Error("this kind of model is not supported yet");
  const o2 = { ...opt }; if (m.task === "chat" && !hw.webgpu) o2.dtype = o2.dtype || "q8";
  let pipe, firstErr;   // some 16-bit and 4-bit conversions fail to start ("type float16 does not match"); retry with other precisions that exist for this model
  const sizeOf = d => (m.dtypes || []).find(x => x[0] === d)?.[1];
  let first = o2.dtype || "fp32";
  // 4-bit and 16-bit files of encoder-decoder and detection models often crash the runtime ("Aborted", numeric errors): use the plain version when it is a sensible size
  if (/^(q4f16|q4|bnb4|fp16)$/.test(first) && ["summarization", "translation", "find-anything", "caption", "qa", "zero-shot-text"].includes(m.task) && sizeOf("fp32") && sizeOf("fp32") <= 700e6) first = "fp32";
  const tries = [first, ...["fp32", "q8", "uint8", "q4"].filter(d => d !== first && sizeOf(d) && sizeOf(d) < 900e6)];
  for (const d of tries) {
    try { pipe = await lb.pipeline(name, m.id, { ...o2, dtype: d === "fp32" ? undefined : d }); break; }
    catch (e) { firstErr = firstErr || e; const msg = String(e.message || e); if (!/create a session|does not match|expected type|float16/i.test(msg) && !/^\d+$/.test(msg)) throw e; st.textContent = "That precision did not work here, trying another..."; }
  }
  let usedDevice = device;
  if (!pipe && device === "webgpu") {   // the graphics card could not run it (unsupported operator, memory): the CPU is slower but runs almost anything
    for (const d of ["fp32", "q8", "uint8"].filter(d => sizeOf(d) && sizeOf(d) < 900e6)) {
      st.textContent = "The graphics card could not run this model, trying the CPU (slower)...";
      try { pipe = await lb.pipeline(name, m.id, { ...o2, device: "wasm", dtype: d === "fp32" ? undefined : d }); usedDevice = "wasm"; break; } catch {}
    }
  }
  if (!pipe) throw firstErr;
  loaded = { id: m.id, pipe, task: m.task, device: usedDevice };
}

/* ---------- task UIs ---------- */
const readFileURL = f => URL.createObjectURL(f);
async function decodeAudio(file) {
  const buf = await file.arrayBuffer(); const ctx = new AudioContext({ sampleRate: 16000 });
  const a = await ctx.decodeAudioData(buf); await ctx.close();
  return a.getChannelData(0);
}
function imagePicker(parent, onPick) {
  const drop = el("div", { className: "drop" }, "Drop a photo here, or click to choose one"); const inp = el("input", { type: "file", accept: "image/*", hidden: true });
  const prev = el("img", { className: "prev", style: "display:none;max-height:260px" });
  const set = f => { if (!f) return; const u = readFileURL(f); prev.src = u; prev.style.display = "block"; drop.textContent = f.name + " (click to change)"; onPick(u, f); };
  drop.onclick = () => inp.click(); inp.onchange = () => set(inp.files[0]);
  drop.ondragover = e => { e.preventDefault(); drop.classList.add("over"); }; drop.ondragleave = () => drop.classList.remove("over");
  drop.ondrop = e => { e.preventDefault(); drop.classList.remove("over"); set(e.dataTransfer.files[0]); };
  parent.append(drop, inp, prev);
}
function audioPicker(parent, onPick) {
  const drop = el("div", { className: "drop" }, "Drop an audio file here, or click to choose one"); const inp = el("input", { type: "file", accept: "audio/*,video/*", hidden: true });
  drop.onclick = () => inp.click(); inp.onchange = () => { if (inp.files[0]) { drop.textContent = inp.files[0].name; onPick(inp.files[0]); } };
  drop.ondragover = e => { e.preventDefault(); drop.classList.add("over"); }; drop.ondragleave = () => drop.classList.remove("over");
  drop.ondrop = e => { e.preventDefault(); drop.classList.remove("over"); const f = e.dataTransfer.files[0]; if (f) { drop.textContent = f.name; onPick(f); } };
  const mic = el("button", { className: "sm ghost", type: "button", style: "margin-top:8px" }, "Record from microphone"); let rec = null, chunks = [];
  mic.onclick = async () => {
    if (rec) { rec.stop(); return; }
    try { const s = await navigator.mediaDevices.getUserMedia({ audio: true }); rec = new MediaRecorder(s); chunks = []; rec.ondataavailable = e => chunks.push(e.data);
      rec.onstop = () => { s.getTracks().forEach(t => t.stop()); const f = new File(chunks, "recording.webm"); rec = null; mic.textContent = "Record from microphone"; drop.textContent = "Recorded " + Math.round(f.size / 1000) + " KB"; onPick(f); };
      rec.start(); mic.textContent = "Stop recording"; } catch { alert("Microphone access was blocked."); } };
  parent.append(drop, inp, mic);
}
function wavBlob(samples, rate) {
  const n = samples.length, b = new ArrayBuffer(44 + n * 2), v = new DataView(b), w = (o, s) => [...s].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
  w(0, "RIFF"); v.setUint32(4, 36 + n * 2, true); w(8, "WAVEfmt "); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true); v.setUint32(24, rate, true); v.setUint32(28, rate * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true); w(36, "data"); v.setUint32(40, n * 2, true);
  for (let i = 0; i < n; i++) { const s = Math.max(-1, Math.min(1, samples[i])); v.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true); }
  return new Blob([b], { type: "audio/wav" });
}
const COLORS = ["#ff5d5d", "#5db3ff", "#ffd45d", "#6dff8f", "#c77dff", "#ff9f5d", "#5dffe6", "#ff5dc8"];
function drawBoxes(url, boxes, out) {
  const img = new Image(); img.onload = () => { const cv = el("canvas", { width: img.naturalWidth, height: img.naturalHeight }), c = cv.getContext("2d"); c.drawImage(img, 0, 0);
    c.lineWidth = Math.max(2, img.naturalWidth / 300); c.font = `${Math.max(12, img.naturalWidth / 45)}px sans-serif`;
    boxes.forEach((b, i) => { const col = COLORS[i % COLORS.length], { xmin, ymin, xmax, ymax } = b.box; c.strokeStyle = col; c.strokeRect(xmin, ymin, xmax - xmin, ymax - ymin); const t = `${b.label} ${(b.score * 100).toFixed(0)}%`; const tw = c.measureText(t).width; c.fillStyle = col; c.fillRect(xmin, ymin - parseInt(c.font) - 4, tw + 8, parseInt(c.font) + 4); c.fillStyle = "#000"; c.fillText(t, xmin + 4, ymin - 5); });
    out.append(cv); }; img.src = url;
}
const rawToCanvas = r => { const cv = r.toCanvas ? r.toCanvas() : null; return cv; };

function buildUI(m, body) {
  const P = loaded.pipe, k = m.task; let imgURL = null, audioFile = null;
  const out = el("div", { className: "out" }), status = t => { out.replaceChildren(t); };
  const go = el("button", { className: "sm", type: "button", style: "margin-top:10px" }, "Run");
  const run = fn => async () => { go.disabled = true; out.replaceChildren("Working..."); gen.stop = false; try { await fn(); } catch (e) { console.error(e); out.replaceChildren("Error: " + (e.message || e)); } go.disabled = false; };
  const ta = (ph, val = "", rows = 3) => el("textarea", { placeholder: ph, rows, value: val });
  const put = (...n) => body.append(...n);

  if (k === "chat") {
    const log = el("div", { className: "chatlog" }), ta1 = ta("Message " + m.name.replace(/^.*\//, ""), "", 1), send = el("button", { className: "sendbtn", type: "button", title: "Send" }, "↑"), stop = el("button", { className: "sm ghost stopbtn", type: "button", style: "display:none" }, "Stop"), clear = el("button", { className: "sm ghost", type: "button" }, "New chat");
    const hasTpl = !!P.tokenizer?.chat_template; let hist = [];
    const sys = el("input", { type: "text", value: "You are a helpful, honest assistant. Keep answers short and clear.", placeholder: "System prompt" });
    // reasoning models write <think>...</think> before the answer: keep it out of the way (collapsed), and let Qwen3 skip it entirely
    const canToggle = /qwen3/i.test(m.name) && hasTpl, think = el("input", { type: "checkbox" });
    const opts = el("details", { className: "copts" }, el("summary", {}, "Chat settings"), hasTpl ? el("label", { className: "f" }, "System prompt") : "", hasTpl ? sys : "", canToggle ? el("label", { className: "f", style: "cursor:pointer" }, think, " Let the model think first (slower, sometimes better answers)") : "");
    const hello = el("div", { className: "chello" }, el("h3", {}, "Say hi to " + m.name.replace(/^.*\//, "")), el("p", {}, "Runs on your device. Nothing you type leaves this tab."), el("div", { className: "chips" }));
    for (const q of ["Hello! What can you do?", "Explain gravity to a 5 year old", "Write a short poem about the sea", "Give me three study tips"]) { const c = el("button", { className: "chip", type: "button" }, q); c.onclick = () => { ta1.value = q; doSend(); }; hello.lastChild.append(c); }
    log.append(hello);
    put(el("div", { className: "chatbar" }, opts, clear), log, el("div", { className: "composer2" }, ta1, stop, send));
    const render = (box, text) => {
      const open = text.indexOf("<think>"), close = text.indexOf("</think>");
      if (open < 0 && close < 0) { box.textContent = text; return; }
      const thinkText = close >= 0 ? text.slice(open >= 0 ? open + 7 : 0, close) : text.slice(open + 7), answer = close >= 0 ? text.slice(close + 8) : "";
      if (close >= 0 && !thinkText.trim()) { box.textContent = answer.trim(); return; }
      const wasOpen = box.querySelector("details")?.open;
      const d = el("details", { style: "margin-bottom:8px;color:var(--mute);font-size:13.5px" }, el("summary", { style: "cursor:pointer" }, close >= 0 ? "Thinking (hidden by default, click to read)" : "Thinking..."), el("div", { style: "white-space:pre-wrap;margin-top:6px" }, thinkText.trim()));
      if (wasOpen) d.open = true;
      box.replaceChildren(d, el("div", {}, answer.trim()));
    };
    const add = (w, t) => { hello.remove(); const u = w === "You", d = el("div", { className: "m " + (u ? "u" : "a") }, u ? "" : el("div", { className: "av" }, w.replace(/^.*\//, "").slice(0, 1).toUpperCase()), el("div", { className: "mcc" }, u ? "" : el("div", { className: "w" }, w.replace(/^.*\//, "")), el("div", { className: "b" }, t))); log.append(d); log.scrollTop = log.scrollHeight; return d.querySelector(".b"); };
    const doSend = async () => {
      const t = ta1.value.trim(); if (!t || send.disabled) return; ta1.value = ""; send.disabled = true; stop.style.display = ""; gen.stop = false; add("You", t); const b = add(m.name, "..."); b.classList.add("typing"); let acc = "";
      try {
        const { TextStreamer, InterruptableStoppingCriteria } = T; const sc = new InterruptableStoppingCriteria(); stop.onclick = () => { gen.stop = true; sc.interrupt(); };
        let input; if (hasTpl) { hist.push({ role: "user", content: t }); input = [{ role: "system", content: sys.value }, ...hist.slice(-12)]; } else input = t;
        if (canToggle && !think.checked) input = P.tokenizer.apply_chat_template(input, { add_generation_prompt: true, tokenize: false, enable_thinking: false });
        const streamer = new TextStreamer(P.tokenizer, { skip_prompt: true, skip_special_tokens: true, callback_function: s => { acc += s.replace(/<\|(im_end|endoftext|end_of_text|eot_id|end)\|>|<\|im_start\|>/g, ""); render(b, acc); log.scrollTop = log.scrollHeight; } });
        await P(input, { max_new_tokens: think.checked || /deepseek-r1/i.test(m.name) ? 1200 : 400, do_sample: true, temperature: 0.7, top_p: 0.9, repetition_penalty: 1.1, streamer, stopping_criteria: sc });
        if (hasTpl) hist.push({ role: "assistant", content: acc.replace(/<think>[\s\S]*?<\/think>/g, "").trim() });
      } catch (e) { render(b, acc); b.append("\n[Error: " + (e.message || e) + "]"); }
      b.classList.remove("typing"); send.disabled = false; stop.style.display = "none"; ta1.focus();
    };
    send.onclick = doSend; ta1.oninput = () => { ta1.style.height = "auto"; ta1.style.height = Math.min(ta1.scrollHeight, 140) + "px"; }; ta1.onkeydown = e => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); doSend(); } }; clear.onclick = () => { hist = []; log.replaceChildren(hello); };
    ta1.focus(); return;
  }
  if (k === "translation") {
    const i = ta("Text to translate", "Hello, how are you today?"); const nl = /nllb|m2m/i.test(m.name), nllb = /nllb/i.test(m.name);
    const s = el("input", { type: "text", value: nllb ? "eng_Latn" : "en" }), d = el("input", { type: "text", value: nllb ? "spa_Latn" : "es" });
    put(i); if (nl) put(el("label", { className: "f" }, nllb ? "From (NLLB code, for example eng_Latn)" : "From (language code, for example en)"), s, el("label", { className: "f" }, nllb ? "To (for example fra_Latn, deu_Latn, zho_Hans)" : "To (for example fr, de, zh)"), d); else put(el("div", { className: "st" }, "This model translates in one fixed direction. Check its name, for example opus-mt-en-es means English to Spanish."));
    go.onclick = run(async () => { const r = await P(i.value, nl ? { src_lang: s.value, tgt_lang: d.value, max_new_tokens: 300 } : { max_new_tokens: 300 }); status(r[0].translation_text); }); put(go, out); return;
  }
  if (k === "summarization") { const i = ta("Paste a long text", "", 8); put(i); go.onclick = run(async () => { const r = await P(i.value, { max_new_tokens: 140, min_length: 20 }); status(r[0].summary_text); }); put(go, out); return; }
  if (k === "sentiment") { const i = ta("Type some text", "I really loved this film, the ending was wonderful."); put(i); go.onclick = run(async () => { const r = await P(i.value, { top_k: 5 }); out.replaceChildren(...[].concat(r).flat().map(x => el("div", { className: "barrow" }, el("span", {}, x.label), el("i", { style: `width:${Math.max(3, 260 * x.score)}px` }), (x.score * 100).toFixed(1) + "%"))); }); put(go, out); return; }
  if (k === "ner") { const i = ta("Type some text", "Marie Curie worked in Paris at the University of Sorbonne."); put(i); go.onclick = run(async () => { const r = await P(i.value); out.replaceChildren(r.length ? r.map(x => `${x.word}  →  ${x.entity}  (${(x.score * 100).toFixed(0)}%)`).join("\n") : "No entities found."); }); put(go, out); return; }
  if (k === "zero-shot-text") { const i = ta("Text to classify", "The new graphics card renders games twice as fast."), l = el("input", { type: "text", value: "technology, sports, cooking, politics" }); put(i, el("label", { className: "f" }, "Your labels, separated by commas"), l); go.onclick = run(async () => { const r = await P(i.value, l.value.split(",").map(s => s.trim()).filter(Boolean)); out.replaceChildren(...r.labels.map((lab, n) => el("div", { className: "barrow" }, el("span", {}, lab), el("i", { style: `width:${Math.max(3, 260 * r.scores[n])}px` }), (r.scores[n] * 100).toFixed(1) + "%"))); }); put(go, out); return; }
  if (k === "qa") { const c = ta("Context passage", "The Eiffel Tower is in Paris, France. It was finished in 1889 and is about 330 meters tall.", 5), q = el("input", { type: "text", value: "How tall is the Eiffel Tower?" }); put(el("label", { className: "f" }, "Passage"), c, el("label", { className: "f" }, "Question"), q); go.onclick = run(async () => { const r = await P(q.value, c.value); status(r.answer + `\n\nconfidence ${(r.score * 100).toFixed(0)}%`); }); put(go, out); return; }
  if (k === "embeddings") { const a = ta("Sentence A", "A cat sits on the sofa.", 2), b = ta("Sentence B", "A kitten is resting on the couch.", 2); put(a, b); go.onclick = run(async () => { const e = await P([a.value, b.value], { pooling: "mean", normalize: true }); const [x, y] = e.tolist(); const cos = x.reduce((s, v, i) => s + v * y[i], 0); status(`Cosine similarity: ${cos.toFixed(3)}  (1 means the same meaning, 0 unrelated)\nVector size: ${x.length}\nFirst values of A: ${x.slice(0, 6).map(v => v.toFixed(3)).join(", ")}`); }); put(go, out); return; }
  if (k === "fill-mask") { const mt = P.tokenizer.mask_token || "[MASK]"; const i = ta("Text with a mask", `Paris is the ${mt} of France.`); put(el("div", { className: "st" }, "Use the mask token " + mt + " where a word is missing."), i); go.onclick = run(async () => { const r = await P(i.value, { top_k: 5 }); out.replaceChildren(...r.map(x => el("div", { className: "barrow" }, el("span", {}, x.token_str), el("i", { style: `width:${Math.max(3, 260 * x.score)}px` }), (x.score * 100).toFixed(1) + "%"))); }); put(go, out); return; }
  if (k === "speech-to-text") { audioPicker(body, f => audioFile = f); go.onclick = run(async () => { if (!audioFile) throw new Error("choose or record some audio first"); const a = await decodeAudio(audioFile); const multi = !/\.en$|-en$/i.test(m.name); const r = await P(a, { chunk_length_s: 30, stride_length_s: 5, ...(multi ? { task: "transcribe" } : {}) }); status(r.text.trim() || "(no speech found)"); }); put(go, out); return; }
  if (k === "audio-classification") { audioPicker(body, f => audioFile = f); go.onclick = run(async () => { if (!audioFile) throw new Error("choose or record some audio first"); const r = await P(await decodeAudio(audioFile), { top_k: 5 }); out.replaceChildren(...r.map(x => el("div", { className: "barrow" }, el("span", {}, x.label), el("i", { style: `width:${Math.max(3, 260 * x.score)}px` }), (x.score * 100).toFixed(1) + "%"))); }); put(go, out); return; }
  if (loaded.music) {
    const i = ta("Describe the music", "A calm piano melody with soft strings", 2), len = el("select", { style: "margin-top:8px;background:var(--panel);color:#fff;border:1px solid var(--line2);border-radius:10px;padding:8px" }, el("option", { value: 256 }, "About 5 seconds"), el("option", { value: 512, selected: true }, "About 10 seconds"), el("option", { value: 768 }, "About 15 seconds"));
    put(el("div", { className: "st" }, "Runs on your CPU, so it is slow: a 10-second clip can take a minute or two. Keep this tab open while it works."), i, len);
    go.textContent = "Make music";
    go.onclick = run(async () => {
      const inputs = loaded.tokenizer(i.value);
      const audio = await P.generate({ ...inputs, max_new_tokens: +len.value, do_sample: true, guidance_scale: 3 });
      const rate = P.config?.audio_encoder?.sampling_rate || 32000;
      const url = URL.createObjectURL(wavBlob(audio.data, rate)); const au = el("audio", { controls: true, src: url, style: "width:100%" });
      out.replaceChildren(au, el("a", { className: "sm ghost", href: url, download: "music.wav", style: "text-decoration:none;display:inline-block;margin-top:8px" }, "Save as .wav")); au.play().catch(() => {});
    }); put(go, out); return;
  }
  if (k === "text-to-speech" || k === "text-to-audio") {
    const i = ta("Text to speak", k === "text-to-audio" ? "A calm piano melody" : "Hello! This voice is running on your own computer.", 3); put(i);
    let voice = null; if (loaded.kokoro) { voice = el("select", { style: "margin-top:8px;background:var(--panel);color:#fff;border:1px solid var(--line2);border-radius:10px;padding:8px" }); const vs = loaded.pipe.list_voices ? Object.keys(loaded.pipe.voices || {}) : []; for (const v of (vs.length ? vs : ["af_heart", "af_bella", "am_michael", "bf_emma", "bm_george"])) voice.append(el("option", { value: v }, v)); put(el("label", { className: "f" }, "Voice"), voice); }
    go.onclick = run(async () => {
      let audio, rate;
      if (loaded.kokoro) { const r = await loaded.pipe.generate(i.value, { voice: voice.value }); audio = r.audio; rate = r.sampling_rate; }
      else { const opt = /speecht5/i.test(m.name) ? { speaker_embeddings: "https://huggingface.co/datasets/Xenova/transformers.js-docs/resolve/main/speaker_embeddings.bin" } : {}; const r = await P(i.value, opt); audio = r.audio; rate = r.sampling_rate; }
      const url = URL.createObjectURL(wavBlob(audio, rate)); const au = el("audio", { controls: true, src: url, style: "width:100%" }); const dl = el("a", { className: "sm ghost", href: url, download: "speech.wav", style: "text-decoration:none;display:inline-block;margin-top:8px" }, "Save as .wav"); out.replaceChildren(au, dl); au.play().catch(() => {});
    }); put(go, out); return;
  }
  // image tasks
  imagePicker(body, u => imgURL = u);
  const need = () => { if (!imgURL) throw new Error("choose a photo first"); };
  if (k === "object-detection") { go.onclick = run(async () => { need(); const r = await P(imgURL, { threshold: 0.5, percentage: false }); out.replaceChildren(r.length ? r.length + " objects found" : "Nothing found above 50% confidence."); drawBoxes(imgURL, r, out); }); }
  else if (k === "find-anything") { const l = el("input", { type: "text", value: "a person, a dog, a cup" }); put(el("label", { className: "f" }, "What to look for, separated by commas"), l); go.onclick = run(async () => { need(); const r = await P(imgURL, l.value.split(",").map(s => s.trim()).filter(Boolean), { threshold: 0.15, percentage: false }); out.replaceChildren(r.length ? r.length + " found" : "Nothing found."); drawBoxes(imgURL, r, out); }); }
  else if (k === "image-classification") { go.onclick = run(async () => { need(); const r = await P(imgURL, { top_k: 5 }); out.replaceChildren(...r.map(x => el("div", { className: "barrow" }, el("span", {}, x.label.slice(0, 28)), el("i", { style: `width:${Math.max(3, 260 * x.score)}px` }), (x.score * 100).toFixed(1) + "%"))); }); }
  else if (k === "zero-shot-image") { const l = el("input", { type: "text", value: "a photo of a cat, a photo of a dog, a photo of a car" }); put(el("label", { className: "f" }, "Your labels, separated by commas"), l); go.onclick = run(async () => { need(); const r = await P(imgURL, l.value.split(",").map(s => s.trim()).filter(Boolean)); out.replaceChildren(...r.map(x => el("div", { className: "barrow" }, el("span", {}, x.label.slice(0, 28)), el("i", { style: `width:${Math.max(3, 260 * x.score)}px` }), (x.score * 100).toFixed(1) + "%"))); }); }
  else if (k === "caption") { go.onclick = run(async () => { need(); const r = await P(imgURL, { max_new_tokens: 60 }); status(r[0].generated_text); }); }
  else if (k === "depth") { go.onclick = run(async () => { need(); const r = await P(imgURL); const cv = r.depth.toCanvas(); out.replaceChildren(el("div", {}, "Brighter means closer.")); out.append(cv); cv.style.maxWidth = "100%"; }); }
  else if (k === "segmentation") { go.onclick = run(async () => { need(); const r = await P(imgURL); out.replaceChildren(r.map(x => x.label).join(", ") || "Nothing found."); const img = new Image(); img.onload = () => { const cv = el("canvas", { width: img.naturalWidth, height: img.naturalHeight }), c = cv.getContext("2d"); c.drawImage(img, 0, 0); r.forEach((seg, n) => { const mk = seg.mask, col = COLORS[n % COLORS.length]; const tmp = el("canvas", { width: mk.width, height: mk.height }), tc = tmp.getContext("2d"), id = tc.createImageData(mk.width, mk.height); const rr = parseInt(col.slice(1, 3), 16), gg = parseInt(col.slice(3, 5), 16), bb = parseInt(col.slice(5, 7), 16); for (let p = 0; p < mk.width * mk.height; p++) { const v = mk.data[p * mk.channels]; id.data[p * 4] = rr; id.data[p * 4 + 1] = gg; id.data[p * 4 + 2] = bb; id.data[p * 4 + 3] = v > 127 ? 130 : 0; } tc.putImageData(id, 0, 0); c.drawImage(tmp, 0, 0, cv.width, cv.height); }); out.append(cv); }; img.src = imgURL; }); }
  else if (k === "background-removal") { go.onclick = run(async () => { need(); const r = await P(imgURL); const im = Array.isArray(r) ? r[0] : r; const cv = im.toCanvas(); cv.style.maxWidth = "100%"; const sv = el("a", { className: "sm ghost", style: "text-decoration:none;display:inline-block;margin-top:8px", href: "#" }, "Save as PNG"); sv.onclick = e => { e.preventDefault(); const a = el("a", { href: cv.toDataURL("image/png"), download: "cutout.png" }); a.click(); }; out.replaceChildren(cv, sv); cv.style.background = "repeating-conic-gradient(#222 0% 25%, #333 0% 50%) 50% / 20px 20px"; }); }
  else if (k === "upscale") { go.onclick = run(async () => { need(); const r = await P(imgURL); const im = Array.isArray(r) ? r[0] : r; const cv = im.toCanvas(); cv.style.maxWidth = "100%"; const sv = el("a", { className: "sm ghost", style: "text-decoration:none;display:inline-block;margin-top:8px", href: "#" }, "Save as PNG"); sv.onclick = e => { e.preventDefault(); el("a", { href: cv.toDataURL("image/png"), download: "upscaled.png" }).click(); }; out.replaceChildren(`${cv.width} × ${cv.height} pixels`, cv, sv); }); }
  put(go, out);
}

boot().catch(e => { console.error(e); $("#list").replaceChildren(el("div", { className: "empty" }, "Could not load the model catalog: " + e.message)); });
