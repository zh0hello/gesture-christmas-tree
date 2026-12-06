// On-device ASR worker: Whisper via transformers.js, off the main thread.
const cache = {};
const origFetch = self.fetch.bind(self);
function isPart(u){ return /\.b64\.\d+$/.test(u); }
function needs(u){ return /assets\/ort\/[^?]+\.wasm$/.test(u) && !isPart(u); }
async function assemble(u){
  if (cache[u]) return cache[u].slice(0);
  const chunks = []; let total = 0;
  for (let i = 0;; i++){
    const r = await origFetch(u + '.b64.' + i);
    if (!r.ok) break;
    const t = await r.text();
    const bin = atob(t.trim());
    const arr = new Uint8Array(bin.length);
    for (let j = 0; j < bin.length; j++) arr[j] = bin.charCodeAt(j);
    chunks.push(arr); total += arr.length;
  }
  if (!chunks.length) return null;
  const out = new Uint8Array(total); let off = 0;
  chunks.forEach(c => { out.set(c, off); off += c.length; });
  cache[u] = out;
  return out.slice(0);
}
self.fetch = async function(input, init){
  const u = typeof input === 'string' ? input : (input && input.url) || '';
  const path = u.split('?')[0];
  if (needs(path)){
    const bytes = await assemble(path);
    if (bytes) return new Response(bytes, { status: 200, headers: { 'Content-Type': 'application/wasm', 'Content-Length': String(bytes.length) } });
  }
  return origFetch(input, init);
};

let transcriber = null;
let busy = false;

async function init(){
  const T = await import('https://zh0hello.github.io/gesture-christmas-tree/teleprompter/assets/transformers.min.js');
  const pipeline = T.pipeline || (T.default && T.default.pipeline);
  const env = T.env || (T.default && T.default.env);
  if (typeof pipeline !== 'function') throw new Error('transformers module missing pipeline');
  env.allowRemoteModels = true;
  env.allowLocalModels = false;
  env.useBrowserCache = true;
  const ORT_BASE = 'https://zh0hello.github.io/gesture-christmas-tree/teleprompter/assets/ort/';
  env.backends.onnx.wasm.wasmPaths = {
    'ort-wasm-simd.wasm': ORT_BASE + 'ort-wasm-simd.wasm',
    'ort-wasm.wasm': ORT_BASE + 'ort-wasm.wasm',
    'ort-wasm-simd-threaded.wasm': ORT_BASE + 'ort-wasm-simd.wasm',
    'ort-wasm-threaded.wasm': ORT_BASE + 'ort-wasm.wasm'
  };
  env.backends.onnx.wasm.numThreads = 1;
  env.backends.onnx.wasm.proxy = false;
  const progress = (p) => {
    if (p && p.status === 'progress' && typeof p.progress === 'number'){
      self.postMessage({ type: 'progress', pct: Math.round(p.progress) });
    }
  };
  const hosts = ['https://hf-mirror.com', 'https://huggingface.co'];
  let lastErr = null;
  for (let attempt = 0; attempt < 2 && !transcriber; attempt++){
    for (const host of hosts){
      env.remoteHost = host;
      try {
        transcriber = await pipeline('automatic-speech-recognition', 'Xenova/whisper-base', { quantized: true, progress_callback: progress });
        lastErr = null;
        break;
      } catch (e){ lastErr = e; transcriber = null; }
    }
    if (!transcriber && attempt === 0){
      // Poisoned cache recovery: clear transformers cache and retry once.
      try { if (self.caches) await self.caches.delete('transformers-cache'); } catch (e){}
    }
  }
  if (!transcriber){
    let diag = '';
    for (const h of ['https://hf-mirror.com', 'https://huggingface.co']){
      try {
        const r = await origFetch(h + '/Xenova/whisper-base/resolve/main/config.json');
        const j = await r.json();
        diag += ' [' + h.split('//')[1] + ' type=' + j.model_type + ' arch=' + JSON.stringify(j.architectures) + ']';
      } catch (e){ diag += ' [' + h.split('//')[1] + ' fail]'; }
    }
    try {
      const w = await self.fetch('https://zh0hello.github.io/gesture-christmas-tree/teleprompter/assets/ort/ort-wasm-simd.wasm');
      const buf = await w.arrayBuffer();
      diag += ' [wasm ' + w.status + ' ' + buf.byteLength + 'B]';
    } catch (e){ diag += ' [wasm fail]'; }
    throw new Error(String(lastErr && lastErr.message || lastErr) + diag);
  }
  self.postMessage({ type: 'ready' });
}

self.onmessage = async (e) => {
  const m = e.data || {};
  if (m.type === 'init'){
    try { await init(); }
    catch (err){ self.postMessage({ type: 'error', stage: '模型加载', message: String(err && err.message || err).slice(0, 200) }); }
    return;
  }
  if (m.type === 'audio'){
    if (!transcriber || busy) return;
    busy = true;
    try {
      const out = await transcriber(m.audio, { language: 'chinese', task: 'transcribe' });
      self.postMessage({ type: 'result', id: m.id, text: (out && out.text) || '' });
    } catch (err){
      self.postMessage({ type: 'error', stage: '推理', message: String(err && err.message || err).slice(0, 200) });
    } finally { busy = false; }
  }
};
