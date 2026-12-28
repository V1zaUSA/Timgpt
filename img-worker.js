// Переводит описание и рисует картинки на видеокарте телефона (SDXS-512)
// Режимы расчёта: на некоторых телефонах видеокарта считает с ошибками и вместо картинки выходит «каша»
const MODES = [
  { version: '1.31.1' },                 // самый быстрый
  { version: '1.31.1', safe: true },     // без спорных ускорений, проявка на процессоре
  { version: '1.28.1', safe: true },     // то же на предыдущей версии движка
];
const TF = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.2.0';
const REPO = 'https://huggingface.co/FraserB-dev/sdxs-512-dreamshaper-onnx/resolve/main/';
const say = status => self.postMessage({ status });

// Точный перевод отдельной моделью-переводчиком (ничего не придумывает от себя)
async function translate(text) {
  const { pipeline } = await import(TF);
  say('Перевожу описание…');
  const translator = await pipeline('translation', 'Xenova/opus-mt-ru-en', {
    device: 'wasm', dtype: 'q8',
    progress_callback: p => p.status === 'progress' && say(`Скачиваю переводчик: ${Math.round(p.progress)}%`),
  });
  const [result] = await translator(text, { max_new_tokens: 90 });
  await translator.dispose();
  return result.translation_text.trim();
}

// Скачивает файл модели один раз и хранит его на телефоне
async function model(path, name) {
  const cache = await caches.open('mini-ai-img');
  let res = await cache.match(REPO + path);
  if (!res) {
    const net = await fetch(REPO + path);
    if (!net.ok) throw new Error('не скачалась модель (' + net.status + ')');
    const total = Number(net.headers.get('content-length')) || 0;
    let loaded = 0, shown = -1;
    const counter = new TransformStream({
      transform(chunk, out) {
        loaded += chunk.byteLength;
        const p = total ? Math.round(loaded / total * 100) : 0;
        if (p !== shown) say(`Скачиваю ${name}: ${shown = p}%`);
        out.enqueue(chunk);
      },
    });
    await cache.put(REPO + path, new Response(net.body.pipeThrough(counter)));
    res = await cache.match(REPO + path);
  }
  return new Uint8Array(await res.arrayBuffer());
}

// Похоже ли это на «кашу»: пустой кадр или соседние точки почти не связаны между собой (часто полосами)
function broken({ data }) {
  const gray = Float32Array.from({ length: 512 * 512 }, (_, i) => (data[i * 4] + data[i * 4 + 1] + data[i * 4 + 2]) / 3);
  const mean = gray.reduce((a, v) => a + v, 0) / gray.length;
  const spread = gray.reduce((a, v) => a + (v - mean) ** 2, 0) / gray.length;
  if (spread < 4) return true;
  let dx = 0, dy = 0;
  for (let i = 0; i < gray.length; i++) {
    if (i % 512) dx += (gray[i] - gray[i - 1]) ** 2;
    if (i >= 512) dy += (gray[i] - gray[i - 512]) ** 2;
  }
  const h = 1 - dx / (511 * 512 * 2 * spread), v = 1 - dy / (511 * 512 * 2 * spread);
  return Math.min(h, v) < 0.6 || (Math.min(h, v) < 0.86 && Math.abs(h - v) > 0.1);
}

async function paint(prompt, count, mode, last) {
  const adapter = navigator.gpu && await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('этот браузер не даёт доступ к видеокарте (нет WebGPU)');
  const gpu = [adapter.info?.vendor, adapter.info?.architecture].filter(Boolean).join(' ');
  const { version, safe } = MODES[mode];
  if (safe && self.GPUAdapter) {
    // не просим у видеокарты «подгруппы»: на части мобильных чипов они считают неверно
    const request = GPUAdapter.prototype.requestDevice;
    GPUAdapter.prototype.requestDevice = function (options = {}) {
      const requiredFeatures = [...(options.requiredFeatures || [])].filter(f => !f.includes('subgroup'));
      return request.call(this, { ...options, requiredFeatures });
    };
  }
  say('Готовлю генератор…');
  const dist = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${version}/dist/`;
  const ort = await import(dist + 'ort.webgpu.min.mjs');
  ort.env.wasm.wasmPaths = dist;
  ort.env.wasm.numThreads = 1;
  const { AutoTokenizer } = await import(TF);
  const tokenizer = await AutoTokenizer.from_pretrained('Xenova/clip-vit-large-patch14');
  let ids = tokenizer.encode(prompt);
  if (ids.length > 77) ids = [...ids.slice(0, 76), 49407];
  while (ids.length < 77) ids.push(49407);

  // Модели загружаются по очереди, чтобы хватило памяти
  async function open(path, name, cpu) {
    const bytes = await model(path, name);
    say(`Рисую: ${name}…`);
    const device = safe ? { name: 'webgpu', preferredLayout: 'NCHW' } : 'webgpu';
    return ort.InferenceSession.create(bytes, { executionProviders: [cpu ? 'wasm' : device], graphOptimizationLevel: safe ? 'basic' : 'all' });
  }
  const run = async (session, feeds, output) => (await session.run(feeds))[output].getData();

  let session = await open('text_encoder/model.onnx', 'разбор описания');
  const text = await run(session, { input_ids: new ort.Tensor('int32', Int32Array.from(ids), [1, 77]) }, 'last_hidden_state');
  await session.release();

  const sigma = 14.6146, shape = [1, 4, 64, 64], latents = [];
  session = await open('unet/model.onnx', 'картинка');
  for (let k = 0; k < count; k++) {
    say(`Рисую вариант ${k + 1} из ${count}…`);
    const noise = Float32Array.from({ length: 4 * 64 * 64 }, () =>
      sigma * Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random()));
    const eps = await run(session, {
      sample: new ort.Tensor('float32', noise.map(v => v / Math.sqrt(sigma * sigma + 1)), shape),
      timestep: new ort.Tensor('int64', BigInt64Array.from([999n]), [1]),
      encoder_hidden_states: new ort.Tensor('float32', text, [1, 77, 768]),
    }, 'out_sample');
    latents.push(noise.map((v, i) => v - sigma * eps[i]));
  }
  await session.release();

  const images = [];
  session = await open('vae_decoder/model.onnx', 'проявка', safe);
  let bad = false;
  for (const latent of latents) {
    const rgb = await run(session, { latent_sample: new ort.Tensor('float32', latent, shape) }, 'sample');
    const img = new ImageData(512, 512), n = 512 * 512;
    for (let i = 0; i < n; i++) {
      for (let c = 0; c < 3; c++) img.data[i * 4 + c] = (rgb[c * n + i] / 2 + 0.5) * 255;
      img.data[i * 4 + 3] = 255;
    }
    bad = broken(img);
    if (bad && !last) break; // дальше нет смысла, пробуем другой режим
    const canvas = new OffscreenCanvas(512, 512);
    canvas.getContext('2d').putImageData(img, 0, 0);
    images.push(await canvas.convertToBlob({ type: 'image/png' }));
  }
  await session.release();
  return { images, bad, gpu };
}

self.onmessage = async ({ data }) => {
  try {
    if (data.translate) self.postMessage({ english: await translate(data.translate) });
    else self.postMessage(await paint(data.prompt, data.count, data.mode, data.last));
  } catch (e) {
    self.postMessage({ error: e?.message || String(e) });
  }
};
