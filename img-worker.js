// Переводит описание и рисует картинки на видеокарте телефона (SDXS-512)
const ORT = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';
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

async function paint(prompt, count) {
  if (!navigator.gpu || !await navigator.gpu.requestAdapter()) throw new Error('этот браузер не даёт доступ к видеокарте (нет WebGPU)');
  say('Готовлю генератор…');
  const ort = await import(ORT + 'ort.webgpu.min.mjs');
  ort.env.wasm.wasmPaths = ORT;
  ort.env.wasm.numThreads = 1;
  const { AutoTokenizer } = await import(TF);
  const tokenizer = await AutoTokenizer.from_pretrained('Xenova/clip-vit-large-patch14');
  let ids = tokenizer.encode(prompt);
  if (ids.length > 77) ids = [...ids.slice(0, 76), 49407];
  while (ids.length < 77) ids.push(49407);

  // Модели загружаются по очереди, чтобы хватило памяти
  async function open(path, name) {
    const bytes = await model(path, name);
    say(`Рисую: ${name}…`);
    return ort.InferenceSession.create(bytes, { executionProviders: ['webgpu'] });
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
  session = await open('vae_decoder/model.onnx', 'проявка');
  for (const latent of latents) {
    const rgb = await run(session, { latent_sample: new ort.Tensor('float32', latent, shape) }, 'sample');
    const img = new ImageData(512, 512), n = 512 * 512;
    for (let i = 0; i < n; i++) {
      for (let c = 0; c < 3; c++) img.data[i * 4 + c] = (rgb[c * n + i] / 2 + 0.5) * 255;
      img.data[i * 4 + 3] = 255;
    }
    const canvas = new OffscreenCanvas(512, 512);
    canvas.getContext('2d').putImageData(img, 0, 0);
    images.push(await canvas.convertToBlob({ type: 'image/png' }));
  }
  await session.release();
  return images;
}

self.onmessage = async ({ data }) => {
  try {
    if (data.translate) self.postMessage({ english: await translate(data.translate) });
    else self.postMessage({ images: await paint(data.prompt, data.count) });
  } catch (e) {
    self.postMessage({ error: e?.message || String(e) });
  }
};
