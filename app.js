const WLLAMA = 'https://cdn.jsdelivr.net/npm/@wllama/wllama@4.0.0/esm';
const MODELS = {
  '0.8B': 'https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-Q4_K_M.gguf',
  '2B': 'https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-Q4_K_M.gguf',
  '4B': 'https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-Q4_K_M.gguf',
};
const system = () => 'Ты внимательный и точный помощник. Сначала пойми, что именно спрашивают, и отвечай ровно на это, на языке пользователя. ' +
  'Не выдумывай факты: если не знаешь, так и скажи. Сегодня ' + new Date().toLocaleDateString('ru-RU', { day: 'numeric', month: 'long', year: 'numeric' }) + '.';
const $ = id => document.getElementById(id);
const status = t => {
  $('status').textContent = t;
  const p = t.match(/(\d+)%/); // полоса загрузки
  $('bar').style.width = p ? p[1] + '%' : '0';
};

let llm = null, stt = null, abort = null, busy = false, thinking = false, speaking = true;
let voiceMode = false, stopRec = null;
let drawing = false, loaded = null, attachment = null, lastImage = null, vision = false;
let history = [];
try { history = JSON.parse(localStorage.getItem('history')) || []; } catch {}

// Изоляция страницы нужна для работы на нескольких ядрах процессора
if ('serviceWorker' in navigator) {
  navigator.serviceWorker.register('sw.js').then(() => navigator.serviceWorker.ready).then(() => {
    let tried = false;
    try { tried = !!sessionStorage.getItem('coi'); sessionStorage.setItem('coi', '1'); } catch { tried = true; }
    if (!window.crossOriginIsolated && !tried) location.reload();
  }).catch(e => status('Офлайн-режим недоступен: ' + e.message));
}

function bubble(role, content = '') {
  const el = document.createElement('div');
  el.className = 'msg ' + role;
  el.textContent = content;
  $('chat').append(el);
  $('chat').scrollTop = 1e9;
  return el;
}

const save = () => { try { localStorage.setItem('history', JSON.stringify(history.slice(-40))); } catch {} };

const svg = d => `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="${d}"/></svg>`;
const ICONS = { stop: svg('M8 8h8v8H8z'), send: svg('M12 19V5M6 11l6-6 6 6'), voice: svg('M5 10v4M9.5 6v12M14.5 8v8M19 10v4'),
  close: svg('M6 6l12 12M18 6 6 18'), mic: svg('M9 6a3 3 0 0 1 6 0v5a3 3 0 0 1-6 0zM5 11a7 7 0 0 0 14 0M12 18v3'),
  muted: svg('M9 6a3 3 0 0 1 6 0v5a3 3 0 0 1-6 0zM5 11a7 7 0 0 0 14 0M12 18v3M4 4l16 16') };
let muted = false;
let loading = false, dictating = false;
const typed = () => drawing || !!attachment || !!$('text').value.trim();
function buttons() {
  // синяя кнопка: стоп, отправить или голосовой разговор
  const kind = busy || voiceMode ? 'stop' : typed() ? 'send' : 'voice';
  $('send').innerHTML = ICONS[kind];
  $('send').setAttribute('aria-label', { stop: 'Остановить', send: 'Отправить', voice: 'Голосовой разговор' }[kind]);
  $('send').disabled = loading || (kind !== 'stop' && !llm && !drawing) || (kind === 'voice' && !llm);
  $('mic').disabled = busy && !voiceMode && !dictating;
  $('mic').classList.toggle('on', dictating || (voiceMode && muted));
  $('mic').innerHTML = voiceMode && muted ? ICONS.muted : ICONS.mic;
  $('mic').setAttribute('aria-label', voiceMode ? 'Выключить микрофон' : 'Надиктовать текст');
  document.body.classList.toggle('voice', voiceMode);
  if (voiceMode) $('send').innerHTML = ICONS.close;
  $('load').disabled = $('model').disabled = busy;
  const ready = llm && $('model').value === loaded;
  $('load').textContent = ready ? '✓ Готов' : loading ? 'Загружаю…' : '✦ Загрузить';
}

async function load() {
  busy = true; loading = true; buttons();
  try {
    status('Загружаю движок…');
    const { Wllama } = await import(WLLAMA + '/index.js');
    if (llm) { await llm.exit().catch(e => console.error(e)); llm = null; }
    navigator.storage?.persist?.();
    const create = () => new Wllama({ default: WLLAMA + '/wasm/wllama.wasm' }, { allowOffline: true });
    const cores = navigator.hardwareConcurrency || 4;
    const url = MODELS[$('model').value];
    const mmprojUrl = url.replace(/[^/]+$/, 'mmproj-F16.gguf');
    const params = {
      n_ctx: 6144,
      n_parallel: 1,
      n_threads: window.crossOriginIsolated ? Math.max(2, Math.min(4, Math.floor(cores / 2))) : 1,
      progressCallback: ({ loaded, total }) =>
        status(`Модель: ${Math.round(loaded / total * 100)}% из ${(total / 1e9).toFixed(2)} ГБ`),
    };
    // Пробуем с видеокартой, потом только процессор, потом без зрения
    const tries = [[0, true], [0, false]];
    if (toggled('gpu') && navigator.gpu) tries.unshift([99999, true]);
    let model, layers, gpuFailed = null;
    for (const [n, see] of tries) {
      model = create();
      try {
        await model.loadModelFromUrl(see ? { url, mmprojUrl } : { url }, { ...params, n_gpu_layers: n });
        if (n) {
          status('Проверяю видеокарту…');
          if (!await sane(model)) throw new Error('видеокарта считает с ошибками');
        }
        vision = see; layers = n;
        break;
      } catch (e) {
        console.error(e);
        if (n) gpuFailed = e;
        await model.exit().catch(() => {});
        model = null;
        if (!see) throw e;
      }
    }
    llm = model; sleeping = false;
    if (gpuFailed) { remember('видеокарта', gpuFailed); gpuOff(); }
    loaded = $('model').value;
    status('Готово (' + (layers ? 'видеокарта' : 'процессор') + '). Всё считается на телефоне.' + (window.crossOriginIsolated ? '' : ' (одно ядро: медленнее)') + (vision ? '' : ' Фото не поддерживаются: не загрузилась часть модели для зрения.'));
  } catch (e) {
    console.error(e);
    remember('загрузка', e);
    status('Не удалось загрузить: ' + (e?.message || e));
  }
  busy = false; loading = false; buttons();
}

// На некоторых видеокартах модель загружается, но считает неверно или падает — проверяем на простом вопросе
async function sane(model) {
  try {
    const stream = await model.createChatCompletion({
      messages: [{ role: 'user', content: 'Сколько будет 2+3? Ответь только числом.' }],
      stream: true, max_tokens: 12, temperature: 0, chat_template_kwargs: { enable_thinking: false },
      abortSignal: AbortSignal.timeout(90000),
    });
    let text = '';
    for await (const chunk of stream) text += chunk.choices?.[0]?.delta?.content || '';
    return /5|пять|five/i.test(text);
  } catch (e) {
    console.error(e);
    return false;
  }
}
function gpuOff() {
  $('gpu').classList.remove('on');
  $('gpu').setAttribute('aria-pressed', false);
  keep();
}
// Последняя ошибка — для отчёта в настройках
function remember(where, e) {
  try { localStorage.setItem('lasterr', `${new Date().toLocaleString('ru-RU')} · ${where}: ${e?.message || e}`); } catch {}
}
async function report() {
  const adapter = await navigator.gpu?.requestAdapter().catch(() => null);
  let last = '';
  try { last = localStorage.getItem('lasterr') || ''; } catch {}
  return [
    document.querySelector('h1').textContent,
    navigator.userAgent,
    `Ядер: ${navigator.hardwareConcurrency} · память: ${navigator.deviceMemory || '?'} ГБ · многоядерность: ${window.crossOriginIsolated ? 'да' : 'нет'}`,
    adapter ? `Видеокарта: ${adapter.info?.vendor || '?'} ${adapter.info?.architecture || ''} · shader-f16: ${adapter.features?.has('shader-f16') ? 'да' : 'нет'}`
      + ` · буфер: ${Math.round((adapter.limits?.maxBufferSize || 0) / 1e6)} МБ` : 'WebGPU: нет',
    `Модель: ${$('model').value} · видеокарта для ответов: ${toggled('gpu') ? 'вкл' : 'выкл'}`,
    'Последняя ошибка: ' + (last || 'нет'),
  ].join('\n');
}

// ---------- Озвучка (только голоса, установленные на телефоне) ----------
function localVoice(text) {
  const lang = /[а-яё]/i.test(text) ? 'ru' : 'en';
  return speechSynthesis.getVoices().find(v => v.localService && v.lang.toLowerCase().startsWith(lang));
}
let queue = Promise.resolve(), speechRun = 0;
function say(text) {
  text = text.replace(/[*_#`>]/g, '').trim();
  if (!speaking || !text || !window.speechSynthesis) return;
  const run = speechRun;
  queue = queue.then(() => new Promise(done => {
    const voice = localVoice(text);
    if (run !== speechRun) return done();
    if (!voice) { status('На телефоне нет офлайн-голоса: добавьте его в настройках синтеза речи.'); return done(); }
    const u = new SpeechSynthesisUtterance(text);
    u.voice = voice; u.lang = voice.lang;
    u.onend = u.onerror = done;
    speechSynthesis.speak(u);
    setTimeout(done, 3000 + text.length * 120); // страховка: не все браузеры присылают onend
  }));
}
function hush() { speechRun++; window.speechSynthesis?.cancel(); queue = Promise.resolve(); }

// ---------- Вложения: всё читается на телефоне ----------
const LIMIT = 5000; // столько символов файла помещается в память маленькой модели

async function shrink(file, side) {
  const bmp = await createImageBitmap(file);
  const k = Math.min(1, side / Math.max(bmp.width, bmp.height));
  const c = document.createElement('canvas');
  c.width = Math.round(bmp.width * k); c.height = Math.round(bmp.height * k);
  c.getContext('2d').drawImage(bmp, 0, 0, c.width, c.height);
  const blob = await new Promise(r => c.toBlob(r, 'image/jpeg', 0.9));
  return blob;
}

// Чёрно-белая контрастная копия: так текст читается точнее
async function enhance(file) {
  const bmp = await createImageBitmap(file);
  const k = Math.min(2, 2200 / Math.max(bmp.width, bmp.height));
  const c = document.createElement('canvas');
  c.width = Math.round(bmp.width * k); c.height = Math.round(bmp.height * k);
  const g = c.getContext('2d');
  g.drawImage(bmp, 0, 0, c.width, c.height);
  const img = g.getImageData(0, 0, c.width, c.height), d = img.data, hist = new Array(256).fill(0);
  for (let i = 0; i < d.length; i += 4) {
    d[i] = Math.round(d[i] * 0.3 + d[i + 1] * 0.59 + d[i + 2] * 0.11);
    hist[d[i]]++;
  }
  const edge = part => { let n = 0, v = 0; while (v < 255 && (n += hist[v]) < part * d.length / 4) v++; return v; };
  const low = edge(0.02), high = Math.max(edge(0.98), low + 40);
  for (let i = 0; i < d.length; i += 4) d[i] = d[i + 1] = d[i + 2] = (d[i] - low) * 255 / (high - low);
  g.putImageData(img, 0, 0);
  return new Promise(r => c.toBlob(r, 'image/png'));
}

async function readText(file) {
  const name = file.name.toLowerCase();
  if (name.endsWith('.pdf')) {
    const base = 'https://cdn.jsdelivr.net/npm/pdfjs-dist@4.10.38/build/';
    const pdfjs = await import(base + 'pdf.min.mjs');
    pdfjs.GlobalWorkerOptions.workerSrc = base + 'pdf.worker.min.mjs';
    const doc = await pdfjs.getDocument({ data: await file.arrayBuffer() }).promise;
    let text = '';
    for (let i = 1; i <= doc.numPages && text.length <= LIMIT; i++) {
      const page = await (await doc.getPage(i)).getTextContent();
      text += page.items.map(x => x.str + (x.hasEOL ? '\n' : '')).join('') + '\n';
    }
    return text;
  }
  if (name.endsWith('.docx')) {
    if (!window.mammoth) await new Promise((ok, fail) => {
      const s = document.createElement('script');
      s.src = 'https://cdn.jsdelivr.net/npm/mammoth@1.8.0/mammoth.browser.min.js';
      s.crossOrigin = 'anonymous'; s.onload = ok; s.onerror = () => fail(new Error('нужен интернет при первом чтении DOCX'));
      document.head.append(s);
    });
    return (await window.mammoth.extractRawText({ arrayBuffer: await file.arrayBuffer() })).value;
  }
  const text = await file.text();
  if (text.includes('\u0000')) throw new Error('этот формат не поддерживается');
  return text;
}

function setAttachment(a) {
  attachment = a;
  $('chip').hidden = !a;
  $('chip').firstElementChild.textContent = a ? a.label : '';
  buttons();
}

$('unattach').onclick = () => setAttachment(null);
$('file').onchange = async () => {
  const file = $('file').files[0];
  $('file').value = '';
  if (!file) return;
  try {
    status('Читаю файл…');
    if (file.type.startsWith('image/')) {
      setAttachment({ label: '🖼 ' + file.name,
        image: await (await shrink(file, 1280)).arrayBuffer(), // для «зрения» модели
        scan: await enhance(file) }); // для распознавания текста
    } else {
      const text = (await readText(file)).trim();
      if (!text) throw new Error('в файле нет текста (скан?) — прикрепите его как фото');
      setAttachment({ label: '📄 ' + file.name, text: text.slice(0, LIMIT) });
      if (text.length > LIMIT) return status('Файл большой: возьму только начало.');
    }
    status('Добавлено. Напишите вопрос и нажмите ➤');
  } catch (e) {
    console.error(e);
    status('Не получилось прочитать: ' + (e?.message || e));
  }
};

// ---------- Распознавание текста на фото (для тестов и задач) ----------
let ocr = null;
async function readPhoto(blob) {
  try {
    if (!ocr) {
      const mod = await import('https://cdn.jsdelivr.net/npm/tesseract.js@5.1.1/dist/tesseract.esm.min.js');
      ocr = await (mod.default || mod).createWorker(['rus', 'eng'], 1, {
        logger: m => m.status === 'recognizing text' && status(`Читаю текст на фото: ${Math.round(m.progress * 100)}%`),
      });
    }
    const { data } = await ocr.recognize(blob);
    return data.confidence > 35 ? data.text.trim().slice(0, 3500) : '';
  } catch (e) {
    console.error(e);
    return '';
  }
}

// ---------- Рисование картинок ----------
const BANNED = /nude|naked|nsfw|porn|sex|erotic|topless|undress|genital|breast|гол(ый|ая|ые|ую|ой)|обнаж|порно|секс|эрот/i;
let painter = null, sleeping = false; // sleeping: чат выгружен на время рисования

// Выгружает модель чата; если она уже упала — просто забываем о ней
async function unload() {
  if (!llm) return;
  const old = llm;
  llm = null; loaded = null; sleeping = true;
  await old.exit().catch(e => console.error(e));
}
// «бмв м5 ф90» переводчик не понимает — названия машин пишем латиницей сразу
const NAMES = { бмв: 'BMW', мерседес: 'Mercedes', ауди: 'Audi', тойота: 'Toyota', порше: 'Porsche', ламборгини: 'Lamborghini', феррари: 'Ferrari' };
const latinNames = text => text
  .replace(/(?<![а-яё])(бмв|мерседес|ауди|тойота|порше|ламборгини|феррари)(?![а-яё])/gi, w => NAMES[w.toLowerCase()])
  .replace(/(?<![а-яё])([мфе])\s?(\d{1,3})(?!\d)/gi, (_, l, n) => ({ м: 'M', ф: 'F', е: 'E' })[l.toLowerCase()] + n)
  .replace(/([ME]\d+)(F\d{2})/g, '$1 $2');
const STYLES = {
  photo: ', RAW photo, photorealistic, 35mm, sharp focus, natural light, detailed face, detailed skin texture',
  art: ', digital painting, vivid colors, highly detailed',
  anime: ', anime style, clean lines, vivid colors',
  '3d': ', 3d render, soft studio lighting, highly detailed',
  none: '',
};
// «Нарисуй мне картинку кота» → «кота»: переводчику нужна только суть
const MOBILE = /Android|iPhone|iPad|Mobile/i.test(navigator.userAgent);
const COMMAND = /^\s*(пожалуйста[,\s]+)?(нарисуй|сгенерируй|создай|сделай|изобрази|покажи)(те)?(?=\s|,|:)[,:\s]*(мне(?=\s)\s*)?(пожалуйста[,\s]+)?((картинку|изображение|рисунок|фотографию|фото)(?=\s|,|:)[,:\s]*)?/i;

// Одно задание генератору; по кнопке ■ прерывается
function order(message) {
  return new Promise((resolve, reject) => {
    const stop = () => reject(new Error('остановлено'));
    abort.signal.addEventListener('abort', stop, { once: true });
    painter.onerror = e => reject(new Error(e.message || 'генератор не запустился'));
    painter.onmessage = ({ data }) => {
      if (data.status) return status(data.status);
      data.error ? reject(new Error(data.error)) : resolve(data);
    };
    painter.postMessage(message);
  });
}

async function llmTranslate(text) {
  const res = await llm.createChatCompletion({
    messages: [
      { role: 'system', content: 'Translate the picture description into English. Keep every object, number and color. Reply with the translation only.' },
      { role: 'user', content: text },
    ],
    max_tokens: 90, temperature: 0.1,
    chat_template_kwargs: { enable_thinking: false },
    abortSignal: abort.signal,
  });
  return res.choices[0].message.content.replace(/<think>[\s\S]*?<\/think>/g, '').trim();
}

async function draw(request) {
  if (busy || !request) return;
  if (BANNED.test(request)) return status('Такие картинки приложение не рисует.');
  busy = true; abort = new AbortController(); buttons(); hush(); awake(true);
  bubble('user', '🎨 ' + request);
  const el = bubble('assistant');
  el.innerHTML = '<div class="wait"><i class="orb"></i><span>Рисую…</span></div>';
  try {
    const subject = request.replace(COMMAND, '').trim() || request;
    let english = latinNames(subject);
    await unload(); // сначала освобождаем память: чат и рисование вместе на телефон не помещаются
    painter = new Worker('img-worker.js', { type: 'module' });
    if (/[а-яё]/i.test(english)) {
      try { english = (await order({ translate: english })).english; }
      catch (e) {
        if (abort.signal.aborted) throw e;
        console.error(e);
        // запасной переводчик — модель чата
        painter.terminate();
        await load(); busy = true; buttons();
        if (!llm) throw e;
        english = await llmTranslate(subject);
        await unload();
        painter = new Worker('img-worker.js', { type: 'module' });
      }
    }
    if (BANNED.test(english)) throw new Error('такие картинки приложение не рисует');
    const prompt = english.replace(/[.\s]+$/, '') + STYLES[$('style').value];
    // Начинаем с режима, который в прошлый раз сработал; если вышла «каша» — пробуем остальные
    let start = 0, result, failure, mode;
    const total = MOBILE ? 3 : 5; // на телефоне рисовать на процессоре не хватит памяти
    try { start = Number(localStorage.getItem('imgmode')) % total || 0; } catch {}
    let kind = $('quality').value, fellBack = false;
    for (let k = 0; k < total; k++) {
      mode = (start + k) % total;
      if (k || fellBack) {
        painter.terminate();
        painter = new Worker('img-worker.js', { type: 'module' });
        status(!k ? 'Не получилось, рисую быстрой моделью…' : mode >= 3 ? 'Видеокарта не подходит, рисую на процессоре…' : 'Видеокарта ошиблась, пробую другой режим…');
      }
      try {
        result = await order({ prompt, count: Number($('count').value), mode, last: k === total - 1, kind });
        if (!result.bad) break;
      } catch (e) {
        if (abort.signal.aborted) throw e;
        console.error(e);
        failure = e;
        result = null;
        // тяжёлая модель не поместилась — переходим на быструю
        if (kind === 'real') { kind = 'fast'; fellBack = true; $('quality').value = 'fast'; keep(); k = -1; }
      }
    }
    if (!result?.images.length) throw failure || new Error('картинка не получилась');
    const { images, bad, gpu } = result;
    if (!bad) try { localStorage.setItem('imgmode', mode); } catch {}
    el.replaceChildren();
    const note = document.createElement('small');
    note.textContent = `Понял так: ${english} · режим ${mode + 1}${gpu ? ' · ' + gpu : ''}`
      + (fellBack ? ' · «Реализм» здесь не запустился, нарисовано быстрой моделью.' : '')
      + (bad ? ' · Похоже, картинка испорчена во всех режимах. Пришлите скриншот этого сообщения.' : '');
    el.append(note);
    for (const image of images) {
      const src = URL.createObjectURL(image);
      const img = new Image(); img.src = src; img.alt = request;
      img.onload = () => { $('chat').scrollTop = 1e9; };
      const link = document.createElement('a'); link.href = src; link.download = 'picture.png'; link.textContent = 'Скачать';
      el.append(img, link);
    }
    const again = document.createElement('button');
    again.textContent = '🔁 Ещё варианты';
    again.onclick = () => draw(request);
    const other = document.createElement('button');
    other.textContent = '🛠 Вышла каша';
    other.onclick = () => {
      if (busy) return;
      try { localStorage.setItem('imgmode', (mode + 1) % total); } catch {}
      draw(request);
    };
    el.append(document.createElement('br'), again, other);
    status('Картинка готова');
  } catch (e) {
    console.error(e);
    remember('рисование', e);
    el.textContent = 'Не получилось нарисовать: ' + (e?.message || e);
    status('Картинка не нарисована');
  }
  painter?.terminate(); painter = null;
  busy = false; buttons(); awake(false);
  if (!drawing && sleeping) await load(); // иначе чат вернётся при выходе из рисования
}

// ---------- Экран не гаснет, пока идёт работа (иначе генерация обрывается) ----------
let lock = null;
async function awake(on) {
  try {
    if (on) lock = await navigator.wakeLock?.request('screen');
    else { await lock?.release(); lock = null; }
  } catch {}
}

// ---------- Поиск в интернете ----------
// Свой сервер (server.py) на втором телефоне в той же Wi-Fi сети
async function ownSearch(address, query) {
  const base = /^https?:\/\//i.test(address) ? address : 'http://' + address;
  const res = await fetch(base.replace(/\/+$/, '') + '/search?q=' + encodeURIComponent(query),
    { signal: AbortSignal.any([abort.signal, AbortSignal.timeout(20000)]) });
  if (!res.ok) throw new Error('сервер ответил ошибкой ' + res.status);
  return { engine: 'Свой сервер', items: (await res.json()).items };
}

async function search(query) {
  const server = $('server').value.trim();
  if (server) {
    try { return await ownSearch(server, query); }
    catch (e) {
      if (abort.signal.aborted) throw e;
      console.error(e);
      remember('свой сервер', e); // дальше — обычный поиск
      status('Свой сервер не отвечает, ищу обычным способом…');
    }
  }
  const signal = AbortSignal.any([abort.signal, AbortSignal.timeout(12000)]);
  const key = $('serper').value.trim();
  const tavily = !key || key.startsWith('tvly-');
  if (tavily) {
    try {
      const res = await fetch('https://api.tavily.com/search', {
        method: 'POST', signal,
        headers: { 'Content-Type': 'application/json', ...(key ? { Authorization: 'Bearer ' + key } : { 'X-Tavily-Access-Mode': 'keyless' }) },
        body: JSON.stringify({ query, max_results: 5 }),
      });
      if (!res.ok) throw new Error(res.status === 401 || res.status === 403 ? 'ключ Tavily не подошёл' : 'поиск ответил ошибкой ' + res.status);
      const data = await res.json();
      return { engine: 'Tavily', items: (data.results || []).map(r => ({ title: r.title, text: (r.content || '').slice(0, 500), link: r.url })) };
    } catch (e) {
      if (key || abort.signal.aborted) throw e; // без ключа запасной вариант — Википедия
      console.error(e);
    }
  } else {
    const res = await fetch('https://google.serper.dev/search', {
      method: 'POST', signal,
      headers: { 'X-API-KEY': key, 'Content-Type': 'application/json' },
      body: JSON.stringify({ q: query, gl: 'ru', hl: 'ru' }),
    });
    if (!res.ok) throw new Error(res.status === 401 || res.status === 403 ? 'ключ Serper не подошёл' : 'поиск ответил ошибкой ' + res.status);
    const data = await res.json(), box = data.answerBox, graph = data.knowledgeGraph;
    const items = [];
    if (box) items.push({ title: box.title || 'Ответ Google', text: box.answer || box.snippet || '', link: box.link });
    if (graph) items.push({ title: graph.title, text: graph.description || '', link: graph.descriptionLink });
    for (const o of (data.organic || []).slice(0, 5)) items.push({ title: o.title, text: (o.date ? o.date + '. ' : '') + (o.snippet || ''), link: o.link });
    return { engine: 'Google', items };
  }
  const res = await fetch('https://ru.wikipedia.org/w/api.php?action=query&format=json&origin=*&generator=search&gsrlimit=3' +
    '&prop=extracts&exintro=1&explaintext=1&exlimit=3&gsrsearch=' + encodeURIComponent(query), { signal });
  const pages = Object.values((await res.json()).query?.pages || {}).sort((a, b) => a.index - b.index);
  return { engine: 'Википедия', items: pages.map(p => ({ title: p.title, text: (p.extract || '').slice(0, 700), link: 'https://ru.wikipedia.org/?curid=' + p.pageid })) };
}

const SMALLTALK = /^\s*(привет|здравствуй|спасибо|пока|как дела|как ты|ок|понятно|ясно|хорошо)(?=[\s,!.?)]|$)/i;

function searchQuery(question) {
  const before = history.filter(m => m.role === 'user').at(-1)?.content || '';
  // короткое уточнение («а сколько ему лет?») ищем вместе с прошлым вопросом
  const follow = /^(а|и|он|она|они|это)(?=\s)/i.test(question) && before.length < 150;
  return (follow ? before + ' ' + question : question).slice(0, 250);
}

// ---------- Код: отдельное окно, копирование и продолжение ----------
const CODE_ASK = /html|css|javascript|python|java(?![а-яё])|скрипт|сайт|веб-?страниц|лендинг|калькулятор|(^|\s)код(а|ом|у)?(?![а-яё])|напиши (мне )?(игру|программу|страницу|функцию)|сделай (мне )?(игру|страницу)/i;
const CODE_RULES = '\nКогда просят код, пиши рабочий и законченный код в блоке ```язык … ```. Без заглушек и «остальное без изменений». ' +
  'HTML делай одним файлом: <!DOCTYPE html>, meta charset utf-8, meta viewport для телефона, CSS в <style>, JavaScript в <script>, без внешних библиотек. ' +
  'Каждая кнопка должна работать. Пояснения — не больше двух предложений.';
const CODE_TOKENS = 2000;

// Делит ответ на обычный текст и блоки кода (незакрытый блок — тоже код)
function split(text) {
  if (/^\s*(<!doctype html|<html)/i.test(text)) text = '```html\n' + text.trimStart();
  const parts = [], re = /```([\w+#.-]*)[^\n]*\n([\s\S]*?)(?:\n?```|$)/g;
  let at = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > at) parts.push({ text: text.slice(at, m.index).trim() });
    parts.push({ lang: m[1] || (/^\s*</.test(m[2]) ? 'html' : ''), code: m[2], open: !m[0].endsWith('```') });
    at = re.lastIndex;
  }
  if (at < text.length) parts.push({ text: text.slice(at).trim() });
  return parts.filter(p => p.code !== undefined || p.text);
}

function action(label, run) {
  const b = document.createElement('button');
  b.textContent = label;
  b.onclick = () => run(b);
  return b;
}

async function copy(text, button) {
  try { await navigator.clipboard.writeText(text); button.textContent = '✓ Скопировано'; }
  catch { button.textContent = 'Не скопировалось'; }
  setTimeout(() => { button.textContent = '📋 Копировать'; }, 2000);
}

function codeBox({ lang, code }) {
  const box = Object.assign(document.createElement('div'), { className: 'code' });
  const head = Object.assign(document.createElement('div'), { className: 'head' });
  const pre = Object.assign(document.createElement('pre'), { textContent: code });
  head.append(Object.assign(document.createElement('span'), { textContent: lang || 'код' }), action('📋 Копировать', b => copy(code, b)));
  if (/^html?$/i.test(lang)) {
    head.append(action('▶ Открыть', b => {
      const old = box.querySelector('iframe');
      if (old) { old.remove(); b.textContent = '▶ Открыть'; return; }
      // страница из ответа работает в изолированной рамке и не видит данные приложения
      const frame = document.createElement('iframe');
      frame.setAttribute('sandbox', 'allow-scripts');
      frame.srcdoc = code;
      box.append(frame); b.textContent = '✕ Закрыть';
    }), action('⬇ Файл', () => {
      const a = document.createElement('a');
      a.href = URL.createObjectURL(new Blob([code], { type: 'text/html' }));
      a.download = 'page.html'; a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 10000);
    }));
  }
  box.append(head, pre);
  return box;
}

function render(el, text) {
  const parts = split(text);
  el.replaceChildren(...parts.map(p => p.code !== undefined ? codeBox(p) : Object.assign(document.createElement('div'), { textContent: p.text })));
  el.closest('.msg')?.classList.toggle('wide', parts.some(p => p.code !== undefined));
  for (const pre of el.querySelectorAll('pre')) pre.scrollTop = 1e9;
}

// Код оборвался на середине?
function unfinished(text) {
  const last = split(text).filter(p => p.code !== undefined).at(-1);
  return !!last && (last.open || (/<html/i.test(last.code) && !/<\/html>/i.test(last.code)));
}

// Приклеивает продолжение: убирает повторное открытие блока и повторённый кусок на стыке
function stitch(old, more) {
  const inside = split(old).at(-1)?.open;
  if (inside) more = more.replace(/^[^\n`]{0,200}\n{0,2}```[\w+#.-]+[^\n]*\n/, '');
  if (inside && /^\s*<!doctype/i.test(more)) return old.slice(0, old.search(/<!doctype|<html/i)) + more; // начал заново
  for (let n = Math.min(400, old.length, more.length); n >= 12; n--) {
    if (old.endsWith(more.slice(0, n))) return old + more.slice(n);
  }
  return old + more;
}

function offerContinue(el, request) {
  document.querySelectorAll('.more').forEach(b => b.remove());
  const b = action('⏩ Продолжить код', () => resume(el, request));
  b.className = 'more main';
  el.append(b);
  $('chat').scrollTop = 1e9;
}

async function resume(el, request) {
  const entry = history.at(-1);
  if (busy || entry?.role !== 'assistant') return;
  if (!llm) return status('Сначала нажмите «Загрузить».');
  busy = true; abort = new AbortController(); buttons(); hush(); awake(true);
  el.querySelector('.more')?.remove();
  const out = el.querySelector('.answer'), old = entry.content;
  let more = '', cut = false, failed = '', drawn = 0;
  status('Дописываю код…');
  try {
    const stream = await llm.createChatCompletion({
      messages: [
        { role: 'system', content: system() + CODE_RULES },
        { role: 'user', content: request.slice(0, 1500) },
        { role: 'assistant', content: old.slice(-3500) },
        { role: 'user', content: 'Ответ оборвался. Продолжи ровно с того символа, где остановился. Не начинай заново, не повторяй уже написанное, без вступления. ' +
          'Последние символы были:\n' + old.slice(-120) },
      ],
      stream: true, max_tokens: CODE_TOKENS, temperature: 0.2, top_p: 0.9, top_k: 20,
      chat_template_kwargs: { enable_thinking: false },
      abortSignal: abort.signal,
    });
    for await (const chunk of stream) {
      const choice = chunk.choices?.[0] || {};
      if (choice.finish_reason === 'length') cut = true;
      more += choice.delta?.content || '';
      if (more.length > 250 && Date.now() - drawn > 250) { render(out, stitch(old, more)); drawn = Date.now(); $('chat').scrollTop = 1e9; }
    }
  } catch (e) {
    if (!abort.signal.aborted) { console.error(e); failed = e?.message || String(e); }
  }
  if (more) entry.content = stitch(old, more);
  render(out, entry.content);
  save();
  busy = false; buttons(); awake(false);
  if (cut || abort.signal.aborted || failed || unfinished(entry.content)) offerContinue(el, request);
  status(failed ? 'Ошибка: ' + failed : 'Готово');
}

// ---------- Ответ модели ----------
// Последние сообщения, которые помещаются в память модели
function recent() {
  const list = history.slice(-7);
  let size = list.reduce((n, m) => n + m.content.length, 0);
  while (list.length > 1 && size > 6000) size -= list.shift().content.length;
  while (list.length > 1 && list[0].role !== 'user') list.shift();
  return list.map(m => m === lastImage?.entry
    ? { role: m.role, content: [{ type: 'image', data: lastImage.data.slice(0) }, { type: 'text', text: m.content }] }
    : { role: m.role, content: m.content });
}

// Модель застряла и повторяет одно и то же?
function looped(text) {
  if (text.length < 300) return false;
  const tail = text.slice(-70);
  return text.slice(-1500).split(tail).length > 3;
}

function folding(title, body) {
  const box = document.createElement('details');
  const head = document.createElement('summary');
  head.textContent = title;
  box.append(head, body);
  return box;
}

async function ask(question) {
  if (!llm || busy || (!question && !attachment)) return;
  const file = attachment;
  const typed = !!question;
  question ||= file?.image ? 'Реши задания на этом фото по порядку. В тесте для каждого вопроса назови правильный вариант и коротко объясни, в задаче покажи решение по шагам. Если заданий нет, опиши фото.' : 'Кратко перескажи файл.';
  setAttachment(null);
  busy = true; abort = new AbortController(); buttons(); hush(); awake(true);
  const user = abort;
  const seen = file?.scan ? await readPhoto(file.scan) : '';
  const finish = () => { busy = false; buttons(); awake(false); };
  if (user.signal.aborted) { finish(); return status('Остановлено'); }
  if (file?.image && !vision && !seen) { finish(); return status('Не смог прочитать текст на фото. Снимите ближе и ровнее.'); }

  bubble('user', file ? file.label + (typed ? '\n' + question : '') : question);
  const el = bubble('assistant');
  if (seen) el.append(folding('Распознанный текст', Object.assign(document.createElement('div'), { textContent: seen })));
  const out = document.createElement('div');
  const wait = label => {
    out.innerHTML = '<div class="wait"><i class="orb"></i><span></span></div>';
    out.querySelector('span').textContent = label;
  };
  el.append(out);

  // Поиск идёт только для обычных вопросов, не для фото и файлов
  let found = '';
  const coding = CODE_ASK.test(question);
  if (toggled('web') && typed && !file && !coding && question.length > 6 && !SMALLTALK.test(question)) {
    wait('Ищу в интернете…'); status('Ищу в интернете…');
    try {
      const { engine, items } = await search(searchQuery(question));
      if (items.length) {
        found = items.map((x, i) => `${i + 1}. ${x.title}: ${x.text}`).join('\n').slice(0, MOBILE ? 1800 : 3000); // на телефоне меньше текста — меньше памяти
        const list = document.createElement('div');
        for (const x of items) {
          if (!/^https?:\/\//.test(x.link || '')) continue;
          const link = Object.assign(document.createElement('a'), { href: x.link, textContent: x.title, target: '_blank', rel: 'noopener' });
          list.append(link, document.createElement('br'));
        }
        out.before(folding('Источники: ' + engine, list));
      }
    } catch (e) {
      console.error(e);
      if (!user.signal.aborted) el.prepend(Object.assign(document.createElement('small'), { textContent: 'Поиск не сработал: ' + (e?.message || e) }));
    }
  }

  const source = file?.text || seen;
  const entry = { role: 'user', content: source ? `${seen ? 'Текст с фото (распознан, возможны опечатки)' : file.label}:\n${source}\n\nЗадание: ${question}` : question };
  history.push(entry);
  if (file?.image && vision) lastImage = { entry, data: file.image };

  const thought = document.createElement('div');
  const thoughts = folding('Размышления', thought);
  const custom = $('custom').value.trim();
  let answer = '', spoken = 0, pieces = 0, first = 0, failed = '', cut = false, drawn = 0;
  out.className = 'answer';

  // Одна попытка ответа. Возвращает true, если модель зациклилась в размышлениях
  async function attempt(think) {
    const budget = Number($('budget').value);
    const messages = [{ role: 'system', content: system() + (coding ? CODE_RULES : '') + (custom ? '\nПожелания пользователя: ' + custom : '') }, ...recent()];
    if (found) {
      messages[messages.length - 1].content = `${question}\n\nРезультаты поиска в интернете:\n${found}\n\n` +
        'Ответь на вопрос, опираясь на эти результаты. Если ответа в них нет, так и скажи.';
    }
    const local = new AbortController();
    user.signal.addEventListener('abort', () => local.abort(), { once: true });
    let raw = '', reasoning = '', thinkingPieces = 0, stuck = false;
    wait(think ? 'Думает…' : 'Печатает…'); status(think ? 'Думаю…' : 'Отвечаю…');
    try {
      const stream = await llm.createChatCompletion({
        messages, stream: true,
        max_tokens: (coding ? CODE_TOKENS : Math.max(Number($('length').value), file?.image ? 900 : 0)) + (think ? budget + 100 : 0),
        // настройки против повторов из описания модели Qwen3.5
        temperature: coding ? 0.2 : file?.image ? 0.3 : think ? 0.6 : Number($('temp').value),
        top_p: think ? 0.95 : 0.8, top_k: 20,
        presence_penalty: coding ? 0 : think ? 1.5 : file ? 1 : 1.2, // в коде повторы нормальны
        thinking_budget_tokens: budget,
        chat_template_kwargs: { enable_thinking: think },
        abortSignal: local.signal,
      });
      for await (const chunk of stream) {
        const d = chunk.choices?.[0]?.delta || {};
        if (chunk.choices?.[0]?.finish_reason === 'length') cut = true;
        if (d.content || d.reasoning_content) { pieces++; first ||= Date.now(); }
        reasoning += d.reasoning_content || '';
        raw += d.content || '';
        const parts = raw.split('</think>');
        let inline = '';
        if (parts.length > 1) { inline = parts[0]; answer = parts.slice(1).join(''); }
        else if (raw.trimStart().startsWith('<think>')) { inline = raw; answer = ''; }
        else answer = raw;
        answer = answer.trimStart();
        const t = (reasoning || inline.replace('<think>', '')).trim();
        if (t) { if (!thoughts.isConnected) out.before(thoughts); thought.textContent = t; }
        const isCode = coding || answer.includes('```');
        if (answer) {
          if (!isCode) out.textContent = answer;
          else if (Date.now() - drawn > 250) { render(out, answer); drawn = Date.now(); }
        }
        // если думает дольше положенного или повторяется, прерываем
        else if (think && (++thinkingPieces > budget + 150 || looped(t))) { stuck = true; local.abort(); break; }
        if (!isCode && looped(answer)) { answer = answer.slice(0, -140) + '…'; local.abort(); break; }
        if (isCode) {
          // код не озвучиваем; обрываем только явное хождение по кругу
          const tail = answer.slice(-200);
          if (answer.length > 1200 && answer.split(tail).length > 3) { local.abort(); break; }
          $('chat').scrollTop = 1e9;
          continue;
        }
        const m = answer.slice(spoken).match(/^[\s\S]*[.!?…\n](?=\s)/);
        if (m) { say(m[0]); spoken += m[0].length; }
        $('chat').scrollTop = 1e9;
      }
    } catch (e) {
      if (!local.signal.aborted) { console.error(e); failed = e?.message || String(e); }
    }
    return stuck;
  }

  if (!user.signal.aborted) {
    const think = thinking && !coding; // для кода всё место отдаём самому коду
    const stuck = await attempt(think);
    if ((stuck || (think && !answer)) && !user.signal.aborted && !failed) await attempt(false);
  }
  const isCode = answer.includes('```') || /^\s*<(!doctype|html)/i.test(answer);
  if (!user.signal.aborted && !isCode) say(answer.slice(spoken));
  render(out, answer || '(нет ответа)');
  if (answer) history.push({ role: 'assistant', content: answer }); else history.pop();
  save();
  finish();
  if (answer && ((isCode && (cut || user.signal.aborted || failed)) || unfinished(answer))) offerContinue(el, question);
  // движок чата упал (обычно не хватило памяти) — перезапускаем
  if (failed) remember('ответ', failed);
  if (/crash|abort|memory/i.test(failed)) { // wllama пишет и просто «(ABORT)»
    // сначала отключаем видеокарту, а если уже отключена — берём модель поменьше
    if (toggled('gpu')) gpuOff(); else $('model').value = '0.8B';
    keep(); await unload(); await load();
    failed = llm ? 'движок упал и перезапущен в безопасном режиме. Повторите вопрос' : 'движок упал. Закройте вкладку, откройте снова и выберите «Быструю» модель';
  }
  status(failed ? 'Ошибка: ' + failed : 'Готово' + (pieces > 5 ? ` · ${(pieces / ((Date.now() - first) / 1000)).toFixed(1)} токенов/с` : ''));
  await queue;
}

// ---------- Микрофон и распознавание на телефоне ----------
function transcribe(audio) {
  if (!stt) stt = new Worker('stt-worker.js', { type: 'module' });
  return new Promise((resolve, reject) => {
    stt.onmessage = ({ data }) => {
      if (data.progress !== undefined) return status('Загружаю распознавание речи: ' + data.progress + '%');
      data.error ? reject(new Error(data.error)) : resolve(data.text);
    };
    stt.onerror = e => { stt = null; reject(new Error(e.message || 'не запустилось распознавание')); };
    status('Распознаю речь…');
    stt.postMessage({ audio }, [audio.buffer]);
  });
}

// Пишет до паузы в речи и возвращает звук 16 кГц (или null, если было тихо)
async function record() {
  const media = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } });
  const ctx = new AudioContext();
  try {
    await ctx.resume();
    const analyser = ctx.createAnalyser();
    ctx.createMediaStreamSource(media).connect(analyser);
    const rec = new MediaRecorder(media), chunks = [];
    rec.ondataavailable = e => chunks.push(e.data);
    const stopped = new Promise(r => { rec.onstop = r; });
    const data = new Float32Array(analyser.fftSize);
    const start = Date.now();
    let heard = false, last = start, noise = 0.01;
    const timer = setInterval(() => {
      analyser.getFloatTimeDomainData(data);
      const level = Math.sqrt(data.reduce((s, x) => s + x * x, 0) / data.length);
      const now = Date.now();
      $('sphere').style.setProperty('--level', Math.min(1, level * 8));
      if (now - start < 300) noise = Math.max(noise, level);
      else if (level > Math.min(0.08, noise * 2)) { heard = true; last = now; }
      if ((heard && now - last > 1500) || (!heard && now - start > 8000) || now - start > 28000) stopRec();
    }, 80);
    stopRec = () => { clearInterval(timer); if (rec.state !== 'inactive') rec.stop(); };
    rec.start();
    status('Слушаю… говорите');
    await stopped;
    if (!heard) return null;
    const buf = await ctx.decodeAudioData(await new Blob(chunks, { type: rec.mimeType }).arrayBuffer());
    const off = new OfflineAudioContext(1, Math.ceil(buf.duration * 16000), 16000);
    const src = off.createBufferSource();
    src.buffer = buf; src.connect(off.destination); src.start();
    return (await off.startRendering()).getChannelData(0).slice();
  } finally {
    media.getTracks().forEach(t => t.stop());
    ctx.close();
    stopRec = null;
  }
}

async function voiceLoop() {
  try {
    while (voiceMode) {
      if (muted) { status('Микрофон выключен'); await new Promise(r => setTimeout(r, 300)); continue; }
      const audio = await record();
      if (muted && voiceMode) continue;
      if (!audio || !voiceMode) break;
      const text = (await transcribe(audio)).trim();
      if (!voiceMode) break;
      if (!text) continue;
      await ask(text);
    }
    status('Готово');
  } catch (e) {
    console.error(e);
    status('Голос: ' + (e?.message || e));
  }
  voiceMode = false; buttons();
}

// Диктовка: речь превращается в текст в поле ввода
async function dictate() {
  if (dictating) return stopRec?.();
  dictating = true; buttons();
  try {
    const audio = await record();
    if (audio) {
      const text = (await transcribe(audio)).trim();
      $('text').value = [$('text').value.trim(), text].filter(Boolean).join(' ');
    }
    status('Готово');
  } catch (e) {
    console.error(e);
    status('Голос: ' + (e?.message || e));
  }
  dictating = false; buttons();
}

function stopAll() { voiceMode = false; stopRec?.(); abort?.abort(); hush(); buttons(); }

$('load').onclick = load;
$('send').onclick = () => {
  if (busy || voiceMode) return stopAll();
  if (!typed()) return talk();
  if (dictating || (!llm && !drawing)) return;
  const q = $('text').value.trim();
  $('text').value = '';
  buttons();
  drawing ? draw(q) : ask(q);
};
$('mic').onclick = () => {
  if (!voiceMode) return dictate();
  muted = !muted;
  if (muted) stopRec?.();
  buttons();
};
function talk() {
  if (busy || dictating || !llm) return;
  // iPhone разрешает озвучку только после нажатия
  window.speechSynthesis?.speak(new SpeechSynthesisUtterance(''));
  muted = false; voiceMode = true; buttons(); voiceLoop();
}
$('text').oninput = buttons;
// На компьютере Enter отправляет, Shift+Enter переносит строку; на телефоне Enter как раньше
$('text').onkeydown = e => {
  if (MOBILE || e.key !== 'Enter' || e.shiftKey || e.isComposing) return;
  e.preventDefault();
  if (!busy && !voiceMode && typed()) $('send').onclick();
};
// Окна выпрыгивают из своей кнопки и так же складываются обратно
function fold(d) {
  if (!d.open || d.classList.contains('closing')) return;
  d.classList.add('closing');
  setTimeout(() => { d.close(); d.classList.remove('closing'); }, 180);
}
for (const d of document.querySelectorAll('dialog')) {
  d.onclick = e => { if (e.target === d) fold(d); };
  d.oncancel = e => { e.preventDefault(); fold(d); };
}
$('menu').onclick = () => $('drawer').showModal();
$('shut').onclick = () => fold($('drawer'));
$('attach').onclick = () => {
  $('harder').classList.toggle('on', thinking);
  $('plusmenu').showModal();
};
const pick = (accept, capture) => {
  fold($('plusmenu'));
  $('file').accept = accept;
  capture ? $('file').setAttribute('capture', 'environment') : $('file').removeAttribute('capture');
  $('file').click();
};
const ANY_FILE = $('file').accept;
$('camera').onclick = () => pick('image/*', true);
$('photo').onclick = () => pick('image/*');
$('doc').onclick = () => pick(ANY_FILE);
$('paintmode').onclick = () => { fold($('plusmenu')); if (!drawing) $('draw').click(); };
$('harder').onclick = () => { $('think').click(); fold($('plusmenu')); status(thinking ? 'Буду думать усерднее' : 'Обычные ответы'); };
$('nodraw').onclick = () => $('draw').click();
for (const b of document.querySelectorAll('#start button')) {
  b.onclick = () => {
    const go = b.dataset.go;
    if (go === 'image' && !drawing) $('draw').click();
    if (go === 'web' && !toggled('web')) $('web').click();
    if (go === 'learn') $('text').value = 'Расскажи что-нибудь новое и интересное';
    if (go === 'write') $('text').value = 'Помоги написать: ';
    if (go === 'web') status('Напишите, что найти');
    buttons(); $('text').focus();
  };
}
for (const [id, set] of [['think', v => thinking = v], ['speak', v => { speaking = v; if (!v) hush(); }], ['gpu', () => { loaded = null; buttons(); }],
  ['draw', v => { drawing = v; $('paint').hidden = !v; $('text').placeholder = v ? 'Что нарисовать?' : 'Спросить Мини ИИ'; buttons(); if (!v && sleeping && !busy) load(); }],
  ['web', v => status(v ? 'Поиск в интернете включён' : 'Поиск выключен: всё остаётся на телефоне')]]) {
  $(id).onclick = () => {
    const on = $(id).classList.toggle('on');
    $(id).setAttribute('aria-pressed', on);
    set(on);
    keep();
  };
}

// ---------- Настройки ----------
const toggled = id => $(id).classList.contains('on');
function keep() {
  try {
    localStorage.setItem('settings', JSON.stringify({ model: $('model').value, length: $('length').value,
      temp: $('temp').value, custom: $('custom').value, think: toggled('think'), speak: toggled('speak'), gpu: toggled('gpu'),
      web: toggled('web'), budget: $('budget').value, style: $('style').value, count: $('count').value, quality: $('quality').value, serper: $('serper').value.trim(), server: $('server').value.trim() }));
  } catch {}
}
try {
  const saved = JSON.parse(localStorage.getItem('settings')) || {};
  for (const id of ['model', 'length', 'temp', 'custom', 'budget', 'style', 'count', 'quality', 'serper', 'server']) if (saved[id] !== undefined) $(id).value = saved[id];
  for (const id of ['think', 'speak', 'gpu', 'web']) if (saved[id] !== undefined && saved[id] !== toggled(id)) $(id).click();
} catch {}
// Модель «Реализм» (2,5 ГБ) в память телефона не помещается — оставляем её только для компьютера
if (MOBILE) {
  $('quality').value = 'fast';
  $('quality').hidden = true;
}
status('Нажмите «Загрузить» вверху. Модель выбирается в меню.');
buttons();
for (const id of ['length', 'temp', 'custom', 'budget', 'style', 'count', 'quality', 'serper', 'server']) $(id).onchange = keep;
$('model').onchange = () => { keep(); buttons(); };
$('gear').onclick = () => $('settings').showModal();
$('diag').onclick = async () => {
  const text = await report();
  $('report').textContent = text;
  $('report').hidden = false;
  navigator.clipboard?.writeText(text).then(() => { $('diag').textContent = '✓ Отчёт скопирован'; }).catch(() => {});
};
$('close').onclick = () => fold($('settings'));
$('clear').onclick = () => { fold($('drawer')); stopAll(); setAttachment(null); lastImage = null; history = []; save(); $('chat').replaceChildren(); };
window.speechSynthesis?.getVoices();

// Прошлая переписка (код — тоже в отдельных окнах)
history.forEach((m, i) => {
  if (m.role !== 'assistant') return bubble(m.role, m.content.length > 600 ? m.content.slice(0, 200) + '…' : m.content);
  const el = bubble('assistant'), out = Object.assign(document.createElement('div'), { className: 'answer' });
  el.append(out);
  render(out, m.content);
  if (i === history.length - 1 && unfinished(m.content)) offerContinue(el, history[i - 1]?.content || '');
});
