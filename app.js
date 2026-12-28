const WLLAMA = 'https://cdn.jsdelivr.net/npm/@wllama/wllama@4.0.0/esm';
const MODELS = {
  '0.8B': 'https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-Q4_K_M.gguf',
  '2B': 'https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-Q4_K_M.gguf',
};
const SYSTEM = 'Ты полезный помощник. Отвечай на языке пользователя, понятно и коротко. Если не знаешь, так и скажи.';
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
history.forEach(m => bubble(m.role, m.content.length > 600 ? m.content.slice(0, 200) + '…' : m.content));
const save = () => { try { localStorage.setItem('history', JSON.stringify(history.slice(-40))); } catch {} };

function buttons() {
  $('send').disabled = !llm && !drawing && !busy;
  $('send').textContent = busy ? '■' : '➤';
  $('mic').disabled = !llm;
  $('mic').classList.toggle('on', voiceMode);
  $('load').disabled = $('model').disabled = busy;
  const ready = llm && $('model').value === loaded;
  $('load').textContent = ready ? '✓ Готова' : 'Загрузить';
}

async function load() {
  busy = true; buttons(); $('send').disabled = true;
  try {
    status('Загружаю движок…');
    const { Wllama } = await import(WLLAMA + '/index.js');
    if (llm) { await llm.exit(); llm = null; }
    navigator.storage?.persist?.();
    const create = () => new Wllama({ default: WLLAMA + '/wasm/wllama.wasm' }, { allowOffline: true });
    const cores = navigator.hardwareConcurrency || 4;
    const url = MODELS[$('model').value];
    const mmprojUrl = url.replace(/[^/]+$/, 'mmproj-F16.gguf');
    const params = {
      n_ctx: 4096,
      n_parallel: 1,
      n_threads: window.crossOriginIsolated ? Math.max(2, Math.min(4, Math.floor(cores / 2))) : 1,
      progressCallback: ({ loaded, total }) =>
        status(`Модель: ${Math.round(loaded / total * 100)}% из ${(total / 1e9).toFixed(2)} ГБ`),
    };
    // Пробуем с видеокартой, потом только процессор, потом без зрения
    const tries = [[0, true], [0, false]];
    if (toggled('gpu') && navigator.gpu) tries.unshift([99999, true]);
    let model, layers;
    for (const [n, see] of tries) {
      model = create();
      try {
        await model.loadModelFromUrl(see ? { url, mmprojUrl } : { url }, { ...params, n_gpu_layers: n });
        vision = see; layers = n;
        break;
      } catch (e) {
        console.error(e);
        await model.exit().catch(() => {});
        model = null;
        if (!see) throw e;
      }
    }
    llm = model;
    loaded = $('model').value;
    status('Готово (' + (layers ? 'видеокарта' : 'процессор') + '). Всё считается на телефоне.' + (window.crossOriginIsolated ? '' : ' (одно ядро: медленнее)') + (vision ? '' : ' Фото не поддерживаются: не загрузилась часть модели для зрения.'));
  } catch (e) {
    console.error(e);
    status('Не удалось загрузить: ' + (e?.message || e));
  }
  busy = false; buttons();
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
}

$('attach').onclick = () => $('file').click();
$('unattach').onclick = () => setAttachment(null);
$('file').onchange = async () => {
  const file = $('file').files[0];
  $('file').value = '';
  if (!file) return;
  try {
    status('Читаю файл…');
    if (file.type.startsWith('image/')) {
      setAttachment({ label: '🖼 ' + file.name,
        image: await (await shrink(file, 1024)).arrayBuffer(), // для «зрения» модели
        scan: await shrink(file, 2000) }); // для распознавания текста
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
let painter = null;

async function draw(request) {
  if (busy || !request) return;
  if (BANNED.test(request)) return status('Такие картинки приложение не рисует.');
  if (!llm && /[а-яё]/i.test(request)) return status('Сначала нажмите «Загрузить»: модель переведёт описание на английский.');
  busy = true; abort = new AbortController(); buttons(); hush();
  bubble('user', '🎨 ' + request);
  const el = bubble('assistant');
  el.innerHTML = '<div class="wait"><i class="orb"></i><span>Рисую…</span></div>';
  const reload = !!llm;
  try {
    let prompt = request;
    if (/[а-яё]/i.test(request)) {
      status('Перевожу описание…');
      const res = await llm.createChatCompletion({
        messages: [
          { role: 'system', content: 'Translate the picture description into English. Reply with the translation only.' },
          { role: 'user', content: request },
        ],
        max_tokens: 80, temperature: 0.1,
        chat_template_kwargs: { enable_thinking: false },
        abortSignal: abort.signal,
      });
      prompt = res.choices[0].message.content.replace(/<think>[\s\S]*?<\/think>/g, '').trim();
    }
    if (BANNED.test(prompt)) throw new Error('такие картинки приложение не рисует');
    // Освобождаем память: вместе две модели на телефон не помещаются
    if (llm) { await llm.exit(); llm = null; loaded = null; }
    const image = await new Promise((resolve, reject) => {
      painter = new Worker('img-worker.js', { type: 'module' });
      abort.signal.addEventListener('abort', () => reject(new Error('остановлено')));
      painter.onerror = e => reject(new Error(e.message || 'генератор не запустился'));
      painter.onmessage = ({ data }) => {
        if (data.status) return status(data.status);
        data.error ? reject(new Error(data.error)) : resolve(data.image);
      };
      painter.postMessage({ prompt });
    });
    const src = URL.createObjectURL(image);
    const img = new Image(); img.src = src; img.alt = request;
    const link = document.createElement('a'); link.href = src; link.download = 'picture.png'; link.textContent = 'Скачать';
    el.replaceChildren(img, link);
    img.onload = () => { $('chat').scrollTop = 1e9; };
    status('Картинка готова');
  } catch (e) {
    console.error(e);
    el.textContent = 'Не получилось нарисовать: ' + (e?.message || e);
    status('Картинка не нарисована');
  }
  painter?.terminate(); painter = null;
  busy = false; buttons();
  if (reload) await load(); // возвращаем модель для разговора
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

async function ask(question) {
  if (!llm || busy || (!question && !attachment)) return;
  const file = attachment;
  const typed = !!question;
  question ||= file?.image ? 'Реши задания на этом фото. В тесте для каждого вопроса назови правильный вариант и коротко объясни. Если заданий нет, опиши фото.' : 'Кратко перескажи файл.';
  setAttachment(null);
  busy = true; abort = new AbortController(); buttons();
  const reading = abort;
  const seen = file?.scan ? await readPhoto(file.scan) : '';
  busy = false;
  if (reading.signal.aborted) { buttons(); return status('Остановлено'); }
  if (file?.image && !vision && !seen) { buttons(); return status('Не смог прочитать текст на фото. Снимите ближе и ровнее.'); }
  bubble('user', file ? file.label + (typed ? '\n' + question : '') : question);
  const source = file?.text || seen;
  const entry = { role: 'user', content: source ? `${seen ? 'Текст с фото (распознан, возможны опечатки)' : file.label}:\n${source}\n\nЗадание: ${question}` : question };
  history.push(entry);
  if (file?.image && vision) lastImage = { entry, data: file.image };
  const el = bubble('assistant');
  if (seen) {
    const found = document.createElement('details');
    found.innerHTML = '<summary>Распознанный текст</summary><div></div>';
    found.lastChild.textContent = seen;
    el.append(found);
  }
  const thought = document.createElement('details');
  thought.innerHTML = '<summary>Размышления</summary><div></div>';
  const out = document.createElement('div');
  const wait = document.createElement('div');
  wait.className = 'wait';
  wait.innerHTML = '<i class="orb"></i><span></span>';
  wait.lastChild.textContent = thinking ? 'Думает…' : 'Печатает…';
  out.append(wait);
  el.append(out);
  let raw = '', reasoning = '', answer = '', spoken = 0, pieces = 0, first = 0;
  status(thinking ? 'Думаю…' : 'Отвечаю…');
  try {
    const stream = await llm.createChatCompletion({
      messages: [{ role: 'system', content: SYSTEM + ($('custom').value.trim() ? '\nПожелания пользователя: ' + $('custom').value.trim() : '') }, ...recent()],
      stream: true,
      max_tokens: Math.max(Number($('length').value), file?.image ? 900 : 0) + (thinking ? 1000 : 0),
      temperature: file?.image ? 0.2 : Number($('temp').value), top_p: 0.8, top_k: 20, presence_penalty: 1.1,
      chat_template_kwargs: { enable_thinking: thinking },
      abortSignal: abort.signal,
    });
    for await (const chunk of stream) {
      const d = chunk.choices?.[0]?.delta || {};
      if (d.content || d.reasoning_content) { pieces++; first ||= Date.now(); }
      reasoning += d.reasoning_content || '';
      raw += d.content || '';
      // на случай, если размышления пришли прямо в тексте внутри <think>
      const parts = raw.split('</think>');
      let inline = '';
      if (parts.length > 1) { inline = parts[0]; answer = parts.slice(1).join(''); }
      else if (raw.trimStart().startsWith('<think>')) { inline = raw; answer = ''; }
      else answer = raw;
      answer = answer.trimStart();
      const t = (reasoning || inline.replace('<think>', '')).trim();
      if (t) { if (!thought.isConnected) out.before(thought); thought.lastChild.textContent = t; }
      if (answer) out.textContent = answer;
      const m = answer.slice(spoken).match(/^[\s\S]*[.!?…\n](?=\s)/);
      if (m) { say(m[0]); spoken += m[0].length; }
      $('chat').scrollTop = 1e9;
    }
  } catch (e) {
    if (!abort.signal.aborted) { console.error(e); status('Ошибка: ' + (e?.message || e)); }
  }
  if (!abort.signal.aborted) say(answer.slice(spoken));
  out.textContent = answer || '(нет ответа)';
  if (answer) history.push({ role: 'assistant', content: answer }); else history.pop();
  save();
  busy = false; buttons();
  if (!$('status').textContent.startsWith('Ошибка')) status('Готово' + (pieces > 5 ? ` · ${(pieces / ((Date.now() - first) / 1000)).toFixed(1)} токенов/с` : ''));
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
      const audio = await record();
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

function stopAll() { voiceMode = false; stopRec?.(); abort?.abort(); hush(); buttons(); }

$('load').onclick = load;
$('send').onclick = () => {
  if (busy) return stopAll();
  if (!llm && !drawing) return;
  const q = $('text').value.trim();
  $('text').value = '';
  drawing ? draw(q) : ask(q);
};
$('mic').onclick = () => {
  if (voiceMode) return stopAll();
  if (busy) return;
  // iPhone разрешает озвучку только после нажатия
  window.speechSynthesis?.speak(new SpeechSynthesisUtterance(''));
  voiceMode = true; buttons(); voiceLoop();
};
for (const [id, set] of [['think', v => thinking = v], ['speak', v => { speaking = v; if (!v) hush(); }], ['gpu', () => { loaded = null; buttons(); }],
  ['draw', v => { drawing = v; $('text').placeholder = v ? 'Нарисовать…' : 'Сообщение'; buttons(); }]]) {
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
      temp: $('temp').value, custom: $('custom').value, think: toggled('think'), speak: toggled('speak'), gpu: toggled('gpu') }));
  } catch {}
}
try {
  const saved = JSON.parse(localStorage.getItem('settings')) || {};
  for (const id of ['model', 'length', 'temp', 'custom']) if (saved[id] !== undefined) $(id).value = saved[id];
  for (const id of ['think', 'speak', 'gpu']) if (saved[id] !== undefined && saved[id] !== toggled(id)) $(id).click();
} catch {}
for (const id of ['length', 'temp', 'custom']) $(id).onchange = keep;
$('model').onchange = () => { keep(); buttons(); };
$('gear').onclick = () => $('settings').showModal();
$('close').onclick = () => $('settings').close();
$('settings').onclick = e => { if (e.target === $('settings')) $('settings').close(); };
$('clear').onclick = () => { $('settings').close(); stopAll(); setAttachment(null); lastImage = null; history = []; save(); $('chat').replaceChildren(); };
window.speechSynthesis?.getVoices();
