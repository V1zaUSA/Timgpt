const WLLAMA = 'https://cdn.jsdelivr.net/npm/@wllama/wllama@3.13.0/esm';
const MODELS = {
  '0.8B': 'https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-Q4_K_M.gguf',
  '2B': 'https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-Q4_K_M.gguf',
};
const SYSTEM = 'Ты полезный помощник. Отвечай на языке пользователя, понятно и коротко. Если не знаешь, так и скажи.';
const $ = id => document.getElementById(id);
const status = t => { $('status').textContent = t; };

let llm = null, stt = null, abort = null, busy = false, thinking = false, speaking = true;
let voiceMode = false, stopRec = null;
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
history.forEach(m => bubble(m.role, m.content));
const save = () => { try { localStorage.setItem('history', JSON.stringify(history.slice(-40))); } catch {} };

function buttons() {
  $('send').disabled = !llm;
  $('send').textContent = busy ? '■' : '➤';
  $('mic').disabled = !llm;
  $('mic').classList.toggle('on', voiceMode);
  $('load').disabled = $('model').disabled = busy;
}

async function load() {
  busy = true; buttons(); $('send').disabled = true;
  try {
    status('Загружаю движок…');
    const { Wllama } = await import(WLLAMA + '/index.js');
    if (llm) { await llm.exit(); llm = null; }
    navigator.storage?.persist?.();
    const next = new Wllama({ default: WLLAMA + '/wasm/wllama.wasm' });
    const cores = navigator.hardwareConcurrency || 4;
    await next.loadModelFromUrl(MODELS[$('model').value], {
      n_ctx: 4096,
      n_gpu_layers: 0, // считаем только на процессоре
      n_parallel: 1,
      n_threads: window.crossOriginIsolated ? Math.max(2, Math.min(4, Math.floor(cores / 2))) : 1,
      progressCallback: ({ loaded, total }) =>
        status(`Модель: ${Math.round(loaded / total * 100)}% из ${(total / 1e9).toFixed(2)} ГБ`),
    });
    llm = next;
    status('Готово. Всё считается на этом телефоне.' + (window.crossOriginIsolated ? '' : ' (одно ядро: медленнее)'));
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

// ---------- Ответ модели ----------
async function ask(question) {
  if (!llm || busy || !question) return;
  busy = true; abort = new AbortController(); buttons(); hush();
  bubble('user', question);
  history.push({ role: 'user', content: question });
  const el = bubble('assistant');
  const thought = document.createElement('details');
  thought.innerHTML = '<summary>Размышления</summary><div></div>';
  const out = document.createElement('div');
  out.textContent = '…';
  el.append(out);
  let raw = '', reasoning = '', answer = '', spoken = 0;
  status(thinking ? 'Думаю…' : 'Отвечаю…');
  try {
    const stream = await llm.createChatCompletion({
      messages: [{ role: 'system', content: SYSTEM }, ...history.slice(-7)],
      stream: true,
      max_tokens: thinking ? 1500 : 500,
      temperature: 0.7, top_p: 0.8, top_k: 20, presence_penalty: 1.1,
      chat_template_kwargs: { enable_thinking: thinking },
      abortSignal: abort.signal,
    });
    for await (const chunk of stream) {
      const d = chunk.choices?.[0]?.delta || {};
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
      if (t) { if (!thought.isConnected) el.prepend(thought); thought.lastChild.textContent = t; }
      out.textContent = answer || '…';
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
  if (!$('status').textContent.startsWith('Ошибка')) status('Готово');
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
  const q = $('text').value.trim();
  $('text').value = '';
  ask(q);
};
$('mic').onclick = () => {
  if (voiceMode) return stopAll();
  if (busy) return;
  // iPhone разрешает озвучку только после нажатия
  window.speechSynthesis?.speak(new SpeechSynthesisUtterance(''));
  voiceMode = true; buttons(); voiceLoop();
};
for (const [id, set] of [['think', v => thinking = v], ['speak', v => { speaking = v; if (!v) hush(); }]]) {
  $(id).onclick = () => {
    const on = $(id).classList.toggle('on');
    $(id).setAttribute('aria-pressed', on);
    set(on);
  };
}
$('clear').onclick = () => { stopAll(); history = []; save(); $('chat').replaceChildren(); };
window.speechSynthesis?.getVoices();
