// Распознавание речи (Whisper) прямо на телефоне, на процессоре
let asr;
self.onmessage = async ({ data }) => {
  try {
    if (!asr) {
      const { pipeline } = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.2.0');
      asr = await pipeline('automatic-speech-recognition', 'onnx-community/whisper-base', {
        device: 'wasm',
        dtype: { encoder_model: 'fp32', decoder_model_merged: 'q4' },
        progress_callback: p => {
          if (p.status === 'progress') self.postMessage({ progress: Math.round(p.progress) });
        },
      });
    }
    const result = await asr(data.audio, { language: 'russian', task: 'transcribe' });
    self.postMessage({ text: result.text });
  } catch (e) {
    asr = undefined;
    self.postMessage({ error: e?.message || String(e) });
  }
};
