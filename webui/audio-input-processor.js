class UnifiedVoiceInputProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.targetRate = 16000;
    this.chunkSamples = 640;
    this.pending = [];
    this.position = 0;
    this.muted = false;
    this.port.onmessage = (event) => {
      if (event.data?.type === "mute") this.muted = Boolean(event.data.value);
    };
  }

  process(inputs) {
    const input = inputs[0]?.[0];
    if (!input || this.muted) return true;
    const ratio = sampleRate / this.targetRate;
    while (this.position < input.length) {
      const start = Math.floor(this.position);
      const end = Math.min(input.length, Math.max(start + 1, Math.floor(this.position + ratio)));
      let total = 0;
      for (let i = start; i < end; i += 1) total += input[i];
      this.pending.push(total / Math.max(1, end - start));
      this.position += ratio;
    }
    this.position -= input.length;

    while (this.pending.length >= this.chunkSamples) {
      const pcm = new Int16Array(this.chunkSamples);
      let peak = 0;
      for (let i = 0; i < this.chunkSamples; i += 1) {
        const value = Math.max(-1, Math.min(1, this.pending[i]));
        peak = Math.max(peak, Math.abs(value));
        pcm[i] = value < 0 ? value * 32768 : value * 32767;
      }
      this.pending.splice(0, this.chunkSamples);
      this.port.postMessage({ type: "audio", buffer: pcm.buffer, peak }, [pcm.buffer]);
    }
    return true;
  }
}

registerProcessor("unified-voice-input", UnifiedVoiceInputProcessor);
