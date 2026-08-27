class UnifiedVoiceOutputProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.queue = [];
    this.gain = 1;
    this.targetGain = 1;
    this.paused = false;
    this.wasPlaying = false;
    this.progressClock = 0;
    this.playedByChunk = new Map();
    this.port.onmessage = (event) => {
      const message = event.data || {};
      if (message.type === "push" && message.samples?.length) {
        this.queue.push({
          samples: message.samples,
          offset: 0,
          chunkId: message.chunkId,
          generation: message.generation,
          sourceSamples: message.sourceSamples || message.samples.length,
          sourcePlayed: 0,
        });
      } else if (message.type === "gain") {
        this.targetGain = Math.max(0, Math.min(1, Number(message.value ?? 1)));
        this.paused = Boolean(message.paused);
        if (this.paused) {
          this.reportProgress();
          this.port.postMessage({
            type: "checkpoint",
            checkpointId: message.checkpointId,
          });
        }
      } else if (message.type === "reset") {
        this.queue = [];
        this.playedByChunk.clear();
        this.paused = false;
        this.wasPlaying = false;
        this.port.postMessage({ type: "idle" });
      }
    };
  }

  reportProgress() {
    for (const [key, playedSamples] of this.playedByChunk.entries()) {
      const split = key.indexOf(":");
      this.port.postMessage({
        type: "progress",
        generation: Number(key.slice(0, split)),
        chunkId: Number(key.slice(split + 1)),
        playedSamples,
      });
    }
  }

  process(_inputs, outputs) {
    const output = outputs[0]?.[0];
    if (!output) return true;
    output.fill(0);
    if (this.paused) return true;
    let out = 0;
    while (out < output.length && this.queue.length) {
      const segment = this.queue[0];
      const count = Math.min(output.length - out, segment.samples.length - segment.offset);
      const ratio = count / segment.samples.length;
      for (let i = 0; i < count; i += 1) {
        this.gain += (this.targetGain - this.gain) * 0.04;
        output[out + i] = segment.samples[segment.offset + i] * this.gain;
      }
      segment.offset += count;
      const previous = segment.sourcePlayed;
      segment.sourcePlayed = Math.min(
        segment.sourceSamples,
        segment.sourcePlayed + Math.round(segment.sourceSamples * ratio),
      );
      const key = `${segment.generation}:${segment.chunkId}`;
      const cumulative = (this.playedByChunk.get(key) || 0) + (segment.sourcePlayed - previous);
      this.playedByChunk.set(key, cumulative);
      out += count;
      this.progressClock += count;
      if (this.progressClock >= sampleRate / 10 || segment.offset >= segment.samples.length) {
        this.progressClock = 0;
        this.port.postMessage({
          type: "progress",
          chunkId: segment.chunkId,
          generation: segment.generation,
          playedSamples: cumulative,
        });
      }
      if (segment.offset >= segment.samples.length) this.queue.shift();
    }
    const playing = out > 0;
    if (playing && !this.wasPlaying) this.port.postMessage({ type: "playing" });
    if (!playing && this.wasPlaying && !this.queue.length) this.port.postMessage({ type: "idle" });
    this.wasPlaying = playing;
    return true;
  }
}

registerProcessor("unified-voice-output", UnifiedVoiceOutputProcessor);
