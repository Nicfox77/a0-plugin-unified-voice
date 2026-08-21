import { createStore } from "/js/AlpineStore.js";

const ROOT = "/plugins/unified_voice/webui";

function resample(samples, sourceRate, targetRate) {
  if (sourceRate === targetRate) return samples;
  const length = Math.max(1, Math.round(samples.length * targetRate / sourceRate));
  const result = new Float32Array(length);
  const ratio = sourceRate / targetRate;
  for (let i = 0; i < length; i += 1) {
    const position = i * ratio;
    const index = Math.floor(position);
    const mix = position - index;
    const y0 = samples[Math.max(0, index - 1)];
    const y1 = samples[Math.min(samples.length - 1, index)];
    const y2 = samples[Math.min(samples.length - 1, index + 1)];
    const y3 = samples[Math.min(samples.length - 1, index + 2)];
    const a = (-0.5 * y0) + (1.5 * y1) - (1.5 * y2) + (0.5 * y3);
    const b = y0 - (2.5 * y1) + (2 * y2) - (0.5 * y3);
    const c = (-0.5 * y0) + (0.5 * y2);
    result[i] = Math.max(-1, Math.min(1, ((a * mix + b) * mix + c) * mix + y1));
  }
  return result;
}

function createCallAudioContext() {
  // Pocket TTS produces native 24 kHz PCM. Keeping the graph at that rate
  // preserves those samples and leaves hardware conversion to the browser's
  // native audio backend instead of resampling every WebSocket frame here.
  try {
    return new AudioContext({ latencyHint: "interactive", sampleRate: 24000 });
  } catch (_error) {
    return new AudioContext({ latencyHint: "interactive" });
  }
}

function pcm16(buffer) {
  const input = new Int16Array(buffer);
  const output = new Float32Array(input.length);
  for (let i = 0; i < input.length; i += 1) output[i] = input[i] / 32768;
  return output;
}

const model = {
  open: false,
  connecting: false,
  connected: false,
  muted: false,
  state: "IDLE",
  status: "Ready",
  provider: "",
  transcript: "",
  response: "",
  error: "",
  level: 0,
  contextId: "",
  startedAt: 0,
  elapsed: "00:00",
  socket: null,
  stream: null,
  audioContext: null,
  inputNode: null,
  outputNode: null,
  inputSink: null,
  timer: null,
  currentAudio: null,
  drainGeneration: null,
  outputIdle: true,

  async start(contextId) {
    if (this.connected || this.connecting) return;
    if (!contextId) {
      this.error = "Select Main before starting a call.";
      this.open = true;
      return;
    }
    this.open = true;
    this.connecting = true;
    this.error = "";
    this.contextId = contextId;
    this.status = "Requesting microphone";
    try {
      this.stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });
      this.audioContext = createCallAudioContext();
      await Promise.all([
        this.audioContext.audioWorklet.addModule(`${ROOT}/audio-input-processor.js`),
        this.audioContext.audioWorklet.addModule(`${ROOT}/audio-output-processor.js`),
      ]);
      await this.audioContext.resume();

      const source = this.audioContext.createMediaStreamSource(this.stream);
      this.inputNode = new AudioWorkletNode(this.audioContext, "unified-voice-input");
      this.inputSink = this.audioContext.createGain();
      this.inputSink.gain.value = 0;
      source.connect(this.inputNode).connect(this.inputSink).connect(this.audioContext.destination);
      this.outputNode = new AudioWorkletNode(this.audioContext, "unified-voice-output");
      this.outputNode.connect(this.audioContext.destination);
      this.inputNode.port.onmessage = (event) => this._onInput(event.data);
      this.outputNode.port.onmessage = (event) => this._onOutput(event.data);

      const protocol = location.protocol === "https:" ? "wss:" : "ws:";
      const url = `${protocol}//${location.host}/voice?context_id=${encodeURIComponent(contextId)}`;
      this.socket = new WebSocket(url);
      this.socket.binaryType = "arraybuffer";
      this.socket.onopen = () => {
        this.connected = true;
        this.connecting = false;
        this.startedAt = Date.now();
        this.status = "Listening";
        const settings = this.stream?.getAudioTracks?.()[0]?.getSettings?.() || {};
        const capture = Object.fromEntries([
          "sampleRate", "sampleSize", "channelCount", "echoCancellation",
          "noiseSuppression", "autoGainControl", "latency",
        ].filter((key) => settings[key] !== undefined).map((key) => [key, settings[key]]));
        this.socket.send(JSON.stringify({
          type: "client_audio_config",
          capture,
          audio_context_rate: this.audioContext?.sampleRate || 0,
          mobile: /Android|iPhone|iPad|iPod/i.test(navigator.userAgent),
        }));
        this.timer = window.setInterval(() => this._tick(), 1000);
      };
      this.socket.onmessage = (event) => this._onMessage(event);
      this.socket.onerror = () => { this.error = "Voice connection failed."; };
      this.socket.onclose = () => this._cleanup(false);
    } catch (error) {
      this.error = error?.message || String(error);
      await this._cleanup(false);
    }
  },

  async end() {
    if (this.socket?.readyState === WebSocket.OPEN) {
      this.socket.send(JSON.stringify({ type: "stop" }));
      this.socket.close(1000, "call ended");
    }
    await this._cleanup(true);
  },

  toggleMute() {
    this.muted = !this.muted;
    this.inputNode?.port.postMessage({ type: "mute", value: this.muted });
    for (const track of this.stream?.getAudioTracks?.() || []) track.enabled = !this.muted;
  },

  _onInput(message) {
    if (message?.type !== "audio") return;
    this.level = Math.min(1, Number(message.peak || 0) * 4);
    if (!this.muted && this.socket?.readyState === WebSocket.OPEN) this.socket.send(message.buffer);
  },

  _onOutput(message) {
    if (!message || !this.socket || this.socket.readyState !== WebSocket.OPEN) return;
    if (message.type === "progress") {
      this.socket.send(JSON.stringify({
        type: "audio_progress",
        chunk_id: message.chunkId,
        generation: message.generation,
        played_samples: message.playedSamples,
      }));
    } else if (message.type === "playing") {
      this.outputIdle = false;
    } else if (message.type === "idle") {
      this.outputIdle = true;
      this._finishDrain();
    }
  },

  _onMessage(event) {
    if (event.data instanceof ArrayBuffer) {
      if (!this.currentAudio || !this.outputNode || !this.audioContext) return;
      const source = pcm16(event.data);
      this.outputIdle = false;
      const samples = resample(source, this.currentAudio.sampleRate, this.audioContext.sampleRate);
      this.outputNode.port.postMessage({
        type: "push",
        samples,
        chunkId: this.currentAudio.chunkId,
        generation: this.currentAudio.generation,
        sourceSamples: source.length,
      }, [samples.buffer]);
      return;
    }
    let message;
    try { message = JSON.parse(event.data); } catch (_error) { return; }
    switch (message.type) {
      case "hello":
        if (message.protocol !== 2) this.error = "Voice protocol mismatch.";
        break;
      case "status":
        this.state = message.state || "IDLE";
        this.status = ({ IDLE: "Listening", LISTENING: "Hearing you", PROCESSING: "Thinking", SPEAKING: "Speaking", BARGE_IN: "Interrupted" })[this.state] || this.state;
        break;
      case "stt_provider": this.provider = message.label || message.provider || ""; break;
      case "transcript": this.transcript = message.text || ""; this.response = ""; break;
      case "llm_text": this.response += `${this.response ? " " : ""}${message.text || ""}`; break;
      case "audio_start":
        this.currentAudio = { sampleRate: message.sample_rate, chunkId: message.chunk_id, generation: message.generation };
        break;
      case "audio_duck": this.outputNode?.port.postMessage({ type: "gain", value: message.gain ?? 0.18, paused: Boolean(message.pause) }); break;
      case "audio_resume": this.outputNode?.port.postMessage({ type: "gain", value: 1, paused: false }); break;
      case "audio_clear":
        this.outputNode?.port.postMessage({ type: "reset" });
        this.outputNode?.port.postMessage({ type: "gain", value: 1 });
        this.response = "";
        this.drainGeneration = null;
        break;
      case "audio_drain": this.drainGeneration = message.generation; this._finishDrain(); break;
      case "stt_error":
      case "error": this.error = message.message || message.error || "Voice error"; break;
      default: break;
    }
  },

  _tick() {
    const seconds = Math.max(0, Math.floor((Date.now() - this.startedAt) / 1000));
    this.elapsed = `${String(Math.floor(seconds / 60)).padStart(2, "0")}:${String(seconds % 60).padStart(2, "0")}`;
  },

  _finishDrain() {
    if (!this.outputIdle || this.drainGeneration === null || this.socket?.readyState !== WebSocket.OPEN) return;
    this.socket.send(JSON.stringify({
      type: "audio_playback_finished",
      generation: this.drainGeneration,
    }));
    this.drainGeneration = null;
  },

  async _cleanup(closeOverlay) {
    if (this.timer) window.clearInterval(this.timer);
    this.timer = null;
    this.socket = null;
    this.connected = false;
    this.connecting = false;
    this.state = "IDLE";
    this.status = "Ready";
    this.level = 0;
    this.currentAudio = null;
    this.drainGeneration = null;
    this.outputIdle = true;
    for (const track of this.stream?.getTracks?.() || []) track.stop();
    this.stream = null;
    try { this.inputNode?.disconnect(); } catch (_error) {}
    try { this.outputNode?.disconnect(); } catch (_error) {}
    if (this.audioContext) await this.audioContext.close().catch(() => {});
    this.audioContext = null;
    this.inputNode = null;
    this.outputNode = null;
    if (closeOverlay) this.open = false;
  },
};

export const store = createStore("unifiedVoice", model);
