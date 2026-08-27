import { createStore } from "/js/AlpineStore.js";

const ROOT = "/plugins/unified_voice/webui";
const ASSET_VERSION = "3.2.0";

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
  _userEnded: false,
  _micLost: false,
  _wakeLock: null,
  _reconnectAttempts: 0,
  _reconnectTimer: null,
  _pendingReconnect: false,
  _inputSource: null,
  _visibilityHandler: null,
  _pageshowHandler: null,
  _resumeHandler: null,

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
    this._userEnded = false;
    this._pendingReconnect = false;
    this._reconnectAttempts = 0;
    this._micLost = false;
    this._attachLifecycleListeners();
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
      for (const track of this.stream.getAudioTracks?.() || []) {
        track.onended = () => { this._micLost = true; };
      }
      this.audioContext = createCallAudioContext();
      this.audioContext.onstatechange = () => {
        if (this.audioContext?.state === "suspended" && this.connected && !document.hidden) {
          this.audioContext.resume().catch(() => {});
        }
      };
      await Promise.all([
        this.audioContext.audioWorklet.addModule(`${ROOT}/audio-input-processor.js?v=${ASSET_VERSION}`),
        this.audioContext.audioWorklet.addModule(`${ROOT}/audio-output-processor.js?v=${ASSET_VERSION}`),
      ]);
      await this.audioContext.resume();

      this._inputSource = this.audioContext.createMediaStreamSource(this.stream);
      this.inputNode = new AudioWorkletNode(this.audioContext, "unified-voice-input");
      this.inputSink = this.audioContext.createGain();
      this.inputSink.gain.value = 0;
      this._inputSource.connect(this.inputNode).connect(this.inputSink).connect(this.audioContext.destination);
      this.outputNode = new AudioWorkletNode(this.audioContext, "unified-voice-output");
      this.outputNode.connect(this.audioContext.destination);
      this.inputNode.port.onmessage = (event) => this._onInput(event.data);
      this.outputNode.port.onmessage = (event) => this._onOutput(event.data);

      this._openSocket(contextId);
    } catch (error) {
      this.error = error?.message || String(error);
      await this._cleanup(false);
    }
  },

  _openSocket(contextId) {
    const protocol = location.protocol === "https:" ? "wss:" : "ws:";
    const url = `${protocol}//${location.host}/voice?context_id=${encodeURIComponent(contextId)}`;
    return new Promise((resolve) => {
      let socket;
      try {
        socket = new WebSocket(url);
      } catch (error) {
        this.error = error?.message || String(error);
        this.connected = false;
        this.connecting = false;
        resolve(false);
        if (!this._userEnded && this.open) {
          if (document.hidden) {
            this._pendingReconnect = true;
            this.status = "Reconnecting…";
          } else {
            this._scheduleReconnect();
          }
        }
        return;
      }
      this.socket = socket;
      this.connecting = true;
      socket.binaryType = "arraybuffer";
      socket.onopen = async () => {
        if (this.socket !== socket || this._userEnded) {
          resolve(false);
          return;
        }
        this.connected = true;
        this.connecting = false;
        this.startedAt = Date.now();
        this.status = "Listening";
        const settings = this.stream?.getAudioTracks?.()[0]?.getSettings?.() || {};
        const capture = Object.fromEntries([
          "sampleRate", "sampleSize", "channelCount", "echoCancellation",
          "noiseSuppression", "autoGainControl", "latency",
        ].filter((key) => settings[key] !== undefined).map((key) => [key, settings[key]]));
        socket.send(JSON.stringify({
          type: "client_audio_config",
          capture,
          audio_context_rate: this.audioContext?.sampleRate || 0,
          mobile: /Android|iPhone|iPad|iPod/i.test(navigator.userAgent),
        }));
        if (!this.timer) this.timer = window.setInterval(() => this._tick(), 1000);
        await this._requestWakeLock();
        this._configureMediaSession();
        resolve(this.socket === socket && socket.readyState === WebSocket.OPEN);
      };
      socket.onmessage = (event) => this._onMessage(event);
      socket.onerror = () => { this.error = "Voice connection failed."; };
      socket.onclose = () => {
        if (this.socket !== socket) {
          resolve(false);
          return;
        }
        this.socket = null;
        this.connected = false;
        this.connecting = false;
        resolve(false);
        if (this._userEnded) return;
        if (document.hidden) {
          this._pendingReconnect = true;
          this.status = "Reconnecting…";
          return;
        }
        this._scheduleReconnect();
      };
    });
  },

  _scheduleReconnect() {
    if (this._reconnectTimer || this._reconnectAttempts >= 3 || this._userEnded || !this.open) return;
    const attempt = this._reconnectAttempts;
    this._reconnectAttempts += 1;
    this.status = "Reconnecting…";
    this._reconnectTimer = window.setTimeout(async () => {
      this._reconnectTimer = null;
      if (this._userEnded || !this.open || this.socket?.readyState === WebSocket.OPEN) return;
      try {
        await this._reconnect();
      } catch (_error) {
        if (this._userEnded || !this.open) return;
        if (this._reconnectAttempts >= 3) {
          this.error = "Voice connection lost. End the call and try again.";
          await this._cleanup(false);
        } else {
          this._scheduleReconnect();
        }
      }
    }, 1000 * (2 ** attempt));
  },

  async _reconnect() {
    if (this._userEnded || !this.open) return false;
    const track = this.stream?.getAudioTracks?.()[0];
    if (this._micLost || track?.readyState === "ended" || !this.stream) {
      await this._reacquireMicrophone();
    }
    if (!this.audioContext || !this.inputNode) throw new Error("Voice audio is unavailable.");
    const connected = await this._openSocket(this.contextId);
    if (!connected) throw new Error("Voice connection failed.");
    this._reconnectAttempts = 0;
    return true;
  },

  async _reacquireMicrophone() {
    if (!this.audioContext || !this.inputNode) throw new Error("Voice audio is unavailable.");
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    });
    for (const track of stream.getAudioTracks?.() || []) {
      track.onended = () => { this._micLost = true; };
    }
    try { this._inputSource?.disconnect(); } catch (_error) {}
    this.stream = stream;
    this._inputSource = this.audioContext.createMediaStreamSource(this.stream);
    this._inputSource.connect(this.inputNode);
    this._micLost = false;
  },

  _attachLifecycleListeners() {
    this._detachLifecycleListeners();
    this._visibilityHandler = () => {
      if (!document.hidden) this._recover().catch(() => {});
    };
    this._pageshowHandler = () => { this._recover().catch(() => {}); };
    document.addEventListener("visibilitychange", this._visibilityHandler);
    window.addEventListener("pageshow", this._pageshowHandler);
    if ("onresume" in document) {
      this._resumeHandler = () => { this._recover().catch(() => {}); };
      document.addEventListener("resume", this._resumeHandler);
    }
  },

  _detachLifecycleListeners() {
    if (this._visibilityHandler) document.removeEventListener("visibilitychange", this._visibilityHandler);
    if (this._pageshowHandler) window.removeEventListener("pageshow", this._pageshowHandler);
    if (this._resumeHandler) document.removeEventListener("resume", this._resumeHandler);
    this._visibilityHandler = null;
    this._pageshowHandler = null;
    this._resumeHandler = null;
  },

  async _recover() {
    if (!this.open) {
      this._detachLifecycleListeners();
      return;
    }
    if (!document.hidden && this.audioContext?.state === "suspended") {
      await this.audioContext.resume().catch(() => {});
    }
    const track = this.stream?.getAudioTracks?.()[0];
    if (this._micLost || track?.readyState === "ended" || !this.stream) {
      await this._reacquireMicrophone();
    }
    if (this._pendingReconnect || !this.socket || this.socket.readyState === WebSocket.CLOSED) {
      this._pendingReconnect = false;
      try {
        await this._reconnect();
      } catch (_error) {
        if (!this._userEnded && this.open && !document.hidden) this._scheduleReconnect();
      }
    }
    await this._requestWakeLock();
  },

  async _requestWakeLock() {
    if (!navigator.wakeLock || !this.open || this._wakeLock?.released === false) return;
    try { this._wakeLock = await navigator.wakeLock.request("screen"); } catch (_error) {}
  },

  _configureMediaSession() {
    if (!("mediaSession" in navigator)) return;
    try {
      if (typeof MediaMetadata !== "undefined") {
        navigator.mediaSession.metadata = new MediaMetadata({ title: "Voice call", artist: "Agent Zero" });
      }
      if (typeof navigator.mediaSession.setActionHandler === "function") {
        navigator.mediaSession.setActionHandler("hangup", () => this.end());
        navigator.mediaSession.setActionHandler("togglemicrophone", () => this.toggleMute());
      }
    } catch (_error) {}
  },

  async end() {
    this._userEnded = true;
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
    } else if (message.type === "checkpoint") {
      this.socket.send(JSON.stringify({
        type: "audio_checkpoint",
        checkpoint_id: message.checkpointId,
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
      case "audio_duck": this.outputNode?.port.postMessage({
        type: "gain",
        value: message.gain ?? 0.18,
        paused: Boolean(message.pause),
        checkpointId: message.checkpoint_id,
      }); break;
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
    if (this._reconnectTimer) window.clearTimeout(this._reconnectTimer);
    this._reconnectTimer = null;
    this._detachLifecycleListeners();
    if (this._wakeLock) {
      try { await this._wakeLock.release(); } catch (_error) {}
      this._wakeLock = null;
    }
    this.socket = null;
    this.connected = false;
    this.connecting = false;
    this.state = "IDLE";
    this.status = "Ready";
    this.level = 0;
    this.currentAudio = null;
    this.drainGeneration = null;
    this.outputIdle = true;
    this._pendingReconnect = false;
    for (const track of this.stream?.getTracks?.() || []) track.stop();
    this._micLost = false;
    this.stream = null;
    try { this._inputSource?.disconnect(); } catch (_error) {}
    this._inputSource = null;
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
