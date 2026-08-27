# Unified Voice

A complete voice layer for Agent Zero. It adds a call control to the selected
chat, continuous browser audio capture, streaming speech recognition and TTS,
CPU semantic end-of-turn detection, echo-cancellation constraints, staged
barge-in, and playback-aware history truncation.

The default architecture is a lean cascade: the browser audio plane handles
timing while Agent Zero remains the reasoning and tool layer. A GPU is not
required. Smart Turn v3.2 is an 8 MB CPU model and runs only after silence.
Active-call context tells the agent that input is ASR-derived and output is
spoken, favors conversational replies, requests clarification when uncertain
transcription changes intent, and preserves explicitly requested structured or
visual output. Committed transcripts use Agent Zero's normal user-message log
and history path with one shared ID, so voice turns survive reloads as visible
user messages. For tool-backed work, the agent can speak one brief initial
acknowledgement and occasional meaningful milestones while routine tool turns
remain silent; the completed answer is plain spoken text.

## Providers

| Modality | Providers | Config |
| --- | --- | --- |
| TTS | `remote_pockettts` (self-hosted service), `pocket_tts` (managed isolated runtime), `minimax` (cloud) | `tts_provider`, `tts_endpoint` |
| STT | `remote_parakeet` (self-hosted service), `parakeet` (in-process), `soniox`, `xai` | `stt_provider`, `stt_endpoint` |

## Installation

Install and enable the plugin in Agent Zero. The lifecycle hook installs only
framework-compatible dependencies. Local Pocket TTS is placed in an isolated
runtime under Agent Zero's persistent `usr/.cache/unified_voice`, avoiding its
NumPy 2 requirement conflicting with the framework. Smart Turn downloads on
first use and is also stored under `usr/`.

Select a chat and press **Call**. Browser capture requests acoustic echo
cancellation, noise suppression, and automatic gain control. A headset remains
the best baseline when validating a new microphone/speaker setup.

## Companion speech stack

For lower latency and independent service restarts, the reference deployment
runs speech services as two small containers next to Agent Zero. Everything
needed to build them ships in this plugin's `deploy/` directory:

```bash
cd deploy
docker compose -f compose.voice.yaml up -d --build
# optional GPU acceleration for STT: uncomment the /dev/dri device lines
```

- **pocket-tts** on :8001 — CPU, ~0.7 GiB. Voice models (`.safetensors`)
  go in `deploy/voices/` (bind-mounted read-only).
- **parakeet** on :8004 — Parakeet Unified Q8; Vulkan GPU when `/dev/dri`
  is passed, CPU otherwise; the model is stored in a
  named volume.

Then point the plugin at them (settings panel or `config.json`):

```json
{
  "tts_provider": "remote_pockettts",
  "tts_endpoint": "http://<host-or-localhost>:8001",
  "stt_provider": "remote_parakeet",
  "stt_endpoint": "http://<host-or-localhost>:8004"
}
```

When the containers share a Docker network with Agent Zero, the service
names (`http://pocket-tts:8001`, `http://parakeet:8004`) work directly.

The same service endpoints also serve standalone use — they are plain
HTTP servers, independent of this plugin.

## Call behavior

The call appears as a docked panel, so the chat remains visible and scrollable.
Calls auto-resume and reconnect when the page regains visibility; supported browsers
use a wake lock to keep the screen on during an active call.
Incoming speech during assistant playback first ducks output. Silero VAD v6.2
provides noise-resistant streaming speech probabilities, with the lightweight
energy detector retained as a no-fail fallback. Short audio is
transcribed and classified as a backchannel, command, or interruption. False
interruptions resume playback; committed interruptions clear unheard audio and
write only the source-word prefix backed by browser playback samples to chat
history. The browser checkpoints its exact PCM position when playback is
paused; the server transcribes that clean synthesized-audio prefix with the
configured STT provider and aligns the final recognized word back to the
assistant's source text. A proportional word-boundary estimate is retained only
as a recorded fallback. The assistant row is permanently truncated, while an
adjacent typed framework record preserves the interruption phase, reasoning,
full generated audit text, exact last-heard word, and delivery evidence. Thus
native provider replay cannot treat unheard output as delivered dialogue.
Connected calls remain registered by context, so later background and subagent
completion turns can be delivered without blocking the call.

## Configuration

See `default_config.yaml` for VAD, Smart Turn, barge-in, speaker verification,
streaming chunking, and provider settings. All common values are editable in
the settings panel.

## Requirements

`requirements.txt` contains framework-safe dependencies.
`requirements-runtime.txt` belongs only to the isolated Pocket TTS runtime.
Service-side dependencies live in `deploy/` Dockerfiles.
