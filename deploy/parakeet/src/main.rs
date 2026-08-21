use std::env;
use std::io::{self, BufRead, Write};
use std::path::Path;
use std::time::Instant;

use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine;
use serde::Deserialize;
use serde_json::{json, Value};
use transcribe_cpp::{
    init_backends_default, Backend, CommitPolicy, Model, ModelOptions, RunOptions,
    SessionOptions, StreamOptions,
};

#[derive(Deserialize)]
struct Command {
    id: String,
    op: String,
    #[serde(default)]
    audio_b64: String,
}

fn emit(value: Value) {
    let mut out = io::stdout().lock();
    let _ = serde_json::to_writer(&mut out, &value);
    let _ = out.write_all(b"\n");
    let _ = out.flush();
}

fn error(id: &str, op: &str, message: impl std::fmt::Display) {
    emit(json!({"id": id, "op": op, "ok": false, "error": message.to_string()}));
}

fn decode_pcm16(encoded: &str) -> Result<Vec<f32>, String> {
    let bytes = BASE64
        .decode(encoded)
        .map_err(|error| format!("invalid base64: {error}"))?;
    if bytes.len() % 2 != 0 {
        return Err("PCM16 payload has an odd byte count".into());
    }
    Ok(bytes
        .chunks_exact(2)
        .map(|bytes| i16::from_le_bytes([bytes[0], bytes[1]]) as f32 / 32768.0)
        .collect())
}

fn requested_backend() -> Result<Backend, String> {
    match env::var("PARAKEET_BACKEND")
        .unwrap_or_else(|_| "auto".into())
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "auto" => Ok(Backend::Auto),
        "cpu" => Ok(Backend::Cpu),
        "vulkan" => Ok(Backend::Vulkan),
        value => Err(format!("unsupported PARAKEET_BACKEND: {value}")),
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    init_backends_default()?;
    let model_path =
        env::var("PARAKEET_MODEL_PATH").map_err(|_| "PARAKEET_MODEL_PATH is required")?;
    if !Path::new(&model_path).is_file() {
        return Err(format!("model not found: {model_path}").into());
    }
    let threads = env::var("PARAKEET_THREADS")
        .ok()
        .and_then(|value| value.parse::<i32>().ok())
        .unwrap_or(8)
        .max(1);
    let backend = requested_backend()?;

    let started = Instant::now();
    eprintln!(
        "[parakeet-worker] loading {model_path} (threads={threads}, backend={backend:?})"
    );
    let model = Model::load_with(
        &model_path,
        &ModelOptions {
            backend,
            ..Default::default()
        },
    )?;
    let capabilities = model.capabilities();
    if !capabilities.supports_streaming {
        return Err("model does not advertise streaming support".into());
    }
    let bound_backend = model.backend();
    let device = model.device()?;
    let architecture = model.arch();
    let variant = model.variant();
    let mut session = model.session_with(&SessionOptions {
        n_threads: threads,
        ..Default::default()
    })?;
    emit(json!({
        "id": "ready",
        "ok": true,
        "sample_rate": 16000,
        "backend": bound_backend,
        "device": device.name,
        "device_kind": device.kind,
        "arch": architecture,
        "variant": variant,
        "quantization": "Q8_0",
        "threads": threads,
        "supports_streaming": true,
        "load_s": started.elapsed().as_secs_f64()
    }));

    let stdin = io::stdin();
    let mut lines = stdin.lock().lines();
    while let Some(line) = lines.next() {
        let line = match line {
            Ok(value) => value,
            Err(_) => break,
        };
        let command: Command = match serde_json::from_str(&line) {
            Ok(value) => value,
            Err(error_value) => {
                error("", "parse", error_value);
                continue;
            }
        };
        if command.op == "shutdown" {
            emit(json!({"id": command.id, "op": "shutdown", "ok": true}));
            break;
        }
        if command.op == "ping" {
            emit(json!({"id": command.id, "op": "pong", "ok": true}));
            continue;
        }
        if command.op != "start" {
            error(&command.id, &command.op, "expected start");
            continue;
        }

        let stream_options = StreamOptions {
            commit_policy: CommitPolicy::Auto,
            ..Default::default()
        };
        let mut stream = match session.stream(&RunOptions::default(), &stream_options) {
            Ok(value) => value,
            Err(error_value) => {
                error(&command.id, "start", error_value);
                continue;
            }
        };
        emit(json!({"id": command.id, "op": "start", "ok": true}));

        while let Some(active_line) = lines.next() {
            let active_line = match active_line {
                Ok(value) => value,
                Err(_) => return Ok(()),
            };
            let active: Command = match serde_json::from_str(&active_line) {
                Ok(value) => value,
                Err(error_value) => {
                    error("", "parse", error_value);
                    continue;
                }
            };
            match active.op.as_str() {
                "feed" => match decode_pcm16(&active.audio_b64)
                    .and_then(|pcm| stream.feed(&pcm).map_err(|error_value| error_value.to_string()))
                {
                    Ok(update) => {
                        let text = stream.text();
                        emit(json!({
                            "id": active.id,
                            "op": "feed",
                            "ok": true,
                            "full": text.full,
                            "committed": text.committed,
                            "tentative": text.tentative,
                            "display": text.display(),
                            "revision": update.revision,
                            "input_received_ms": update.input_received_ms,
                            "audio_committed_ms": update.audio_committed_ms,
                            "buffered_ms": update.buffered_ms
                        }));
                    }
                    Err(error_value) => error(&active.id, "feed", error_value),
                },
                "finish" => {
                    match stream.finalize() {
                        Ok(update) => {
                            let text = stream.text();
                            emit(json!({
                                "id": active.id,
                                "op": "finish",
                                "ok": true,
                                "full": text.full,
                                "committed": text.committed,
                                "tentative": text.tentative,
                                "display": text.display(),
                                "revision": update.revision,
                                "is_final": update.is_final,
                                "input_received_ms": update.input_received_ms
                            }));
                        }
                        Err(error_value) => error(&active.id, "finish", error_value),
                    }
                    break;
                }
                "cancel" => {
                    emit(json!({"id": active.id, "op": "cancel", "ok": true}));
                    break;
                }
                _ => error(&active.id, &active.op, "expected feed, finish, or cancel"),
            }
        }
    }
    Ok(())
}
