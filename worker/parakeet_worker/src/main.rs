use std::env;
use std::io::{self, BufRead, Write};
use std::path::Path;
use std::time::Instant;

use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine;
use serde::Deserialize;
use serde_json::{json, Value};
use transcribe_cpp::{CommitPolicy, Model, RunOptions, SessionOptions, StreamOptions};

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
    let bytes = BASE64.decode(encoded).map_err(|e| format!("invalid base64: {e}"))?;
    if bytes.len() % 2 != 0 {
        return Err("PCM16 payload has an odd byte count".into());
    }
    Ok(bytes
        .chunks_exact(2)
        .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0)
        .collect())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model_path = env::var("PARAKEET_MODEL_PATH")
        .map_err(|_| "PARAKEET_MODEL_PATH is required")?;
    if !Path::new(&model_path).is_file() {
        return Err(format!("model not found: {model_path}").into());
    }
    let threads = env::var("PARAKEET_THREADS")
        .ok()
        .and_then(|v| v.parse::<i32>().ok())
        .unwrap_or(0)
        .max(0);

    let started = Instant::now();
    eprintln!("[parakeet-worker] loading {model_path} (threads={threads})");
    let model = Model::load(&model_path)?;
    let caps = model.capabilities();
    if !caps.supports_streaming {
        return Err("model does not advertise streaming support".into());
    }
    let backend = model.backend();
    let arch = model.arch();
    let variant = model.variant();
    let mut session = model.session_with(&SessionOptions {
        n_threads: threads,
        ..Default::default()
    })?;
    emit(json!({
        "id": "ready", "ok": true, "sample_rate": 16000,
        "backend": backend, "arch": arch, "variant": variant,
        "supports_streaming": true, "load_s": started.elapsed().as_secs_f64()
    }));

    let stdin = io::stdin();
    let mut lines = stdin.lock().lines();
    while let Some(line) = lines.next() {
        let line = match line { Ok(v) => v, Err(_) => break };
        let cmd: Command = match serde_json::from_str(&line) {
            Ok(v) => v,
            Err(e) => { error("", "parse", e); continue; }
        };
        if cmd.op == "shutdown" {
            emit(json!({"id": cmd.id, "op": "shutdown", "ok": true}));
            break;
        }
        if cmd.op == "ping" {
            emit(json!({"id": cmd.id, "op": "pong", "ok": true}));
            continue;
        }
        if cmd.op != "start" {
            error(&cmd.id, &cmd.op, "expected start");
            continue;
        }

        let stream_opts = StreamOptions {
            commit_policy: CommitPolicy::Auto,
            ..Default::default()
        };
        let mut stream = match session.stream(&RunOptions::default(), &stream_opts) {
            Ok(v) => v,
            Err(e) => { error(&cmd.id, "start", e); continue; }
        };
        emit(json!({"id": cmd.id, "op": "start", "ok": true}));

        while let Some(active_line) = lines.next() {
            let active_line = match active_line { Ok(v) => v, Err(_) => return Ok(()) };
            let active: Command = match serde_json::from_str(&active_line) {
                Ok(v) => v,
                Err(e) => { error("", "parse", e); continue; }
            };
            match active.op.as_str() {
                "feed" => match decode_pcm16(&active.audio_b64).and_then(|pcm| {
                    stream.feed(&pcm).map_err(|e| e.to_string())
                }) {
                    Ok(update) => {
                        let text = stream.text();
                        emit(json!({
                            "id": active.id, "op": "feed", "ok": true,
                            "full": text.full, "committed": text.committed,
                            "tentative": text.tentative, "display": text.display(),
                            "revision": update.revision,
                            "input_received_ms": update.input_received_ms,
                            "audio_committed_ms": update.audio_committed_ms,
                            "buffered_ms": update.buffered_ms
                        }));
                    }
                    Err(e) => error(&active.id, "feed", e),
                },
                "finish" => {
                    match stream.finalize() {
                        Ok(update) => {
                            let text = stream.text();
                            emit(json!({
                                "id": active.id, "op": "finish", "ok": true,
                                "full": text.full, "committed": text.committed,
                                "tentative": text.tentative, "display": text.display(),
                                "revision": update.revision, "is_final": update.is_final,
                                "input_received_ms": update.input_received_ms
                            }));
                        }
                        Err(e) => error(&active.id, "finish", e),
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
