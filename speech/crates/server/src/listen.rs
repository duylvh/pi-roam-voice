//! `WS /listen`: microphone audio in, each utterance's text out. `Finals` (a connection's texts in the order spoken) and
//! `parse_silence` serve the rooms too.

use crate::api::{number, refuse, resolve_heard, App};
use crate::segmenter::{Event, Segmenter, MAX_SILENCE, MIN_SILENCE, RATE};
use crate::socket::{self, Bounds, Out};
use crate::speech::{Decoder, Speech, NOT_READY};
use axum::extract::ws::{Message, WebSocketUpgrade};
use axum::extract::{Query, State};
use axum::http::StatusCode;
use axum::response::Response;
use serde_json::{json, Value};
use speech_engine::Heard;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::mpsc;
use tokio::task::JoinHandle;

/// The end-of-speech pause a client asks for.
pub fn parse_silence(value: Option<&Value>) -> Result<f32, String> {
    let seconds = value.and_then(number).ok_or("silence must be a number of seconds")?;
    if !(MIN_SILENCE..=MAX_SILENCE).contains(&seconds) {
        return Err(format!("silence must be {MIN_SILENCE:.1}-{MAX_SILENCE:.1} s"));
    }
    Ok(seconds)
}

/// `?silence=` of a request; a refusal when it isn't one.
pub fn asked_silence(query: &HashMap<String, String>) -> Result<Option<f32>, Response> {
    let Some(value) = query.get("silence") else { return Ok(None) };
    parse_silence(Some(&Value::String(value.clone())))
        .map(Some)
        .map_err(|error| refuse(StatusCode::BAD_REQUEST, "invalid_config", &error))
}

/// 16-bit little-endian PCM as samples.
pub fn samples(data: &[u8]) -> Vec<f32> {
    data.chunks_exact(2).map(|pair| i16::from_le_bytes([pair[0], pair[1]]) as f32 / 32768.0).collect()
}

/// A connection's decodes: their texts go out in the order spoken, even when a later one is done first.
pub struct Finals {
    decoder: Decoder,
    speech: Arc<Speech>,
    out: Arc<Out>,
    order: mpsc::UnboundedSender<(Instant, JoinHandle<anyhow::Result<String>>)>,
}

impl Finals {
    pub fn new(speech: Arc<Speech>, out: Arc<Out>) -> Self {
        let (decoder, told) = (Decoder::new(speech.clone()), out.clone());
        let (order, mut texts) = mpsc::unbounded_channel::<(Instant, JoinHandle<anyhow::Result<String>>)>();
        tokio::spawn(async move {
            while let Some((started, text)) = texts.recv().await {
                // Every utterance gets its final, also one that failed: a client counts on it.
                let text = text.await.unwrap_or_else(|error| Err(error.into())).unwrap_or_else(|error| {
                    failed(&told, &error);
                    String::new()
                });
                told.json(json!({ "type": "final", "text": text, "ms": started.elapsed().as_millis() as u64 }));
            }
        });
        Finals { decoder, speech, out, order }
    }

    pub fn heard(&self) -> Option<&'static Heard> {
        self.decoder.heard
    }

    /// Loads the recognizer; `ready` once it is there.
    pub fn prepare(&self, ready: Option<Value>) {
        let (speech, out, heard) = (self.speech.clone(), self.out.clone(), self.decoder.heard);
        tokio::spawn(async move {
            match (speech.prepare(heard).await, ready) {
                (Ok(()), Some(message)) => out.json(message),
                (Ok(()), None) => {}
                (Err(error), _) => failed(&out, &error),
            }
        });
    }

    /// `{"type": "hear", "language"}`: the language spoken from here on.
    pub fn hear(&mut self, body: &Value) -> Result<(), String> {
        let heard = resolve_heard(body.get("language"))?;
        self.decoder.forget();
        self.decoder.heard = heard;
        self.prepare(Some(json!({ "type": "hear", "language": heard.map(|heard| heard.id) })));
        Ok(())
    }

    pub fn pause(&mut self, samples: Vec<f32>) {
        self.decoder.pause(samples);
    }

    pub fn end(&mut self, samples: Vec<f32>) {
        let _ = self.order.send((Instant::now(), self.decoder.end(samples)));
    }

    pub fn forget(&mut self) {
        self.decoder.forget();
    }
}

fn failed(out: &Out, error: &anyhow::Error) {
    eprintln!("listen: {error:#}");
    out.json(json!({ "type": "error", "code": "recognizer_failed", "message": format!("Speech recognition failed: {error:#}") }));
}

pub async fn handle(State(app): State<Arc<App>>, Query(query): Query<HashMap<String, String>>, upgrade: WebSocketUpgrade) -> Response {
    let silence = match asked_silence(&query) {
        Ok(silence) => silence,
        Err(refusal) => return refusal,
    };
    if !app.speech.models.ready() {
        return refuse(StatusCode::SERVICE_UNAVAILABLE, "not_ready", NOT_READY);
    }
    let mut segmenter = app.speech.segmenter(silence);
    upgrade.max_message_size(1 << 20).on_upgrade(move |socket| async move {
        let _user = app.speech.connect();
        let out = Out::new(Bounds::NONE);
        let mut messages = socket::run(socket, out.clone());
        let mut finals = Finals::new(app.speech.clone(), out.clone());
        finals.prepare(None);
        out.json(json!({ "type": "ready", "sampleRate": RATE, "silence": rounded(segmenter.silence()) }));
        let mut last = Instant::now();
        let mut stall = tokio::time::interval(Duration::from_millis(200));
        loop {
            let events = tokio::select! {
                _ = stall.tick() => {
                    let idle = last.elapsed().as_secs_f32();
                    if !segmenter.stalled(idle) {
                        continue;
                    }
                    eprintln!("listen: audio stalled {idle:.1} s mid-utterance; ending it");
                    segmenter.flush()
                }
                message = messages.next() => match message {
                    None => break,
                    Some(Message::Binary(data)) => {
                        last = Instant::now();
                        segmenter.accept(&samples(&data))
                    }
                    Some(Message::Text(text)) => {
                        command(&text, &mut segmenter, &mut finals, &out);
                        continue;
                    }
                    Some(_) => continue,
                }
            };
            for event in events {
                match event {
                    Event::Start => out.json(json!({ "type": "speech_start" })),
                    Event::Pause(samples) => finals.pause(samples),
                    Event::Resume => finals.forget(),
                    Event::End(samples) => {
                        out.json(json!({ "type": "speech_end" }));
                        finals.end(samples);
                    }
                }
            }
        }
    })
}

/// A pause in seconds without the noise of a 32-bit float.
pub fn rounded(seconds: f32) -> f64 {
    (seconds as f64 * 1e4).round() / 1e4
}

fn command(text: &str, segmenter: &mut Segmenter, finals: &mut Finals, out: &Out) {
    let Ok(body) = serde_json::from_str::<Value>(text) else { return };
    match body.get("type").and_then(Value::as_str) {
        Some("reset") => {
            let speaking = segmenter.speaking;
            segmenter.reset();
            finals.forget();
            if speaking {
                out.json(json!({ "type": "speech_end" }));
            }
        }
        Some("hear") => {
            if let Err(message) = finals.hear(&body) {
                out.json(json!({ "type": "error", "code": "invalid_config", "message": message }));
            }
        }
        Some("vad") => match parse_silence(body.get("silence")) {
            Ok(silence) => {
                segmenter.set_silence(silence);
                out.json(json!({ "type": "vad", "silence": rounded(segmenter.next_silence()) }));
            }
            Err(message) => out.json(json!({ "type": "error", "code": "invalid_config", "message": message })),
        },
        _ => {}
    }
}
