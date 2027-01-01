//! `WS /listen`: microphone audio in, each utterance's text out. `Finals` (a connection's texts in the order spoken) and
//! `parse_silence` serve the rooms too.

use crate::api::{number, refuse, resolve_spoken, App};
use crate::segmenter::{Event, Segmenter, MAX_SILENCE, MIN_SILENCE, RATE};
use crate::socket::{self, Bounds, Out};
use crate::speech::{Decoder, Speech, NOT_READY};
use crate::endings::{Asked, Endings, Turn};
use axum::extract::ws::{Message, WebSocketUpgrade};
use axum::extract::{Query, State};
use axum::http::StatusCode;
use axum::response::Response;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};
use speech_engine::{Said, Spoken};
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

/// `turn` and `fixed` of a client's `vad` (`endings.rs`).
pub fn parse_turn(body: &Value) -> Result<Asked, String> {
    let fixed = body.get("fixed").map(|value| parse_silence(Some(value)).map_err(|error| error.replace("silence", "fixed"))).transpose()?;
    Ok(Asked { turn: body.get("turn").and_then(Value::as_bool), fixed })
}

/// The same of a request: `?turn=1&fixed=0.8`; a refusal when it isn't one.
pub fn asked_turn(query: &HashMap<String, String>) -> Result<Asked, Response> {
    let mut body = json!({});
    if let Some(turn) = query.get("turn") {
        body["turn"] = (turn == "1").into();
    }
    if let Some(fixed) = query.get("fixed") {
        body["fixed"] = fixed.clone().into();
    }
    parse_turn(&body).map_err(|error| refuse(StatusCode::BAD_REQUEST, "invalid_config", &error))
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
    order: mpsc::UnboundedSender<(Instant, Turn, JoinHandle<anyhow::Result<Said>>)>,
}

impl Finals {
    pub fn new(speech: Arc<Speech>, out: Arc<Out>) -> Self {
        let (order, mut texts) = mpsc::unbounded_channel::<(Instant, Turn, JoinHandle<anyhow::Result<Said>>)>();
        let (judge, told) = (speech.clone(), out.clone());
        tokio::spawn(async move {
            while let Some((started, turn, text)) = texts.recv().await {
                // Every utterance gets its final, also one that failed: a client counts on it.
                let said = text.await.unwrap_or_else(|error| Err(error.into())).unwrap_or_else(|error| {
                    failed(&told, &error);
                    Said::default()
                });
                let noise = judge.noise(&said, turn.shape.voice);
                let why = turn.line(&said, noise);
                eprintln!("turn: {why}");
                let text = if noise { "" } else { &*said.text };
                let silence = rounded(turn.shape.silent);
                let mut message = json!({ "type": "final", "text": text, "ms": started.elapsed().as_millis() as u64, "why": why, "silence": silence });
                if turn.open(text) {
                    message["unfinished"] = true.into();
                }
                told.json(message);
            }
        });
        Finals { decoder: Decoder::new(speech.clone()), speech, out, order }
    }

    pub fn spoken(&self) -> Option<&'static Spoken> {
        self.decoder.spoken
    }

    /// Loads the recognizer; `ready` once it is there.
    pub fn prepare(&self, ready: Option<Value>) {
        let (speech, out, spoken) = (self.speech.clone(), self.out.clone(), self.decoder.spoken);
        tokio::spawn(async move {
            match (speech.load_recognizer(spoken).await, ready) {
                (Ok(()), Some(message)) => out.json(message),
                (Ok(()), None) => {}
                (Err(error), _) => failed(&out, &error),
            }
        });
    }

    /// `{"type": "hear", "language"}`: the language spoken from here on. Whether its words say when somebody goes on
    /// (`Endings::words`).
    pub fn hear(&mut self, body: &Value) -> Result<bool, String> {
        let spoken = resolve_spoken(body.get("language"))?;
        self.decoder.forget();
        self.decoder.spoken = spoken;
        self.prepare(Some(json!({ "type": "hear", "language": spoken.map(|spoken| spoken.id) })));
        Ok(spoken.is_none_or(|spoken| ["en", "de"].contains(&spoken.id)))
    }

    pub fn pause(&mut self, samples: Vec<f32>) {
        self.decoder.pause(samples);
    }

    /// What was said up to the pause now going on, once it is decoded.
    pub fn said(&self) -> Option<&Said> {
        self.decoder.said()
    }

    pub fn end(&mut self, samples: Vec<f32>, turn: Turn) {
        let _ = self.order.send((Instant::now(), turn, self.decoder.end(samples)));
    }

    pub fn forget(&mut self) {
        self.decoder.forget();
    }

    /// This much of the utterance is over, and it goes on.
    pub fn piece(&mut self, samples: Vec<f32>) {
        self.decoder.piece(samples);
    }

    pub fn reset(&mut self) {
        self.decoder.reset();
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
    let turn = match asked_turn(&query) {
        Ok(turn) => turn,
        Err(refusal) => return refusal,
    };
    if !app.speech.models.ready() {
        return refuse(StatusCode::SERVICE_UNAVAILABLE, "not_ready", NOT_READY);
    }
    let mut segmenter = app.speech.segmenter(silence);
    upgrade.max_message_size(1 << 20).on_upgrade(move |socket| async move {
        let _user = app.speech.connect(false);
        let out = Out::new(Bounds::NONE);
        let mut messages = socket::run(socket, out.clone());
        let mut finals = Finals::new(app.speech.clone(), out.clone());
        finals.prepare(None);
        let mut endings = Endings::new(app.speech.clone(), turn);
        out.json(json!({ "type": "ready", "sampleRate": RATE, "silence": rounded(segmenter.silence()) }));
        let mut last = Instant::now();
        let mut stall = tokio::time::interval(Duration::from_millis(200));
        loop {
            let events = tokio::select! {
                _ = stall.tick() => {
                    let idle = last.elapsed().as_secs_f32();
                    if !endings.stalled(&segmenter, idle) {
                        continue;
                    }
                    eprintln!("listen: audio stalled {idle:.1} s mid-utterance; ending it");
                    segmenter.flush()
                }
                answer = endings.answer() => endings.answered(answer, &mut segmenter, finals.said()).into_iter().collect(),
                message = messages.next() => match message {
                    None => break,
                    Some(Message::Binary(data)) => {
                        last = Instant::now();
                        let mut events = segmenter.accept(&samples(&data));
                        events.extend(endings.listen(&mut segmenter, finals.said()));
                        events
                    }
                    Some(Message::Text(text)) => {
                        command(&text, &mut segmenter, &mut finals, &mut endings, &out);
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
                    Event::Piece(samples) => finals.piece(samples),
                    Event::End(samples) => {
                        out.json(json!({ "type": "speech_end" }));
                        finals.end(samples, endings.why(&segmenter));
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

fn command(text: &str, segmenter: &mut Segmenter, finals: &mut Finals, endings: &mut Endings, out: &Out) {
    let Ok(body) = serde_json::from_str::<Value>(text) else { return };
    match body.get("type").and_then(Value::as_str) {
        Some("reset") => {
            let speaking = segmenter.speaking;
            segmenter.reset();
            finals.reset();
            if speaking {
                out.json(json!({ "type": "speech_end" }));
            }
        }
        Some("hear") => match finals.hear(&body) {
            Ok(words) => endings.words = words,
            Err(message) => out.json(json!({ "type": "error", "code": "invalid_config", "message": message })),
        },
        Some("vad") => match parse_silence(body.get("silence")).and_then(|silence| Ok((silence, parse_turn(&body)?))) {
            Ok((silence, turn)) => {
                endings.set(turn);
                if endings.on { segmenter.extend_silence(silence) } else { segmenter.set_silence(silence) }
                out.json(json!({ "type": "vad", "silence": rounded(segmenter.next_silence()) }));
            }
            Err(message) => out.json(json!({ "type": "error", "code": "invalid_config", "message": message })),
        },
        _ => {}
    }
}
