//! The HTTP side: the token, `/health`, `/voices`, `/speak`, `/models`, and what the sockets share of reading requests.
//! README.md specifies the whole API.

use crate::rooms::Hub;
use crate::speech::{Say, Speech};
use crate::{listen, rooms, stream};
use axum::body::Body;
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::{header, HeaderValue, StatusCode};
use axum::middleware::{from_fn_with_state, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Value};
use speech_engine::{Heard, HEARD, LANGUAGES, SAMPLE_RATE, VOICES};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Instant;

pub const ENGINE: &str = "supertonic";
/// What `/health` says of this API: raised when a client written against it before would no longer do. The plugin asks
/// for the least it needs (`NEEDED_API` in server-check.ts).
const API: u32 = 1;
const MAX_TEXT: usize = 2000;

pub struct App {
    pub token: String,
    pub speech: Arc<Speech>,
    pub hub: Arc<Hub>,
}

pub fn router(app: Arc<App>) -> Router {
    Router::new()
        .route("/health", get(|| async { Json(json!({ "ok": true, "server": "pi-speech", "version": env!("CARGO_PKG_VERSION"), "api": API })) }))
        .route("/voices", get(|| async { Json(voices()) }))
        .route("/speak", post(speak))
        .route("/speak/stream", get(stream::handle))
        .route("/listen", get(listen::handle))
        .route("/room", get(rooms::handle))
        .route("/models", get(|State(app): State<Arc<App>>| async move { Json(app.speech.models.report()) }))
        .route("/models/download", post(download))
        .layer(DefaultBodyLimit::max(64 * 1024))
        .layer(from_fn_with_state(app.clone(), authorize))
        .with_state(app)
}

/// Compares without saying by its time where they differ.
fn same(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0, |all, (x, y)| all | (x ^ y)) == 0
}

async fn authorize(State(app): State<Arc<App>>, request: Request, next: Next) -> Response {
    let given = request.headers().get(header::AUTHORIZATION).map_or(&b""[..], |value| value.as_bytes());
    if request.uri().path() == "/health" || same(given, format!("Bearer {}", app.token).as_bytes()) {
        next.run(request).await
    } else {
        (StatusCode::UNAUTHORIZED, Json(json!({ "error": "unauthorized" }))).into_response()
    }
}

pub fn refuse(status: StatusCode, code: &str, message: &str) -> Response {
    (status, Json(json!({ "code": code, "message": message }))).into_response()
}

fn voices() -> Value {
    let list = |pairs: &[(&str, &str)], prefix: &str| -> Vec<Value> {
        pairs.iter().map(|(id, name)| json!({ "id": format!("{prefix}{id}"), "name": name })).collect()
    };
    json!({
        "engines": [{
            "id": ENGINE,
            "name": "Supertonic 3",
            "streaming": false,
            "sampleRate": SAMPLE_RATE,
            "voices": list(VOICES, "supertonic-"),
            "languages": list(LANGUAGES, ""),
            "defaultLanguage": LANGUAGES[0].0,
        }],
        "heard": HEARD.iter().map(|heard| json!({ "id": heard.id, "name": heard.name })).collect::<Vec<_>>(),
        "default": { "engine": ENGINE, "voice": voice_id(VOICES[0].0), "language": LANGUAGES[0].0 },
    })
}

pub fn voice_id(voice: &str) -> String {
    format!("{ENGINE}-{voice}")
}

/// Whether a field says something: not when it is absent, null, "", 0 or false.
fn given(value: Option<&Value>) -> Option<String> {
    match value? {
        Value::Null | Value::Bool(false) => None,
        Value::String(text) => (!text.is_empty()).then(|| text.clone()),
        Value::Number(number) if number.as_f64() == Some(0.0) => None,
        other => Some(other.to_string()),
    }
}

/// The voice of `{engine?, voice?}`; the default without either. `voice` is a voice id from `/voices`.
pub fn resolve(engine: Option<&Value>, voice: Option<&Value>) -> Result<&'static str, String> {
    let engine = given(engine);
    if let Some(voice) = given(voice) {
        let found = voice.strip_prefix("supertonic-").and_then(|name| VOICES.iter().find(|(id, _)| *id == name));
        let Some((id, _)) = found else { return Err(format!("unknown voice {voice}")) };
        if engine.is_some_and(|engine| engine != ENGINE) {
            return Err("voice does not belong to engine".into());
        }
        return Ok(id);
    }
    match engine {
        Some(engine) if engine != ENGINE => Err(format!("unknown engine {engine}")),
        _ => Ok(VOICES[0].0),
    }
}

/// A language code; the default when none is given.
pub fn resolve_language(value: Option<&Value>) -> Result<&'static str, String> {
    match value {
        None | Some(Value::Null) => Ok(LANGUAGES[0].0),
        Some(Value::String(code)) if code.is_empty() => Ok(LANGUAGES[0].0),
        Some(value) => {
            let known = value.as_str().and_then(|code| LANGUAGES.iter().find(|(known, _)| *known == code));
            let shown = value.as_str().map_or_else(|| value.to_string(), str::to_string);
            known.map(|(code, _)| *code).ok_or_else(|| format!("unknown language {shown} for engine {ENGINE}"))
        }
    }
}

/// The language somebody speaks, one of `/voices`' `heard`; none for null or "": Parakeet.
pub fn resolve_heard(value: Option<&Value>) -> Result<Option<&'static Heard>, String> {
    let Some(id) = given(value) else { return Ok(None) };
    HEARD.iter().find(|heard| heard.id == id).map(Some).ok_or_else(|| format!("unknown language to hear: {id}"))
}

/// A number, or a text that is one.
pub fn number(value: &Value) -> Option<f32> {
    match value {
        Value::Number(number) => number.as_f64().map(|n| n as f32),
        Value::String(text) => text.trim().parse().ok(),
        _ => None,
    }
}

pub fn parse_speed(value: Option<&Value>) -> Result<Option<f32>, String> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(value) => match number(value) {
            Some(speed) if (0.5..=2.0).contains(&speed) => Ok(Some(speed)),
            _ => Err("invalid speed".into()),
        },
    }
}

pub fn parse_say(body: &Value) -> Result<Say, String> {
    let text = body.get("text").and_then(Value::as_str).ok_or("expected {text, engine?, voice?, speed?, language?}")?;
    let text = text.trim();
    if text.is_empty() || text.chars().count() > MAX_TEXT {
        return Err("invalid text".into());
    }
    Ok(Say {
        text: text.to_string(),
        voice: resolve(body.get("engine"), body.get("voice"))?,
        speed: parse_speed(body.get("speed"))?,
        language: resolve_language(body.get("language"))?,
    })
}

/// Whether `id` may name an utterance or a participant.
pub fn valid_id(id: &str) -> bool {
    (1..=64).contains(&id.len()) && id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

async fn speak(State(app): State<Arc<App>>, body: axum::body::Bytes) -> Response {
    let bad = |message: String| (StatusCode::BAD_REQUEST, Json(json!({ "error": message }))).into_response();
    let say = match serde_json::from_slice(&body).map_err(|error| error.to_string()).and_then(|body| parse_say(&body)) {
        Ok(say) => say,
        Err(error) => return bad(error),
    };
    let started = Instant::now();
    let voice = say.voice;
    let (chunks, mut heard) = tokio::sync::mpsc::unbounded_channel();
    // The client went away: `stop` is set as this future is dropped.
    let stop = StopOnDrop(Arc::new(AtomicBool::new(false)));
    let said = app.speech.say(say, stop.0.clone(), chunks);
    let collect = async {
        let mut pcm = vec![];
        while let Some(chunk) = heard.recv().await {
            pcm.extend(chunk);
        }
        pcm
    };
    let (result, pcm) = tokio::join!(said, collect);
    if let Err(error) = result {
        eprintln!("speak: {error:#}");
        return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({ "error": format!("{error:#}") }))).into_response();
    }
    let mut response = Response::new(Body::from(wav(&pcm)));
    let headers = response.headers_mut();
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static("audio/wav"));
    headers.insert("X-Synthesis-Ms", HeaderValue::from(started.elapsed().as_millis() as u64));
    headers.insert("X-Voice", HeaderValue::from_str(&voice_id(voice)).unwrap());
    response
}

pub struct StopOnDrop(pub Arc<AtomicBool>);

impl Drop for StopOnDrop {
    fn drop(&mut self) {
        self.0.store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

/// `pcm` (16-bit mono) as a WAV file.
pub fn wav(pcm: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(44 + pcm.len());
    out.extend(b"RIFF");
    out.extend((36 + pcm.len() as u32).to_le_bytes());
    out.extend(b"WAVEfmt ");
    out.extend(16u32.to_le_bytes());
    out.extend(1u16.to_le_bytes());
    out.extend(1u16.to_le_bytes());
    out.extend(SAMPLE_RATE.to_le_bytes());
    out.extend((SAMPLE_RATE * 2).to_le_bytes());
    out.extend(2u16.to_le_bytes());
    out.extend(16u16.to_le_bytes());
    out.extend(b"data");
    out.extend((pcm.len() as u32).to_le_bytes());
    out.extend(pcm);
    out
}

async fn download(State(app): State<Arc<App>>) -> Response {
    app.speech.models.download();
    (StatusCode::ACCEPTED, Json(app.speech.models.report())).into_response()
}
