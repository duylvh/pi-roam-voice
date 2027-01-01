//! The HTTP side: the token, `/health`, `/voices`, `/speak`, `/transcribe`, `/models`, and what the sockets share of reading requests.
//! README.md specifies the whole API.

use crate::rooms::Hub;
use crate::natural::{self, checked, recording};
use crate::speech::{Say, Speech, Voice};
use crate::{listen, rooms, stream};
use axum::body::Body;
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::{header, HeaderValue, StatusCode};
use axum::middleware::{from_fn_with_state, Next};
use axum::response::{IntoResponse, Response};
use axum::extract::Path;
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use base64::Engine as _;
use serde_json::{json, Value};
use speech_engine::{Spoken, LANGUAGES, SPOKEN, SAMPLE_RATE, VOICES};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::{Duration, Instant};

pub const ENGINE: &str = "supertonic";
/// What `/health` says of this API: raised when a client written against it before would no longer do. The plugin asks
/// for the least it needs (`NEEDED_API` in server-check.ts).
const API: u32 = 1;
const MAX_TEXT: usize = 2000;
/// The largest body with a recording: 30 s of stereo at 48 kHz and 32 bits, in base64.
const MAX_RECORDING: usize = 16 << 20;

pub struct App {
    pub token: String,
    pub speech: Arc<Speech>,
    pub hub: Arc<Hub>,
}

pub fn router(app: Arc<App>) -> Router {
    Router::new()
        .route("/health", get(|| async { Json(json!({ "ok": true, "server": "pi-speech", "version": env!("CARGO_PKG_VERSION"), "api": API })) }))
        .route("/voices", get(|State(app): State<Arc<App>>| async move { Json(voices(&app.speech)) }).post(learn).layer(DefaultBodyLimit::max(MAX_RECORDING)))
        .route("/voices/{id}", delete(unlearn))
        .route("/transcribe", post(transcribe).layer(DefaultBodyLimit::max(MAX_RECORDING)))
        .route("/speak", post(speak))
        .route("/speak/stream", get(stream::handle))
        .route("/listen", get(listen::handle))
        .route("/room", get(rooms::handle))
        .route("/models", get(|State(app): State<Arc<App>>| async move { Json(report(&app.speech)) }))
        .route("/models/supertonic", delete(remove_supertonic))
        .route("/models/download", post(download))
        .route("/models/qwen", get(|State(app): State<Arc<App>>| async move { Json(app.speech.naturals.report()) }).delete(remove_naturals))
        .route("/models/qwen/download", post(download_naturals))
        .route("/models/qwen/accept", post(accept_naturals))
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

/// What there is to speak with. An engine whose `state` isn't `ready` can't be used yet, or not here.
fn voices(speech: &Speech) -> Value {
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
            "speeds": true,
            "state": speech.supertonic.report()["state"],
        }, {
            "id": natural::ENGINE,
            "name": natural::NAME,
            "streaming": true,
            "sampleRate": natural::SAMPLE_RATE,
            "voices": speech.naturals.voices.all().iter().map(|made| json!({ "id": made.id, "name": made.name, "made": made.here, "language": made.language })).collect::<Vec<_>>(),
            "languages": list(natural::LANGUAGES, ""),
            "defaultLanguage": natural::LANGUAGES[0].0,
            "speeds": false,
            "state": speech.naturals.report()["state"],
        }],
        "heard": SPOKEN.iter().map(|spoken| json!({ "id": spoken.id, "name": spoken.name })).collect::<Vec<_>>(),
        "default": { "engine": ENGINE, "voice": Voice::Quick(VOICES[0].0).id(), "language": LANGUAGES[0].0 },
    })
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
pub fn resolve(speech: &Speech, engine: Option<&Value>, voice: Option<&Value>) -> Result<Voice, String> {
    let engine = given(engine);
    let known = |engine: &str| engine == ENGINE || engine == natural::ENGINE;
    if let Some(voice) = given(voice) {
        let quick = voice.strip_prefix("supertonic-").and_then(|name| VOICES.iter().find(|(id, _)| *id == name)).map(|(id, _)| Voice::Quick(id));
        let found = quick.or_else(|| speech.naturals.voices.has(&voice).then(|| Voice::Natural(voice.as_str().into())));
        let Some(found) = found else { return Err(format!("unknown voice {voice}")) };
        if engine.is_some_and(|engine| engine != found.engine()) {
            return Err("voice does not belong to engine".into());
        }
        return Ok(found);
    }
    match engine {
        Some(engine) if !known(&engine) => Err(format!("unknown engine {engine}")),
        Some(engine) if engine == natural::ENGINE => {
            let first = speech.naturals.voices.all().into_iter().next().ok_or("engine qwen has no voice")?;
            Ok(Voice::Natural(first.id.into()))
        }
        _ => Ok(Voice::Quick(VOICES[0].0)),
    }
}

/// The code of a language `voice` speaks; the default when none is given.
pub fn resolve_language(voice: &Voice, value: Option<&Value>) -> Result<&'static str, String> {
    let languages = voice.languages();
    match value {
        None | Some(Value::Null) => Ok(languages[0].0),
        Some(Value::String(code)) if code.is_empty() => Ok(languages[0].0),
        Some(value) => {
            let known = value.as_str().and_then(|code| languages.iter().find(|(known, _)| *known == code));
            let shown = value.as_str().map_or_else(|| value.to_string(), str::to_string);
            known.map(|(code, _)| *code).ok_or_else(|| format!("unknown language {shown} for engine {}", voice.engine()))
        }
    }
}

/// The language somebody speaks, one of `/voices`' `heard`; none for null or "": Parakeet.
pub fn resolve_spoken(value: Option<&Value>) -> Result<Option<&'static Spoken>, String> {
    let Some(id) = given(value) else { return Ok(None) };
    SPOKEN.iter().find(|spoken| spoken.id == id).map(Some).ok_or_else(|| format!("unknown language to hear: {id}"))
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

pub fn parse_say(speech: &Speech, body: &Value) -> Result<Say, String> {
    let text = body.get("text").and_then(Value::as_str).ok_or("expected {text, engine?, voice?, speed?, language?}")?;
    let text = text.trim();
    if text.is_empty() || text.chars().count() > MAX_TEXT {
        return Err("invalid text".into());
    }
    let voice = resolve(speech, body.get("engine"), body.get("voice"))?;
    let language = resolve_language(&voice, body.get("language"))?;
    Ok(Say { texts: vec![text.to_string()], voice, speed: parse_speed(body.get("speed"))?, language, heard: Duration::ZERO })
}

/// Whether `id` may name an utterance or a participant.
pub fn valid_id(id: &str) -> bool {
    (1..=64).contains(&id.len()) && id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

fn bad(message: String) -> Response {
    (StatusCode::BAD_REQUEST, Json(json!({ "error": message }))).into_response()
}

fn failed(what: &str, error: anyhow::Error) -> Response {
    eprintln!("{what}: {error:#}");
    (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({ "error": format!("{error:#}") }))).into_response()
}

async fn speak(State(app): State<Arc<App>>, body: axum::body::Bytes) -> Response {
    let say = match serde_json::from_slice(&body).map_err(|error| error.to_string()).and_then(|body| parse_say(&app.speech, &body)) {
        Ok(say) => say,
        Err(error) => return bad(error),
    };
    let started = Instant::now();
    let voice = say.voice.clone();
    let (chunks, mut heard) = tokio::sync::mpsc::unbounded_channel();
    // The client went away: `stop` is set as this future is dropped.
    let stop = StopOnDrop(Arc::new(AtomicBool::new(false)));
    let said = app.speech.say(say, stop.0.clone(), chunks);
    let collect = async {
        let mut pcm = vec![];
        while let Some((_, chunk)) = heard.recv().await {
            pcm.extend(chunk);
        }
        pcm
    };
    let (result, pcm) = tokio::join!(said, collect);
    if let Err(error) = result {
        return failed("speak", error);
    }
    let mut response = Response::new(Body::from(wav(&pcm, voice.rate())));
    let headers = response.headers_mut();
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static("audio/wav"));
    headers.insert("X-Synthesis-Ms", HeaderValue::from(started.elapsed().as_millis() as u64));
    headers.insert("X-Voice", HeaderValue::from_str(&voice.id()).unwrap());
    response
}

pub struct StopOnDrop(pub Arc<AtomicBool>);

impl Drop for StopOnDrop {
    fn drop(&mut self) {
        self.0.store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

/// `pcm` (16-bit mono, `rate`) as a WAV file.
pub fn wav(pcm: &[u8], rate: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(44 + pcm.len());
    out.extend(b"RIFF");
    out.extend((36 + pcm.len() as u32).to_le_bytes());
    out.extend(b"WAVEfmt ");
    out.extend(16u32.to_le_bytes());
    out.extend(1u16.to_le_bytes());
    out.extend(1u16.to_le_bytes());
    out.extend(rate.to_le_bytes());
    out.extend((rate * 2).to_le_bytes());
    out.extend(2u16.to_le_bytes());
    out.extend(16u16.to_le_bytes());
    out.extend(b"data");
    out.extend((pcm.len() as u32).to_le_bytes());
    out.extend(pcm);
    out
}

/// The parts there are to download, by name: `parakeet` (the recognizer), `supertonic` and `qwen`. Without a word of the
/// parts, as before there were any, the first two count as one.
fn report(speech: &Speech) -> Value {
    let (parakeet, supertonic) = (speech.models.report(), speech.supertonic.report());
    let sum = |key: &str| parakeet[key].as_u64().unwrap_or(0) + supertonic[key].as_u64().unwrap_or(0);
    let either = |state: &str| parakeet["state"] == state || supertonic["state"] == state;
    let state = ["downloading", "failed", "missing"].into_iter().find(|state| either(state)).unwrap_or("ready");
    let error = [&parakeet["error"], &supertonic["error"]].into_iter().find(|error| !error.is_null()).cloned();
    json!({ "state": state, "done": sum("done"), "total": sum("total"), "error": error,
            "parts": { "parakeet": parakeet, "supertonic": supertonic, "qwen": speech.naturals.report() } })
}

/// `{"parts": ["parakeet", …]}`: downloads those; the first two without a body.
async fn download(State(app): State<Arc<App>>, body: axum::body::Bytes) -> Response {
    let speech = &app.speech;
    let asked: Vec<String> = if body.is_empty() {
        vec!["parakeet".into(), "supertonic".into()]
    } else {
        let parts = serde_json::from_slice::<Value>(&body).ok().and_then(|body| serde_json::from_value(body["parts"].clone()).ok());
        let Some(parts) = parts else { return bad("expected {parts}".into()) };
        parts
    };
    if let Some(other) = asked.iter().find(|part| !["parakeet", "supertonic", "qwen"].contains(&part.as_str())) {
        return bad(format!("unknown part {other}"));
    }
    for part in &asked {
        match part.as_str() {
            "parakeet" => {
                speech.models.download();
                speech.ends.download();
            }
            "supertonic" => speech.supertonic.download(),
            _ if speech.naturals.supported => want_qwen(&speech.naturals),
            _ => {} // its state says it
        }
    }
    (StatusCode::ACCEPTED, Json(report(speech))).into_response()
}

/// Downloads Qwen, or measures it again where it was too slow.
fn want_qwen(naturals: &crate::speech::Naturals) {
    if naturals.models.ready() && naturals.trouble().is_some() {
        naturals.models.check_again();
    } else {
        naturals.models.download();
    }
}

async fn remove_supertonic(State(app): State<Arc<App>>) -> Response {
    match app.speech.remove_supertonic().await {
        Ok(()) => Json(report(&app.speech)).into_response(),
        Err(error) => failed("removing Supertonic", error),
    }
}

/// Whether Qwen can be used now; else the answer that says why.
fn usable(speech: &Speech) -> Result<(), Response> {
    speech.naturals.trouble().map_or(Ok(()), |trouble| Err(refuse(StatusCode::CONFLICT, "not_ready", trouble)))
}

/// `{"name", "text", "audio"}`: a voice of a recording (a WAV file in base64) of somebody saying `text`.
async fn learn(State(app): State<Arc<App>>, body: axum::body::Bytes) -> Response {
    if let Err(refusal) = usable(&app.speech) {
        return refusal;
    }
    let read = || -> Result<_, String> {
        let body: Value = serde_json::from_slice(&body).map_err(|error| error.to_string())?;
        let field = |name: &str| body.get(name).and_then(Value::as_str).ok_or("expected {name, text, audio}");
        let (name, text) = checked(field("name")?, field("text")?)?;
        let audio = base64::engine::general_purpose::STANDARD.decode(field("audio")?).map_err(|_| "audio: a WAV file in base64")?;
        let (samples, rate) = recording(&audio)?;
        Ok((name.to_string(), text.to_string(), samples, rate))
    };
    let (name, text, samples, rate) = match read() {
        Ok(read) => read,
        Err(error) => return bad(error),
    };
    match app.speech.learn(name, samples, rate, text).await {
        Ok(made) => (StatusCode::CREATED, Json(json!({ "id": made.id, "name": made.name, "made": true }))).into_response(),
        Err(error) => failed("a voice of a recording", error),
    }
}

async fn unlearn(State(app): State<Arc<App>>, Path(id): Path<String>) -> Response {
    match app.speech.unlearn(id).await {
        Ok(true) => StatusCode::NO_CONTENT.into_response(),
        Ok(false) => refuse(StatusCode::NOT_FOUND, "unknown_voice", "no voice made here has this id"),
        Err(error) => failed("deleting a voice", error),
    }
}

/// What a recording (a WAV file, the body) says: `{"text"}`.
async fn transcribe(State(app): State<Arc<App>>, body: axum::body::Bytes) -> Response {
    if !app.speech.models.ready() {
        return refuse(StatusCode::SERVICE_UNAVAILABLE, "not_ready", crate::speech::NOT_READY);
    }
    let (samples, rate) = match recording(&body) {
        Ok(read) => read,
        Err(error) => return bad(error),
    };
    match app.speech.transcribe(resampled(&samples, rate, crate::segmenter::RATE as u32)).await {
        Ok(text) => Json(json!({ "text": text })).into_response(),
        Err(error) => failed("transcribe", error),
    }
}

/// `samples` at a lower rate: each the mean of those it stands for. Good enough to recognize words.
pub fn resampled(samples: &[f32], from: u32, to: u32) -> Vec<f32> {
    let step = f64::from(from) / f64::from(to);
    (0..(samples.len() as f64 / step) as usize)
        .map(|n| {
            let start = (n as f64 * step) as usize;
            let part = &samples[start..(((n + 1) as f64 * step) as usize).clamp(start + 1, samples.len())];
            part.iter().sum::<f32>() / part.len() as f32
        })
        .collect()
}

/// Starts Qwen's download; where they are there and were too slow, measures again.
async fn download_naturals(State(app): State<Arc<App>>) -> Response {
    let naturals = &app.speech.naturals;
    if !naturals.supported {
        return refuse(StatusCode::CONFLICT, "unsupported", naturals.trouble().unwrap_or_default());
    }
    want_qwen(naturals);
    (StatusCode::ACCEPTED, Json(naturals.report())).into_response()
}

/// Uses them although this machine was measured as too slow.
async fn accept_naturals(State(app): State<Arc<App>>) -> Response {
    match app.speech.naturals.accept() {
        Ok(true) => Json(app.speech.naturals.report()).into_response(),
        Ok(false) => refuse(StatusCode::CONFLICT, "not_ready", app.speech.naturals.trouble().unwrap_or("nothing was measured")),
        Err(error) => failed("accepting Qwen", error),
    }
}

async fn remove_naturals(State(app): State<Arc<App>>) -> Response {
    match app.speech.remove_naturals().await {
        Ok(()) => Json(app.speech.naturals.report()).into_response(),
        Err(error) => failed("removing Qwen", error),
    }
}
