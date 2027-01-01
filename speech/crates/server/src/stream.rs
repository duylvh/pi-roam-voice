//! `WS /speak/stream`: requests spoken in order, one at a time per socket, each streamed while it is made.

use crate::api::{parse_say, valid_id, App};
use crate::socket::{self, Bounds, Out};
use crate::speech::{Say, Speech};
use axum::extract::ws::{Message, WebSocketUpgrade};
use axum::extract::State;
use axum::response::Response;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tokio::sync::mpsc;

struct Job {
    id: String,
    say: Say,
    stop: Arc<AtomicBool>,
}

/// The waiting and running jobs' stops, by id.
type Queued = Arc<Mutex<HashMap<String, Arc<AtomicBool>>>>;

pub async fn handle(State(app): State<Arc<App>>, upgrade: WebSocketUpgrade) -> Response {
    upgrade.max_message_size(64 * 1024).on_upgrade(move |socket| async move {
        let speech = app.speech.clone();
        let _user = speech.connect(false);
        let out = Out::new(Bounds::NONE);
        let mut messages = socket::run(socket, out.clone());
        let queued: Queued = Arc::default();
        let (jobs, waiting) = mpsc::unbounded_channel();
        let worker = tokio::spawn(work(speech, out.clone(), queued.clone(), waiting));
        out.json(json!({ "type": "ready" }));
        while let Some(message) = messages.next().await {
            let Message::Text(text) = message else {
                out.json(json!({ "type": "error", "error": "expected text frames" }));
                continue;
            };
            if let Err((id, error)) = receive(&app.speech, &text, &queued, &jobs) {
                let mut message = json!({ "type": "error", "error": error });
                if let Some(id) = id {
                    message["id"] = id.into();
                }
                out.json(message);
            }
        }
        for stop in queued.lock().unwrap().values() {
            stop.store(true, Ordering::Relaxed);
        }
        worker.abort();
    })
}

/// Queues or cancels what `text` asks for; an error with the request's id once that is known.
fn receive(speech: &Speech, text: &str, queued: &Queued, jobs: &mpsc::UnboundedSender<Job>) -> Result<(), (Option<String>, String)> {
    let body: Value = serde_json::from_str(text).map_err(|_| (None, "invalid JSON".to_string()))?;
    match body.get("type").and_then(Value::as_str) {
        Some("cancel") => {
            let target = body.get("id").filter(|id| !id.is_null());
            for (id, stop) in queued.lock().unwrap().iter() {
                if target.is_none_or(|target| target.as_str() == Some(id)) {
                    stop.store(true, Ordering::Relaxed);
                }
            }
            Ok(())
        }
        Some("speak") => {
            let id = body.get("id").and_then(Value::as_str).filter(|id| valid_id(id)).ok_or((None, "invalid id".to_string()))?;
            let mut queued = queued.lock().unwrap();
            if queued.contains_key(id) {
                return Err((Some(id.into()), "duplicate id".into()));
            }
            let say = parse_say(speech, &body).map_err(|error| (Some(id.to_string()), error))?;
            let stop = Arc::new(AtomicBool::new(false));
            queued.insert(id.into(), stop.clone());
            let _ = jobs.send(Job { id: id.into(), say, stop });
            Ok(())
        }
        _ => Err((None, "expected type speak or cancel".into())),
    }
}

async fn work(speech: Arc<Speech>, out: Arc<Out>, queued: Queued, mut jobs: mpsc::UnboundedReceiver<Job>) {
    while let Some(job) = jobs.recv().await {
        if job.stop.load(Ordering::Relaxed) {
            out.json(json!({ "type": "done", "id": job.id, "cancelled": true, "firstChunkMs": null, "ms": 0, "audioMs": 0 }));
        } else {
            run(&speech, &out, &job).await;
        }
        queued.lock().unwrap().remove(&job.id);
    }
}

async fn run(speech: &Arc<Speech>, out: &Arc<Out>, job: &Job) {
    let started = Instant::now();
    let (mut first, mut bytes) = (None, 0);
    out.json(json!({ "type": "start", "id": job.id, "engine": job.say.voice.engine(), "voice": job.say.voice.id(),
                     "language": job.say.language, "sampleRate": job.say.voice.rate() }));
    let (chunks, mut heard) = mpsc::unbounded_channel::<(usize, Vec<u8>)>();
    let send = async {
        while let Some((_, pcm)) = heard.recv().await {
            if job.stop.load(Ordering::Relaxed) {
                continue;
            }
            first.get_or_insert_with(|| started.elapsed().as_millis() as u64);
            bytes += pcm.len();
            let mut frame = Vec::with_capacity(1 + job.id.len() + pcm.len());
            frame.push(job.id.len() as u8);
            frame.extend(job.id.as_bytes());
            frame.extend(pcm);
            out.push(Message::Binary(frame.into()));
        }
    };
    let (result, ()) = tokio::join!(speech.say(job.say.clone(), job.stop.clone(), chunks), send);
    if let Err(error) = result {
        out.json(json!({ "type": "error", "id": job.id, "error": format!("{error:#}") }));
        return;
    }
    out.json(json!({ "type": "done", "id": job.id, "cancelled": job.stop.load(Ordering::Relaxed), "firstChunkMs": first,
                     "ms": started.elapsed().as_millis() as u64,
                     "audioMs": (bytes as f64 / 2.0 * 1000.0 / f64::from(job.say.voice.rate())).round() as u64 }));
}
