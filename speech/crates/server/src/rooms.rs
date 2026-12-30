//! Voice rooms (`WS /room`): one owner-controlled speaker, many listeners, people heard by each other. Speech is made
//! once per room and sent to everyone; microphones are relayed, never mixed. README.md specifies the protocol.

use crate::api::{parse_speed, refuse, resolve, resolve_language, valid_id, voice_id, App, ENGINE};
use crate::listen::{asked_silence, parse_silence, rounded, samples, Finals};
use crate::segmenter::{Event, Segmenter, RATE};
use crate::socket::{self, Bounds, Out};
use crate::speech::{Say, Speech, NOT_READY};
use axum::extract::ws::{Message, WebSocketUpgrade};
use axum::extract::{Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::Response;
use serde_json::{json, Value};
use speech_engine::{LANGUAGES, SAMPLE_RATE, VOICES};
use std::collections::{HashMap, HashSet, VecDeque};
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::{mpsc, Notify};

const KIND_TTS: u8 = 1;
const KIND_HUMAN: u8 = 2;
const MAX_MIC_FRAME: usize = 16_000;
const MAX_FRAME: usize = 65_536;
const MAX_TEXT_FRAME: usize = 8192;
const MAX_TEXT: usize = 2000;
const MIC_BURST: f32 = 2.0;
const MIC_EXCESS: f32 = 10.0;
const RECENT: usize = 256;

fn setting<T: FromStr>(name: &str, default: T) -> T {
    std::env::var(name).ok().and_then(|value| value.parse().ok()).unwrap_or(default)
}

struct Limits {
    rooms: usize,
    per_room: usize,
    total: usize,
    publishers: usize,
    pending: usize,
    bounds: Bounds,
    /// Samples between interims; 0: none.
    interim_every: usize,
    interim_until: usize,
}

pub struct Hub {
    limits: Limits,
    rooms: Mutex<HashMap<String, Arc<Room>>>,
    counter: AtomicU64,
}

struct Utterance {
    id: String,
    say: Say,
    stop: Arc<AtomicBool>,
}

struct Inner {
    connections: Vec<Arc<Connection>>,
    voice: &'static str,
    speed: Option<f32>,
    language: &'static str,
    pending: VecDeque<Utterance>,
    current: Option<(String, &'static str, &'static str, Arc<AtomicBool>)>,
    recent: VecDeque<String>,
    seen: HashSet<String>,
    /// Its last connection left: its worker ends.
    over: bool,
}

struct Room {
    id: String,
    inner: Mutex<Inner>,
    wake: Notify,
}

struct Connection {
    out: Arc<Out>,
    pid: String,
    name: String,
    owner: bool,
    cid: String,
    publishing: AtomicBool,
    talking: AtomicBool,
}

impl Hub {
    pub fn new() -> Arc<Self> {
        let limits = Limits {
            rooms: setting("VOICE_ROOM_MAX_ROOMS", 32),
            per_room: setting("VOICE_ROOM_MAX_CONNECTIONS", 16),
            total: setting("VOICE_ROOM_MAX_TOTAL_CONNECTIONS", 128),
            publishers: setting("VOICE_ROOM_MAX_PUBLISHERS", 8),
            pending: setting("VOICE_ROOM_MAX_PENDING", 32),
            bounds: Bounds {
                backlog: setting("VOICE_ROOM_MAX_BACKLOG_BYTES", 4 << 20),
                lossy: (setting("VOICE_ROOM_HUMAN_QUEUE_S", 1.0f64) * (RATE * 2) as f64) as usize,
                send: Duration::from_secs_f64(setting("VOICE_ROOM_SEND_TIMEOUT_S", 10.0f64).max(0.1)),
            },
            interim_every: setting("VOICE_INTERIM_MS", 400) * RATE / 1000,
            interim_until: (setting("VOICE_INTERIM_MAX_S", 6.0f64) * RATE as f64) as usize,
        };
        Arc::new(Hub { limits, rooms: Mutex::default(), counter: AtomicU64::new(1) })
    }

    /// Joins `connection` to its room, made when it is the first; `Err` when the room or the service is full.
    fn join(&self, speech: &Arc<Speech>, id: &str, connection: &Arc<Connection>) -> Option<Arc<Room>> {
        let mut rooms = self.rooms.lock().unwrap();
        self.fits(&rooms, id).ok()?;
        let room = rooms.entry(id.to_string()).or_insert_with(|| Room::open(id, speech.clone())).clone();
        // Under the rooms' lock: a room is removed with its last connection, never between these two.
        room.enter(connection, &self.limits);
        Some(room)
    }

    fn fits(&self, rooms: &HashMap<String, Arc<Room>>, id: &str) -> Result<(), (&'static str, &'static str)> {
        let sizes = |room: &Arc<Room>| room.inner.lock().unwrap().connections.len();
        let room = rooms.get(id);
        if room.is_none() && rooms.len() >= self.limits.rooms {
            return Err(("too_many_rooms", "too many rooms"));
        }
        if rooms.values().map(sizes).sum::<usize>() >= self.limits.total || room.is_some_and(|room| sizes(room) >= self.limits.per_room) {
            return Err(("room_full", "room or service full"));
        }
        Ok(())
    }

    fn leave(&self, room: &Arc<Room>, connection: &Arc<Connection>) {
        let mut rooms = self.rooms.lock().unwrap();
        if room.exit(connection) {
            rooms.remove(&room.id);
        }
    }
}

fn frame(kind: u8, id: &str, pcm: &[u8]) -> axum::body::Bytes {
    let mut out = Vec::with_capacity(3 + id.len() + pcm.len());
    out.extend([kind, id.len() as u8]);
    out.extend(id.as_bytes());
    if out.len() % 2 == 1 {
        out.push(0);
    }
    out.extend(pcm);
    out.into()
}

impl Inner {
    fn member(&self, pid: &str) -> Value {
        let mut same = self.connections.iter().filter(|c| c.pid == pid);
        let first = same.next();
        json!({ "id": pid, "name": first.map_or(pid, |c| &c.name), "role": if first.is_some_and(|c| c.owner) { "owner" } else { "guest" },
                "connections": first.map_or(0, |_| 1 + same.count()) })
    }

    fn members(&self) -> Vec<Value> {
        let mut seen = HashSet::new();
        self.connections.iter().filter(|c| seen.insert(&c.pid)).map(|c| self.member(&c.pid)).collect()
    }

    fn settings(&self) -> Value {
        // A 32-bit speed as the decimal it was given as.
        let speed = self.speed.map(rounded);
        json!({ "engine": ENGINE, "voice": voice_id(self.voice), "speed": speed, "language": self.language })
    }

    fn broadcast(&self, message: &Value, skip: Option<&Arc<Connection>>) {
        let text = message.to_string();
        for connection in &self.connections {
            if !skip.is_some_and(|skip| Arc::ptr_eq(skip, connection)) {
                connection.out.push(Message::Text(text.as_str().into()));
            }
        }
    }

    fn cancel(&mut self, id: Option<&str>) {
        let (gone, kept): (Vec<_>, Vec<_>) = std::mem::take(&mut self.pending).into_iter().partition(|u| id.is_none_or(|id| u.id == id));
        self.pending = kept.into();
        for utterance in gone {
            self.broadcast(&json!({ "type": "tts_done", "id": utterance.id, "cancelled": true }), None);
        }
        if let Some((current, _, _, stop)) = &self.current {
            if id.is_none_or(|id| current == id) {
                stop.store(true, Ordering::SeqCst);
            }
        }
    }

    fn configure(&mut self, body: &Value) -> Result<Value, String> {
        let present = |key: &str| body.get(key).filter(|value| !value.is_null());
        // Only speed or language changes: the voice stays.
        let voice = match (present("engine"), present("voice")) {
            (None, None) => self.voice,
            (engine, voice) => resolve(engine, voice)?,
        };
        let speed = if body.get("speed").is_some() { parse_speed(body.get("speed"))? } else { self.speed };
        let language = if present("language").is_some() { resolve_language(body.get("language"))? } else { self.language };
        (self.voice, self.speed, self.language) = (voice, speed, language);
        let mut message = self.settings();
        message["type"] = "config".into();
        Ok(message)
    }

    /// Queues an utterance; `false` when its id was seen before.
    fn speak(&mut self, id: &str, text: &str, limit: usize) -> Result<bool, &'static str> {
        if self.seen.contains(id) {
            return Ok(false);
        }
        if self.pending.len() >= limit {
            return Err("too many pending utterances");
        }
        self.seen.insert(id.into());
        self.recent.push_back(id.into());
        if self.recent.len() > RECENT {
            if let Some(old) = self.recent.pop_front() {
                self.seen.remove(&old);
            }
        }
        let say = Say { text: text.into(), voice: self.voice, speed: self.speed, language: self.language };
        self.pending.push_back(Utterance { id: id.into(), say, stop: Arc::default() });
        Ok(true)
    }
}

impl Room {
    fn open(id: &str, speech: Arc<Speech>) -> Arc<Self> {
        let room = Arc::new(Room {
            id: id.into(),
            inner: Mutex::new(Inner {
                connections: vec![],
                voice: VOICES[0].0,
                speed: None,
                language: LANGUAGES[0].0,
                pending: VecDeque::new(),
                current: None,
                recent: VecDeque::new(),
                seen: HashSet::new(),
                over: false,
            }),
            wake: Notify::new(),
        });
        tokio::spawn(Self::work(room.clone(), speech));
        room
    }

    /// Says the room's utterances one after another, until the room is gone.
    async fn work(room: Arc<Self>, speech: Arc<Speech>) {
        loop {
            let next = {
                let mut inner = room.inner.lock().unwrap();
                let next = inner.pending.pop_front();
                if let Some(utterance) = &next {
                    let (id, say) = (&utterance.id, &utterance.say);
                    inner.current = Some((id.clone(), say.voice, say.language, utterance.stop.clone()));
                    inner.broadcast(&json!({ "type": "tts_start", "id": id, "engine": ENGINE, "voice": voice_id(say.voice),
                                             "language": say.language, "sampleRate": SAMPLE_RATE }), None);
                }
                next
            };
            match next {
                Some(utterance) => room.say(&speech, utterance).await,
                // `notify_one` keeps a wake that comes before this wait; the last connection's `exit` wakes it too.
                None if room.inner.lock().unwrap().over => return,
                None => room.wake.notified().await,
            }
        }
    }

    async fn say(&self, speech: &Arc<Speech>, utterance: Utterance) {
        let Utterance { id, say, stop } = utterance;
        let (chunks, mut heard) = mpsc::unbounded_channel::<Vec<u8>>();
        let send = async {
            while let Some(pcm) = heard.recv().await {
                let inner = self.inner.lock().unwrap();
                if !stop.load(Ordering::SeqCst) {
                    let data = frame(KIND_TTS, &id, &pcm);
                    inner.connections.iter().for_each(|c| c.out.push(Message::Binary(data.clone())));
                }
            }
        };
        let (result, ()) = tokio::join!(speech.say(say, stop.clone(), chunks), send);
        let mut inner = self.inner.lock().unwrap();
        inner.current = None;
        let message = match result {
            Ok(()) => json!({ "type": "tts_done", "id": id, "cancelled": stop.load(Ordering::SeqCst) }),
            Err(error) => {
                eprintln!("room {}: {error:#}", self.id);
                json!({ "type": "tts_error", "id": id, "code": "synthesis_failed", "message": format!("{error:#}") })
            }
        };
        inner.broadcast(&message, None);
    }

    fn enter(&self, connection: &Arc<Connection>, limits: &Limits) {
        let mut inner = self.inner.lock().unwrap();
        let first = !inner.connections.iter().any(|c| c.pid == connection.pid);
        inner.connections.push(connection.clone());
        let mut you = inner.member(&connection.pid);
        you["connectionId"] = connection.cid.clone().into();
        let current = inner.current.as_ref().map(|(id, voice, language, _)| {
            json!({ "id": id, "engine": ENGINE, "voice": voice_id(voice), "language": language, "sampleRate": SAMPLE_RATE })
        });
        connection.out.json(json!({
            "type": "welcome", "room": self.id, "you": you, "members": inner.members(), "tts": inner.settings(), "current": current,
            "micSampleRate": RATE,
            "limits": { "maxConnectionsPerRoom": limits.per_room, "maxPublishersPerRoom": limits.publishers,
                        "maxPendingUtterances": limits.pending, "maxMicFrameBytes": MAX_MIC_FRAME, "maxTextChars": MAX_TEXT },
        }));
        let kind = if first { "member_joined" } else { "member_updated" };
        inner.broadcast(&json!({ "type": kind, "member": inner.member(&connection.pid) }), Some(connection));
    }

    /// Whether the room is empty now.
    fn exit(&self, connection: &Arc<Connection>) -> bool {
        let mut inner = self.inner.lock().unwrap();
        inner.connections.retain(|c| !Arc::ptr_eq(c, connection));
        if connection.talking.load(Ordering::SeqCst) {
            inner.broadcast(&json!({ "type": "talking", "participant": connection.pid, "on": false }), None);
        }
        if inner.connections.is_empty() {
            inner.cancel(None);
            inner.over = true;
            self.wake.notify_one();
            return true;
        }
        let gone = !inner.connections.iter().any(|c| c.pid == connection.pid);
        let kind = if gone { "member_left" } else { "member_updated" };
        inner.broadcast(&json!({ "type": kind, "member": inner.member(&connection.pid) }), None);
        false
    }
}

fn header<'a>(headers: &'a HeaderMap, name: &str) -> &'a str {
    headers.get(name).and_then(|value| value.to_str().ok()).unwrap_or("")
}

fn unquote(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = vec![];
    let mut at = 0;
    while at < bytes.len() {
        let hex = bytes.get(at + 1..at + 3).and_then(|pair| std::str::from_utf8(pair).ok()).and_then(|pair| u8::from_str_radix(pair, 16).ok());
        match (bytes[at], hex) {
            (b'%', Some(byte)) => {
                out.push(byte);
                at += 3;
            }
            (byte, _) => {
                out.push(byte);
                at += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

pub async fn handle(State(app): State<Arc<App>>, Query(query): Query<HashMap<String, String>>, headers: HeaderMap, upgrade: WebSocketUpgrade) -> Response {
    let (room_id, pid, role) = (header(&headers, "X-Room"), header(&headers, "X-Participant-Id"), header(&headers, "X-Participant-Role"));
    let tail = room_id.strip_prefix("p2-").unwrap_or("");
    let valid_room = (3..=160).contains(&tail.len()) && tail.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');
    if !valid_room || !valid_id(pid) || !matches!(role, "owner" | "guest") {
        return refuse(StatusCode::BAD_REQUEST, "invalid_identity", "missing or invalid X-Room / X-Participant-* headers");
    }
    let name: String = unquote(header(&headers, "X-Participant-Name")).trim().chars().take(64).collect();
    let silence = match asked_silence(&query) {
        Ok(silence) => silence,
        Err(refusal) => return refusal,
    };
    if !app.speech.models.ready() {
        return refuse(StatusCode::SERVICE_UNAVAILABLE, "not_ready", NOT_READY);
    }
    let hub = app.hub.clone();
    if let Err((code, message)) = hub.fits(&hub.rooms.lock().unwrap(), room_id) {
        return refuse(StatusCode::SERVICE_UNAVAILABLE, code, message);
    }
    let connection = Arc::new(Connection {
        out: Out::new(hub.limits.bounds),
        pid: pid.into(),
        name: if name.is_empty() { pid.into() } else { name },
        owner: role == "owner",
        cid: format!("c{}", hub.counter.fetch_add(1, Ordering::Relaxed)),
        publishing: AtomicBool::new(false),
        talking: AtomicBool::new(false),
    });
    let room_id = room_id.to_string();
    // Larger than any allowed frame, so a frame too large gets its answer; above that the socket closes with 1009.
    upgrade.max_message_size(4 * MAX_FRAME).max_frame_size(4 * MAX_FRAME).on_upgrade(move |socket| async move {
        let _user = app.speech.connect();
        let out = connection.out.clone();
        let mut messages = socket::run(socket, out.clone());
        let Some(room) = hub.join(&app.speech, &room_id, &connection) else {
            out.shut(1013, "room or service full");
            while messages.next().await.is_some() {}
            return;
        };
        let mut session = Session {
            finals: Finals::new(app.speech.clone(), out.clone()),
            hub: hub.clone(), room: room.clone(), connection: connection.clone(), speech: app.speech.clone(), silence, mic: None,
        };
        let mut stall = tokio::time::interval(Duration::from_millis(200));
        loop {
            tokio::select! {
                _ = stall.tick() => session.stall(),
                message = messages.next() => match message {
                    None => break,
                    Some(message) if match &message { Message::Text(t) => t.len(), Message::Binary(d) => d.len(), _ => 0 } > MAX_FRAME => {
                        out.shut(1009, "message too large");
                    }
                    Some(Message::Binary(data)) => session.audio(&data),
                    Some(Message::Text(text)) => session.command(&text),
                    Some(_) => {}
                }
            }
        }
        hub.leave(&room, &connection);
        let backlog = out.backlog();
        if backlog > 0 {
            eprintln!("room {}: {}/{} left with {backlog} bytes waiting", room.id, connection.pid, connection.cid);
        }
    })
}

/// A connection's microphone.
struct Mic {
    segmenter: Segmenter,
    last: Instant,
    bucket: f32,
    filled: Instant,
    excess: f32,
    noticed: Option<Instant>,
    /// An interim decode is under way.
    busy: Arc<AtomicBool>,
    /// `since_start` at the last interim.
    interim: usize,
    /// The utterance in progress (0: none): an interim is sent only while its own still is.
    utterance: Arc<AtomicU64>,
}

struct Session {
    hub: Arc<Hub>,
    room: Arc<Room>,
    connection: Arc<Connection>,
    speech: Arc<Speech>,
    finals: Finals,
    silence: Option<f32>,
    mic: Option<Mic>,
}

impl Session {
    fn error(&self, code: &str, message: &str, id: Option<&Value>) {
        let mut body = json!({ "type": "error", "code": code, "message": message });
        if let Some(id @ Value::String(_)) = id {
            body["id"] = id.clone();
        }
        self.connection.out.json(body);
    }

    fn command(&mut self, text: &str) {
        if text.chars().count() > MAX_TEXT_FRAME {
            return self.error("invalid_message", "message too large", None);
        }
        let Some(body) = serde_json::from_str::<Value>(text).ok().filter(Value::is_object) else {
            return self.error("invalid_json", "invalid JSON", None);
        };
        let id = body.get("id");
        match body.get("type").and_then(Value::as_str).unwrap_or("") {
            "reset" => {
                if let Some(mic) = &mut self.mic {
                    let speaking = mic.segmenter.speaking;
                    mic.segmenter.reset();
                    mic.utterance.store(0, Ordering::SeqCst);
                    self.finals.forget();
                    if speaking {
                        self.ended();
                    }
                }
            }
            "vad" => match parse_silence(body.get("silence")) {
                Ok(silence) => {
                    self.silence = Some(silence);
                    if let Some(mic) = &mut self.mic {
                        mic.segmenter.set_silence(silence);
                    }
                    self.connection.out.json(json!({ "type": "vad", "silence": rounded(silence) }));
                }
                Err(message) => self.error("invalid_config", &message, None),
            },
            "hear" => {
                if let Err(message) = self.finals.hear(&body) {
                    self.error("invalid_config", &message, None);
                }
            }
            kind @ ("config" | "speak" | "cancel") if !self.connection.owner => self.error("forbidden", &format!("{kind} is for the owner"), id),
            "config" => {
                let mut inner = self.room.inner.lock().unwrap();
                match inner.configure(&body) {
                    Ok(message) => inner.broadcast(&message, None),
                    Err(message) => {
                        drop(inner);
                        self.error("invalid_config", &message, None);
                    }
                }
            }
            "cancel" => {
                let id = id.filter(|id| !id.is_null()).map(|id| id.as_str().map_or_else(|| id.to_string(), str::to_string));
                self.room.inner.lock().unwrap().cancel(id.as_deref());
            }
            "speak" => {
                let Some(name) = id.and_then(Value::as_str).filter(|id| valid_id(id)) else {
                    return self.error("invalid_id", "id must match [A-Za-z0-9_-]{1,64}", None);
                };
                let text = body.get("text").and_then(Value::as_str).filter(|text| !text.trim().is_empty() && text.chars().count() <= MAX_TEXT);
                let Some(text) = text else {
                    return self.error("invalid_text", &format!("text: 1-{MAX_TEXT} characters"), id);
                };
                let fresh = self.room.inner.lock().unwrap().speak(name, text.trim(), self.hub.limits.pending);
                match fresh {
                    Ok(fresh) => {
                        self.connection.out.json(json!({ "type": "speak_ack", "id": name, "duplicate": !fresh }));
                        self.room.wake.notify_one();
                    }
                    Err(message) => self.error("too_many_pending", message, id),
                }
            }
            _ => self.error("invalid_message", "unknown message type", None),
        }
    }

    fn audio(&mut self, data: &axum::body::Bytes) {
        if data.len() % 2 == 1 || data.len() > MAX_MIC_FRAME {
            return self.error("invalid_frame", &format!("microphone frames: even length, at most {MAX_MIC_FRAME} bytes"), None);
        }
        if self.mic.is_none() && !self.publish() {
            return;
        }
        if !self.allow(data.len() as f32 / 2.0 / RATE as f32) {
            return;
        }
        let relayed = frame(KIND_HUMAN, &self.connection.pid, data);
        for other in &self.room.inner.lock().unwrap().connections {
            if other.pid != self.connection.pid {
                other.out.push_lossy(relayed.clone());
            }
        }
        let Some(mic) = &mut self.mic else { return };
        mic.last = Instant::now();
        let events = mic.segmenter.accept(&samples(data));
        self.heard(events);
        self.interim();
    }

    /// Makes this connection a publisher.
    fn publish(&mut self) -> bool {
        {
            let inner = self.room.inner.lock().unwrap();
            if inner.connections.iter().filter(|c| c.publishing.load(Ordering::SeqCst)).count() >= self.hub.limits.publishers {
                drop(inner);
                self.error("too_many_publishers", "too many microphones in this room", None);
                return false;
            }
            self.connection.publishing.store(true, Ordering::SeqCst);
        }
        self.finals.prepare(None);
        let now = Instant::now();
        self.mic = Some(Mic {
            segmenter: self.speech.segmenter(self.silence), last: now, bucket: MIC_BURST, filled: now, excess: 0.0, noticed: None,
            busy: Arc::default(), interim: 0, utterance: Arc::default(),
        });
        true
    }

    /// Real time plus a burst. `false` (and the excess counted) for a frame over the rate.
    fn allow(&mut self, seconds: f32) -> bool {
        let Some(mic) = &mut self.mic else { return false };
        let now = Instant::now();
        mic.bucket = MIC_BURST.min(mic.bucket + now.duration_since(mic.filled).as_secs_f32());
        mic.filled = now;
        if mic.bucket >= seconds {
            mic.bucket -= seconds;
            return true;
        }
        mic.excess += seconds;
        let close = mic.excess > MIC_EXCESS;
        if mic.noticed.is_none_or(|at| now.duration_since(at) > Duration::from_secs(1)) {
            mic.noticed = Some(now);
            self.error("mic_rate", "microphone audio faster than real time; frames dropped", None);
        }
        if close {
            eprintln!("room {}: closing {}/{}: microphone audio faster than real time", self.room.id, self.connection.pid, self.connection.cid);
            self.connection.out.shut(1008, "microphone audio faster than real time");
        }
        false
    }

    fn stall(&mut self) {
        let Some(mic) = &mut self.mic else { return };
        let idle = mic.last.elapsed().as_secs_f32();
        if mic.segmenter.stalled(idle) {
            eprintln!("room {}: {}/{} audio stalled {idle:.1} s mid-utterance; ending it", self.room.id, self.connection.pid, self.connection.cid);
            let events = mic.segmenter.flush();
            self.heard(events);
        }
    }

    fn heard(&mut self, events: Vec<Event>) {
        for event in events {
            match event {
                Event::Start => {
                    if let Some(mic) = &mut self.mic {
                        mic.interim = 0;
                        mic.utterance.store(mic.segmenter.utterances, Ordering::SeqCst);
                    }
                    self.connection.out.json(json!({ "type": "speech_start" }));
                    self.talking(true);
                }
                Event::Pause(samples) => self.finals.pause(samples),
                Event::Resume => self.finals.forget(),
                Event::End(samples) => {
                    if let Some(mic) = &self.mic {
                        mic.utterance.store(0, Ordering::SeqCst);
                    }
                    self.ended();
                    self.finals.end(samples);
                }
            }
        }
    }

    fn ended(&self) {
        self.connection.out.json(json!({ "type": "speech_end" }));
        self.talking(false);
    }

    fn talking(&self, on: bool) {
        if self.connection.talking.swap(on, Ordering::SeqCst) != on {
            let message = json!({ "type": "talking", "participant": self.connection.pid, "on": on });
            self.room.inner.lock().unwrap().broadcast(&message, None);
        }
    }

    /// Decodes the utterance so far when one is due: lets a client tell words from noise early.
    fn interim(&mut self) {
        let limits = &self.hub.limits;
        let Some(mic) = &mut self.mic else { return };
        let heard = mic.segmenter.since_start;
        let due = limits.interim_every > 0 && mic.segmenter.speaking && heard >= limits.interim_every
            && heard <= limits.interim_until && heard - mic.interim >= limits.interim_every;
        if !due || mic.busy.load(Ordering::SeqCst) {
            return;
        }
        let Some(audio) = mic.segmenter.partial().map(<[f32]>::to_vec) else { return };
        mic.interim = heard;
        mic.busy.store(true, Ordering::SeqCst);
        let (busy, current, mine) = (mic.busy.clone(), mic.utterance.clone(), mic.segmenter.utterances);
        let (speech, out, heard) = (self.speech.clone(), self.connection.out.clone(), self.finals.heard());
        tokio::spawn(async move {
            let started = Instant::now();
            let text = speech.interim(audio, heard).await;
            busy.store(false, Ordering::SeqCst);
            match text {
                Ok(text) if !text.is_empty() && current.load(Ordering::SeqCst) == mine => {
                    out.json(json!({ "type": "interim", "text": text, "ms": started.elapsed().as_millis() as u64 }));
                }
                Ok(_) => {}
                Err(error) => eprintln!("interim: {error:#}"),
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::number;

    #[test]
    fn frames_keep_the_samples_aligned() {
        assert_eq!(&frame(1, "ab", &[9, 9])[..], [1, 2, b'a', b'b', 9, 9]);
        assert_eq!(&frame(2, "abc", &[9, 9])[..], [2, 3, b'a', b'b', b'c', 0, 9, 9]);
    }

    #[test]
    fn names_are_unquoted() {
        assert_eq!(unquote("J%C3%B6rg%20%zz%"), "Jörg %zz%");
    }

    #[test]
    fn numbers_may_be_texts() {
        assert_eq!(number(&json!("1.5")), Some(1.5));
        assert_eq!(parse_silence(Some(&json!("nan"))), Err("silence must be 0.3-2.0 s".into()));
    }
}
