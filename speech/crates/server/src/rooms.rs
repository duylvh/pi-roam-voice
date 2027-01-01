//! Voice rooms (`WS /room`): one owner-controlled speaker, many listeners, people heard by each other. Speech is made
//! once per room and sent to everyone; microphones are relayed, never mixed. README.md specifies the protocol.
//!
//! **Qwen's voices** say what waits in one go, a few sentences at most, and while they are heard the next sentences
//! gather (`Inner::next`): together they sound better than one by one. The next go begins early enough to leave no gap.
//! Where more waits than one go takes, several are made together, which is less work: each still starts and ends by itself.

use crate::api::{parse_speed, refuse, resolve, resolve_language, valid_id, App};
use crate::listen::{asked_silence, asked_turn, parse_silence, parse_turn, rounded, samples, Finals};
use crate::segmenter::{Event, Segmenter, RATE};
use crate::socket::{self, Bounds, Out};
use crate::natural::{recorded_in, PIECE_CHARS, PIECE_SENTENCES, TOGETHER};
use crate::speech::{Say, Speech, Voice, NOT_READY};
use crate::text::{english_or_german, sentences};
use crate::endings::{Answer, Endings};
use axum::extract::ws::{Message, WebSocketUpgrade};
use axum::extract::{Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::Response;
use serde_json::{json, Value};
use speech_engine::{LANGUAGES, VOICES};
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

/// What is being said: one utterance, or several in one go, its audio sent as the first one's. `stop` ends what is made
/// together with it, too.
struct Current {
    ids: Vec<String>,
    voice: Voice,
    language: &'static str,
    stop: Arc<AtomicBool>,
}

impl Current {
    fn start(&self) -> Value {
        json!({ "id": self.ids[0], "engine": self.voice.engine(), "voice": self.voice.id(), "language": self.language, "sampleRate": self.voice.rate() })
    }
}

/// How long the speech sent so far is still heard, by whoever plays it as it comes.
#[derive(Default)]
struct Heard {
    until: Option<Instant>,
}

impl Heard {
    fn left(&self) -> Duration {
        self.until.map_or(Duration::ZERO, |until| until.saturating_duration_since(Instant::now()))
    }

    fn add(&mut self, length: Duration) {
        let now = Instant::now();
        self.until = Some(self.until.filter(|until| *until > now).unwrap_or(now) + length);
    }
}

/// The characters of a turn beside another room: a sentence, or two short ones. With more the other waits too long; with
/// one short sentence each, two rooms need more time than they speak (measured on 4 fast cores).
const SHARE: usize = 45;

/// What a room does next.
enum Next {
    /// Goes, one after another, each of one utterance or several.
    Say(Vec<Vec<Utterance>>),
    /// Something may be due after this long; more may come before.
    Wait(Duration),
    Rest,
}

/// Qwen's speech is made at most this far ahead: what is cancelled was not made for nothing, and a talker's words
/// find the processor free.
const AHEAD: Duration = Duration::from_secs(12);
/// With less than this still to hear, the next go begins with what is there.
const SHORT: Duration = Duration::from_secs(2);

struct Inner {
    connections: Vec<Arc<Connection>>,
    voice: Voice,
    speed: Option<f32>,
    language: &'static str,
    /// The answer last asked for, and the language it is in.
    spoken: Option<(String, &'static str)>,
    pending: VecDeque<Utterance>,
    current: Option<Current>,
    /// The ids of what is made together with it and comes after it.
    together: Vec<String>,
    heard: Heard,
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

    /// Whether the room is gone with it.
    fn leave(&self, room: &Arc<Room>, connection: &Arc<Connection>) -> bool {
        let mut rooms = self.rooms.lock().unwrap();
        let empty = room.exit(connection);
        if empty {
            rooms.remove(&room.id);
        }
        empty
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
        json!({ "engine": self.voice.engine(), "voice": self.voice.id(), "speed": speed, "language": self.language })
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
        // Said in one go, they end in one go.
        if let Some(current) = &self.current {
            if id.is_none_or(|id| current.ids.iter().chain(&self.together).any(|one| one == id)) {
                current.stop.store(true, Ordering::SeqCst);
                self.heard = Heard::default();
            }
        }
        if id.is_none() {
            self.heard = Heard::default();
        }
    }

    /// Takes what to say next. `begins`: how long Qwen takes to its first sound; `shared`: another room speaks with it too, so
    /// each says a sentence or two short ones, then lets the other.
    fn next(&mut self, begins: Duration, shared: bool) -> Next {
        let Some(first) = self.pending.front() else { return Next::Rest };
        if matches!(first.say.voice, Voice::Quick(_)) {
            return Next::Say(vec![self.pending.pop_front().into_iter().collect()]);
        }
        let left = self.heard.left();
        // Nothing is heard: the first go alone, for its first sound's sake.
        let most = if left.is_zero() || shared { 1 } else { TOGETHER };
        let mut goes: Vec<usize> = vec![];
        let mut taken = 0;
        while goes.len() < most {
            let (count, full) = if shared { (self.turn(left), true) } else { self.go(taken) };
            // One that isn't full may still grow, and says so for itself alone.
            if count == 0 || (!full && !goes.is_empty()) {
                break;
            }
            let due = if full { AHEAD } else { SHORT.max(begins * 5 / 2) };
            if left > due {
                return Next::Wait(left - due);
            }
            goes.push(count);
            taken += count;
        }
        Next::Say(goes.into_iter().map(|count| self.pending.drain(..count).collect()).collect())
    }

    /// How many of the waiting utterances make a turn while another room speaks too: one while nothing is heard, else as
    /// many as give `SHARE` characters. Each turn costs the reading of the voice again, dear for a short sentence.
    fn turn(&self, left: Duration) -> usize {
        let most = self.go(0).0;
        let mut chars = 0;
        let enough = self.pending.iter().take(most).position(|one| {
            chars += one.say.texts[0].chars().count();
            left.is_zero() || chars >= SHARE
        });
        enough.map_or(most, |last| last + 1)
    }

    /// How many of the waiting utterances from `from` on go together, and whether nothing that comes later would.
    fn go(&self, from: usize) -> (usize, bool) {
        let mut waiting = self.pending.iter().skip(from);
        let Some(first) = self.pending.get(from) else { return (0, false) };
        let (mut count, mut said, mut chars) = (0, 0, 0);
        for utterance in &mut waiting {
            let text = &utterance.say.texts[0];
            let (more, length) = (sentences(text).len(), text.chars().count());
            let same = utterance.say.voice == first.say.voice && utterance.say.language == first.say.language;
            if count > 0 && (!same || said + more > PIECE_SENTENCES || chars + 1 + length > PIECE_CHARS) {
                return (count, true);
            }
            (count, said, chars) = (count + 1, said + more, chars + 1 + length);
        }
        (count, said >= PIECE_SENTENCES)
    }

    /// Tells everyone that `go` begins, as what is said now.
    fn start(&mut self, go: &[Utterance], stop: &Arc<AtomicBool>) {
        let ids = go.iter().map(|one| one.id.clone()).collect();
        let current = Current { ids, voice: go[0].say.voice.clone(), language: go[0].say.language, stop: stop.clone() };
        let mut message = current.start();
        message["type"] = "tts_start".into();
        self.broadcast(&message, None);
        self.current = Some(current);
    }

    /// Tells everyone that each of `ids` ended: whether it was cancelled, or why it failed.
    fn end(&self, ids: &[String], result: &Result<bool, String>) {
        for id in ids {
            let message = match result {
                Ok(cancelled) => json!({ "type": "tts_done", "id": id, "cancelled": cancelled }),
                Err(error) => json!({ "type": "tts_error", "id": id, "code": "synthesis_failed", "message": error }),
            };
            self.broadcast(&message, None);
        }
    }

    fn configure(&mut self, speech: &Speech, body: &Value) -> Result<Value, String> {
        let present = |key: &str| body.get(key).filter(|value| !value.is_null());
        // Only speed or language changes: the voice stays.
        let voice = match (present("engine"), present("voice")) {
            (None, None) => self.voice.clone(),
            (engine, voice) => resolve(speech, engine, voice)?,
        };
        let speed = if body.get("speed").is_some() { parse_speed(body.get("speed"))? } else { self.speed };
        let language = match present("language") {
            // One the new voice doesn't speak gives way to its own.
            None => voice.languages().iter().find(|(code, _)| *code == self.language).unwrap_or(&voice.languages()[0]).0,
            language => resolve_language(&voice, language)?,
        };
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
        // Qwen is told the language of its voice, unless an answer is surely in another one: from its first long sentence
        // that is, to its end.
        let answer = id.rsplit_once('-').map_or(id, |(answer, _)| answer);
        let before = self.spoken.take().filter(|(of, _)| of == answer).map(|(_, language)| language);
        let language = match &self.voice {
            Voice::Quick(_) => self.language,
            Voice::Natural(voice) => {
                let sure = (text.chars().filter(|c| c.is_alphabetic()).count() >= SURE).then(|| english_or_german(text)).flatten();
                sure.or(before).unwrap_or_else(|| spoken_by(voice, self.language))
            }
        };
        self.spoken = Some((answer.into(), language));
        let say = Say { texts: vec![text.into()], voice: self.voice.clone(), speed: self.speed, language, heard: Duration::ZERO };
        self.pending.push_back(Utterance { id: id.into(), say, stop: Arc::default() });
        Ok(true)
    }
}

/// Letters in a sentence that leave no doubt about its language.
const SURE: usize = 40;

/// The language a voice speaks where `set` is: its recording's, unless another one than English and German is set, which
/// says what is wanted.
fn spoken_by(voice: &str, set: &'static str) -> &'static str {
    recorded_in(voice).filter(|_| matches!(set, "en" | "de")).unwrap_or(set)
}

/// The texts of `go` as one, each ending as a sentence.
fn joined(go: &[Utterance]) -> String {
    let mut out = String::new();
    for one in go {
        if out.ends_with(char::is_alphanumeric) {
            out.push('.');
        }
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(&one.say.texts[0]);
    }
    out
}

impl Room {
    fn open(id: &str, speech: Arc<Speech>) -> Arc<Self> {
        let room = Arc::new(Room {
            id: id.into(),
            inner: Mutex::new(Inner {
                connections: vec![],
                voice: Voice::Quick(VOICES[0].0),
                speed: None,
                language: LANGUAGES[0].0,
                spoken: None,
                pending: VecDeque::new(),
                current: None,
                together: vec![],
                heard: Heard::default(),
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
            let begins = Duration::from_millis(speech.begins.load(Ordering::Relaxed));
            let next = {
                let mut inner = room.inner.lock().unwrap();
                let next = inner.next(begins, speech.shared(&room.id));
                if let Next::Say(goes) = &next {
                    inner.start(&goes[0], &goes[0][0].stop);
                    inner.together = goes[1..].iter().flatten().map(|one| one.id.clone()).collect();
                }
                next
            };
            match next {
                Next::Say(goes) => room.say(&speech, goes).await,
                Next::Wait(time) => {
                    let _ = tokio::time::timeout(time, room.wake.notified()).await;
                }
                // `notify_one` keeps a wake that comes before this wait; the last connection's `exit` wakes it too.
                Next::Rest if room.inner.lock().unwrap().over => return,
                Next::Rest => room.wake.notified().await,
            }
        }
    }

    /// Says `goes`, made together: each starts and ends for the listeners as if alone.
    async fn say(&self, speech: &Arc<Speech>, goes: Vec<Vec<Utterance>>) {
        let ids: Vec<Vec<String>> = goes.iter().map(|go| go.iter().map(|one| one.id.clone()).collect()).collect();
        let first = &goes[0][0];
        let (stop, rate) = (first.stop.clone(), first.say.voice.rate());
        let heard_before = self.inner.lock().unwrap().heard.left();
        let say = Say { texts: goes.iter().map(|go| joined(go)).collect(), heard: heard_before, ..first.say.clone() };
        let (chunks, mut heard) = mpsc::unbounded_channel::<(usize, Vec<u8>)>();
        let mut now = 0;
        let send = async {
            while let Some((go, pcm)) = heard.recv().await {
                let mut inner = self.inner.lock().unwrap();
                if stop.load(Ordering::SeqCst) {
                    continue;
                }
                while now < go {
                    inner.end(&ids[now], &Ok(false));
                    now += 1;
                    inner.start(&goes[now], &stop);
                }
                inner.heard.add(Duration::from_secs_f64(pcm.len() as f64 / 2.0 / f64::from(rate)));
                let data = frame(KIND_TTS, &ids[go][0], &pcm);
                inner.connections.iter().for_each(|c| c.out.push(Message::Binary(data.clone())));
            }
        };
        speech.speaks(&self.id);
        let (result, ()) = tokio::join!(speech.say(say, stop.clone(), chunks), send);
        speech.speaks(&self.id);
        let mut inner = self.inner.lock().unwrap();
        inner.current = None;
        inner.together.clear();
        if let Err(error) = &result {
            eprintln!("room {}: {error:#}", self.id);
        }
        let result = result.map(|()| stop.load(Ordering::SeqCst)).map_err(|error| format!("{error:#}"));
        ids[now..].iter().for_each(|go| inner.end(go, &result));
    }

    fn enter(&self, connection: &Arc<Connection>, limits: &Limits) {
        let mut inner = self.inner.lock().unwrap();
        let first = !inner.connections.iter().any(|c| c.pid == connection.pid);
        inner.connections.push(connection.clone());
        let mut you = inner.member(&connection.pid);
        you["connectionId"] = connection.cid.clone().into();
        let current = inner.current.as_ref().map(Current::start);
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
    let turn = match asked_turn(&query) {
        Ok(turn) => turn,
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
    let quiet = query.get("quiet").is_some_and(|quiet| quiet == "1");
    // Larger than any allowed frame, so a frame too large gets its answer; above that the socket closes with 1009.
    upgrade.max_message_size(4 * MAX_FRAME).max_frame_size(4 * MAX_FRAME).on_upgrade(move |socket| async move {
        let _user = app.speech.connect(quiet);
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
            endings: Endings::new(app.speech.clone(), turn),
        };
        let mut stall = tokio::time::interval(Duration::from_millis(200));
        loop {
            tokio::select! {
                _ = stall.tick() => session.stall(),
                answer = session.endings.answer() => session.answered(answer),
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
        if hub.leave(&room, &connection) {
            app.speech.unwant(&room.id);
        }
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
    endings: Endings,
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
                    self.finals.reset();
                    if speaking {
                        self.ended();
                    }
                }
            }
            "vad" => match parse_silence(body.get("silence")).and_then(|silence| Ok((silence, parse_turn(&body)?))) {
                Ok((silence, turn)) => {
                    self.silence = Some(silence);
                    self.endings.set(turn);
                    if let Some(mic) = &mut self.mic {
                        if self.endings.on { mic.segmenter.extend_silence(silence) } else { mic.segmenter.set_silence(silence) }
                    }
                    self.connection.out.json(json!({ "type": "vad", "silence": rounded(silence) }));
                }
                Err(message) => self.error("invalid_config", &message, None),
            },
            "hear" => match self.finals.hear(&body) {
                Ok(words) => self.endings.words = words,
                Err(message) => self.error("invalid_config", &message, None),
            },
            kind @ ("config" | "speak" | "cancel") if !self.connection.owner => self.error("forbidden", &format!("{kind} is for the owner"), id),
            "config" => {
                let mut inner = self.room.inner.lock().unwrap();
                match inner.configure(&self.speech, &body) {
                    Ok(message) => {
                        inner.broadcast(&message, None);
                        self.speech.want(&self.room.id, &inner.voice);
                        self.speech.prepare(&inner.voice, inner.language);
                    }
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
        let mut events = mic.segmenter.accept(&samples(data));
        events.extend(self.endings.listen(&mut mic.segmenter, self.finals.said()));
        self.heard(events);
        self.interim();
    }

    /// The model says how sure it is that the speaker has finished.
    fn answered(&mut self, answer: Answer) {
        let event = self.mic.as_mut().and_then(|mic| self.endings.answered(answer, &mut mic.segmenter, self.finals.said()));
        self.heard(event.into_iter().collect());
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
        if self.endings.stalled(&mic.segmenter, idle) {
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
                Event::Piece(samples) => self.finals.piece(samples),
                Event::End(samples) => {
                    if let Some(mic) = &self.mic {
                        mic.utterance.store(0, Ordering::SeqCst);
                    }
                    self.ended();
                    if let Some(mic) = &self.mic {
                        self.finals.end(samples, self.endings.why(&mic.segmenter));
                    }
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
        let (speech, out, voice) = (self.speech.clone(), self.connection.out.clone(), mic.segmenter.sounds().voice);
        let spoken = self.finals.spoken();
        tokio::spawn(async move {
            let started = Instant::now();
            // A cough interrupts nobody.
            let text = speech.interim(audio, spoken).await.map(|said| if speech.noise(&said, voice) { String::new() } else { said.text });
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

    use crate::natural::{Natural, Speed, Voices};
    use crate::speech::Naturals;
    use speech_engine::ModelFile;
    use std::path::PathBuf;

    /// Stands in for the model: tells what it is asked to say, and says 2.2 s at once; "forever" until it is stopped.
    struct Teller(std::sync::mpsc::Sender<(String, bool)>);

    impl Natural for Teller {
        fn prepare(&mut self, _: &str, _: &str) -> anyhow::Result<()> {
            Ok(())
        }
        fn say(&mut self, _: &str, _: &str, pieces: &[&str], heard: Duration, stop: &AtomicBool, sink: &mut dyn FnMut(usize, &[f32])) -> anyhow::Result<()> {
            let text = pieces.join("|");
            self.0.send((text.clone(), heard.is_zero()))?;
            (0..pieces.len()).for_each(|n| sink(n, &[0.1; 52_800]));
            while text.contains("forever") && !stop.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(5));
            }
            Ok(())
        }
        fn learn(&mut self, _: &[f32], _: u32, _: &str) -> anyhow::Result<Vec<u8>> {
            Ok(vec![])
        }
        fn forget(&mut self, _: &str) {}
        fn measure(&mut self, _: &[u8]) -> anyhow::Result<Speed> {
            Ok(Speed { factor: 0.4, first: 0.5, accepted: false })
        }
    }

    /// A server's `Speech` with `Teller`, its folder, a voice of Qwen's, and what was asked of it.
    fn teller(name: &str, factor: f64) -> (Arc<Speech>, PathBuf, String, std::sync::mpsc::Receiver<(String, bool)>) {
        let dir = std::env::temp_dir().join(format!("pi-speech-room-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("model"), "x").unwrap();
        Speed { factor, first: 0.5, accepted: false }.write(&dir).unwrap();
        let file: &'static ModelFile = Box::leak(Box::new(ModelFile { path: "model", url: "", size: 1, sha256: "00000000" }));
        let models = Arc::new(crate::models::Models::of(dir.clone(), vec![file], &[]));
        let voices = Voices::new(dir.join("voices"));
        let voice = voices.add("Test", b"x").unwrap().id;
        let (tell, told) = std::sync::mpsc::channel();
        let load = Box::new(move |_: &Voices| Ok(Box::new(Teller(tell.clone())) as Box<dyn Natural>));
        let none = Arc::new(crate::models::Models::of(dir.join("none"), vec![file], &[]));
        (Speech::new(none.clone(), none.clone(), none, Naturals::with(models, voices, true, load)), dir, voice, told)
    }

    fn ask(room: &Room, sentences: &[&str]) {
        let mut inner = room.inner.lock().unwrap();
        for (n, text) in sentences.iter().enumerate() {
            let id = format!("s{}-{n}", inner.recent.len());
            assert!(inner.speak(&id, text, 32).unwrap());
        }
        drop(inner);
        room.wake.notify_one();
    }

    #[tokio::test]
    async fn qwen_says_what_waits_together_and_what_comes_meanwhile_next() {
        let (speech, dir, voice, told) = teller("together", 0.4);
        speech.begins.store(500, Ordering::SeqCst);
        let room = Room::open("p2-test", speech.clone());
        room.inner.lock().unwrap().configure(&speech, &json!({ "voice": voice, "language": "de" })).unwrap();
        ask(&room, &["Eins.", "Zwei", "Drei.", "Vier.", "Fünf."]);
        let blocking = tokio::task::spawn_blocking(move || {
            let next = || {
                let (text, trim) = told.recv_timeout(Duration::from_secs(5)).unwrap();
                (text, trim, Instant::now())
            };
            let (text, trim, at) = next();
            assert_eq!((text.as_str(), trim), ("Eins. Zwei. Drei.", true), "all that waits, three at most");
            // 2.2 s are heard: the rest gathers until 2 s are left, then goes on without waiting for a third.
            let (text, trim, then) = next();
            assert_eq!((text.as_str(), trim), ("Vier. Fünf.", false));
            assert!((100..1000).contains(&(then - at).as_millis()), "{:?}", then - at);
        });
        blocking.await.unwrap();
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn a_long_answer_is_made_together_after_its_first_go() {
        let (speech, dir, voice, told) = teller("long", 0.4);
        let room = Room::open("p2-test", speech.clone());
        room.inner.lock().unwrap().configure(&speech, &json!({ "voice": voice })).unwrap();
        let sentences: Vec<String> = (1..=11).map(|n| format!("Satz {n}.")).collect();
        ask(&room, &sentences.iter().map(String::as_str).collect::<Vec<_>>());
        let next = tokio::task::spawn_blocking(move || {
            let next = || told.recv_timeout(Duration::from_secs(5)).unwrap();
            assert_eq!(next(), ("Satz 1. Satz 2. Satz 3.".into(), true), "the first alone");
            let (rest, trim) = next();
            assert_eq!((rest.as_str(), trim), ("Satz 4. Satz 5. Satz 6.|Satz 7. Satz 8. Satz 9.", false), "the last two may still grow");
            assert_eq!(next().0, "Satz 10. Satz 11.");
        });
        next.await.unwrap();
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn two_rooms_take_turns() {
        let (speech, dir, voice, told) = teller("two", 0.4);
        let rooms = ["p2-one", "p2-two"].map(|id| {
            let room = Room::open(id, speech.clone());
            let mut inner = room.inner.lock().unwrap();
            inner.configure(&speech, &json!({ "voice": voice })).unwrap();
            speech.want(id, &inner.voice);
            drop(inner);
            speech.speaks(id);
            room
        });
        let long = |name: &str| format!("{name} is a sentence long enough for a turn alone.");
        ask(&rooms[0], &["A one.", "A two.", &long("A three")]);
        ask(&rooms[1], &["B one.", &long("B two"), "B three."]);
        let all = tokio::task::spawn_blocking(move || (0..5).map(|_| told.recv_timeout(Duration::from_secs(5)).unwrap().0).collect::<Vec<_>>());
        let all = all.await.unwrap();
        let place = |text: &str| all.iter().position(|one| one.starts_with(text)).unwrap_or_else(|| panic!("{text} alone in {all:?}"));
        for (before, after) in [("A one.", "B two"), ("B one.", "A two. A three"), ("A two.", "B three."), ("B two", "B three.")] {
            assert!(place(before) < place(after), "{all:?}");
        }
        speech.unwant("p2-two");
        assert!(!speech.shared("p2-one") && speech.shared("p2-other"));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn a_cancel_ends_natural_speech_and_all_said_with_it() {
        let (speech, dir, voice, told) = teller("cancel", 0.4);
        let room = Room::open("p2-test", speech.clone());
        room.inner.lock().unwrap().configure(&speech, &json!({ "voice": voice })).unwrap();
        ask(&room, &["This goes on forever.", "With this.", "And this.", "This waits."]);
        while told.try_recv().is_err() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        room.inner.lock().unwrap().cancel(None);
        let started = Instant::now();
        while room.inner.lock().unwrap().current.is_some() {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        assert!(started.elapsed() < Duration::from_millis(160), "{:?}", started.elapsed());
        let left = room.inner.lock().unwrap().pending.len();
        assert_eq!((left, told.try_recv().is_err()), (0, true));
        ask(&room, &["Next."]);
        let (text, trim) = tokio::task::spawn_blocking(move || told.recv_timeout(Duration::from_secs(5)).unwrap()).await.unwrap();
        assert_eq!((text.as_str(), trim), ("Next.", true), "at once, as nothing is heard any more");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn a_machine_too_slow_says_so() {
        let (speech, dir, voice, _told) = teller("slow", 1.4);
        assert_eq!(speech.naturals.report()["state"], "slow");
        let say = Say { texts: vec!["Hi.".into()], voice: Voice::Natural(voice.into()), speed: None, language: "en", heard: Duration::ZERO };
        let error = speech.say(say, Arc::default(), mpsc::unbounded_channel().0).await.unwrap_err();
        assert_eq!(error.to_string(), "this machine is too slow for Qwen");
        // Somebody wants them all the same, and that stays.
        assert!(speech.naturals.accept().unwrap() && speech.naturals.trouble().is_none());
        assert!(Speed::read(&dir).unwrap().enough());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn a_voice_brings_a_language_it_speaks() {
        let (speech, dir, voice, _told) = teller("language", 0.4);
        let room = Room::open("p2-test", speech.clone());
        let configure = |body: Value| room.inner.lock().unwrap().configure(&speech, &body);
        assert_eq!(configure(json!({ "language": "sv" })).unwrap()["language"], "sv");
        let now = configure(json!({ "voice": voice })).unwrap();
        assert_eq!((&now["engine"], &now["language"]), (&json!("qwen"), &json!("en")));
        assert_eq!(configure(json!({ "language": "sv" })).unwrap_err(), "unknown language sv for engine qwen");
        assert_eq!(configure(json!({ "engine": "supertonic", "voice": voice })).unwrap_err(), "voice does not belong to engine");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn qwen_changes_the_language_only_for_an_answer_surely_in_another() {
        let (speech, dir, voice, _told) = teller("languages", 0.4);
        let room = Room::open("p2-test", speech.clone());
        let mut inner = room.inner.lock().unwrap();
        let ask = |inner: &mut Inner, id: &str, text: &str| {
            assert!(inner.speak(id, text, 32).unwrap());
            inner.pending.back().unwrap().say.language
        };
        const LONG: &str = "I will look at the file and tell you what is wrong with it.";
        for (voice, set, short, long) in [
            ("qwen-pipi-de", "en", "de", "en"),
            ("qwen-pipi-en", "de", "en", "en"),
            ("qwen-pipi-de", "fr", "fr", "en"),
            (voice.as_str(), "de", "de", "en"),
            ("supertonic-F1", "de", "de", "de"),
        ] {
            inner.configure(&speech, &json!({ "voice": voice, "language": set })).unwrap();
            assert_eq!(ask(&mut inner, &format!("{voice}{set}a-0"), "Hello, the tests are green."), short, "{voice}: too short to say");
            assert_eq!(ask(&mut inner, &format!("{voice}{set}a-1"), LONG), long);
            assert_eq!(ask(&mut inner, &format!("{voice}{set}a-2"), "Done."), long, "to its end");
            assert_eq!(ask(&mut inner, &format!("{voice}{set}b-0"), "Okay."), short, "another answer");
        }
        drop(inner);
        std::fs::remove_dir_all(dir).unwrap();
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
