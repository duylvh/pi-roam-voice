//! The model files, in parts somebody chooses (`Parts`): downloaded once into the data folder, each checked against its size and SHA-256, resumed where a
//! download stopped. One server downloads into a folder at a time.

use anyhow::{bail, ensure, Context, Result};
use sha2::{Digest, Sha256};
use speech_engine::ModelFile;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// The recognizer's and Supertonic's folders below the data folder.
pub const PARAKEET: &str = "parakeet/";
pub const SUPERTONIC: &str = "supertonic3/";

/// Bytes asked for at once: a request that stalls loses no more than its time limit, what arrived is kept.
const PIECE: u64 = 32 << 20;
const PIECE_LIMIT: Duration = Duration::from_secs(600);
/// Failures in a row (nothing new arrived) before giving up.
const TRIES: u32 = 5;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum State {
    Missing,
    Downloading,
    /// All is there; what `Models::check` does with it goes on.
    Checking,
    Ready,
    Failed,
}

struct Status {
    state: State,
    done: u64,
    error: Option<String>,
}

pub struct Models {
    pub dir: PathBuf,
    /// The folder is this part's alone, with what else it puts there.
    alone: bool,
    files: Vec<&'static ModelFile>,
    retired: &'static [&'static str],
    status: Mutex<Status>,
    /// Done once all is there, before it counts as ready (see `check`).
    then: Mutex<Option<Check>>,
    /// Somebody wants the files gone: the download ends.
    unwanted: AtomicBool,
}

type Check = Arc<dyn Fn() -> Result<()> + Send + Sync>;

impl Models {
    /// The recognizer and Supertonic in `dir`, together: ready when every file is there whole.
    pub fn new(dir: PathBuf) -> Self {
        Self::of(dir, speech_engine::MODELS.iter().collect(), speech_engine::RETIRED)
    }

    /// Those of them below `folder`.
    pub fn part(dir: PathBuf, folder: &str) -> Self {
        let files = speech_engine::MODELS.iter().filter(|file| file.path.starts_with(folder)).collect();
        Self::of(dir, files, if folder == PARAKEET { speech_engine::RETIRED } else { &[] })
    }

    /// What hears the end of a turn: comes with the recognizer, which works without it.
    pub fn ends(dir: PathBuf) -> Self {
        Self::of(dir, speech_engine::ENDS.iter().collect(), &[])
    }

    /// `of`, in a folder with nothing else in it.
    pub fn alone(dir: PathBuf, files: Vec<&'static ModelFile>) -> Self {
        Models { alone: true, ..Self::of(dir, files, &[]) }
    }

    pub fn of(dir: PathBuf, files: Vec<&'static ModelFile>, retired: &'static [&'static str]) -> Self {
        let status = Mutex::new(Status { state: State::Missing, done: 0, error: None });
        let models = Models { dir, alone: false, files, retired, status, then: Mutex::new(None), unwanted: AtomicBool::new(false) };
        let have: u64 = models.files.iter().map(|file| models.present(file)).sum();
        {
            let mut status = models.status.lock().unwrap();
            status.done = have;
            if !models.files.is_empty() && models.files.iter().all(|file| models.whole(file)) {
                status.state = State::Ready;
            }
        }
        models
    }

    /// Has `check` run after a download, before the files count as ready; its failure is the download's.
    pub fn check(&self, check: Check) {
        *self.then.lock().unwrap() = Some(check);
    }

    pub fn state(&self) -> State {
        self.status.lock().unwrap().state
    }

    /// Runs `check` again for files that are there.
    pub fn check_again(self: &Arc<Self>) {
        let check = self.then.lock().unwrap().clone();
        {
            let mut status = self.status.lock().unwrap();
            if status.state != State::Ready || check.is_none() {
                return;
            }
            status.state = State::Checking;
        }
        let models = self.clone();
        std::thread::spawn(move || models.settle(check.map_or(Ok(()), |check| check())));
    }

    fn settle(&self, result: Result<()>) {
        let mut status = self.status.lock().unwrap();
        match result {
            Ok(()) => status.state = State::Ready,
            Err(error) => {
                eprintln!("models: {error:#}");
                status.state = State::Failed;
                status.error = Some(format!("{error:#}"));
            }
        }
    }

    /// Ends a download, and waits until it has. Blocking.
    pub fn stop(&self) {
        self.unwanted.store(true, Ordering::SeqCst);
        while matches!(self.state(), State::Downloading | State::Checking) {
            std::thread::sleep(Duration::from_millis(50));
        }
        self.unwanted.store(false, Ordering::SeqCst);
    }

    /// Ends a download and deletes the files. Blocking.
    pub fn remove(&self) -> Result<()> {
        self.stop();
        let mut status = self.status.lock().unwrap();
        let there = |result: std::io::Result<()>| match result {
            Err(error) if error.kind() != std::io::ErrorKind::NotFound => Err(error).with_context(|| format!("deleting {}", self.dir.display())),
            _ => Ok(()),
        };
        let result = if self.alone {
            there(fs::remove_dir_all(&self.dir))
        } else {
            self.files.iter().flat_map(|file| [self.dir.join(file.path), self.part_of(file)]).map(|path| there(fs::remove_file(path))).collect()
        };
        // Part of it may be gone in any case.
        *status = Status { state: State::Missing, done: 0, error: None };
        result
    }

    pub fn ready(&self) -> bool {
        self.status.lock().unwrap().state == State::Ready
    }

    fn total(&self) -> u64 {
        self.files.iter().map(|file| file.size).sum()
    }

    pub fn report(&self) -> serde_json::Value {
        let status = self.status.lock().unwrap();
        let state = match status.state {
            State::Missing => "missing",
            State::Downloading => "downloading",
            State::Checking => "checking",
            State::Ready => "ready",
            State::Failed => "failed",
        };
        serde_json::json!({ "state": state, "done": status.done, "total": self.total(), "error": status.error })
    }

    /// Only a checked download gets the file's own name (`fetch`), so a file of its size is the file.
    fn whole(&self, file: &ModelFile) -> bool {
        fs::metadata(self.dir.join(file.path)).is_ok_and(|meta| meta.len() == file.size)
    }

    fn part_of(&self, file: &ModelFile) -> PathBuf {
        self.dir.join(format!("{}.{}.part", file.path, &file.sha256[..8]))
    }

    fn present(&self, file: &ModelFile) -> u64 {
        if self.whole(file) {
            return file.size;
        }
        fs::metadata(self.part_of(file)).map_or(0, |meta| meta.len().min(file.size))
    }

    /// Starts downloading what is missing, on a thread of its own; nothing to do when it runs or is done.
    pub fn download(self: &Arc<Self>) {
        {
            let mut status = self.status.lock().unwrap();
            if matches!(status.state, State::Downloading | State::Checking | State::Ready) {
                return;
            }
            status.state = State::Downloading;
            status.error = None;
        }
        let models = self.clone();
        std::thread::spawn(move || {
            let result = models.fetch_all().and_then(|()| {
                let check = models.then.lock().unwrap().clone();
                models.status.lock().unwrap().state = State::Checking;
                check.map_or(Ok(()), |check| check())
            });
            models.settle(result);
        });
    }

    /// Has `files` in the folder too, downloading what is missing. Blocking.
    pub fn need(&self, files: &[&'static ModelFile]) -> Result<()> {
        if files.iter().all(|file| self.whole(file)) {
            return Ok(());
        }
        Self::of(self.dir.clone(), files.to_vec(), &[]).fetch_all()
    }

    fn fetch_all(&self) -> Result<()> {
        fs::create_dir_all(&self.dir).with_context(|| format!("making {}", self.dir.display()))?;
        let lock = File::create(self.dir.join(".download.lock"))?;
        lock.lock().context("waiting for another download into this folder")?;
        // Deprecated for want of post-quantum key exchange: public files, checked by their hash, need none.
        #[allow(deprecated)]
        let _ = rustls::crypto::ring::default_provider().install_default(); // fails when it is already
        // Another server may have finished while this one waited.
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .timeout_connect(Some(Duration::from_secs(20)))
            .timeout_global(Some(PIECE_LIMIT))
            .http_status_as_error(false)
            .build()
            .into();
        for file in &self.files {
            if !self.whole(file) {
                self.fetch(&agent, file).with_context(|| format!("downloading {}", file.path))?;
            }
            self.count();
        }
        for path in self.retired {
            // A file that stays costs only disk space.
            match fs::remove_file(self.dir.join(path)) {
                Err(error) if error.kind() != std::io::ErrorKind::NotFound => eprintln!("models: deleting {path}, no longer used: {error}"),
                _ => {}
            }
        }
        Ok(())
    }

    fn count(&self) {
        let done = self.files.iter().map(|file| self.present(file)).sum();
        self.status.lock().unwrap().done = done;
    }

    fn fetch(&self, agent: &ureq::Agent, file: &ModelFile) -> Result<()> {
        let path = self.dir.join(file.path);
        let part = self.part_of(file);
        fs::create_dir_all(path.parent().context("a model file has a folder")?)?;
        let mut failures = 0;
        while self.length(&part) < file.size {
            ensure!(!self.unwanted.load(Ordering::SeqCst), "it was stopped");
            let before = self.length(&part);
            if let Err(error) = self.piece(agent, file, &part, before) {
                failures = if self.length(&part) > before { 0 } else { failures + 1 };
                if failures >= TRIES {
                    return Err(error);
                }
                eprintln!("models: {}: {error:#}; trying again", file.path);
                std::thread::sleep(Duration::from_secs(1 << failures));
            } else {
                failures = 0;
            }
        }
        let sum = checksum(&part)?;
        if sum != file.sha256 {
            fs::remove_file(&part)?;
            bail!("its checksum is {sum}, not {}", file.sha256);
        }
        fs::rename(&part, &path)?;
        Ok(())
    }

    fn length(&self, part: &Path) -> u64 {
        fs::metadata(part).map_or(0, |meta| meta.len())
    }

    /// Appends the next piece of `file` to `part`, which holds `from` bytes.
    fn piece(&self, agent: &ureq::Agent, file: &ModelFile, part: &Path, from: u64) -> Result<()> {
        let to = (from + PIECE).min(file.size) - 1;
        let mut answer = agent.get(file.url).header("Range", format!("bytes={from}-{to}")).header("Accept-Encoding", "identity").call()?;
        let (status, partial) = (answer.status(), answer.status().as_u16() == 206);
        ensure!(status.is_success(), "the server answered {status}");
        // 200: a server without ranges sends it all from the start.
        let mut out = OpenOptions::new().create(true).write(true).append(partial).truncate(!partial).open(part)?;
        let mut room = if partial { to + 1 - from } else { file.size };
        let mut body = answer.body_mut().with_config().limit(u64::MAX).reader();
        let mut buffer = vec![0; 1 << 16];
        let mut since = 0;
        loop {
            let read = body.read(&mut buffer)?;
            if read == 0 {
                break;
            }
            ensure!(read as u64 <= room, "it is longer than expected");
            ensure!(!self.unwanted.load(Ordering::SeqCst), "it was stopped");
            room -= read as u64;
            out.write_all(&buffer[..read])?;
            since += read;
            if since > 1 << 20 {
                since = 0;
                self.count();
            }
        }
        ensure!(room == 0, "the connection ended early");
        Ok(())
    }
}

fn checksum(path: &Path) -> Result<String> {
    let mut file = File::open(path)?;
    let mut hash = Sha256::new();
    let mut buffer = vec![0; 1 << 20];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            return Ok(hash.finalize().iter().map(|byte| format!("{byte:02x}")).collect());
        }
        hash.update(&buffer[..read]);
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use std::io::{BufRead, BufReader};
    use std::net::TcpListener;

    /// Serves `body`, cutting every connection after `cut` bytes of it; says the ranges asked for.
    pub fn serve(body: Vec<u8>, cut: usize) -> (String, Arc<Mutex<Vec<String>>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/model", listener.local_addr().unwrap());
        let asked = Arc::new(Mutex::new(vec![]));
        let ranges = asked.clone();
        std::thread::spawn(move || {
            for socket in listener.incoming() {
                let mut socket = socket.unwrap();
                let mut range = String::new();
                for line in BufReader::new(socket.try_clone().unwrap()).lines() {
                    let line = line.unwrap();
                    if line.is_empty() {
                        break;
                    }
                    if let Some(value) = line.to_lowercase().strip_prefix("range: bytes=") {
                        range = value.to_string();
                    }
                }
                let (from, to) = range.split_once('-').unwrap();
                let (from, to): (usize, usize) = (from.parse().unwrap(), to.parse().unwrap());
                ranges.lock().unwrap().push(range.clone());
                let piece = &body[from..=to];
                let _ = write!(socket, "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", piece.len());
                let _ = socket.write_all(&piece[..piece.len().min(cut)]);
            }
        });
        (url, asked)
    }

    fn folder(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("pi-speech-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    pub fn file(url: String, body: &[u8], sha256: Option<String>) -> &'static ModelFile {
        let sum = Sha256::digest(body).iter().map(|byte| format!("{byte:02x}")).collect();
        Box::leak(Box::new(ModelFile { path: "a/model.bin", url: url.leak(), size: body.len() as u64, sha256: sha256.unwrap_or(sum).leak() }))
    }

    #[test]
    fn resumes_and_checks() {
        let body: Vec<u8> = (0..100_000u32).map(|n| (n * 7 % 251) as u8).collect();
        let (url, asked) = serve(body.clone(), 60_000);
        let dir = folder("resume");
        let models = Models::of(dir.clone(), vec![file(url, &body, None)], &[]);
        assert_eq!(models.report()["state"], "missing");
        models.fetch_all().unwrap();
        assert_eq!(fs::read(dir.join("a/model.bin")).unwrap(), body);
        assert_eq!(*asked.lock().unwrap(), ["0-99999", "60000-99999"], "the second request goes on where the first broke");
        assert_eq!(models.report()["done"], 100_000);
        assert!(Models::of(dir.clone(), models.files.clone(), &[]).ready(), "found whole at the next start");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn counts_as_ready_once_checked_and_goes_when_unwanted() {
        let body = vec![1; 1000];
        let (url, _) = serve(body.clone(), usize::MAX);
        let dir = folder("check");
        let wait = |models: &Arc<Models>, state| {
            while models.state() != state {
                std::thread::sleep(Duration::from_millis(5));
            }
        };
        let models = Arc::new(Models::alone(dir.clone(), vec![file(url, &body, None)]));
        models.check(Arc::new(|| bail!("too old a machine")));
        models.download();
        wait(&models, State::Failed);
        assert_eq!(models.report()["error"], "too old a machine");
        let (go, gone) = std::sync::mpsc::channel::<()>();
        let gone = Mutex::new(gone);
        models.check(Arc::new(move || Ok(gone.lock().unwrap().recv()?)));
        models.download();
        wait(&models, State::Checking);
        assert!(!models.ready() && models.report()["state"] == "checking");
        go.send(()).unwrap();
        wait(&models, State::Ready);
        models.remove().unwrap();
        assert!(!dir.exists() && models.report()["state"] == "missing" && models.report()["done"] == 0);
        // Asked for in the middle of a download that would go on for long.
        let slow = Arc::new(Models::of(dir.clone(), vec![file("http://127.0.0.1:9/model".into(), &body, None)], &[]));
        slow.download();
        slow.remove().unwrap();
        assert_eq!(slow.report()["state"], "missing");
        // A part that shares its folder takes only its own files along.
        fs::create_dir_all(dir.join("a")).unwrap();
        for name in ["a/model.bin", "a/other.bin"] {
            fs::write(dir.join(name), &body).unwrap();
        }
        let shared = Models::of(dir.clone(), vec![file("".into(), &body, None)], &[]);
        assert!(shared.ready());
        shared.remove().unwrap();
        assert!(!shared.ready() && !dir.join("a/model.bin").exists() && dir.join("a/other.bin").exists());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn refuses_another_file() {
        let body = vec![1; 1000];
        let (url, _) = serve(body.clone(), usize::MAX);
        let dir = folder("refuse");
        let models = Models::of(dir.clone(), vec![file(url, &body, Some("0".repeat(64)))], &[]);
        let error = format!("{:#}", models.fetch_all().unwrap_err());
        assert!(error.contains("checksum"), "{error}");
        assert!(!dir.join("a/model.bin").exists() && models.present(models.files[0]) == 0, "nothing of it is kept");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn deletes_what_earlier_versions_used_once_the_new_is_there() {
        let body = vec![1; 1000];
        let (url, _) = serve(body.clone(), usize::MAX);
        let dir = folder("retire");
        fs::create_dir_all(dir.join("a")).unwrap();
        for name in ["a/old.bin", "a/unknown.bin"] {
            fs::write(dir.join(name), "x").unwrap();
        }
        let there = |name: &str| dir.join(name).exists();
        let retired = &["a/old.bin", "a/never-had.bin"];
        Models::of(dir.clone(), vec![file(url.clone(), &body, Some("0".repeat(64)))], retired).fetch_all().unwrap_err();
        assert!(there("a/old.bin") && there("a/unknown.bin"), "a failed download deletes nothing");
        Models::of(dir.clone(), vec![file(url, &body, None)], retired).fetch_all().unwrap();
        assert!(there("a/model.bin") && there("a/unknown.bin") && !there("a/old.bin"));
        fs::remove_dir_all(dir).unwrap();
    }
}
