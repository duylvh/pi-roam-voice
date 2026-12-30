//! The model files: downloaded once into the data folder, each checked against its size and SHA-256, resumed where a
//! download stopped. One server downloads into a folder at a time.

use anyhow::{bail, ensure, Context, Result};
use sha2::{Digest, Sha256};
use speech_engine::ModelFile;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Bytes asked for at once: a request that stalls loses no more than its time limit, what arrived is kept.
const PIECE: u64 = 32 << 20;
const PIECE_LIMIT: Duration = Duration::from_secs(600);
/// Failures in a row (nothing new arrived) before giving up.
const TRIES: u32 = 5;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum State {
    Missing,
    Downloading,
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
    files: Vec<&'static ModelFile>,
    retired: &'static [&'static str],
    status: Mutex<Status>,
}

impl Models {
    /// The models in `dir`: ready when every file is there whole.
    pub fn new(dir: PathBuf) -> Self {
        Self::of(dir, speech_engine::MODELS.iter().collect(), speech_engine::RETIRED)
    }

    fn of(dir: PathBuf, files: Vec<&'static ModelFile>, retired: &'static [&'static str]) -> Self {
        let models = Models { dir, files, retired, status: Mutex::new(Status { state: State::Missing, done: 0, error: None }) };
        let have: u64 = models.files.iter().map(|file| models.present(file)).sum();
        {
            let mut status = models.status.lock().unwrap();
            status.done = have;
            if models.files.iter().all(|file| models.whole(file)) {
                status.state = State::Ready;
            }
        }
        models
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
            State::Ready => "ready",
            State::Failed => "failed",
        };
        serde_json::json!({ "state": state, "done": status.done, "total": self.total(), "error": status.error })
    }

    /// Only a checked download gets the file's own name (`fetch`), so a file of its size is the file.
    fn whole(&self, file: &ModelFile) -> bool {
        fs::metadata(self.dir.join(file.path)).is_ok_and(|meta| meta.len() == file.size)
    }

    fn part(&self, file: &ModelFile) -> PathBuf {
        self.dir.join(format!("{}.{}.part", file.path, &file.sha256[..8]))
    }

    fn present(&self, file: &ModelFile) -> u64 {
        if self.whole(file) {
            return file.size;
        }
        fs::metadata(self.part(file)).map_or(0, |meta| meta.len().min(file.size))
    }

    /// Starts downloading what is missing, on a thread of its own; nothing to do when it runs or is done.
    pub fn download(self: &Arc<Self>) {
        {
            let mut status = self.status.lock().unwrap();
            if matches!(status.state, State::Downloading | State::Ready) {
                return;
            }
            status.state = State::Downloading;
            status.error = None;
        }
        let models = self.clone();
        std::thread::spawn(move || {
            let result = models.fetch_all();
            let mut status = models.status.lock().unwrap();
            match result {
                Ok(()) => status.state = State::Ready,
                Err(error) => {
                    eprintln!("models: {error:#}");
                    status.state = State::Failed;
                    status.error = Some(format!("{error:#}"));
                }
            }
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
        let part = self.part(file);
        fs::create_dir_all(path.parent().context("a model file has a folder")?)?;
        let mut failures = 0;
        while self.length(&part) < file.size {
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
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader};
    use std::net::TcpListener;

    /// Serves `body`, cutting every connection after `cut` bytes of it; says the ranges asked for.
    fn serve(body: Vec<u8>, cut: usize) -> (String, Arc<Mutex<Vec<String>>>) {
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

    fn file(url: String, body: &[u8], sha256: Option<String>) -> &'static ModelFile {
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
