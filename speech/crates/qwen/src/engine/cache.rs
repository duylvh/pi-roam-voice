//! Private, disposable voice cache. Never written beside model weights.
use super::{Engine, Result, Voice, io, nonce};
use crate::{graph::Cache, voc::State};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
};
const MAGIC: &[u8] = b"QWEN-VOICE-1\0";
pub(super) fn path(dir: &Path, json: &[u8], language: &str) -> PathBuf {
    let mut h = Sha256::new();
    h.update(MAGIC);
    h.update(super::archive::VERSION.to_le_bytes());
    h.update(language.as_bytes());
    h.update([0]);
    h.update(json);
    dir.join(format!("{:x}.qvc", h.finalize()))
}
pub(super) fn read(engine: &Engine, file: &Path, frames: usize) -> Option<(Cache, State)> {
    let mut bytes = Vec::new();
    let f = fs::File::open(file).ok()?;
    let limit = 320 << 20;
    if f.metadata().ok()?.len() > limit {
        return None;
    }
    f.take(limit + 1).read_to_end(&mut bytes).ok()?;
    if !bytes.starts_with(MAGIC) || bytes.len() < MAGIC.len() + 32 {
        return None;
    }
    let (payload, hash) = bytes.split_at(bytes.len() - 32);
    if Sha256::digest(payload)[..] != *hash {
        return None;
    }
    let mut src = &payload[MAGIC.len()..];
    let prefix = engine.model.talk.read_cache(&mut src).ok()?;
    let state = engine.voc.checked_state(&mut src, frames).ok()?;
    src.is_empty().then_some((prefix, state))
}
pub(super) fn store(file: &Path, v: &Voice) -> Result<()> {
    let mut out = MAGIC.to_vec();
    io(v.prompt.prefix.write(&mut out), file)?;
    v.state.save(&mut out);
    let digest = Sha256::digest(&out);
    let dir = file.parent().ok_or("invalid voice cache path")?;
    io(fs::create_dir_all(dir), dir)?;
    let tmp = file.with_extension(format!("{}-{}.tmp", std::process::id(), nonce()));
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut f = io(opts.open(&tmp), &tmp)?;
    let result = f
        .write_all(&out)
        .and_then(|_| f.write_all(&digest))
        .and_then(|_| f.sync_all());
    drop(f);
    let result = result.and_then(|_| fs::rename(&tmp, file));
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    io(result, file)
}
