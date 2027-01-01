//! Pinned Qwen3-TTS-12Hz-1.7B-Base → deterministic little-endian v1 archive.
//! No user-controlled archive offsets: dimensions, ordering and padding are
//! fixed by the schema below. Header = magic, LE version, kind, schema SHA256,
//! zero padding to 64 bytes. Payload is ordered by the original tensor names.
use super::{Result, cores, fail, io};
use crate::{
    mat::{Mat, Prec},
    pool::Pool,
    tokenizer::Tokenizer,
    weights::Weights,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::Write,
    path::{Path, PathBuf},
    sync::Arc,
};
const SCHEMA: &str = include_str!("shapes.json");
const BASE: &str = include_str!("base.json");
const CODEC: &str = include_str!("codec.json");
pub(super) const VERSION: u32 = 1;
const VOCAB: &str = "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910";
const MERGES: &str = "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3";
fn text(path: &Path, limit: u64) -> Result<String> {
    let f = io(File::open(path), path)?;
    use std::io::Read;
    let mut s = String::new();
    io(f.take(limit + 1).read_to_string(&mut s), path)?;
    if s.len() as u64 > limit {
        return fail(format!("{} is too large", path.display()));
    }
    Ok(s)
}
fn tokenizer(dir: &Path) -> Result<(String, String)> {
    let vocab = text(&dir.join("vocab.json"), 4 << 20)?;
    let merges = text(&dir.join("merges.txt"), 4 << 20)?;
    if format!("{:x}", Sha256::digest(vocab.as_bytes())) != VOCAB
        || format!("{:x}", Sha256::digest(merges.as_bytes())) != MERGES
    {
        return fail("expected exact Qwen3-TTS Base 1.7B vocab.json and merges.txt");
    }
    Ok((vocab, merges))
}
fn config(path: &Path, want: &str) -> Result<Value> {
    let cfg: Value = serde_json::from_str(&text(path, 1 << 20)?)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let expected: Value = serde_json::from_str(want).map_err(|e| e.to_string())?;
    if cfg != expected {
        return fail(format!(
            "unsupported configuration in {}; expected Qwen3-TTS-12Hz-1.7B-Base",
            path.display()
        ));
    }
    Ok(cfg)
}
pub(super) fn codec() -> Result<Value> {
    serde_json::from_str(CODEC).map_err(|e| e.to_string())
}
pub(super) fn assets(dir: &Path) -> Result<(Value, Tokenizer)> {
    let cfg = config(&dir.join("config.json"), BASE)?;
    let (v, m) = tokenizer(dir)?;
    Ok((cfg, Tokenizer::validated(v.as_bytes(), &m)))
}
struct Entry {
    key: String,
    source: Vec<String>,
    kind: Kind,
    offset: usize,
    end: usize,
}
#[derive(Clone, Copy)]
enum Kind {
    Raw,
    Matrix(Prec, usize, usize),
    Conv(usize, usize, usize),
    Merged,
}
struct Layout {
    header: [u8; 64],
    entries: Vec<Entry>,
    meta: Value,
    size: usize,
}
type Shapes = BTreeMap<String, (String, Vec<usize>)>;
fn raw_len(dtype: &str, shape: &[usize]) -> usize {
    shape.iter().product::<usize>() * if dtype == "BF16" { 2 } else { 4 }
}
fn layout(clone: bool) -> Result<Layout> {
    let shapes: Shapes = serde_json::from_str(SCHEMA).map_err(|e| e.to_string())?;
    let mut entries = vec![];
    let mut meta = json!({});
    let mut at = 0;
    for (key, (dtype, s)) in &shapes {
        if (key.starts_with("encoder.") || key.starts_with("speaker_encoder.")) != clone {
            continue;
        }
        if key.ends_with(".initialized")
            || key.starts_with("decoder.quantizer.") && key.ends_with("input_proj.weight")
            || key.starts_with("encoder.quantizer.") && key.ends_with("output_proj.weight")
        {
            continue;
        }
        if let Some(suffix) =
            key.strip_prefix("encoder.quantizer.acoustic_residual_vector_quantizer.layers.")
            && suffix
                .split('.')
                .next()
                .and_then(|v| v.parse::<usize>().ok())
                .is_some_and(|id| id >= 15)
        {
            continue;
        }
        let mut source = vec![key.clone()];
        let kind = if clone || !key.ends_with(".weight") {
            Kind::Raw
        } else if s.len() == 2
            && !key.contains("embedding")
            && !key.starts_with("talker.text_projection.")
        {
            if ["k_proj.weight", "v_proj.weight", "gate_proj.weight"]
                .iter()
                .any(|a| key.ends_with(a))
            {
                Kind::Merged
            } else {
                if key.ends_with("q_proj.weight") {
                    source.extend([
                        key.replace("q_proj", "k_proj"),
                        key.replace("q_proj", "v_proj"),
                    ])
                }
                if key.ends_with("up_proj.weight") {
                    source.push(key.replace("up_proj", "gate_proj"))
                }
                let n = source.iter().map(|k| shapes[k].1[0]).sum();
                let prec = if key.starts_with("talker.") && key.contains(".layers.") {
                    Prec::Q4
                } else {
                    Prec::Q8
                };
                Kind::Matrix(prec, n, s[1])
            }
        } else if key.ends_with(".conv.weight")
            && !key.contains("dwconv")
            && s.len() == 3
            && s[0] != 1
        {
            let rate = if key.starts_with("decoder.upsample.") {
                2
            } else if key.ends_with(".block.1.conv.weight") {
                s[2] / 2
            } else {
                0
            };
            if rate > 0 {
                Kind::Conv(rate, s[1] * rate, s[0] * s[2] / rate)
            } else {
                Kind::Conv(0, s[0], s[1] * s[2])
            }
        } else {
            Kind::Raw
        };
        let mut h = json!({"dtype":dtype,"shape":s});
        let len = match kind {
            Kind::Raw => raw_len(dtype, s),
            Kind::Merged => 0,
            Kind::Matrix(prec, n, k) => {
                h["format"] = json!(format!("{prec:?}"));
                h["n"] = json!(n);
                h["k"] = json!(k);
                if prec == Prec::Q4 {
                    n * k / 2 + n * k / 16 + n * 4
                } else {
                    n * k + n * 8
                }
            }
            Kind::Conv(_, n, k) => {
                h["format"] = json!("Q8");
                h["n"] = json!(n);
                h["k"] = json!(k);
                n * k + n * 8
            }
        };
        h["data_offsets"] = json!([at, at + len]);
        meta[key] = h;
        entries.push(Entry {
            key: key.clone(),
            source,
            kind,
            offset: at,
            end: at + len,
        });
        at = (at + len).next_multiple_of(64);
    }
    let mut header = [0; 64];
    header[..8].copy_from_slice(b"QWENTTS\0");
    header[8..12].copy_from_slice(&VERSION.to_le_bytes());
    header[12] = clone as u8;
    header[16..48].copy_from_slice(&Sha256::digest(SCHEMA.replace("\r\n", "\n").as_bytes()));
    Ok(Layout {
        header,
        entries,
        meta,
        size: at + 64,
    })
}
pub(super) fn open(dir: &Path, clone: bool) -> Result<Weights> {
    let path = dir.join(if clone { "clone.qwen" } else { "model.qwen" });
    let p = &path;
    let l = layout(clone)?;
    let f = io(File::open(p), p)?;
    if io(f.metadata(), p)?.len() != l.size as u64 {
        return fail(format!(
            "{}: wrong file length (truncated or incompatible)",
            p.display()
        ));
    }
    let map = io(unsafe { memmap2::Mmap::map(&f) }, p)?;
    if map.len() != l.size || map[..64] != l.header || map.as_ptr().align_offset(64) != 0 {
        return fail(format!(
            "{}: wrong archive type, schema or version",
            p.display()
        ));
    }
    Ok(Weights {
        map: Arc::new(map),
        cache: None,
        archive: true,
        base: 64,
        headers: l.meta,
    })
}
fn source(path: &Path, codec: bool) -> Result<Weights> {
    let w = Weights::try_open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let shapes: Shapes = serde_json::from_str(SCHEMA).map_err(|e| e.to_string())?;
    let mut ranges = vec![];
    for (k, (dtype, s)) in shapes {
        if (k.starts_with("decoder.") || k.starts_with("encoder.")) != codec {
            continue;
        }
        let v = &w.headers[&k];
        let expected = raw_len(&dtype, &s);
        let range = &v["data_offsets"];
        let start = range[0].as_u64().ok_or_else(|| format!("missing {k}"))?;
        let end = range[1].as_u64().ok_or_else(|| format!("missing {k}"))?;
        if v["shape"] != json!(s)
            || v["dtype"] != dtype
            || end.checked_sub(start) != Some(expected as u64)
            || end > (w.map.len() - w.base) as u64
        {
            return fail(format!("wrong shape/type/offset for {k}"));
        }
        ranges.push((start, end));
    }
    ranges.sort_unstable();
    if ranges.windows(2).any(|p| p[0].1 > p[1].0) {
        return fail("overlapping tensors");
    }
    Ok(w)
}
fn write(
    p: &Pool,
    path: &Path,
    l: &Layout,
    base: &Weights,
    codec: &Weights,
    report: &dyn Fn(f32),
) -> Result<()> {
    let mut file = io(File::create_new(path), path)?;
    io(file.write_all(&l.header), path)?;
    for entry in &l.entries {
        let k = &entry.key;
        let w = if k.starts_with("talker.") || k.starts_with("speaker_encoder.") {
            base
        } else {
            codec
        };
        match entry.kind {
            Kind::Raw => io(file.write_all(w.bytes(k)), path)?,
            Kind::Merged => continue,
            other => {
                let mat = match other {
                    Kind::Conv(rate, ..) => crate::voc::pack_conv(p, w, k, rate),
                    Kind::Matrix(prec, _, d) => {
                        let mut data = vec![];
                        for key in &entry.source {
                            data.extend(w.f(key))
                        }
                        Mat::pack(p, d, &data, vec![], prec)
                    }
                    _ => return fail("internal layout"),
                };
                io(mat.write_archive(&mut file), path)?;
            }
        }
        let pad = entry.end.next_multiple_of(64) - entry.end;
        io(file.write_all(&[0u8; 64][..pad]), path)?;
        if entry.end > entry.offset {
            report(entry.end as f32 / l.size as f32)
        }
    }
    if io(file.metadata(), path)?.len() != l.size as u64 {
        return fail("archive length mismatch");
    }
    io(file.sync_all(), path)
}
struct Stage(PathBuf);
impl Drop for Stage {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
pub(super) fn convert(official: &Path, out: &Path, progress: &dyn Fn(f32)) -> Result<()> {
    if !cfg!(target_endian = "little") {
        return fail("Qwen engine requires a little-endian target");
    }
    if out.exists() {
        return fail("destination already exists; choose a fresh folder");
    }
    let parent = out.parent().ok_or("missing output parent")?;
    io(fs::create_dir_all(parent), parent)?;
    let (vocab, merges) = tokenizer(official)?;
    config(&official.join("config.json"), BASE)?;
    config(&official.join("speech_tokenizer/config.json"), CODEC)?;
    let base = source(&official.join("model.safetensors"), false)?;
    let codec = source(&official.join("speech_tokenizer/model.safetensors"), true)?;
    let dir = parent.join(format!(".qwen-{}-{}", std::process::id(), super::nonce()));
    io(fs::create_dir(&dir), &dir)?;
    let stage = Stage(dir);
    progress(0.);
    let p = Pool::for_engine(&cores::discover())?;
    for (name, data) in [
        ("vocab.json", vocab),
        ("merges.txt", merges),
        ("config.json", BASE.replace("\r\n", "\n")),
    ] {
        let path = stage.0.join(name);
        io(fs::write(&path, data), &path)?
    }
    write(
        &p,
        &stage.0.join("model.qwen"),
        &layout(false)?,
        &base,
        &codec,
        &|f| progress(f * 0.9),
    )?;
    write(
        &p,
        &stage.0.join("clone.qwen"),
        &layout(true)?,
        &base,
        &codec,
        &|f| progress(0.9 + f * 0.09),
    )?;
    io(fs::rename(&stage.0, out), out)?;
    progress(1.);
    Ok(())
}
