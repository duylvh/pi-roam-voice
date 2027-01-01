//! Read-only safetensors, restricted to the floating point tensors in the Qwen checkpoints.
use memmap2::Mmap;
use serde_json::Value;
use std::{fs::File, path::Path};

pub struct Weights {
    pub(crate) map: std::sync::Arc<Mmap>,
    pub(crate) archive: bool,
    pub(crate) cache: Option<std::path::PathBuf>,
    pub(crate) base: usize,
    pub(crate) headers: Value,
}
impl Weights {
    pub fn open(path: impl AsRef<Path>) -> Self {
        Self::try_open(path.as_ref()).unwrap_or_else(|e| panic!("{}: {e}", path.as_ref().display()))
    }
    pub(crate) fn try_open(path: &Path) -> Result<Self, String> {
        let f = File::open(path).map_err(|e| e.to_string())?;
        let map = unsafe { Mmap::map(&f) }.map_err(|e| e.to_string())?;
        if map.len() < 8 {
            return Err("truncated safetensors".into());
        }
        let n = u64::from_le_bytes(map[..8].try_into().map_err(|_| "invalid header")?);
        if n > 64 << 20 || n as usize > map.len() - 8 {
            return Err("invalid safetensors header length".into());
        }
        let base = 8 + n as usize;
        let headers = serde_json::from_slice(&map[8..base]).map_err(|e| e.to_string())?;
        Ok(Self {
            map: std::sync::Arc::new(map),
            base,
            headers,
            cache: None,
            archive: false,
        })
    }
    pub fn cached(path: &Path) -> Self {
        let mut w = Self::open(path);
        if std::env::var_os("NO_PACK").is_none() {
            let stamp = path
                .metadata()
                .unwrap()
                .modified()
                .unwrap()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let dir = path.parent().unwrap().join(format!("pack-v1-{stamp}"));
            if std::fs::create_dir_all(&dir).is_ok() {
                w.cache = Some(dir)
            }
        }
        w
    }
    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.headers
            .as_object()
            .into_iter()
            .flat_map(|m| m.keys())
            .map(|s| s.as_str())
            .filter(|s| *s != "__metadata__")
    }
    pub fn has(&self, k: &str) -> bool {
        !self.headers[k].is_null()
    }
    pub fn shape(&self, k: &str) -> Vec<usize> {
        self.headers[k]["shape"]
            .as_array()
            .unwrap_or_else(|| panic!("missing {k}"))
            .iter()
            .map(|x| x.as_u64().unwrap() as usize)
            .collect()
    }
    pub fn bytes(&self, k: &str) -> &[u8] {
        let a = &self.headers[k]["data_offsets"];
        let start = self.base + a[0].as_u64().unwrap() as usize;
        let end = self.base + a[1].as_u64().unwrap() as usize;
        &self.map[start..end]
    }
    pub fn f(&self, k: &str) -> Vec<f32> {
        let size = self.shape(k).iter().product();
        self.range(k, 0, size)
    }
    pub fn indices(&self, key: &str) -> Vec<usize> {
        let b = self.bytes(key);
        match self.headers[key]["dtype"].as_str().unwrap() {
            "I64" => b
                .chunks_exact(8)
                .map(|x| u64::from_le_bytes(x.try_into().unwrap()) as usize)
                .collect(),
            "I32" => b
                .chunks_exact(4)
                .map(|x| u32::from_le_bytes(x.try_into().unwrap()) as usize)
                .collect(),
            "I16" => b
                .chunks_exact(2)
                .map(|x| u16::from_le_bytes(x.try_into().unwrap()) as usize)
                .collect(),
            _ => self.f(key).into_iter().map(|x| x as usize).collect(),
        }
    }
    pub fn range(&self, k: &str, off: usize, len: usize) -> Vec<f32> {
        let data = self.bytes(k);
        match self.headers[k]["dtype"].as_str().unwrap() {
            "BF16" => data[off * 2..][..len * 2]
                .chunks_exact(2)
                .map(|p| f32::from_bits((u16::from_le_bytes(p.try_into().unwrap()) as u32) << 16))
                .collect(),
            "F32" => data[off * 4..][..len * 4]
                .chunks_exact(4)
                .map(|p| f32::from_le_bytes(p.try_into().unwrap()))
                .collect(),
            "F16" => data[off * 2..][..len * 2]
                .chunks_exact(2)
                .map(|p| half_to_float(u16::from_le_bytes(p.try_into().unwrap())))
                .collect(),
            d => panic!("unsupported {d} in {k}"),
        }
    }
}
fn half_to_float(h: u16) -> f32 {
    let sign = (h as u32 & 0x8000) << 16;
    let mag = (h as u32) & 0x7fff;
    if mag < 1024 {
        f32::from_bits(sign | ((mag as f32 * (1. / 16777216.)).to_bits()))
    } else {
        f32::from_bits(sign | ((mag + (112 << 10)) << 13))
    }
}
