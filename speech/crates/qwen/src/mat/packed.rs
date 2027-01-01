//! Optional disposable, local-format packed weight cache. Files are immutable
//! after publication, so existing mappings remain valid during replacement.
use super::{Group, Line, Mat, Pool, Prec, Storage};
use crate::weights::Weights;
use std::{
    fs::File,
    io::{Read, Write},
    path::Path,
};
impl Storage {
    pub(super) fn scales(&self) -> &[Group] {
        if let Some(a) = &self.archive {
            return unsafe {
                std::slice::from_raw_parts(a.file.as_ptr().add(a.start + a.bytes).cast(), a.scales)
            };
        }
        &self.scales
    }
    pub(super) fn correction(&self) -> &[[i32; 16]] {
        if let Some(a) = &self.archive {
            return unsafe {
                std::slice::from_raw_parts(
                    a.file
                        .as_ptr()
                        .add(a.start + a.bytes + a.scales * 64)
                        .cast(),
                    a.n / 16,
                )
            };
        }
        &self.correction
    }
    pub(super) fn lines(&self) -> &[Line] {
        if let Some(a) = &self.archive {
            return unsafe {
                std::slice::from_raw_parts(a.file.as_ptr().add(a.start).cast(), a.bytes / 64)
            };
        }
        match &self.mapped {
            None => &self.data,
            Some(m) => {
                // A mapping starts at page alignment; only full Lines are exposed.
                debug_assert_eq!(m.as_ptr().align_offset(64), 0);
                unsafe { std::slice::from_raw_parts(m.as_ptr().cast(), m.len() / 64) }
            }
        }
    }
}
impl Mat {
    // The converter generates the complete layout from the pinned tensor schema.
    // The loader checks that exact header and file length before exposing it.
    pub(crate) fn archived(w: &Weights, key: &str, bias: Vec<f32>) -> Self {
        let h = &w.headers[key];
        let n = h["n"].as_u64().unwrap() as usize;
        let k = h["k"].as_u64().unwrap() as usize;
        let prec = if h["format"] == "Q4" {
            Prec::Q4
        } else {
            Prec::Q8
        };
        let bytes = k * n / if prec == Prec::Q4 { 2 } else { 1 };
        let scales = n / 16 * if prec == Prec::Q4 { k / 64 } else { 1 };
        let start = w.base + h["data_offsets"][0].as_u64().unwrap() as usize;
        // Internal invariants of the compiled layout; no disk dimensions used.
        assert_eq!(bias.len(), n);
        assert_eq!(start % 64, 0);
        assert_eq!(bytes % 64, 0);
        assert!(start + bytes + scales * 64 + n * 4 <= w.map.len());
        let archive = Some(super::Archive {
            file: w.map.clone(),
            start,
            bytes,
            scales,
            n,
        });
        Self {
            k,
            n,
            prec,
            rescale: vec![],
            bias,
            w: Storage {
                mapped: None,
                archive,
                data: vec![],
                scales: vec![],
                correction: vec![],
                fp: vec![],
            },
        }
    }
    pub(crate) fn write_archive(&self, file: &mut impl Write) -> std::io::Result<()> {
        unsafe {
            file.write_all(std::slice::from_raw_parts(
                self.w.data.as_ptr().cast(),
                self.w.data.len() * 64,
            ))?;
            file.write_all(std::slice::from_raw_parts(
                self.w.scales.as_ptr().cast(),
                self.w.scales.len() * 64,
            ))?;
            file.write_all(std::slice::from_raw_parts(
                self.w.correction.as_ptr().cast(),
                self.w.correction.len() * 64,
            ))?;
        }
        Ok(())
    }
    pub(crate) fn from_weights(
        p: &Pool,
        w: &Weights,
        keys: &[String],
        bias: Option<&str>,
        prec: Prec,
    ) -> Self {
        let k = w.shape(&keys[0])[1];
        let mut n = 0;
        for key in keys {
            let sh = w.shape(key);
            assert_eq!(&sh[1..], &[k]);
            n += sh[0];
        }
        assert!(n > 0 && n % 16 == 0 && k > 0 && k % 4 == 0);
        if prec.group() > 0 {
            assert_eq!(k % prec.group(), 0)
        }
        let bias = bias
            .filter(|b| w.has(b))
            .map_or_else(|| vec![0.; n], |b| w.f(b));
        assert_eq!(bias.len(), n);
        if w.archive && prec != Prec::F32 {
            return Self::archived(w, &keys[0], bias);
        }
        let name = format!("{}-{}x{}-{prec:?}", keys[0], n, k);
        let overlay = if keys[0].starts_with("talker.code_predictor.") {
            "CP_CAL"
        } else {
            "TALK_CAL"
        };
        if prec != Prec::F32
            && keys[0].starts_with("talker.")
            && let Some(dir) = std::env::var_os(overlay)
        {
            let path = Path::new(&dir).join(&name);
            if path.is_file() {
                let weights = Self::map(&path, k, n, prec).unwrap();
                let b = std::fs::read(Path::new(&dir).join(format!("{name}.x"))).unwrap();
                assert_eq!(b.len(), k * 4);
                let mut rescale: Vec<f32> = b
                    .chunks_exact(4)
                    .map(|p| f32::from_le_bytes(p.try_into().unwrap()))
                    .collect();
                if rescale.iter().all(|&x| x == 1.) {
                    rescale.clear();
                }
                return Self {
                    k,
                    n,
                    prec,
                    w: weights,
                    bias,
                    rescale,
                };
            }
        }
        let file = w
            .cache
            .as_ref()
            .filter(|_| prec != Prec::F32)
            .map(|d| d.join(&name));
        if let Some(path) = &file
            && let Ok(weights) = Self::map(path, k, n, prec)
        {
            return Self {
                k,
                n,
                prec,
                w: weights,
                rescale: vec![],
                bias,
            };
        }
        let mut all = Vec::with_capacity(n * k);
        for name in keys {
            all.extend_from_slice(&w.f(name));
        }
        let mat = Self::pack(p, k, &all, bias, prec);
        if let Some(path) = file {
            if let Err(e) = mat.store(&path) {
                eprintln!("packed cache: {e}")
            }
        }
        mat
    }
    fn map(path: &Path, k: usize, n: usize, prec: Prec) -> std::io::Result<Storage> {
        let mut file = File::open(path)?;
        let four = prec.group() > 0;
        let scale_count = if four {
            n / 16 * (k / prec.group())
        } else {
            n / 16
        };
        let bytes = k * n / if four { 2 } else { 1 };
        if file.metadata()?.len() != (bytes + scale_count * 64 + n * 4) as u64 {
            return Err(std::io::ErrorKind::InvalidData.into());
        }
        let map = unsafe { memmap2::MmapOptions::new().len(bytes).map(&file)? };
        assert_eq!(map.as_ptr().align_offset(64), 0);
        use std::io::Seek;
        file.seek(std::io::SeekFrom::Start(bytes as u64))?;
        let mut scales = vec![Group([0.; 16]); scale_count];
        let mut correction = vec![[0i32; 16]; n / 16];
        unsafe {
            file.read_exact(std::slice::from_raw_parts_mut(
                scales.as_mut_ptr().cast(),
                scale_count * 64,
            ))?;
            file.read_exact(std::slice::from_raw_parts_mut(
                correction.as_mut_ptr().cast(),
                n * 4,
            ))?;
        }
        Ok(Storage {
            data: vec![],
            mapped: Some(map),
            archive: None,
            scales,
            correction,
            fp: vec![],
        })
    }
    pub fn store(&self, path: &Path) -> std::io::Result<()> {
        let tmp = path.with_extension(format!("tmp{}", std::process::id()));
        let mut f = File::create(&tmp)?;
        unsafe {
            f.write_all(std::slice::from_raw_parts(
                self.w.data.as_ptr().cast(),
                self.w.data.len() * 64,
            ))?;
            f.write_all(std::slice::from_raw_parts(
                self.w.scales.as_ptr().cast(),
                self.w.scales.len() * 64,
            ))?;
            f.write_all(std::slice::from_raw_parts(
                self.w.correction.as_ptr().cast(),
                self.n * 4,
            ))?;
        }
        drop(f);
        std::fs::rename(tmp, path)
    }
}
