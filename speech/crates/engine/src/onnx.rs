//! Reads the weights out of .onnx files: just the parts of the protobuf that hold tensors and name their readers.

use anyhow::{bail, ensure, Context, Result};
use std::collections::HashMap;
use std::path::Path;

pub struct Tensor<'a> { pub shape: Vec<usize>, kind: u64, raw: &'a [u8], floats: Vec<f32>, ints: Vec<i64> }

#[derive(Default)]
pub struct Node<'a> { pub inputs: Vec<&'a str>, outputs: Vec<&'a str>, name: &'a str, kind: &'a str, value: Option<Tensor<'a>> }

pub struct Model<'a> { tensors: HashMap<&'a str, Tensor<'a>>, nodes: HashMap<&'a str, Node<'a>> }

struct Fields<'a>(&'a [u8]);
enum Value<'a> { Number(u64), Bytes(&'a [u8]) }

impl<'a> Fields<'a> {
    fn varint(&mut self) -> Result<u64> {
        let (mut value, mut shift) = (0u64, 0);
        loop {
            let (byte, rest) = self.0.split_first().context("a truncated file")?;
            self.0 = rest;
            value |= ((byte & 127) as u64) << shift;
            if byte & 128 == 0 { return Ok(value); }
            shift += 7;
            ensure!(shift < 64, "a damaged file");
        }
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        ensure!(n <= self.0.len(), "a truncated file");
        let (head, rest) = self.0.split_at(n);
        self.0 = rest;
        Ok(head)
    }
    fn next(&mut self) -> Result<Option<(u64, Value<'a>)>> {
        if self.0.is_empty() { return Ok(None); }
        let key = self.varint()?;
        let value = match key & 7 {
            0 => Value::Number(self.varint()?),
            1 => Value::Bytes(self.take(8)?),
            2 => { let n = self.varint()? as usize; Value::Bytes(self.take(n)?) }
            5 => Value::Bytes(self.take(4)?),
            other => bail!("a damaged file (wire type {other})"),
        };
        Ok(Some((key >> 3, value)))
    }
}

fn floats(bytes: &[u8]) -> Vec<f32> { bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect() }

fn tensor(bytes: &[u8]) -> Result<(&str, Tensor<'_>)> {
    let mut fields = Fields(bytes);
    let (mut name, mut out) = ("", Tensor { shape: vec![], kind: 0, raw: &[], floats: vec![], ints: vec![] });
    while let Some((field, value)) = fields.next()? {
        match (field, value) {
            (1, Value::Number(n)) => out.shape.push(n as usize),
            (1, Value::Bytes(b)) => { let mut f = Fields(b); while !f.0.is_empty() { out.shape.push(f.varint()? as usize); } }
            (2, Value::Number(n)) => out.kind = n,
            (4, Value::Bytes(b)) => out.floats.extend(floats(b)),
            (5 | 7, Value::Number(n)) => out.ints.push(n as i64),
            (5 | 7, Value::Bytes(b)) => { let mut f = Fields(b); while !f.0.is_empty() { out.ints.push(f.varint()? as i64); } }
            (8, Value::Bytes(b)) => name = std::str::from_utf8(b)?,
            (9, Value::Bytes(b)) => out.raw = b,
            (14, Value::Number(1)) => bail!("{name}: weights in another file"),
            _ => {}
        }
    }
    Ok((name, out))
}

/// Tells the system that these bytes of a mapped file are not needed in memory any more: a model is copied tensor by
/// tensor, and file and copy together would double what loading takes.
pub fn done_with(_bytes: &[u8]) {
    #[cfg(unix)]
    unsafe {
        let page = libc::sysconf(libc::_SC_PAGESIZE) as usize;
        let (start, end) = ((_bytes.as_ptr() as usize).next_multiple_of(page), (_bytes.as_ptr() as usize + _bytes.len()) / page * page);
        if end > start { libc::madvise(start as *mut _, end - start, libc::MADV_DONTNEED); }
    }
}

impl Tensor<'_> {
    pub fn floats(&self) -> Result<Vec<f32>> {
        ensure!(self.kind == 1, "not a float tensor");
        let out = if self.raw.is_empty() { self.floats.clone() } else { floats(self.raw) };
        done_with(self.raw);
        ensure!(out.len() == self.shape.iter().product::<usize>(), "a tensor of the wrong size");
        Ok(out)
    }
}

impl Tensor<'_> {
    /// A number of any kind the 8-bit models scale and shift with.
    fn one(&self) -> Result<f32> {
        let number = match self.kind { 1 => self.floats()?.first().copied(), _ => self.ints.first().map(|x| *x as f32).or(self.raw.first().map(|x| *x as f32)) };
        number.context("an empty tensor")
    }
}

impl<'a> Model<'a> {
    /// The weights of a product or convolution in ONNX Runtime's dynamic 8 bits, as numbers again: `node` multiplies
    /// whole numbers, its input 1 the weights and 3 what stands for zero; their scale is named like them.
    pub fn dequantized(&self, node: &str) -> Result<Vec<f32>> {
        let inputs = &self.node(node)?.inputs;
        ensure!(inputs.len() == 4, "{node}: another operation");
        let (weights, zero) = (self.tensor(inputs[1])?, self.tensor(inputs[3])?.one()?);
        let scale = self.tensor(&inputs[1].replace("_quantized", "_scale"))?.one()?;
        ensure!(weights.kind == 2 && weights.raw.len() == weights.shape.iter().product::<usize>(), "{node}: weights of another kind");
        let out = weights.raw.iter().map(|x| (*x as f32 - zero) * scale).collect();
        done_with(weights.raw);
        Ok(out)
    }

    pub fn parse(bytes: &'a [u8]) -> Result<Model<'a>> {
        let mut out = Model { tensors: HashMap::new(), nodes: HashMap::new() };
        let mut model = Fields(bytes);
        while let Some((field, value)) = model.next()? {
            let (7, Value::Bytes(graph)) = (field, value) else { continue };
            let mut graph = Fields(graph);
            while let Some((field, value)) = graph.next()? {
                match (field, value) {
                    (1, Value::Bytes(b)) => {
                        let (mut fields, mut node) = (Fields(b), Node::default());
                        while let Some((field, value)) = fields.next()? {
                            let Value::Bytes(b) = value else { continue };
                            match field {
                                1 => node.inputs.push(std::str::from_utf8(b)?),
                                2 => node.outputs.push(std::str::from_utf8(b)?),
                                3 => node.name = std::str::from_utf8(b)?,
                                4 => node.kind = std::str::from_utf8(b)?,
                                5 => {
                                    let mut attribute = Fields(b);
                                    while let Some((field, value)) = attribute.next()? {
                                        if let (5, Value::Bytes(b)) = (field, value) { node.value = Some(tensor(b)?.1); }
                                    }
                                }
                                _ => {}
                            }
                        }
                        if node.kind == "Constant" {
                            if let Some(value) = node.value.take() { out.tensors.insert(node.outputs[0], value); }
                        } else {
                            out.nodes.insert(if node.name.is_empty() { node.outputs[0] } else { node.name }, node); // some have no name
                        }
                    }
                    (5, Value::Bytes(b)) => { let (name, value) = tensor(b)?; out.tensors.insert(name, value); }
                    _ => {}
                }
            }
        }
        ensure!(!out.tensors.is_empty(), "not an ONNX model");
        Ok(out)
    }

    pub fn tensor(&self, name: &str) -> Result<&Tensor<'a>> { self.tensors.get(name).with_context(|| format!("no weights {name}")) }
    pub fn floats(&self, name: &str) -> Result<Vec<f32>> { self.tensor(name)?.floats().with_context(|| name.to_string()) }
    pub fn node(&self, name: &str) -> Result<&Node<'a>> { self.nodes.get(name).with_context(|| format!("no operation {name}")) }
    /// The constant a node reads as input `index`.
    pub fn read_by(&self, node: &str, index: usize) -> Result<&Tensor<'a>> { self.tensor(self.node(node)?.inputs.get(index).context("no such input")?) }
}

/// Maps a model file for the time of `load`.
pub fn with_file<T>(path: &Path, load: impl FnOnce(&Model) -> Result<T>) -> Result<T> {
    let run = || {
        let file = std::fs::File::open(path)?;
        // Sound as long as nobody writes the file meanwhile: the server puts whole files in place by renaming.
        let bytes = unsafe { memmap2::Mmap::map(&file)? };
        load(&Model::parse(&bytes)?)
    };
    run().with_context(|| path.display().to_string())
}
