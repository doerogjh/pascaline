//! GGUF v3 reader: metadata, tensor directory, split files, block formats and the tokenizer.
pub mod quant;
pub mod tables;
pub mod tokenizer;
pub mod words;

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek};
use std::path::{Path, PathBuf};

pub use quant::Ty;

/// How the first part of a feed forward becomes its hidden values. Gate and up are multiplied by the same input.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Curve {
    /// silu(gate) * up
    Silu,
    /// gelu(gate) * up, the GELU with a tanh
    Gelu,
    /// relu(up)^2, without a gate
    Relu2,
}

pub type Result<T> = std::result::Result<T, String>;

#[derive(Clone, Debug)]
pub enum Value {
    U64(u64),
    I64(i64),
    F64(f64),
    Bool(bool),
    Str(String),
    Arr(Vec<Value>),
}

#[derive(Clone, Debug)]
pub struct Tensor {
    pub name: String,
    pub ty: Ty,
    /// ggml order: `dims[0]` is the length of one row.
    pub dims: Vec<usize>,
    /// Which split file holds the data, and the absolute offset inside it.
    pub file: usize,
    pub offset: u64,
    pub bytes: usize,
}

impl Tensor {
    pub fn cols(&self) -> usize {
        self.dims[0]
    }
    pub fn rows(&self) -> usize {
        self.dims[1..].iter().product()
    }
}

pub struct Gguf {
    pub path: PathBuf,
    pub files: Vec<File>,
    paths: Vec<PathBuf>,
    pub meta: HashMap<String, Value>,
    pub tensors: HashMap<String, Tensor>,
}

struct Rd<R: Read> {
    r: R,
}

impl<R: Read> Rd<R> {
    fn b<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut b = [0u8; N];
        self.r.read_exact(&mut b).map_err(|e| format!("truncated GGUF header: {e}"))?;
        Ok(b)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.b()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.b()?))
    }
    fn str(&mut self) -> Result<String> {
        let n = self.u64()? as usize;
        if n > 1 << 28 {
            return Err(format!("GGUF string of {n} bytes: the header is corrupt"));
        }
        let mut v = vec![0u8; n];
        self.r.read_exact(&mut v).map_err(|e| format!("truncated GGUF string: {e}"))?;
        Ok(String::from_utf8_lossy(&v).into_owned())
    }
    fn val(&mut self, t: u32) -> Result<Value> {
        Ok(match t {
            0 => Value::U64(self.b::<1>()?[0] as u64),
            1 => Value::I64(self.b::<1>()?[0] as i8 as i64),
            2 => Value::U64(u16::from_le_bytes(self.b()?) as u64),
            3 => Value::I64(i16::from_le_bytes(self.b()?) as i64),
            4 => Value::U64(self.u32()? as u64),
            5 => Value::I64(self.u32()? as i32 as i64),
            6 => Value::F64(f32::from_le_bytes(self.b()?) as f64),
            7 => Value::Bool(self.b::<1>()?[0] != 0),
            8 => Value::Str(self.str()?),
            9 => {
                let et = self.u32()?;
                if et == 9 {
                    return Err("GGUF array of arrays: no model has one, the header is corrupt".into());
                }
                let n = self.u64()? as usize;
                if n > 1 << 26 {
                    return Err(format!("GGUF array of {n} items: the header is corrupt"));
                }
                let mut v = Vec::with_capacity(n.min(1 << 20));
                for _ in 0..n {
                    v.push(self.val(et)?);
                }
                Value::Arr(v)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(self.u64()? as i64),
            12 => Value::F64(f64::from_le_bytes(self.b()?)),
            _ => return Err(format!("unknown GGUF value type {t}")),
        })
    }
}

/// The n-gram table of Qwen4: more than half of the model, so some publishers put it in a file of its own.
pub const NGRAMS: &str = "per_layer_token_embd.weight";

/// Whether a file of this name holds only that table.
pub fn only_ngrams(name: &str) -> bool {
    name.starts_with("ple-")
}

/// The file with the n-gram table in the directory of a model that comes without one.
fn beside(model: &Path) -> Result<PathBuf> {
    let dir = model.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let mut all: Vec<PathBuf> = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?.flatten().map(|e| e.path()).collect();
    all.retain(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| only_ngrams(n) && n.ends_with(".gguf")));
    match &all[..] {
        [one] => Ok(one.clone()),
        [] => Err("this model comes without its n-gram table: put the publisher's ple-*.gguf (in Q8_0) next to it".into()),
        _ => Err(format!("{} files ple-*.gguf lie next to this model, so it is not clear which table is its own", all.len())),
    }
}

impl Gguf {
    pub fn open(path: &Path) -> Result<Gguf> {
        let mut g = Gguf { path: path.into(), files: vec![], paths: vec![], meta: HashMap::new(), tensors: HashMap::new() };
        g.add_file(path)?;
        let n = g.u("split.count").unwrap_or(1) as usize;
        if n > 1 {
            let s = path.to_string_lossy().into_owned();
            let tag = format!("-00001-of-{n:05}.gguf");
            let Some(stem) = s.strip_suffix(&tag) else {
                return Err(format!("this model has {n} parts, open the part that ends with {tag}"));
            };
            for i in 2..=n {
                g.add_file(Path::new(&format!("{stem}-{i:05}-of-{n:05}.gguf")))?;
            }
        }
        if g.s("general.architecture") == Some("qwen4exp") && !g.tensors.contains_key(NGRAMS) {
            g.add_file(&beside(path)?)?;
        }
        Ok(g)
    }

    fn add_file(&mut self, path: &Path) -> Result<()> {
        let f = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let size = f.metadata().map_err(|e| e.to_string())?.len();
        let idx = self.files.len();
        let mut r = Rd { r: BufReader::with_capacity(1 << 20, f.try_clone().map_err(|e| e.to_string())?) };
        if &r.b::<4>()? != b"GGUF" {
            return Err(format!("{}: not a GGUF file", path.display()));
        }
        let ver = r.u32()?;
        if ver != 3 {
            return Err(format!("{}: GGUF version {ver}, only version 3 is supported", path.display()));
        }
        let nt = r.u64()?;
        let nk = r.u64()?;
        for _ in 0..nk {
            let k = r.str()?;
            let t = r.u32()?;
            let v = r.val(t)?;
            self.meta.entry(k).or_insert(v);
        }
        let mut list = vec![];
        for _ in 0..nt {
            let name = r.str()?;
            let nd = r.u32()? as usize;
            if nd == 0 || nd > 4 {
                return Err(format!("tensor {name}: {nd} dimensions"));
            }
            let mut dims = vec![];
            for _ in 0..nd {
                dims.push(r.u64()? as usize);
            }
            let ty = Ty::from_id(r.u32()?).map_err(|e| format!("tensor {name}: {e}"))?;
            let off = r.u64()?;
            let (bs, block) = ty.block();
            if dims.contains(&0) {
                return Err(format!("tensor {name} is empty: {dims:?}"));
            }
            if dims[0] % bs != 0 {
                return Err(format!("tensor {name}: row of {} is not a multiple of {bs}", dims[0]));
            }
            let bytes = dims[1..].iter().try_fold(dims[0] / bs, |a, &d| a.checked_mul(d)).and_then(|n| n.checked_mul(block)).ok_or_else(|| format!("tensor {name}: impossible size {dims:?}"))?;
            list.push(Tensor { name, ty, dims, file: idx, offset: off, bytes });
        }
        let pos = r.r.stream_position().map_err(|e| e.to_string())?;
        let align = self.u("general.alignment").unwrap_or(32);
        if !align.is_power_of_two() || align > 1 << 20 {
            return Err(format!("{}: an alignment of {align} bytes, the header is corrupt", path.display()));
        }
        let base = pos.div_ceil(align) * align;
        for mut t in list {
            t.offset = t.offset.saturating_add(base);
            if t.offset.checked_add(t.bytes as u64).is_none_or(|end| end > size) {
                return Err(format!("tensor {} ends past the end of {}: the file is incomplete", t.name, path.display()));
            }
            self.tensors.insert(t.name.clone(), t);
        }
        self.files.push(f);
        self.paths.push(path.into());
        Ok(())
    }

    pub fn get(&self, k: &str) -> Option<&Value> {
        self.meta.get(k)
    }
    pub fn u(&self, k: &str) -> Option<u64> {
        match self.meta.get(k)? {
            Value::U64(v) => Some(*v),
            Value::I64(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }
    pub fn f(&self, k: &str) -> Option<f64> {
        match self.meta.get(k)? {
            Value::F64(v) => Some(*v),
            Value::U64(v) => Some(*v as f64),
            Value::I64(v) => Some(*v as f64),
            _ => None,
        }
    }
    pub fn s(&self, k: &str) -> Option<&str> {
        match self.meta.get(k)? {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn arr(&self, k: &str) -> Option<&[Value]> {
        match self.meta.get(k)? {
            Value::Arr(v) => Some(v),
            _ => None,
        }
    }
    pub fn tensor(&self, n: &str) -> Result<&Tensor> {
        self.tensors.get(n).ok_or_else(|| format!("tensor {n} is missing from {}", self.path.display()))
    }

    /// Reads part of a tensor and drops the pages from the page cache when `drop_cache` is set, so that a
    /// 14 GB load does not push the user's programs out of RAM.
    pub fn read(&self, t: &Tensor, at: usize, buf: &mut [u8], drop_cache: bool) -> Result<()> {
        assert!(at + buf.len() <= t.bytes);
        let f = &self.files[t.file];
        let off = t.offset + at as u64;
        host::sys::read_exact_at(f, buf, off).map_err(|e| format!("reading {}: {e}", t.name))?;
        if drop_cache {
            host::sys::forget(f, off, buf.len());
        }
        Ok(())
    }

    /// The path of the file that holds a tensor, and where the tensor starts in it.
    pub fn place(&self, t: &Tensor) -> (&Path, u64) {
        (&self.paths[t.file], t.offset)
    }

    /// The same with the file opened once more.
    pub fn source(&self, t: &Tensor) -> Result<(File, u64)> {
        let (p, at) = self.place(t);
        Ok((File::open(p).map_err(|e| format!("{}: {e}", p.display()))?, at))
    }

    pub fn read_all(&self, t: &Tensor) -> Result<Vec<u8>> {
        let mut v = vec![0u8; t.bytes];
        self.read(t, 0, &mut v, false)?;
        Ok(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(s: &str) -> Vec<u8> {
        [&(s.len() as u64).to_le_bytes()[..], s.as_bytes()].concat()
    }
    fn number(key: &str, v: u32) -> Vec<u8> {
        [&text(key)[..], &4u32.to_le_bytes(), &v.to_le_bytes()].concat()
    }
    fn tensor(name: &str, dims: &[u64], offset: u64) -> Vec<u8> {
        let mut v = [&text(name)[..], &(dims.len() as u32).to_le_bytes()].concat();
        dims.iter().for_each(|d| v.extend(d.to_le_bytes()));
        // F32
        [&v[..], &0u32.to_le_bytes(), &offset.to_le_bytes()].concat()
    }
    /// What `open` says about a file with these keys and tensors and 256 bytes of values.
    fn open(name: &str, keys: &[Vec<u8>], tensors: &[Vec<u8>]) -> Result<Gguf> {
        let p = std::env::temp_dir().join(format!("pascaline-test-{}-{name}.gguf", std::process::id()));
        let head = [&b"GGUF"[..], &3u32.to_le_bytes(), &(tensors.len() as u64).to_le_bytes(), &(keys.len() as u64).to_le_bytes()].concat();
        std::fs::write(&p, [head, keys.concat(), tensors.concat(), vec![0; 256]].concat()).unwrap();
        let r = Gguf::open(&p);
        std::fs::remove_file(&p).unwrap();
        r
    }

    #[test]
    fn damaged_files_are_errors() {
        let good = tensor("a", &[4, 4], 0);
        let g = open("good", &[number("general.alignment", 32)], std::slice::from_ref(&good)).unwrap();
        assert_eq!((g.tensor("a").unwrap().bytes, g.tensor("a").unwrap().rows()), (64, 4));
        let bad = |name: &str, keys: &[Vec<u8>], tensors: &[Vec<u8>], says: &str| {
            let e = open(name, keys, tensors).err().unwrap_or_else(|| panic!("{name} was accepted"));
            assert!(e.contains(says), "{name}: {e}");
        };
        // an array of arrays of arrays ... 100,000 deep
        let one = [&9u32.to_le_bytes()[..], &1u64.to_le_bytes()].concat();
        bad("nested", &[[&text("k")[..], &9u32.to_le_bytes(), &one.repeat(100_000)].concat()], &[], "array of arrays");
        bad("alignment", &[number("general.alignment", 0)], &[good], "alignment");
        bad("empty", &[], &[tensor("a", &[4, 0], 0)], "empty");
        bad("huge", &[], &[tensor("a", &[1 << 62, 4], 0)], "impossible size");
        bad("wraps", &[], &[tensor("a", &[1 << 32, 1 << 32], 0)], "impossible size");
        bad("offset", &[], &[tensor("a", &[4, 4], u64::MAX - 40)], "incomplete");
        bad("short", &[], &[tensor("a", &[4, 4096], 0)], "incomplete");
    }
}
