//! Zero-copy `mmap` GGUF v2/v3 reader (`madvise(MADV_WILLNEED)`, O(1) indexed lookup,
//! on-demand row decoding) + minimal writer for synthetic fixtures.

use crate::error::{Error, Result};
use std::collections::HashMap;
use std::ffi::{c_int, c_void};
use std::fs::File;
use std::os::fd::AsRawFd;
use std::path::Path;
use std::ptr;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const DEFAULT_ALIGNMENT: usize = 32;
const PROT_READ: c_int = 1;
#[cfg(target_os = "macos")]
const MAP_SHARED: c_int = 1;
const MAP_PRIVATE: c_int = 2;
const MADV_WILLNEED: c_int = 3;
const MAP_FAILED: *mut c_void = !0usize as *mut c_void;

unsafe extern "C" {
    fn mmap(addr: *mut c_void, len: usize, prot: c_int, flags: c_int, fd: c_int, off: i64) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> c_int;
    fn madvise(addr: *mut c_void, len: usize, advice: c_int) -> c_int;
}

pub struct MmapRegion {
    ptr: *const u8,
    len: usize,
    shared: bool,
    _file: File,
}
unsafe impl Send for MmapRegion {}
unsafe impl Sync for MmapRegion {}

impl MmapRegion {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).map_err(|e| Error::io(format!("failed to open {}", path.display()), e))?;
        let meta = file
            .metadata()
            .map_err(|e| Error::io(format!("failed to stat {}", path.display()), e))?;
        let len = usize::try_from(meta.len()).map_err(|_| Error::Model("file too large for address space".into()))?;
        if len == 0 {
            return Err(Error::Model(format!("file {} is empty", path.display())));
        }
        #[cfg(target_os = "macos")]
        let (ptr, shared) = unsafe {
            let p = mmap(ptr::null_mut(), len, PROT_READ, MAP_SHARED, file.as_raw_fd(), 0);
            if p == MAP_FAILED {
                (
                    mmap(ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, file.as_raw_fd(), 0),
                    false,
                )
            } else {
                (p, true)
            }
        };
        #[cfg(not(target_os = "macos"))]
        let (ptr, shared) = (
            unsafe { mmap(ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, file.as_raw_fd(), 0) },
            false,
        );
        if ptr == MAP_FAILED {
            return Err(Error::io(
                format!("mmap failed for {}", path.display()),
                std::io::Error::last_os_error(),
            ));
        }
        Ok(Self {
            ptr: ptr.cast::<u8>(),
            len,
            shared,
            _file: file,
        })
    }

    pub fn advise_willneed(&self) {
        if !self.ptr.is_null() && self.len > 0 {
            unsafe { madvise(self.ptr as *mut c_void, self.len, MADV_WILLNEED) };
        }
    }
    #[inline]
    pub fn is_shared(&self) -> bool {
        self.shared
    }
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for MmapRegion {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            unsafe { munmap(self.ptr as *mut c_void, self.len) };
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Q8K = 15,
    Bf16 = 30,
    Unknown = 255,
}

#[rustfmt::skip]
const GGML_TABLE: &[(u32, GgmlType, &str, usize, usize)] = &[
    (0, GgmlType::F32, "F32", 1, 4), (1, GgmlType::F16, "F16", 1, 2), (2, GgmlType::Q4_0, "Q4_0", 32, 18),
    (3, GgmlType::Q4_1, "Q4_1", 32, 20), (6, GgmlType::Q5_0, "Q5_0", 32, 22), (7, GgmlType::Q5_1, "Q5_1", 32, 24),
    (8, GgmlType::Q8_0, "Q8_0", 32, 34), (9, GgmlType::Q8_1, "Q8_1", 32, 36), (10, GgmlType::Q2K, "Q2_K", 256, 84),
    (11, GgmlType::Q3K, "Q3_K", 256, 110), (12, GgmlType::Q4K, "Q4_K", 256, 144), (13, GgmlType::Q5K, "Q5_K", 256, 176),
    (14, GgmlType::Q6K, "Q6_K", 256, 210), (15, GgmlType::Q8K, "Q8_K", 256, 292), (30, GgmlType::Bf16, "BF16", 1, 2),
];

impl GgmlType {
    pub fn from_u32(v: u32) -> Self {
        GGML_TABLE.iter().find(|r| r.0 == v).map_or(Self::Unknown, |r| r.1)
    }
    fn meta(self) -> (&'static str, usize, usize) {
        GGML_TABLE
            .iter()
            .find(|r| r.1 == self)
            .map_or(("UNKNOWN", 0, 0), |r| (r.2, r.3, r.4))
    }
    pub fn name(self) -> &'static str {
        self.meta().0
    }
    pub fn block_size(self) -> usize {
        self.meta().1
    }

    pub fn checked_byte_len(self, n_elements: usize) -> Result<usize> {
        let (name, bs, ts) = self.meta();
        if bs == 0 || ts == 0 {
            return Err(Error::Model(format!("unsupported ggml type {name}")));
        }
        if !n_elements.is_multiple_of(bs) {
            return Err(Error::Model(format!(
                "element count {n_elements} not divisible by {name} block size {bs}"
            )));
        }
        (n_elements / bs)
            .checked_mul(ts)
            .ok_or_else(|| Error::Model(format!("byte length overflow for {name} ({n_elements})")))
    }
}

#[derive(Debug, Clone)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    U64(u64),
    I64(i64),
    F64(f64),
    Array(Vec<GgufValue>),
}

impl GgufValue {
    pub fn as_str(&self) -> Option<&str> {
        if let Self::Str(s) = self { Some(s) } else { None }
    }
    pub fn as_i64(&self) -> Option<i64> {
        match *self {
            Self::U8(v) => Some(i64::from(v)),
            Self::I8(v) => Some(i64::from(v)),
            Self::U16(v) => Some(i64::from(v)),
            Self::I16(v) => Some(i64::from(v)),
            Self::U32(v) => Some(i64::from(v)),
            Self::I32(v) => Some(i64::from(v)),
            Self::U64(v) => i64::try_from(v).ok(),
            Self::I64(v) => Some(v),
            _ => None,
        }
    }
    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            _ => self.as_i64().map(|v| v as f32),
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(b) => Some(b),
            _ => self.as_i64().map(|v| v != 0),
        }
    }
    pub fn summary(&self) -> String {
        if let Some(v) = self.as_i64() {
            return v.to_string();
        }
        match self {
            Self::U64(v) => v.to_string(),
            Self::F32(v) => format!("{v}"),
            Self::F64(v) => format!("{v}"),
            Self::Bool(v) => v.to_string(),
            Self::Str(s) => format!("\"{s}\""),
            Self::Array(a) if a.len() <= 8 => {
                format!("[{}]", a.iter().map(Self::summary).collect::<Vec<_>>().join(", "))
            }
            Self::Array(a) => format!("[array len={}]", a.len()),
            _ => String::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<usize>,
    pub dtype: GgmlType,
    pub offset: usize,
    pub n_elements: usize,
    pub n_bytes: usize,
}

enum Backing {
    Mmap(MmapRegion),
    Owned(Vec<u8>),
}
impl Backing {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Mmap(m) => m.as_bytes(),
            Self::Owned(v) => v,
        }
    }
}

pub struct GgufFile {
    pub version: u32,
    pub alignment: usize,
    pub data_offset: usize,
    pub metadata: HashMap<String, GgufValue>,
    pub metadata_order: Vec<String>,
    pub tensors: Vec<TensorInfo>,
    tensor_index: HashMap<String, usize>,
    backing: Backing,
}

impl GgufFile {
    pub fn open(path: &Path) -> Result<Self> {
        Self::parse_backing(Backing::Mmap(MmapRegion::open(path)?))
    }
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        Self::parse_backing(Backing::Owned(bytes))
    }
    pub fn advise_willneed(&self) {
        if let Backing::Mmap(m) = &self.backing {
            m.advise_willneed();
        }
    }

    fn parse_backing(backing: Backing) -> Result<Self> {
        let data = backing.as_bytes();
        let mut r = Reader { data, pos: 0 };
        if r.take(4)? != GGUF_MAGIC {
            return Err(Error::Model("invalid GGUF magic".into()));
        }
        let version = r.u32()?;
        if version != 2 && version != 3 {
            return Err(Error::Model(format!("unsupported GGUF version {version}")));
        }
        let tensor_count = usize::try_from(r.u64()?).map_err(|_| Error::Model("tensor_count overflow".into()))?;
        let kv_count = usize::try_from(r.u64()?).map_err(|_| Error::Model("kv_count overflow".into()))?;

        let (mut metadata, mut metadata_order) = (
            HashMap::with_capacity(kv_count.min(4096)),
            Vec::with_capacity(kv_count.min(4096)),
        );
        for _ in 0..kv_count {
            let (key, vtype) = (r.string()?, r.u32()?);
            let val = read_value(&mut r, vtype)?;
            metadata_order.push(key.clone());
            metadata.insert(key, val);
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(GgufValue::as_i64)
            .and_then(|v| usize::try_from(v).ok())
            .filter(|&v| v > 0 && v.is_power_of_two())
            .unwrap_or(DEFAULT_ALIGNMENT);

        let (mut tensors, mut tensor_index) = (
            Vec::with_capacity(tensor_count.min(8192)),
            HashMap::with_capacity(tensor_count.min(8192)),
        );
        for idx in 0..tensor_count {
            let (name, n_dims) = (r.string()?, r.u32()? as usize);
            if n_dims == 0 || n_dims > 8 {
                return Err(Error::Model(format!("tensor {name} invalid n_dims={n_dims}")));
            }
            let (mut dims, mut n_elements) = (Vec::with_capacity(n_dims), 1usize);
            for _ in 0..n_dims {
                let d = usize::try_from(r.u64()?).map_err(|_| Error::Model(format!("tensor {name} dim overflow")))?;
                if d == 0 {
                    return Err(Error::Model(format!("tensor {name} has zero dim")));
                }
                dims.push(d);
                n_elements = n_elements
                    .checked_mul(d)
                    .ok_or_else(|| Error::Model(format!("tensor {name} elem overflow")))?;
            }
            let raw_dt = r.u32()?;
            let dtype = GgmlType::from_u32(raw_dt);
            if dtype == GgmlType::Unknown {
                return Err(Error::Model(format!("tensor {name} unknown ggml dtype {raw_dt}")));
            }
            let offset =
                usize::try_from(r.u64()?).map_err(|_| Error::Model(format!("tensor {name} offset overflow")))?;
            let n_bytes = dtype
                .checked_byte_len(n_elements)
                .map_err(|e| Error::Model(format!("tensor {name}: {e}")))?;
            if !dims[0].is_multiple_of(dtype.block_size()) {
                return Err(Error::Model(format!(
                    "tensor {name} dims[0]={} not divisible by block size",
                    dims[0]
                )));
            }
            tensor_index.insert(name.clone(), idx);
            tensors.push(TensorInfo {
                name,
                dims,
                dtype,
                offset,
                n_elements,
                n_bytes,
            });
        }

        let data_offset = align_up(r.pos, alignment).ok_or_else(|| Error::Model("GGUF data_offset overflow".into()))?;
        if data_offset > data.len() {
            return Err(Error::Model("GGUF data_offset exceeds file length".into()));
        }
        for t in &tensors {
            let end = data_offset
                .checked_add(t.offset)
                .and_then(|s| s.checked_add(t.n_bytes))
                .ok_or_else(|| Error::Model(format!("tensor {} range overflow", t.name)))?;
            if end > data.len() {
                return Err(Error::Model(format!(
                    "tensor {} end {end} exceeds file size {}",
                    t.name,
                    data.len()
                )));
            }
        }
        Ok(Self {
            version,
            alignment,
            data_offset,
            metadata,
            metadata_order,
            tensors,
            tensor_index,
            backing,
        })
    }

    pub fn file_size(&self) -> usize {
        self.backing.as_bytes().len()
    }
    pub fn raw_bytes(&self) -> &[u8] {
        self.backing.as_bytes()
    }
    #[cfg(target_os = "macos")]
    pub fn is_shared_mmap(&self) -> bool {
        matches!(&self.backing, Backing::Mmap(m) if m.is_shared())
    }
    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).and_then(GgufValue::as_str)
    }
    pub fn get_i64(&self, key: &str) -> Option<i64> {
        self.metadata.get(key).and_then(GgufValue::as_i64)
    }
    pub fn get_usize(&self, key: &str) -> Option<usize> {
        self.get_i64(key).and_then(|v| usize::try_from(v).ok())
    }
    pub fn get_f32(&self, key: &str) -> Option<f32> {
        self.metadata.get(key).and_then(GgufValue::as_f32)
    }
    pub fn get_bool(&self, key: &str) -> Option<bool> {
        self.metadata.get(key).and_then(GgufValue::as_bool)
    }
    pub fn get_str_array(&self, key: &str) -> Option<Vec<String>> {
        let GgufValue::Array(arr) = self.metadata.get(key)? else {
            return None;
        };
        arr.iter().map(|i| i.as_str().map(str::to_string)).collect()
    }
    pub fn get_i32_array(&self, key: &str) -> Option<Vec<i32>> {
        let GgufValue::Array(arr) = self.metadata.get(key)? else {
            return None;
        };
        arr.iter().map(|i| i.as_i64().map(|v| v as i32)).collect()
    }
    #[inline]
    pub fn tensor_by_index(&self, idx: usize) -> TensorView<'_> {
        let info = &self.tensors[idx];
        let start = self.data_offset + info.offset;
        TensorView {
            index: idx,
            info,
            data: &self.backing.as_bytes()[start..start + info.n_bytes],
            file_offset: start,
        }
    }
    pub fn tensor_by_name<'a>(&'a self, name: &str) -> Result<TensorView<'a>> {
        self.tensor_opt(name)
            .ok_or_else(|| Error::Model(format!("missing required GGUF tensor: {name}")))
    }
    pub fn tensor_opt<'a>(&'a self, name: &str) -> Option<TensorView<'a>> {
        Some(self.tensor_by_index(*self.tensor_index.get(name)?))
    }
    pub fn tensor_first_of<'a>(&'a self, names: &[&str]) -> Result<TensorView<'a>> {
        self.tensor_first_of_opt(names)
            .ok_or_else(|| Error::Model(format!("missing GGUF tensor (tried: {})", names.join(", "))))
    }
    pub fn tensor_first_of_opt<'a>(&'a self, names: &[&str]) -> Option<TensorView<'a>> {
        names.iter().find_map(|&n| self.tensor_opt(n))
    }
}

#[derive(Clone, Copy)]
pub struct TensorView<'a> {
    pub index: usize,
    pub info: &'a TensorInfo,
    pub data: &'a [u8],
    pub file_offset: usize,
}

impl TensorView<'_> {
    pub fn check_len(self, expected_n: usize) -> Result<Self> {
        if self.info.n_elements != expected_n {
            return Err(Error::Model(format!(
                "tensor {} expected {expected_n} elems, got {}",
                self.info.name, self.info.n_elements
            )));
        }
        Ok(self)
    }
    pub fn check_linear(self, k: usize, n: usize) -> Result<Self> {
        let ok = matches!(self.info.dims.as_slice(), [d0, d1] if *d0 == k && *d1 == n)
            || matches!(self.info.dims.as_slice(), [1, d1, d2] if *d1 == k && *d2 == n);
        if !ok {
            return Err(Error::Model(format!(
                "linear {} expected [{k}, {n}], got {:?}",
                self.info.name, self.info.dims
            )));
        }
        Ok(self)
    }
    pub fn read_f32_row(self, row: usize, cols: usize, dst: &mut [f32]) -> Result<()> {
        let rb = self.info.dtype.checked_byte_len(cols)?;
        let start = row
            .checked_mul(rb)
            .ok_or_else(|| Error::Model("row offset overflow".into()))?;
        let Some(slice) = self.data.get(start..start + rb) else {
            dst[..cols].fill(0.0);
            return Ok(());
        };
        decode_slice_to_f32(self.info.dtype, slice, &mut dst[..cols], &self.info.name)
    }
    pub fn to_f32_vec(self) -> Result<Vec<f32>> {
        let mut out = vec![0.0f32; self.info.n_elements];
        decode_slice_to_f32(self.info.dtype, self.data, &mut out, &self.info.name)?;
        Ok(out)
    }
}

fn decode_slice_to_f32(dtype: GgmlType, data: &[u8], out: &mut [f32], name: &str) -> Result<()> {
    match dtype {
        GgmlType::F32 => {
            for (d, &c) in out.iter_mut().zip(data.as_chunks::<4>().0) {
                *d = f32::from_le_bytes(c);
            }
        }
        GgmlType::F16 => {
            for (d, &c) in out.iter_mut().zip(data.as_chunks::<2>().0) {
                *d = crate::accel::f16_to_f32(u16::from_le_bytes(c));
            }
        }
        GgmlType::Bf16 => {
            for (d, &c) in out.iter_mut().zip(data.as_chunks::<2>().0) {
                *d = crate::accel::bf16_to_f32(u16::from_le_bytes(c));
            }
        }
        GgmlType::Q8_0 => {
            for (bi, blk) in data.as_chunks::<34>().0.iter().enumerate() {
                let s = crate::accel::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                for j in 0..32 {
                    out[bi * 32 + j] = s * f32::from(blk[2 + j] as i8);
                }
            }
        }
        other => {
            return Err(Error::Model(format!(
                "tensor {name} unsupported dtype {}",
                other.name()
            )));
        }
    }
    Ok(())
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| Error::Model("GGUF offset overflow".into()))?;
        if end > self.data.len() {
            return Err(Error::Model("unexpected EOF while parsing GGUF".into()));
        }
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn string(&mut self) -> Result<String> {
        let len = usize::try_from(self.u64()?).map_err(|_| Error::Model("GGUF string len overflow".into()))?;
        String::from_utf8(self.take(len)?.to_vec()).map_err(|_| Error::Model("invalid UTF-8 in GGUF string".into()))
    }
}

fn read_value(r: &mut Reader<'_>, vtype: u32) -> Result<GgufValue> {
    match vtype {
        0 => Ok(GgufValue::U8(r.u8()?)),
        1 => Ok(GgufValue::I8(r.u8()? as i8)),
        2 => Ok(GgufValue::U16(u16::from_le_bytes(r.take(2)?.try_into().unwrap()))),
        3 => Ok(GgufValue::I16(i16::from_le_bytes(r.take(2)?.try_into().unwrap()))),
        4 => Ok(GgufValue::U32(r.u32()?)),
        5 => Ok(GgufValue::I32(r.u32()? as i32)),
        6 => Ok(GgufValue::F32(f32::from_le_bytes(r.take(4)?.try_into().unwrap()))),
        7 => Ok(GgufValue::Bool(r.u8()? != 0)),
        8 => Ok(GgufValue::Str(r.string()?)),
        9 => {
            let (et, len) = (
                r.u32()?,
                usize::try_from(r.u64()?).map_err(|_| Error::Model("GGUF array len overflow".into()))?,
            );
            let mut arr = Vec::with_capacity(len.min(131_072));
            for _ in 0..len {
                arr.push(read_value(r, et)?);
            }
            Ok(GgufValue::Array(arr))
        }
        10 => Ok(GgufValue::U64(r.u64()?)),
        11 => Ok(GgufValue::I64(r.u64()? as i64)),
        12 => Ok(GgufValue::F64(f64::from_le_bytes(r.take(8)?.try_into().unwrap()))),
        other => Err(Error::Model(format!("unknown GGUF value type {other}"))),
    }
}

#[inline]
fn align_up(offset: usize, alignment: usize) -> Option<usize> {
    offset.checked_add(alignment - 1).map(|v| v & !(alignment - 1))
}

pub struct GgufBuilder {
    kvs: Vec<(String, GgufValue)>,
    tensors: Vec<(String, Vec<usize>, GgmlType, Vec<u8>)>,
}
impl Default for GgufBuilder {
    fn default() -> Self {
        Self::new()
    }
}
impl GgufBuilder {
    pub fn new() -> Self {
        Self {
            kvs: Vec::new(),
            tensors: Vec::new(),
        }
    }
    pub fn add_kv(&mut self, key: impl Into<String>, val: GgufValue) {
        self.kvs.push((key.into(), val));
    }
    pub fn add_f32_tensor(&mut self, name: impl Into<String>, dims: Vec<usize>, vals: &[f32]) {
        self.tensors.push((
            name.into(),
            dims,
            GgmlType::F32,
            vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ));
    }
    pub fn add_f16_tensor(&mut self, name: impl Into<String>, dims: Vec<usize>, vals: &[f32]) {
        let raw = vals
            .iter()
            .flat_map(|&v| crate::accel::f32_to_f16(v).to_le_bytes())
            .collect();
        self.tensors.push((name.into(), dims, GgmlType::F16, raw));
    }
    pub fn add_raw_tensor(&mut self, name: impl Into<String>, dims: Vec<usize>, dtype: GgmlType, raw: Vec<u8>) {
        self.tensors.push((name.into(), dims, dtype, raw));
    }
    pub fn build(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(GGUF_MAGIC);
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(self.kvs.len() as u64).to_le_bytes());
        for (k, v) in &self.kvs {
            write_str(&mut out, k);
            let (ty, payload) = encode_value(v);
            out.extend_from_slice(&ty.to_le_bytes());
            out.extend_from_slice(&payload);
        }
        let (mut offsets, mut cur) = (Vec::with_capacity(self.tensors.len()), 0usize);
        for (_, _, _, raw) in &self.tensors {
            cur = align_up(cur, DEFAULT_ALIGNMENT).unwrap_or(cur);
            offsets.push(cur);
            cur += raw.len();
        }
        for ((name, dims, dtype, _), &off) in self.tensors.iter().zip(&offsets) {
            write_str(&mut out, name);
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                out.extend_from_slice(&(d as u64).to_le_bytes());
            }
            out.extend_from_slice(&(*dtype as u32).to_le_bytes());
            out.extend_from_slice(&(off as u64).to_le_bytes());
        }
        let data_start = align_up(out.len(), DEFAULT_ALIGNMENT).unwrap_or(out.len());
        out.resize(data_start, 0);
        for ((_, _, _, raw), &off) in self.tensors.iter().zip(&offsets) {
            let target = data_start + off;
            if out.len() < target {
                out.resize(target, 0);
            }
            out.extend_from_slice(raw);
        }
        out
    }
}

fn write_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}
fn encode_value(v: &GgufValue) -> (u32, Vec<u8>) {
    let mut b = Vec::new();
    let ty = match v {
        GgufValue::U8(x) => {
            b.push(*x);
            0
        }
        GgufValue::I8(x) => {
            b.push(*x as u8);
            1
        }
        GgufValue::U16(x) => {
            b.extend_from_slice(&x.to_le_bytes());
            2
        }
        GgufValue::I16(x) => {
            b.extend_from_slice(&x.to_le_bytes());
            3
        }
        GgufValue::U32(x) => {
            b.extend_from_slice(&x.to_le_bytes());
            4
        }
        GgufValue::I32(x) => {
            b.extend_from_slice(&x.to_le_bytes());
            5
        }
        GgufValue::F32(x) => {
            b.extend_from_slice(&x.to_le_bytes());
            6
        }
        GgufValue::Bool(x) => {
            b.push(u8::from(*x));
            7
        }
        GgufValue::Str(s) => {
            write_str(&mut b, s);
            8
        }
        GgufValue::Array(arr) => {
            let et = arr.first().map_or(8, |x| encode_value(x).0);
            b.extend_from_slice(&et.to_le_bytes());
            b.extend_from_slice(&(arr.len() as u64).to_le_bytes());
            for item in arr {
                b.extend_from_slice(&encode_value(item).1);
            }
            9
        }
        GgufValue::U64(x) => {
            b.extend_from_slice(&x.to_le_bytes());
            10
        }
        GgufValue::I64(x) => {
            b.extend_from_slice(&x.to_le_bytes());
            11
        }
        GgufValue::F64(x) => {
            b.extend_from_slice(&x.to_le_bytes());
            12
        }
    };
    (ty, b)
}
