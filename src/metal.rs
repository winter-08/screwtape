//! Native macOS Metal compute backend via direct Objective-C runtime FFI (`objc_msgSend`).
//! Zero crates, zero C++: `MTLBinaryArchive` cache, `MTLResourceStorageModePrivate` workspace,
//! `64x64`/`32x64` Q8_0/F16 `simdgroup_half8x8` GEMM with fused SiLU, fused residual+LayerNorm,
//! 3-way QKV, `simdgroup` 1x1 conv2d, GPU rel-pos, and BQ=2 `exp2` MHSA.

use crate::error::{Error, Result};
use crate::gguf::GgmlType;
use std::ffi::{CStr, CString, c_char, c_void};
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::{Mutex, OnceLock};

type Id = *mut c_void;
type Sel = *mut c_void;
type Cls = *mut c_void;

const MTL_SHARED: usize = 0;
const MTL_PRIVATE: usize = 2 << 4;
const MTL_UNTRACKED: usize = 1 << 8;
const MSL_SOURCE: &str = include_str!("kernels.metal");

#[repr(C)]
#[derive(Clone, Copy)]
struct MtlSize {
    width: usize,
    height: usize,
    depth: usize,
}
#[inline]
const fn mtl(width: usize, height: usize, depth: usize) -> MtlSize {
    MtlSize { width, height, depth }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MatMulParams {
    m: u32,
    n: u32,
    k: u32,
    flags: u32,
    out_scale: f32,
    _pad: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct LayerNormParams {
    rows: u32,
    d: u32,
    eps: f32,
    res_scale: f32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct ElemParams {
    len: u32,
    scale: f32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct GluParams {
    t_len: u32,
    d: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct DwConvParams {
    t_len: u32,
    d: u32,
    k_sz: u32,
    pad_left: i32,
    has_bias: u32,
    fuse_bn_silu: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct MhsaParams {
    t_len: u32,
    d: u32,
    n_heads: u32,
    d_head: u32,
    scale_log2: f32,
    att_style: u32,
    att_left: i32,
    att_right: i32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct Conv2dParams {
    c_in: u32,
    c_out: u32,
    h_in: u32,
    w_in: u32,
    h_out: u32,
    w_out: u32,
    valid_h: u32,
    _pad: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct RelPosParams {
    t_len: u32,
    d: u32,
}

#[link(name = "Metal", kind = "framework")]
unsafe extern "C" {
    fn MTLCreateSystemDefaultDevice() -> Id;
}
#[link(name = "Foundation", kind = "framework")]
unsafe extern "C" {}
#[link(name = "objc")]
unsafe extern "C" {
    fn objc_getClass(name: *const c_char) -> Cls;
    fn sel_registerName(name: *const c_char) -> Sel;
    fn objc_msgSend();
    fn objc_autoreleasePoolPush() -> *mut c_void;
    fn objc_autoreleasePoolPop(pool: *mut c_void);
}
unsafe extern "C" {
    fn sysconf(name: i32) -> isize;
}

macro_rules! objc_msg {
    ($obj:expr, $sel:expr => $ret:ty $(; $($arg:expr => $ty:ty),+ )?) => {{
        let f: unsafe extern "C" fn(Id, Sel $(, $($ty),+)?) -> $ret = std::mem::transmute(objc_msgSend as *const ());
        f($obj, $sel $(, $($arg),+)?)
    }};
}

#[inline]
unsafe fn sel(name: &CStr) -> Sel {
    unsafe { sel_registerName(name.as_ptr()) }
}
#[inline]
unsafe fn cls(name: &CStr) -> Cls {
    unsafe { objc_getClass(name.as_ptr()) }
}
unsafe fn alloc_init(c: Cls) -> Option<OwnedId> {
    if c.is_null() {
        return None;
    }
    OwnedId::new(unsafe { objc_msg!(objc_msg!(c, sel(c"alloc") => Id), sel(c"init") => Id) })
}

fn page_size() -> usize {
    let v = unsafe { sysconf(29) };
    if v > 0 { v as usize } else { 16_384 }
}

struct OwnedId(Id);
impl OwnedId {
    fn new(raw: Id) -> Option<Self> {
        (!raw.is_null()).then_some(Self(raw))
    }
    #[inline]
    fn raw(&self) -> Id {
        self.0
    }
}
impl Drop for OwnedId {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { objc_msg!(self.0, sel(c"release") => ()) };
        }
    }
}

struct AutoReleasePool(*mut c_void);
impl AutoReleasePool {
    fn new() -> Self {
        Self(unsafe { objc_autoreleasePoolPush() })
    }
}
impl Drop for AutoReleasePool {
    fn drop(&mut self) {
        unsafe { objc_autoreleasePoolPop(self.0) };
    }
}

struct MetalSelectors {
    set_pipe: Sel,
    set_buf: Sel,
    set_bytes: Sel,
    dispatch: Sel,
    end_enc: Sel,
    commit: Sel,
    wait: Sel,
    gpu_start: Sel,
    gpu_end: Sel,
    cmd_buf: Sel,
    compute_enc: Sel,
    contents: Sel,
    new_buf_len: Sel,
    new_buf_bytes: Sel,
    new_buf_nocopy: Sel,
}
impl MetalSelectors {
    unsafe fn init() -> Self {
        unsafe {
            Self {
                set_pipe: sel(c"setComputePipelineState:"),
                set_buf: sel(c"setBuffer:offset:atIndex:"),
                set_bytes: sel(c"setBytes:length:atIndex:"),
                dispatch: sel(c"dispatchThreadgroups:threadsPerThreadgroup:"),
                end_enc: sel(c"endEncoding"),
                commit: sel(c"commit"),
                wait: sel(c"waitUntilCompleted"),
                gpu_start: sel(c"GPUStartTime"),
                gpu_end: sel(c"GPUEndTime"),
                cmd_buf: sel(c"commandBuffer"),
                compute_enc: sel(c"computeCommandEncoder"),
                contents: sel(c"contents"),
                new_buf_len: sel(c"newBufferWithLength:options:"),
                new_buf_bytes: sel(c"newBufferWithBytes:length:options:"),
                new_buf_nocopy: sel(c"newBufferWithBytesNoCopy:length:options:deallocator:"),
            }
        }
    }
}

unsafe fn nsstring(s: &str) -> Result<Id> {
    let c = CString::new(s).map_err(|_| Error::Platform("NUL byte in NSString".into()))?;
    let obj = unsafe { objc_msg!(cls(c"NSString"), sel(c"stringWithUTF8String:") => Id; c.as_ptr() => *const c_char) };
    if obj.is_null() {
        Err(Error::Platform("NSString creation failed".into()))
    } else {
        Ok(obj)
    }
}
unsafe fn nsurl_file(path: &Path) -> Option<Id> {
    let s = unsafe { nsstring(path.to_str()?).ok()? };
    let url = unsafe { objc_msg!(cls(c"NSURL"), sel(c"fileURLWithPath:") => Id; s => Id) };
    (!url.is_null()).then_some(url)
}
unsafe fn nserror_desc(err: Id) -> String {
    if err.is_null() {
        return "unknown Metal error".into();
    }
    unsafe {
        let desc = objc_msg!(err, sel(c"localizedDescription") => Id);
        let cs = if desc.is_null() {
            ptr::null()
        } else {
            objc_msg!(desc, sel(c"UTF8String") => *const c_char)
        };
        if cs.is_null() {
            "Metal error".into()
        } else {
            CStr::from_ptr(cs).to_string_lossy().into_owned()
        }
    }
}

fn fnv1a_64(parts: &[&[u8]]) -> u64 {
    parts
        .iter()
        .flat_map(|p| p.iter())
        .fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
            (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
        })
}
fn binarch_cache_path(hash: u64) -> Option<PathBuf> {
    if std::env::var_os("NIX_BUILD_TOP").is_some() {
        return None;
    }
    if let Ok(home) = std::env::var("HOME")
        && !home.is_empty()
    {
        return Some(PathBuf::from(home).join(format!("Library/Caches/screwtape/metal-{hash:016x}.binarch")));
    }
    Some(std::env::temp_dir().join(format!("screwtape-metal-{hash:016x}.binarch")))
}

pub type BufSlice<'a> = (&'a MetalBuffer, usize);

pub struct MetalBuffer {
    raw: OwnedId,
    len: usize,
    shared: bool,
    readonly: bool,
}
unsafe impl Send for MetalBuffer {}
unsafe impl Sync for MetalBuffer {}

impl MetalBuffer {
    pub fn len(&self) -> usize {
        self.len
    }

    fn contents_ptr<T>(&self) -> Result<*mut T> {
        if !self.shared {
            return Err(Error::Platform("cannot map GPU-private MetalBuffer".into()));
        }
        let ptr = unsafe { objc_msg!(self.raw.raw(), sel(c"contents") => *mut c_void) };
        if ptr.is_null() || !(ptr as usize).is_multiple_of(align_of::<T>()) {
            return Err(Error::Platform("MetalBuffer contents() null or unaligned".into()));
        }
        Ok(ptr.cast())
    }
    fn slice<T>(&self) -> Result<&[T]> {
        Ok(unsafe { std::slice::from_raw_parts(self.contents_ptr::<T>()?, self.len / size_of::<T>()) })
    }
    fn slice_mut<T>(&mut self) -> Result<&mut [T]> {
        if self.readonly {
            return Err(Error::Platform("cannot mutably map read-only MetalBuffer".into()));
        }
        Ok(unsafe { std::slice::from_raw_parts_mut(self.contents_ptr::<T>()?, self.len / size_of::<T>()) })
    }

    pub fn as_u8_slice(&self) -> Result<&[u8]> {
        self.slice::<u8>()
    }
    pub fn as_f32_slice(&self) -> Result<&[f32]> {
        self.slice::<f32>()
    }

    pub fn write_f32(&mut self, src: &[f32]) -> Result<()> {
        let dst = self.slice_mut::<f32>()?;
        if src.len() > dst.len() {
            return Err(Error::Platform(format!(
                "write_f32 overflow: {} > {}",
                src.len(),
                dst.len()
            )));
        }
        dst[..src.len()].copy_from_slice(src);
        Ok(())
    }
    pub fn write_f32_as_f16(&mut self, src: &[f32]) -> Result<()> {
        let dst = self.slice_mut::<u16>()?;
        if src.len() > dst.len() {
            return Err(Error::Platform(format!(
                "write_f16 overflow: {} > {}",
                src.len(),
                dst.len()
            )));
        }
        for (d, &v) in dst[..src.len()].iter_mut().zip(src) {
            *d = crate::accel::f32_to_f16(v);
        }
        Ok(())
    }
    pub fn read_f16_to_f32_vec(&self, count: usize) -> Result<Vec<f32>> {
        let src = self.slice::<u16>()?;
        if count > src.len() {
            return Err(Error::Platform(format!("read_f16 overflow: {count} > {}", src.len())));
        }
        Ok(src[..count].iter().map(|&b| crate::accel::f16_to_f32(b)).collect())
    }
}

/// Reusable FP16 GPU activation workspace (`MTLResourceStorageModePrivate` for GPU-only buffers).
pub struct EncoderGpuWorkspace {
    caps: [usize; 5], // [t_mel, t_enc, d, ff_dim, tmp_dim]
    pub mel: MetalBuffer,
    pub conv: [MetalBuffer; 2],
    pub x: [MetalBuffer; 2],
    pub norm: MetalBuffer,
    pub pos: MetalBuffer,
    pub ff: MetalBuffer,
    pub qkv: [MetalBuffer; 3],
    pub p: MetalBuffer,
    pub ctx: MetalBuffer,
    pub tmp: MetalBuffer,
}
impl EncoderGpuWorkspace {
    pub fn ensure<'a>(
        dev: &MetalDevice,
        slot: &'a mut Option<Self>,
        dims: [usize; 7], // [t_mel, n_mels, c_sub, t_enc, d, ff_dim, tmp_dim]
    ) -> Result<&'a mut Self> {
        let [t_mel, n_mels, c_sub, t_enc, d, ff_dim, tmp_dim] = dims;
        let tmp_dim = tmp_dim.max(d);
        if slot.as_ref().is_none_or(|ws| {
            ws.caps[0] < t_mel || ws.caps[1] < t_enc || ws.caps[2] != d || ws.caps[3] < ff_dim || ws.caps[4] < tmp_dim
        }) {
            let (cm, ct) = if slot.is_some() {
                (t_mel.next_power_of_two().max(256), t_enc.next_power_of_two().max(64))
            } else {
                (t_mel.max(1), t_enc.max(1))
            };
            let (cb, td, pb, fb, tb) = (
                c_sub * (cm / 2 + 1) * (n_mels / 2 + 1) * 4,
                ct * d * 2,
                (2 * ct) * d * 2,
                ct * ff_dim * 2,
                ct * tmp_dim * 2,
            );
            *slot = Some(Self {
                caps: [cm, ct, d, ff_dim, tmp_dim],
                mel: dev.alloc_shared(cm * n_mels * 4)?,
                conv: [dev.alloc_private(cb)?, dev.alloc_private(cb)?],
                x: [dev.alloc_shared(td)?, dev.alloc_shared(td)?],
                norm: dev.alloc_private(td)?,
                pos: dev.alloc_private(pb)?,
                ff: dev.alloc_private(fb)?,
                qkv: [dev.alloc_private(td)?, dev.alloc_private(td)?, dev.alloc_private(td)?],
                p: dev.alloc_private(pb)?,
                ctx: dev.alloc_private(td)?,
                tmp: dev.alloc_shared(tb)?,
            });
        }
        Ok(slot.as_mut().unwrap())
    }
}

pub struct MetalCommandBatch<'a> {
    dev: &'a MetalDevice,
    _pool: AutoReleasePool,
    cmd_buf: Id,
    enc: Id,
    finished: bool,
}
impl Drop for MetalCommandBatch<'_> {
    fn drop(&mut self) {
        if !self.finished && !self.enc.is_null() {
            unsafe { objc_msg!(self.enc, self.dev.sels.end_enc => ()) };
            self.finished = true;
        }
    }
}

#[inline]
fn raw0(b: &MetalBuffer) -> (Id, usize) {
    (b.raw.raw(), 0)
}
#[inline]
fn raw_s(s: BufSlice<'_>) -> (Id, usize) {
    (s.0.raw.raw(), s.1)
}

impl MetalCommandBatch<'_> {
    unsafe fn dispatch_p<T>(&self, pipe: P, bufs: &[(Id, usize)], params: &T, grid: MtlSize, tg: MtlSize) {
        unsafe { self.dispatch_k(self.dev.pipe(pipe), bufs, params, grid, tg) };
    }
    unsafe fn dispatch_k<T>(&self, pipe: Id, bufs: &[(Id, usize)], params: &T, grid: MtlSize, tg: MtlSize) {
        let s = &self.dev.sels;
        unsafe {
            objc_msg!(self.enc, s.set_pipe => (); pipe => Id);
            for (i, &(b, off)) in bufs.iter().enumerate() {
                objc_msg!(self.enc, s.set_buf => (); b => Id, off => usize, i => usize);
            }
            objc_msg!(self.enc, s.set_bytes => (); ptr::from_ref(params).cast::<c_void>() => *const c_void, size_of::<T>() => usize, bufs.len() => usize);
            objc_msg!(self.enc, s.dispatch => (); grid => MtlSize, tg => MtlSize);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_matmul(
        &self,
        h16: bool,
        dtype: GgmlType,
        x: &MetalBuffer,
        w: BufSlice<'_>,
        bias: Option<BufSlice<'_>>,
        y: &MetalBuffer,
        mnk: [usize; 3],
        out_scale: f32,
        fuse_silu: bool,
    ) -> Result<()> {
        let ([m, n, k], elem) = (mnk, if h16 { 2 } else { 4 });
        if m == 0 || n == 0 || k == 0 {
            return Err(Error::Platform(format!(
                "Metal matmul requires positive dims, got [{m}, {n}, {k}]"
            )));
        }
        check_ranges(
            &[
                (x, 0, checked_mul3(m, k, elem)?),
                (y, 0, checked_mul3(m, n, elem)?),
                (w.0, w.1, required_weight_bytes(dtype, n, k)?),
            ],
            "matmul",
        )?;
        if let Some((bb, bo)) = bias {
            check_range(
                bb,
                bo,
                n.checked_mul(4)
                    .ok_or_else(|| Error::Platform("bias overflow".into()))?,
                "bias",
            )?;
        }
        let (pipe, grid, tg) = self.dev.matmul_pipeline_grid(h16, dtype, m, n)?;
        let params = MatMulParams {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            flags: u32::from(bias.is_some()) | (u32::from(fuse_silu) << 1),
            out_scale,
            _pad: 0,
        };
        let b_arg = bias.map_or((self.dev.dummy_bias.raw.raw(), 0), |(b, o)| (b.raw.raw(), o));
        unsafe {
            self.dispatch_k(
                pipe,
                &[(x.raw.raw(), 0), (w.0.raw.raw(), w.1), b_arg, (y.raw.raw(), 0)],
                &params,
                grid,
                tg,
            )
        };
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_qkv_q8_0_h16(
        &self,
        x: &MetalBuffer,
        w: &MetalBuffer,
        w_offs: [usize; 3],
        biases: [Option<BufSlice<'_>>; 3],
        outs: &[MetalBuffer; 3],
        m: usize,
        d: usize,
    ) -> Result<()> {
        if m == 0 || d == 0 {
            return Err(Error::Platform(format!(
                "Metal qkv requires positive dims, got m={m} d={d}"
            )));
        }
        let (io, wb) = (m * d * 2, required_weight_bytes(GgmlType::Q8_0, d, d)?);
        check_ranges(
            &[
                (x, 0, io),
                (&outs[0], 0, io),
                (&outs[1], 0, io),
                (&outs[2], 0, io),
                (w, w_offs[0], wb),
                (w, w_offs[1], wb),
                (w, w_offs[2], wb),
            ],
            "qkv",
        )?;
        let (all_some, all_none) = (biases.iter().all(Option::is_some), biases.iter().all(Option::is_none));
        if !all_some && !all_none {
            return Err(Error::Platform(
                "Metal qkv requires all-Some or all-None Q/K/V biases".into(),
            ));
        }
        let (has_bias, dummy) = (all_some, (self.dev.dummy_bias.raw.raw(), 0));
        let mut b_args = [dummy; 3];
        if has_bias {
            for (slot, opt) in b_args.iter_mut().zip(biases) {
                let (b, o) = opt.unwrap();
                check_range(b, o, d * 4, "qkv b")?;
                *slot = (b.raw.raw(), o);
            }
        }
        let (pipe, grid) = if m > 32 {
            (self.dev.pipe(P::Q8Qkv64), mtl(d.div_ceil(64), m.div_ceil(64), 3))
        } else {
            (self.dev.pipe(P::Q8Qkv32), mtl(d.div_ceil(64), m.div_ceil(32), 3))
        };
        let params = MatMulParams {
            m: m as u32,
            n: d as u32,
            k: d as u32,
            flags: u32::from(has_bias),
            out_scale: 1.0,
            _pad: 0,
        };
        let bufs = [
            (x.raw.raw(), 0),
            (w.raw.raw(), w_offs[0]),
            (w.raw.raw(), w_offs[1]),
            (w.raw.raw(), w_offs[2]),
            b_args[0],
            b_args[1],
            b_args[2],
            (outs[0].raw.raw(), 0),
            (outs[1].raw.raw(), 0),
            (outs[2].raw.raw(), 0),
        ];
        unsafe { self.dispatch_k(pipe, &bufs, &params, grid, mtl(128, 1, 1)) };
        Ok(())
    }

    pub fn encode_build_rel_pos_h16(&self, out: &MetalBuffer, t_len: usize, d: usize) -> Result<()> {
        if t_len == 0 || d < 2 {
            return Err(Error::Platform(format!(
                "Metal rel_pos invalid dims t_len={t_len} d={d}"
            )));
        }
        let pos_len = 2 * t_len - 1;
        check_range(out, 0, pos_len * d * 2, "rel_pos")?;
        let p = RelPosParams {
            t_len: t_len as u32,
            d: d as u32,
        };
        let g = mtl((d / 2).div_ceil(32), pos_len.div_ceil(4), 1);
        unsafe { self.dispatch_p(P::RelPos, &[raw0(out)], &p, g, mtl(32, 4, 1)) };
        Ok(())
    }

    pub fn encode_conv2d_stage(
        &self,
        kind: u8,
        inp: &MetalBuffer,
        w: BufSlice<'_>,
        b: BufSlice<'_>,
        out: &MetalBuffer,
        dims: [usize; 7],
    ) -> Result<()> {
        let [ci, co, hi, wi, ho, wo, vh] = dims;
        if vh > ho {
            return Err(Error::Platform(format!("Metal conv2d valid_h={vh} > h_out={ho}")));
        }
        let wb = match kind {
            0 => co * ci * 36,
            1 => co * 36,
            _ => co * ci * 4,
        };
        check_ranges(
            &[
                (inp, 0, ci * hi * wi * 4),
                (out, 0, co * ho * wo * 4),
                (w.0, w.1, wb),
                (b.0, b.1, co * 4),
            ],
            "conv2d",
        )?;
        let p = match kind {
            0 => P::Conv0,
            1 => P::ConvDw,
            _ => P::ConvPw,
        };
        let prm = Conv2dParams {
            c_in: ci as u32,
            c_out: co as u32,
            h_in: hi as u32,
            w_in: wi as u32,
            h_out: ho as u32,
            w_out: wo as u32,
            valid_h: vh as u32,
            _pad: 0,
        };
        let (g, tg) = if kind == 2 {
            (mtl((ho * wo).div_ceil(32), co.div_ceil(32), 1), mtl(128, 1, 1))
        } else {
            (mtl(wo.div_ceil(8), ho.div_ceil(8), co), mtl(8, 8, 1))
        };
        unsafe { self.dispatch_p(p, &[raw0(inp), raw_s(w), raw_s(b), raw0(out)], &prm, g, tg) };
        Ok(())
    }

    pub fn encode_pre_flatten_h16(
        &self,
        inp: &MetalBuffer,
        out: &MetalBuffer,
        co: usize,
        ho: usize,
        wo: usize,
        vh: usize,
    ) -> Result<()> {
        check_ranges(&[(inp, 0, co * ho * wo * 4), (out, 0, vh * co * wo * 2)], "flatten")?;
        let prm = Conv2dParams {
            c_in: 0,
            c_out: co as u32,
            h_in: 0,
            w_in: 0,
            h_out: ho as u32,
            w_out: wo as u32,
            valid_h: vh as u32,
            _pad: 0,
        };
        unsafe {
            self.dispatch_p(
                P::PreFlat,
                &[raw0(inp), raw0(out)],
                &prm,
                mtl(wo.div_ceil(8), co.div_ceil(8), vh),
                mtl(8, 8, 1),
            )
        };
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_layernorm_h16(
        &self,
        x: &MetalBuffer,
        res: Option<(&MetalBuffer, f32)>,
        w: BufSlice<'_>,
        b: BufSlice<'_>,
        y: &MetalBuffer,
        rows: usize,
        d: usize,
        eps: f32,
    ) -> Result<()> {
        let io = checked_mul3(rows, d, 2)?;
        check_ranges(&[(x, 0, io), (y, 0, io), (w.0, w.1, d * 4), (b.0, b.1, d * 4)], "ln")?;
        let prm = LayerNormParams {
            rows: rows as u32,
            d: d as u32,
            eps,
            res_scale: res.map_or(0.0, |(_, s)| s),
        };
        let (g, tg) = (mtl(rows, 1, 1), mtl(128, 1, 1));
        if let Some((r, _)) = res {
            check_range(r, 0, io, "ln R")?;
            unsafe { self.dispatch_p(P::AddLn, &[raw0(x), raw0(r), raw_s(w), raw_s(b), raw0(y)], &prm, g, tg) };
        } else {
            unsafe { self.dispatch_p(P::Ln, &[raw0(x), raw_s(w), raw_s(b), raw0(y)], &prm, g, tg) };
        }
        Ok(())
    }

    pub fn encode_silu_h16(&self, buf: &MetalBuffer, len: usize) -> Result<()> {
        check_range(buf, 0, len * 2, "silu")?;
        let prm = ElemParams {
            len: len as u32,
            scale: 1.0,
        };
        unsafe {
            self.dispatch_p(
                P::Silu,
                &[raw0(buf)],
                &prm,
                mtl(len.div_ceil(4).div_ceil(256), 1, 1),
                mtl(256, 1, 1),
            )
        };
        Ok(())
    }

    pub fn encode_glu_h16(&self, src: &MetalBuffer, dst: &MetalBuffer, t_len: usize, d: usize) -> Result<()> {
        check_ranges(&[(src, 0, t_len * 2 * d * 2), (dst, 0, t_len * d * 2)], "glu")?;
        let prm = GluParams {
            t_len: t_len as u32,
            d: d as u32,
        };
        let g = mtl(d.div_ceil(4).div_ceil(32), t_len.div_ceil(4), 1);
        unsafe { self.dispatch_p(P::Glu, &[raw0(src), raw0(dst)], &prm, g, mtl(32, 4, 1)) };
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_dw_conv1d_h16(
        &self,
        src: &MetalBuffer,
        dw_w: BufSlice<'_>,
        dw_b: Option<BufSlice<'_>>,
        bn: Option<(BufSlice<'_>, BufSlice<'_>)>,
        dst: &MetalBuffer,
        t_len: usize,
        d: usize,
        k_sz: usize,
        pad_left: isize,
    ) -> Result<()> {
        check_ranges(
            &[
                (src, 0, t_len * d * 2),
                (dst, 0, t_len * d * 2),
                (dw_w.0, dw_w.1, d * k_sz * 4),
            ],
            "dw",
        )?;
        if let Some((bb, bo)) = dw_b {
            check_range(bb, bo, d * 4, "dw B")?;
        }
        if let Some(((sb, so), (bb, bo))) = bn {
            check_ranges(&[(sb, so, d * 4), (bb, bo, d * 4)], "bn")?;
        }
        let dm = raw0(&self.dev.dummy_bias);
        let (ba, (bs, bb)) = (
            dw_b.map_or(dm, raw_s),
            bn.map_or((dm, dm), |(s, b)| (raw_s(s), raw_s(b))),
        );
        let prm = DwConvParams {
            t_len: t_len as u32,
            d: d as u32,
            k_sz: k_sz as u32,
            pad_left: pad_left as i32,
            has_bias: u32::from(dw_b.is_some()),
            fuse_bn_silu: u32::from(bn.is_some()),
        };
        let g = mtl(d.div_ceil(32), t_len.div_ceil(4), 1);
        unsafe {
            self.dispatch_p(
                P::DwConv,
                &[raw0(src), raw_s(dw_w), ba, bs, bb, raw0(dst)],
                &prm,
                g,
                mtl(32, 4, 1),
            )
        };
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_rel_pos_mhsa_h16(
        &self,
        qkv: &[MetalBuffer; 3],
        p: &MetalBuffer,
        bs: [BufSlice<'_>; 2],
        out: &MetalBuffer,
        t_len: usize,
        d: usize,
        n_heads: usize,
        att: (u32, isize, isize),
    ) -> Result<()> {
        if t_len == 0 || n_heads == 0 || !d.is_multiple_of(n_heads) {
            return Err(Error::Platform(format!(
                "Metal rel_pos_mhsa invalid dims t_len={t_len} d={d} n_heads={n_heads}"
            )));
        }
        let dh = d / n_heads;
        if dh > 256 {
            return Err(Error::Platform(format!(
                "Metal rel_pos_mhsa supports d_head <= 256, got {dh}"
            )));
        }
        let io = t_len * d * 2;
        check_ranges(
            &[
                (&qkv[0], 0, io),
                (&qkv[1], 0, io),
                (&qkv[2], 0, io),
                (out, 0, io),
                (p, 0, (2 * t_len - 1) * d * 2),
                (bs[0].0, bs[0].1, d * 4),
                (bs[1].0, bs[1].1, d * 4),
            ],
            "mhsa",
        )?;
        let prm = MhsaParams {
            t_len: t_len as u32,
            d: d as u32,
            n_heads: n_heads as u32,
            d_head: dh as u32,
            scale_log2: std::f32::consts::LOG2_E / (dh as f32).sqrt(),
            att_style: att.0,
            att_left: att.1 as i32,
            att_right: att.2 as i32,
        };
        let bufs = [
            raw0(&qkv[0]),
            raw0(&qkv[1]),
            raw0(&qkv[2]),
            raw0(p),
            raw_s(bs[0]),
            raw_s(bs[1]),
            raw0(out),
        ];
        unsafe { self.dispatch_p(P::Mhsa, &bufs, &prm, mtl(t_len.div_ceil(2), n_heads, 1), mtl(32, 1, 1)) };
        Ok(())
    }

    pub fn commit_and_wait_gpu_ms(mut self) -> f64 {
        self.finished = true;
        let s = &self.dev.sels;
        unsafe {
            objc_msg!(self.enc, s.end_enc => ());
            objc_msg!(self.cmd_buf, s.commit => ());
            objc_msg!(self.cmd_buf, s.wait => ());
            (objc_msg!(self.cmd_buf, s.gpu_end => f64) - objc_msg!(self.cmd_buf, s.gpu_start => f64)) * 1000.0
        }
    }
    pub fn commit_and_wait(self) {
        let _ = self.commit_and_wait_gpu_ms();
    }
}

#[repr(usize)]
#[derive(Clone, Copy)]
enum P {
    Q8Mv,
    Q8Sg32,
    Q8Sg64,
    Q8Qkv32,
    Q8Qkv64,
    F16Mv,
    F16Sg32,
    F16Sg64,
    RelPos,
    Conv0,
    ConvDw,
    ConvPw,
    PreFlat,
    Ln,
    AddLn,
    Silu,
    Glu,
    DwConv,
    Mhsa,
}
#[rustfmt::skip]
const HOT_KERNELS: [&str; 19] = [
    "q8_0_matvec_h16", "q8_0_matmul_sg32_h16", "q8_0_matmul_sg64_h16", "q8_0_qkv_sg32_h16", "q8_0_qkv_sg64_h16",
    "f16_matvec_h16", "f16_matmul_sg32_h16", "f16_matmul_sg64_h16", "build_rel_pos_h16", "conv2d_k3_s2_p1_relu",
    "conv2d_dw_k3_s2_p1", "conv2d_pw_1x1_relu", "pre_encode_flatten_h16", "layernorm_h16", "add_layernorm_h16",
    "silu_inplace_h16", "glu_h16", "dw_conv1d_bn_silu_h16", "rel_pos_mhsa_fused_h16",
];
#[rustfmt::skip]
const COLD_KERNELS: [&str; 6] = [
    "q8_0_matvec", "q8_0_matmul_sg_f32", "f16_matvec", "f16_matmul_sg_f32", "f32_matmul", "f32_matmul_h16",
];

struct ScratchPool {
    x_buf: Option<MetalBuffer>,
    y_buf: Option<MetalBuffer>,
    b_buf: Option<MetalBuffer>,
}

pub struct MetalDevice {
    device: OwnedId,
    queue: OwnedId,
    library: OwnedId,
    sels: MetalSelectors,
    hot_pipes: [OwnedId; 19],
    cold_pipes: [OnceLock<OwnedId>; 6],
    dummy_bias: MetalBuffer,
    scratch: Mutex<ScratchPool>,
    device_name: String,
}
unsafe impl Send for MetalDevice {}
unsafe impl Sync for MetalDevice {}

impl MetalDevice {
    pub fn new() -> Result<Self> {
        let _p = AutoReleasePool::new();
        unsafe { Self::init_inner() }
    }
    #[inline]
    fn pipe(&self, p: P) -> Id {
        self.hot_pipes[p as usize].raw()
    }

    unsafe fn init_inner() -> Result<Self> {
        unsafe {
            let sels = MetalSelectors::init();
            let device = OwnedId::new(MTLCreateSystemDefaultDevice())
                .ok_or_else(|| Error::Platform("MTLCreateSystemDefaultDevice returned null".into()))?;
            let name_ns = objc_msg!(device.raw(), sel(c"name") => Id);
            let name_c = if name_ns.is_null() {
                ptr::null()
            } else {
                objc_msg!(name_ns, sel(c"UTF8String") => *const c_char)
            };
            let device_name = if name_c.is_null() {
                "Apple GPU".into()
            } else {
                CStr::from_ptr(name_c).to_string_lossy().into_owned()
            };
            let queue = OwnedId::new(objc_msg!(device.raw(), sel(c"newCommandQueue") => Id))
                .ok_or_else(|| Error::Platform("Metal newCommandQueue failed".into()))?;

            let (src_ns, mut err) = (nsstring(MSL_SOURCE)?, ptr::null_mut());
            let library = OwnedId::new(objc_msg!(device.raw(), sel(c"newLibraryWithSource:options:error:") => Id; src_ns => Id, ptr::null_mut() => Id, &raw mut err => *mut Id))
                .ok_or_else(|| Error::Platform(format!("Metal shader compile failed: {}", nserror_desc(err))))?;

            let cache_path = binarch_cache_path(fnv1a_64(&[
                b"screwtape-msl-v4:",
                device_name.as_bytes(),
                MSL_SOURCE.as_bytes(),
            ]));
            let (archive, cache_hit) = open_binary_archive(device.raw(), cache_path.as_deref());
            let (d, l, arch_raw) = (
                device.raw(),
                library.raw(),
                archive.as_ref().map_or(ptr::null_mut(), OwnedId::raw),
            );
            let mut pv = Vec::with_capacity(HOT_KERNELS.len());
            for name in HOT_KERNELS {
                pv.push(build_pipeline(d, l, name, arch_raw, !cache_hit)?);
            }
            let dummy_raw = OwnedId::new(objc_msg!(d, sels.new_buf_len => Id; 16usize => usize, MTL_SHARED => usize))
                .ok_or_else(|| Error::Platform("Metal dummy buffer alloc failed".into()))?;

            if !cache_hit && let (Some(ref arch), Some(ref path)) = (archive, cache_path) {
                if let Some(parent) = path.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                let tmp = path.with_extension(format!("binarch.tmp.{}", std::process::id()));
                if let Some(url) = nsurl_file(&tmp) {
                    let mut ser_err: Id = ptr::null_mut();
                    let ok = objc_msg!(arch.raw(), sel(c"serializeToURL:error:") => i8; url => Id, &raw mut ser_err => *mut Id);
                    if ok != 0 {
                        let _ = std::fs::rename(&tmp, path);
                    } else {
                        let _ = std::fs::remove_file(&tmp);
                    }
                }
            }
            Ok(Self {
                device,
                queue,
                library,
                sels,
                hot_pipes: pv.try_into().ok().unwrap(),
                cold_pipes: std::array::from_fn(|_| OnceLock::new()),
                dummy_bias: MetalBuffer {
                    raw: dummy_raw,
                    len: 16,
                    shared: true,
                    readonly: false,
                },
                scratch: Mutex::new(ScratchPool {
                    x_buf: None,
                    y_buf: None,
                    b_buf: None,
                }),
                device_name,
            })
        }
    }

    pub fn name(&self) -> &str {
        &self.device_name
    }

    fn lazy_pipe(&self, idx: usize) -> Result<Id> {
        if let Some(p) = self.cold_pipes[idx].get() {
            return Ok(p.raw());
        }
        let _pool = AutoReleasePool::new();
        let built = unsafe {
            build_pipeline(
                self.device.raw(),
                self.library.raw(),
                COLD_KERNELS[idx],
                ptr::null_mut(),
                false,
            )?
        };
        Ok(self.cold_pipes[idx].get_or_init(|| built).raw())
    }

    pub fn begin_batch(&self) -> Result<MetalCommandBatch<'_>> {
        let pool = AutoReleasePool::new();
        let cmd_buf = unsafe { objc_msg!(self.queue.raw(), self.sels.cmd_buf => Id) };
        let enc = if cmd_buf.is_null() {
            ptr::null_mut()
        } else {
            unsafe { objc_msg!(cmd_buf, self.sels.compute_enc => Id) }
        };
        if enc.is_null() {
            return Err(Error::Platform(
                "Metal commandBuffer/computeCommandEncoder returned null".into(),
            ));
        }
        Ok(MetalCommandBatch {
            dev: self,
            _pool: pool,
            cmd_buf,
            enc,
            finished: false,
        })
    }

    fn alloc_buf(&self, bytes: usize, opts: usize, shared: bool) -> Result<MetalBuffer> {
        let len = bytes.max(16);
        let raw = OwnedId::new(unsafe {
            objc_msg!(self.device.raw(), self.sels.new_buf_len => Id; len => usize, opts => usize)
        })
        .ok_or_else(|| Error::Platform(format!("Metal buffer alloc failed ({len} bytes)")))?;
        Ok(MetalBuffer {
            raw,
            len,
            shared,
            readonly: false,
        })
    }
    fn alloc_with_ptr(&self, ptr: *const c_void, len: usize, opts: usize) -> Result<MetalBuffer> {
        if len == 0 {
            return self.alloc_shared(16);
        }
        let raw = OwnedId::new(unsafe { objc_msg!(self.device.raw(), self.sels.new_buf_bytes => Id; ptr => *const c_void, len => usize, opts => usize) })
            .ok_or_else(|| Error::Platform(format!("Metal newBufferWithBytes failed ({len} bytes)")))?;
        Ok(MetalBuffer {
            raw,
            len,
            shared: true,
            readonly: false,
        })
    }

    pub fn alloc_shared(&self, bytes: usize) -> Result<MetalBuffer> {
        self.alloc_buf(bytes, MTL_SHARED, true)
    }
    pub fn alloc_private(&self, bytes: usize) -> Result<MetalBuffer> {
        self.alloc_buf(bytes, MTL_PRIVATE, false)
    }
    pub fn buffer_from_bytes(&self, data: &[u8]) -> Result<MetalBuffer> {
        self.alloc_with_ptr(data.as_ptr().cast(), data.len(), MTL_SHARED)
    }
    pub fn buffer_from_bytes_untracked(&self, data: &[u8]) -> Result<MetalBuffer> {
        self.alloc_with_ptr(data.as_ptr().cast(), data.len(), MTL_SHARED | MTL_UNTRACKED)
    }
    pub fn buffer_from_f32(&self, data: &[f32]) -> Result<MetalBuffer> {
        self.alloc_with_ptr(data.as_ptr().cast(), size_of_val(data), MTL_SHARED)
    }

    pub fn alloc_shared_mt_copy(&self, data: &[u8]) -> Result<MetalBuffer> {
        let buf = self.alloc_buf(data.len(), MTL_SHARED | MTL_UNTRACKED, true)?;
        let ptr = unsafe { objc_msg!(buf.raw.raw(), self.sels.contents => *mut c_void) }.cast::<u8>();
        if ptr.is_null() {
            return Err(Error::Platform("Metal contents() returned null".into()));
        }
        let dst = unsafe { std::slice::from_raw_parts_mut(ptr, data.len()) };
        let chunk = data.len().div_ceil(4).max(65_536);
        std::thread::scope(|s| {
            for (d, src) in dst.chunks_mut(chunk).zip(data.chunks(chunk)) {
                s.spawn(move || d.copy_from_slice(src));
            }
        });
        Ok(buf)
    }

    /// # Safety
    /// `data` must be a page-aligned read-only `mmap` mapping whose full last page is valid and outlives the buffer.
    pub unsafe fn wrap_mmap_nocopy(&self, data: &[u8]) -> Option<MetalBuffer> {
        let (ps, ptr) = (page_size(), data.as_ptr() as usize);
        if ptr == 0 || !ptr.is_multiple_of(ps) || data.is_empty() {
            return None;
        }
        let aligned_len = data.len().checked_add(ps - 1)? & !(ps - 1);
        let opts = MTL_SHARED | MTL_UNTRACKED;
        let raw = OwnedId::new(unsafe {
            objc_msg!(self.device.raw(), self.sels.new_buf_nocopy => Id; ptr as *mut c_void => *mut c_void, aligned_len => usize, opts => usize, ptr::null_mut() => *mut c_void)
        })?;
        Some(MetalBuffer {
            raw,
            len: data.len(),
            shared: true,
            readonly: true,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn matmul_resident(
        &self,
        dtype: GgmlType,
        x: &[f32],
        w_buf: &MetalBuffer,
        w_off: usize,
        bias: Option<&[f32]>,
        m: usize,
        n: usize,
        k: usize,
        out: &mut [f32],
    ) -> Result<()> {
        if x.len() < m * k || out.len() < m * n || bias.is_some_and(|b| b.len() < n) {
            return Err(Error::Platform(
                "matmul_resident: x, bias, or out slice too small".into(),
            ));
        }
        check_range(w_buf, w_off, required_weight_bytes(dtype, n, k)?, "matmul weight")?;
        let mut pool = self
            .scratch
            .lock()
            .map_err(|_| Error::Platform("Metal scratch mutex poisoned".into()))?;
        ensure_scratch(self, &mut pool.x_buf, m * k * 4)?;
        ensure_scratch(self, &mut pool.y_buf, m * n * 4)?;
        if let Some(b) = bias {
            ensure_scratch(self, &mut pool.b_buf, n * 4)?;
            pool.b_buf.as_mut().unwrap().write_f32(&b[..n])?;
        }
        pool.x_buf.as_mut().unwrap().write_f32(&x[..m * k])?;
        let (x_buf, y_buf, b_arg) = (
            pool.x_buf.as_ref().unwrap(),
            pool.y_buf.as_ref().unwrap(),
            bias.map(|_| (pool.b_buf.as_ref().unwrap(), 0)),
        );
        let batch = self.begin_batch()?;
        batch.encode_matmul(false, dtype, x_buf, (w_buf, w_off), b_arg, y_buf, [m, n, k], 1.0, false)?;
        batch.commit_and_wait();
        out[..m * n].copy_from_slice(&y_buf.as_f32_slice()?[..m * n]);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn matmul_bytes(
        &self,
        dtype: GgmlType,
        x: &[f32],
        w: &[u8],
        b: Option<&[f32]>,
        m: usize,
        n: usize,
        k: usize,
        out: &mut [f32],
    ) -> Result<()> {
        self.matmul_resident(dtype, x, &self.buffer_from_bytes(w)?, 0, b, m, n, k, out)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_q8_bench(
        &self,
        h16: bool,
        x: &MetalBuffer,
        w: &MetalBuffer,
        bias: Option<&MetalBuffer>,
        y: &MetalBuffer,
        m: usize,
        n: usize,
        k: usize,
        repeats: usize,
    ) -> Result<f64> {
        let batch = self.begin_batch()?;
        for _ in 0..repeats {
            batch.encode_matmul(
                h16,
                GgmlType::Q8_0,
                x,
                (w, 0),
                bias.map(|b| (b, 0)),
                y,
                [m, n, k],
                1.0,
                false,
            )?;
        }
        Ok(batch.commit_and_wait_gpu_ms() / (repeats.max(1) as f64))
    }

    fn matmul_pipeline_grid(&self, h16: bool, dtype: GgmlType, m: usize, n: usize) -> Result<(Id, MtlSize, MtlSize)> {
        let (tg, g64, g32, gmv) = (
            mtl(128, 1, 1),
            mtl(n.div_ceil(64), m.div_ceil(64), 1),
            mtl(n.div_ceil(64), m.div_ceil(32), 1),
            mtl(n.div_ceil(4), m, 1),
        );
        match (h16, dtype) {
            (true, GgmlType::Q8_0) if m > 32 => Ok((self.pipe(P::Q8Sg64), g64, tg)),
            (true, GgmlType::Q8_0) if m >= 8 => Ok((self.pipe(P::Q8Sg32), g32, tg)),
            (true, GgmlType::Q8_0) => Ok((self.pipe(P::Q8Mv), gmv, tg)),
            (true, GgmlType::F16) if m > 32 => Ok((self.pipe(P::F16Sg64), g64, tg)),
            (true, GgmlType::F16) if m >= 8 => Ok((self.pipe(P::F16Sg32), g32, tg)),
            (true, GgmlType::F16) => Ok((self.pipe(P::F16Mv), gmv, tg)),
            (true, GgmlType::F32) => Ok((self.lazy_pipe(5)?, gmv, tg)),
            (false, GgmlType::Q8_0) if m >= 8 => Ok((self.lazy_pipe(1)?, g32, tg)),
            (false, GgmlType::Q8_0) => Ok((self.lazy_pipe(0)?, gmv, tg)),
            (false, GgmlType::F16) if m >= 8 => Ok((self.lazy_pipe(3)?, g32, tg)),
            (false, GgmlType::F16) => Ok((self.lazy_pipe(2)?, gmv, tg)),
            (false, GgmlType::F32) => Ok((self.lazy_pipe(4)?, gmv, tg)),
            (_, other) => Err(Error::Platform(format!(
                "Metal matmul unsupported dtype {}",
                other.name()
            ))),
        }
    }
}

unsafe fn open_binary_archive(device: Id, path: Option<&Path>) -> (Option<OwnedId>, bool) {
    unsafe {
        let make = |url: Option<Id>| -> Option<OwnedId> {
            let desc = alloc_init(cls(c"MTLBinaryArchiveDescriptor"))?;
            if let Some(u) = url {
                objc_msg!(desc.raw(), sel(c"setUrl:") => (); u => Id);
            }
            let mut err: Id = ptr::null_mut();
            OwnedId::new(
                objc_msg!(device, sel(c"newBinaryArchiveWithDescriptor:error:") => Id; desc.raw() => Id, &raw mut err => *mut Id),
            )
        };
        if let Some(p) = path
            && p.exists()
            && let Some(url) = nsurl_file(p)
            && let Some(arch) = make(Some(url))
        {
            return (Some(arch), true);
        }
        (make(None), false)
    }
}

unsafe fn build_pipeline(device: Id, library: Id, fn_name: &str, archive: Id, record: bool) -> Result<OwnedId> {
    unsafe {
        let func = OwnedId::new(objc_msg!(library, sel(c"newFunctionWithName:") => Id; nsstring(fn_name)? => Id))
            .ok_or_else(|| Error::Platform(format!("Metal function '{fn_name}' not found")))?;
        if !archive.is_null()
            && let Some(pd) = alloc_init(cls(c"MTLComputePipelineDescriptor"))
        {
            objc_msg!(pd.raw(), sel(c"setComputeFunction:") => (); func.raw() => Id);
            let arr = objc_msg!(cls(c"NSArray"), sel(c"arrayWithObject:") => Id; archive => Id);
            if !arr.is_null() {
                objc_msg!(pd.raw(), sel(c"setBinaryArchives:") => (); arr => Id);
            }
            let mut err: Id = ptr::null_mut();
            if let Some(pipe) = OwnedId::new(
                objc_msg!(device, sel(c"newComputePipelineStateWithDescriptor:options:reflection:error:") => Id; pd.raw() => Id, 0usize => usize, ptr::null_mut() => *mut Id, &raw mut err => *mut Id),
            ) {
                if record {
                    let mut ae: Id = ptr::null_mut();
                    let _ = objc_msg!(archive, sel(c"addComputePipelineFunctionsWithDescriptor:error:") => i8; pd.raw() => Id, &raw mut ae => *mut Id);
                }
                return Ok(pipe);
            }
        }
        let mut err: Id = ptr::null_mut();
        OwnedId::new(objc_msg!(device, sel(c"newComputePipelineStateWithFunction:error:") => Id; func.raw() => Id, &raw mut err => *mut Id))
            .ok_or_else(|| Error::Platform(format!("Metal pipeline '{fn_name}' failed: {}", nserror_desc(err))))
    }
}

fn checked_mul3(a: usize, b: usize, c: usize) -> Result<usize> {
    a.checked_mul(b)
        .and_then(|v| v.checked_mul(c))
        .ok_or_else(|| Error::Platform("Metal buffer size overflow".into()))
}
fn required_weight_bytes(dtype: GgmlType, n: usize, k: usize) -> Result<usize> {
    if dtype == GgmlType::Q8_0 && !k.is_multiple_of(32) {
        return Err(Error::Platform(format!(
            "Q8_0 Metal matmul requires K % 32 == 0, got {k}"
        )));
    }
    dtype.checked_byte_len(
        n.checked_mul(k)
            .ok_or_else(|| Error::Platform("matmul dims overflow".into()))?,
    )
}
fn check_range(buf: &MetalBuffer, offset: usize, len: usize, label: &str) -> Result<()> {
    let end = offset
        .checked_add(len)
        .ok_or_else(|| Error::Platform(format!("Metal {label} offset overflow")))?;
    if end > buf.len() {
        return Err(Error::Platform(format!(
            "Metal {label} OOB: {offset}+{len} > {}",
            buf.len()
        )));
    }
    Ok(())
}
fn check_ranges(items: &[(&MetalBuffer, usize, usize)], label: &str) -> Result<()> {
    for &(b, o, l) in items {
        check_range(b, o, l, label)?;
    }
    Ok(())
}
fn ensure_scratch(dev: &MetalDevice, slot: &mut Option<MetalBuffer>, min_bytes: usize) -> Result<()> {
    let need = min_bytes.max(16);
    if !slot.as_ref().is_some_and(|b| b.len() >= need) {
        *slot = Some(dev.alloc_shared(need.next_power_of_two().max(4096))?);
    }
    Ok(())
}
