//! Compute acceleration kernels:
//! Native IEEE-754 `f16` (`#![feature(f16)]`), `std::simd` Q8 quantization & dense F32 matmul,
//! zero-inline-asm `vdotq_s32` (aarch64) & AVX2+FMA+F16C (x86_64) 4-row Q8_0,
//! 128-byte cache-line-padded `DecodeMatvecPool`, and macOS Metal GPU dispatch.

use crate::error::{Error, Result};
use crate::gguf::{GgmlType, TensorView};
use std::cell::UnsafeCell;
use std::fmt;
use std::marker::PhantomData;
use std::simd::StdFloat;
use std::simd::prelude::*;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    Metal,
    Cpu,
}
impl Default for BackendKind {
    fn default() -> Self {
        if cfg!(target_os = "macos") {
            Self::Metal
        } else {
            Self::Cpu
        }
    }
}
impl BackendKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Metal => "metal",
            Self::Cpu => "cpu",
        }
    }
}
impl fmt::Display for BackendKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}
impl FromStr for BackendKind {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "metal" | "gpu" => Ok(Self::Metal),
            "cpu" | "neon" | "avx2" => Ok(Self::Cpu),
            "auto" => Ok(Self::default()),
            other => Err(Error::Cli(format!(
                "unknown backend '{other}' (expected metal, cpu, or auto)"
            ))),
        }
    }
}

pub struct ComputeContext {
    pub backend: BackendKind,
    pub threads: usize,
    #[cfg(target_os = "macos")]
    pub metal: Option<crate::metal::MetalDevice>,
}

impl ComputeContext {
    pub fn new(requested: BackendKind, threads: usize) -> Self {
        let threads = threads.max(1);
        #[cfg(target_os = "macos")]
        {
            if requested == BackendKind::Metal
                && let Ok(dev) = crate::metal::MetalDevice::new()
            {
                return Self {
                    backend: BackendKind::Metal,
                    threads,
                    metal: Some(dev),
                };
            }
            Self {
                backend: BackendKind::Cpu,
                threads,
                metal: None,
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = requested;
            Self {
                backend: BackendKind::Cpu,
                threads,
            }
        }
    }

    pub fn backend_label(&self) -> String {
        #[cfg(target_os = "macos")]
        if let Some(ref m) = self.metal {
            return format!("metal ({})", m.name());
        }
        format!("cpu ({} threads)", self.threads)
    }

    #[cfg(target_os = "macos")]
    #[allow(clippy::too_many_arguments)]
    pub fn linear_resident(
        &self,
        x: &[f32],
        w: TensorView<'_>,
        resident: Option<&crate::metal::MetalBuffer>,
        bias: Option<&[f32]>,
        m: usize,
        n: usize,
        k: usize,
        out: &mut [f32],
    ) -> Result<()> {
        if self.backend == BackendKind::Metal
            && m * n * k >= 65_536
            && let Some(ref dev) = self.metal
        {
            let ok = matches!(w.info.dtype, GgmlType::F16 | GgmlType::F32)
                || (w.info.dtype == GgmlType::Q8_0 && k.is_multiple_of(32));
            if ok {
                return match resident {
                    Some(buf) => dev.matmul_resident(w.info.dtype, x, buf, w.file_offset, bias, m, n, k, out),
                    None => dev.matmul_bytes(w.info.dtype, x, w.data, bias, m, n, k, out),
                };
            }
        }
        self.linear_cpu(x, w, bias, m, n, k, out)
    }

    #[cfg(not(target_os = "macos"))]
    #[allow(clippy::too_many_arguments)]
    pub fn linear_resident(
        &self,
        x: &[f32],
        w: TensorView<'_>,
        _resident: Option<&()>,
        bias: Option<&[f32]>,
        m: usize,
        n: usize,
        k: usize,
        out: &mut [f32],
    ) -> Result<()> {
        self.linear_cpu(x, w, bias, m, n, k, out)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn linear_cpu(
        &self,
        x: &[f32],
        w: TensorView<'_>,
        bias: Option<&[f32]>,
        m: usize,
        n: usize,
        k: usize,
        out: &mut [f32],
    ) -> Result<()> {
        match w.info.dtype {
            GgmlType::Q8_0 => matmul_q8_0_cpu(x, w.data, bias, m, n, k, out, self.threads),
            GgmlType::F32 => matmul_f32_cpu(x, w.data, bias, m, n, k, out, self.threads),
            GgmlType::F16 => matmul_f16_cpu(x, w.data, bias, m, n, k, out, self.threads),
            GgmlType::Bf16 => matmul_dense_cpu(x, w.data, bias, m, n, k, out, self.threads, 2, read_bf16_le),
            other => {
                return Err(Error::Model(format!(
                    "unsupported weight dtype {} for linear {}",
                    other.name(),
                    w.info.name
                )));
            }
        }
        Ok(())
    }

    /// Zero-allocation single-row matvec (`M = 1`) for the RNN-T/TDT decoder hot loop.
    #[allow(clippy::too_many_arguments)]
    pub fn matvec_cpu_fast(
        &self,
        x: &[f32],
        w: TensorView<'_>,
        bias: Option<&[f32]>,
        n: usize,
        k: usize,
        out: &mut [f32],
        q_scales: &mut Vec<f32>,
        q_quants: &mut Vec<i8>,
    ) -> Result<()> {
        match w.info.dtype {
            GgmlType::Q8_0 => {
                quantize_activation_q8_into(&x[..k], q_scales, q_quants);
                matvec_q8_0_unrolled(w.data, q_scales, q_quants, bias, n, k, out);
            }
            GgmlType::F32 => matmul_f32_cpu(x, w.data, bias, 1, n, k, out, 1),
            GgmlType::F16 => matmul_f16_cpu(x, w.data, bias, 1, n, k, out, 1),
            GgmlType::Bf16 => matmul_dense_cpu(x, w.data, bias, 1, n, k, out, 1, 2, read_bf16_le),
            other => {
                return Err(Error::Model(format!(
                    "unsupported weight dtype {} for matvec {}",
                    other.name(),
                    w.info.name
                )));
            }
        }
        Ok(())
    }
}

#[inline]
fn read_f16_le(c: &[u8]) -> f32 {
    f16_to_f32(u16::from_le_bytes([c[0], c[1]]))
}
#[inline]
fn read_bf16_le(c: &[u8]) -> f32 {
    bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))
}
#[inline(always)]
pub fn f16_to_f32(bits: u16) -> f32 {
    f16::from_bits(bits) as f32
}
#[inline(always)]
pub fn f32_to_f16(val: f32) -> u16 {
    (val as f16).to_bits()
}
#[inline(always)]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

pub fn quantize_row_q8_0(src: &[f32], dst: &mut [u8]) {
    assert_eq!(src.len() % 32, 0);
    assert!(dst.len() >= (src.len() / 32) * 34);
    for (b, xs) in src.as_chunks::<32>().0.iter().enumerate() {
        let d = xs.iter().fold(0.0f32, |m, &v| m.max(v.abs())) / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let blk = &mut dst[b * 34..(b + 1) * 34];
        blk[0..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
        for i in 0..32 {
            blk[2 + i] = (xs[i] * id).round().clamp(-127.0, 127.0) as i8 as u8;
        }
    }
}

pub struct QuantizedRowQ8 {
    pub scales: Vec<f32>,
    pub quants: Vec<i8>,
}

/// Portable SIMD (`f32x8`) Q8 activation quantization (scales + `[-127, 127]` i8 quants).
#[optimize(speed)]
pub fn quantize_activation_q8_into(src: &[f32], scales: &mut Vec<f32>, quants: &mut Vec<i8>) {
    assert_eq!(src.len() % 32, 0);
    scales.clear();
    scales.reserve(src.len() / 32);
    quants.resize(src.len(), 0);
    let (lo, hi) = (f32x8::splat(-127.0), f32x8::splat(127.0));
    for (xs, dst) in src
        .as_chunks::<32>()
        .0
        .iter()
        .zip(quants.as_chunks_mut::<32>().0.iter_mut())
    {
        let (v0, v1, v2, v3) = (
            f32x8::from_slice(&xs[0..8]),
            f32x8::from_slice(&xs[8..16]),
            f32x8::from_slice(&xs[16..24]),
            f32x8::from_slice(&xs[24..32]),
        );
        let d = v0
            .abs()
            .simd_max(v1.abs())
            .simd_max(v2.abs().simd_max(v3.abs()))
            .reduce_max()
            / 127.0;
        scales.push(d);
        let id = f32x8::splat(if d != 0.0 { 1.0 / d } else { 0.0 });
        for (i, v) in [v0, v1, v2, v3].into_iter().enumerate() {
            (v * id)
                .round()
                .simd_clamp(lo, hi)
                .cast::<i8>()
                .copy_to_slice(&mut dst[i * 8..(i + 1) * 8]);
        }
    }
}

pub fn quantize_activation_q8(src: &[f32]) -> QuantizedRowQ8 {
    let (mut scales, mut quants) = (Vec::new(), Vec::new());
    quantize_activation_q8_into(src, &mut scales, &mut quants);
    QuantizedRowQ8 { scales, quants }
}

#[inline]
#[optimize(speed)]
pub fn dot_q8_0_row(w_row: &[u8], act_scales: &[f32], act_quants: &[i8]) -> f32 {
    let nb = act_scales.len();
    assert!(w_row.len() >= nb * 34 && act_quants.len() >= nb * 32);
    #[cfg(target_arch = "aarch64")]
    {
        #[cfg(not(screwtape_cranelift))]
        if cfg!(target_os = "macos") || std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { dot_q8_0_aarch64_sdot(w_row, act_scales, act_quants) };
        }
        return unsafe { dot_q8_0_aarch64_neon(w_row, act_scales, act_quants) };
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
        && std::arch::is_x86_feature_detected!("f16c")
    {
        return unsafe { dot_q8_0_x86_avx2(w_row, act_scales, act_quants) };
    }
    #[allow(unreachable_code)]
    dot_q8_0_scalar(w_row, act_scales, act_quants)
}

#[inline]
pub fn dot_q8_0_f32_exact(w_row: &[u8], x: &[f32]) -> f32 {
    assert!(x.len().is_multiple_of(32) && w_row.len() >= (x.len() / 32) * 34);
    let mut sum = 0.0f32;
    for (b, xs) in x.as_chunks::<32>().0.iter().enumerate() {
        let blk = &w_row[b * 34..(b + 1) * 34];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let acc: f32 = (0..32).map(|i| f32::from(blk[2 + i] as i8) * xs[i]).sum();
        sum += d * acc;
    }
    sum
}

/// 4-row-unrolled Q8_0 matvec over `n` rows using aarch64 `vdotq_s32` or x86_64 AVX2+FMA+F16C.
#[optimize(speed)]
pub fn matvec_q8_0_unrolled(
    w_q8: &[u8],
    act_scales: &[f32],
    act_quants: &[i8],
    bias: Option<&[f32]>,
    n: usize,
    k: usize,
    out: &mut [f32],
) {
    assert_eq!(k % 32, 0);
    let rb = (k / 32) * 34;
    assert!(w_q8.len() >= n * rb && out.len() >= n && act_scales.len() >= k / 32 && act_quants.len() >= k);
    let (act_scales, act_quants, mut ni) = (&act_scales[..k / 32], &act_quants[..k], 0usize);

    #[cfg(all(target_arch = "aarch64", not(screwtape_cranelift)))]
    if cfg!(target_os = "macos") || std::arch::is_aarch64_feature_detected!("dotprod") {
        while ni + 4 <= n {
            let sums = unsafe { dot_q8_0_4rows_sdot(w_q8.as_ptr().add(ni * rb), rb, act_scales, act_quants) };
            write_4_with_bias(&mut out[ni..ni + 4], sums, bias.map(|b| &b[ni..ni + 4]));
            ni += 4;
        }
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
        && std::arch::is_x86_feature_detected!("f16c")
    {
        while ni + 4 <= n {
            let sums = unsafe { dot_q8_0_4rows_avx2(w_q8.as_ptr().add(ni * rb), rb, act_scales, act_quants) };
            write_4_with_bias(&mut out[ni..ni + 4], sums, bias.map(|b| &b[ni..ni + 4]));
            ni += 4;
        }
    }
    while ni < n {
        out[ni] = dot_q8_0_row(&w_q8[ni * rb..(ni + 1) * rb], act_scales, act_quants) + bias.map_or(0.0, |b| b[ni]);
        ni += 1;
    }
}

#[inline(always)]
fn write_4_with_bias(dst: &mut [f32], sums: [f32; 4], bias: Option<&[f32]>) {
    if let Some(b) = bias {
        for i in 0..4 {
            dst[i] = sums[i] + b[i];
        }
    } else {
        dst[..4].copy_from_slice(&sums);
    }
}

#[cfg(all(target_arch = "aarch64", not(screwtape_cranelift)))]
#[target_feature(enable = "dotprod")]
#[optimize(speed)]
unsafe fn dot_q8_0_4rows_sdot(w_base: *const u8, rb: usize, act_scales: &[f32], act_quants: &[i8]) -> [f32; 4] {
    use std::arch::aarch64::{
        vcvtq_f32_s32, vdotq_s32, vdupq_n_f32, vdupq_n_s32, vfmaq_f32, vld1q_s8, vmulq_n_f32, vpaddq_s32,
        vsetq_lane_f32, vst1q_f32,
    };
    unsafe {
        let mut acc_f = vdupq_n_f32(0.0);
        let (mut p0, mut p1, mut p2, mut p3) = (w_base, w_base.add(rb), w_base.add(rb * 2), w_base.add(rb * 3));
        let mut a_ptr = act_quants.as_ptr();
        for &a_scale in act_scales {
            let (a0, a1) = (vld1q_s8(a_ptr), vld1q_s8(a_ptr.add(16)));
            let mut d_vec = vdupq_n_f32(f16_to_f32(u16::from_le_bytes([*p0, *p0.add(1)])));
            d_vec = vsetq_lane_f32(f16_to_f32(u16::from_le_bytes([*p1, *p1.add(1)])), d_vec, 1);
            d_vec = vsetq_lane_f32(f16_to_f32(u16::from_le_bytes([*p2, *p2.add(1)])), d_vec, 2);
            d_vec = vsetq_lane_f32(f16_to_f32(u16::from_le_bytes([*p3, *p3.add(1)])), d_vec, 3);
            let z = vdupq_n_s32(0);
            let c0 = vdotq_s32(
                vdotq_s32(z, vld1q_s8(p0.add(2).cast()), a0),
                vld1q_s8(p0.add(18).cast()),
                a1,
            );
            let c1 = vdotq_s32(
                vdotq_s32(z, vld1q_s8(p1.add(2).cast()), a0),
                vld1q_s8(p1.add(18).cast()),
                a1,
            );
            let c2 = vdotq_s32(
                vdotq_s32(z, vld1q_s8(p2.add(2).cast()), a0),
                vld1q_s8(p2.add(18).cast()),
                a1,
            );
            let c3 = vdotq_s32(
                vdotq_s32(z, vld1q_s8(p3.add(2).cast()), a0),
                vld1q_s8(p3.add(18).cast()),
                a1,
            );
            acc_f = vfmaq_f32(
                acc_f,
                vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(c0, c1), vpaddq_s32(c2, c3))),
                vmulq_n_f32(d_vec, a_scale),
            );
            (p0, p1, p2, p3, a_ptr) = (p0.add(34), p1.add(34), p2.add(34), p3.add(34), a_ptr.add(32));
        }
        let mut out = [0.0f32; 4];
        vst1q_f32(out.as_mut_ptr(), acc_f);
        out
    }
}

#[cfg(all(target_arch = "aarch64", not(screwtape_cranelift)))]
#[target_feature(enable = "dotprod")]
#[optimize(speed)]
unsafe fn dot_q8_0_aarch64_sdot(w_row: &[u8], act_scales: &[f32], act_quants: &[i8]) -> f32 {
    use std::arch::aarch64::{vaddvq_s32, vdotq_s32, vdupq_n_s32, vld1q_s8};
    unsafe {
        let (mut sum, mut w_ptr, mut a_ptr) = (0.0f32, w_row.as_ptr(), act_quants.as_ptr());
        for &a_scale in act_scales {
            let ws = f16_to_f32(u16::from_le_bytes([*w_ptr, *w_ptr.add(1)]));
            let c = vdotq_s32(vdupq_n_s32(0), vld1q_s8(w_ptr.add(2).cast()), vld1q_s8(a_ptr));
            let acc = vdotq_s32(c, vld1q_s8(w_ptr.add(18).cast()), vld1q_s8(a_ptr.add(16)));
            sum += (ws * a_scale) * (vaddvq_s32(acc) as f32);
            (w_ptr, a_ptr) = (w_ptr.add(34), a_ptr.add(32));
        }
        sum
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[optimize(speed)]
unsafe fn dot_q8_0_aarch64_neon(w_row: &[u8], act_scales: &[f32], act_quants: &[i8]) -> f32 {
    use std::arch::aarch64::{vaddvq_s32, vget_low_s8, vld1q_s8, vmull_high_s8, vmull_s8, vpadalq_s16, vpaddlq_s16};
    unsafe {
        let (mut sum, mut w_ptr, mut a_ptr) = (0.0f32, w_row.as_ptr(), act_quants.as_ptr());
        for &a_scale in act_scales {
            let ws = f16_to_f32(u16::from_le_bytes([*w_ptr, *w_ptr.add(1)]));
            let (w0, w1, a0, a1) = (
                vld1q_s8(w_ptr.add(2).cast()),
                vld1q_s8(w_ptr.add(18).cast()),
                vld1q_s8(a_ptr),
                vld1q_s8(a_ptr.add(16)),
            );
            let mut acc = vpaddlq_s16(vmull_s8(vget_low_s8(w0), vget_low_s8(a0)));
            acc = vpadalq_s16(acc, vmull_high_s8(w0, a0));
            acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(w1), vget_low_s8(a1)));
            acc = vpadalq_s16(acc, vmull_high_s8(w1, a1));
            sum += (ws * a_scale) * (vaddvq_s32(acc) as f32);
            (w_ptr, a_ptr) = (w_ptr.add(34), a_ptr.add(32));
        }
        sum
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let s4 = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    let shuf = _mm_movehdup_ps(s4);
    let s2 = _mm_add_ps(s4, shuf);
    _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehl_ps(shuf, s2)))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[optimize(speed)]
unsafe fn dot_q8_0_4rows_avx2(w_base: *const u8, rb: usize, act_scales: &[f32], act_quants: &[i8]) -> [f32; 4] {
    use std::arch::x86_64::*;
    unsafe {
        let ones16 = _mm256_set1_epi16(1);
        let (mut acc0, mut acc1, mut acc2, mut acc3) = (
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
        );
        let (mut p0, mut p1, mut p2, mut p3) = (w_base, w_base.add(rb), w_base.add(rb * 2), w_base.add(rb * 3));
        let mut a_ptr = act_quants.as_ptr();
        let dot_blk = |wp: *const u8, av: __m256i| -> __m256 {
            let wv = _mm256_loadu_si256(wp.add(2).cast());
            _mm256_cvtepi32_ps(_mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_abs_epi8(wv), _mm256_sign_epi8(av, wv)),
                ones16,
            ))
        };
        for &a_scale in act_scales {
            let av = _mm256_loadu_si256(a_ptr.cast());
            let h4 = _mm_setr_epi16(
                i16::from_le_bytes([*p0, *p0.add(1)]),
                i16::from_le_bytes([*p1, *p1.add(1)]),
                i16::from_le_bytes([*p2, *p2.add(1)]),
                i16::from_le_bytes([*p3, *p3.add(1)]),
                0,
                0,
                0,
                0,
            );
            let mut ds = [0.0f32; 4];
            _mm_storeu_ps(ds.as_mut_ptr(), _mm_mul_ps(_mm_cvtph_ps(h4), _mm_set1_ps(a_scale)));
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(ds[0]), dot_blk(p0, av), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(ds[1]), dot_blk(p1, av), acc1);
            acc2 = _mm256_fmadd_ps(_mm256_set1_ps(ds[2]), dot_blk(p2, av), acc2);
            acc3 = _mm256_fmadd_ps(_mm256_set1_ps(ds[3]), dot_blk(p3, av), acc3);
            (p0, p1, p2, p3, a_ptr) = (p0.add(34), p1.add(34), p2.add(34), p3.add(34), a_ptr.add(32));
        }
        [hsum256_ps(acc0), hsum256_ps(acc1), hsum256_ps(acc2), hsum256_ps(acc3)]
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[optimize(speed)]
unsafe fn dot_q8_0_x86_avx2(w_row: &[u8], act_scales: &[f32], act_quants: &[i8]) -> f32 {
    use std::arch::x86_64::*;
    unsafe {
        let (ones16, mut acc, mut wp, mut ap) = (
            _mm256_set1_epi16(1),
            _mm256_setzero_ps(),
            w_row.as_ptr(),
            act_quants.as_ptr(),
        );
        for &a_scale in act_scales {
            let d = f16_to_f32(u16::from_le_bytes([*wp, *wp.add(1)])) * a_scale;
            let (av, wv) = (_mm256_loadu_si256(ap.cast()), _mm256_loadu_si256(wp.add(2).cast()));
            let q = _mm256_cvtepi32_ps(_mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_abs_epi8(wv), _mm256_sign_epi8(av, wv)),
                ones16,
            ));
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d), q, acc);
            (wp, ap) = (wp.add(34), ap.add(32));
        }
        hsum256_ps(acc)
    }
}

#[allow(dead_code)]
#[inline]
fn dot_q8_0_scalar(w_row: &[u8], act_scales: &[f32], act_quants: &[i8]) -> f32 {
    let mut sum = 0.0f32;
    for (b, &a_scale) in act_scales.iter().enumerate() {
        let (blk, aq) = (&w_row[b * 34..(b + 1) * 34], &act_quants[b * 32..(b + 1) * 32]);
        let ws = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let acc: i32 = (0..32).map(|i| i32::from(blk[2 + i] as i8) * i32::from(aq[i])).sum();
        sum += (ws * a_scale) * (acc as f32);
    }
    sum
}

fn parallel_rows(
    m: usize,
    n: usize,
    threads: usize,
    min_ops: usize,
    ops: usize,
    out: &mut [f32],
    work: impl Fn(usize, &mut [f32]) + Sync,
) {
    if m == 0 || n == 0 {
        return;
    }
    if threads <= 1 || ops < min_ops || m < 2 {
        work(0, &mut out[..m * n]);
    } else {
        let per = m.div_ceil(threads);
        std::thread::scope(|s| {
            for (ci, chunk) in out[..m * n].chunks_mut(per * n).enumerate() {
                let w = &work;
                s.spawn(move || w(ci * per, chunk));
            }
        });
    }
}

#[allow(clippy::too_many_arguments)]
#[optimize(speed)]
pub fn matmul_q8_0_cpu(
    x: &[f32],
    w_q8: &[u8],
    bias: Option<&[f32]>,
    m: usize,
    n: usize,
    k: usize,
    out: &mut [f32],
    threads: usize,
) {
    if m == 0 || n == 0 {
        return;
    }
    assert_eq!(k % 32, 0);
    let (nb, rb) = (k / 32, (k / 32) * 34);
    assert!(w_q8.len() >= n * rb && x.len() >= m * k && out.len() >= m * n);
    if let Some(b) = bias {
        assert!(b.len() >= n);
    }
    let (mut all_s, mut all_q, mut tmp_s, mut tmp_q) = (
        vec![0.0f32; m * nb],
        vec![0i8; m * k],
        Vec::with_capacity(nb),
        Vec::with_capacity(k),
    );
    for row in 0..m {
        quantize_activation_q8_into(&x[row * k..(row + 1) * k], &mut tmp_s, &mut tmp_q);
        all_s[row * nb..(row + 1) * nb].copy_from_slice(&tmp_s);
        all_q[row * k..(row + 1) * k].copy_from_slice(&tmp_q);
    }
    if threads <= 1 || m * n * k < 2_000_000 {
        for mi in 0..m {
            matvec_q8_0_unrolled(
                w_q8,
                &all_s[mi * nb..(mi + 1) * nb],
                &all_q[mi * k..(mi + 1) * k],
                bias,
                n,
                k,
                &mut out[mi * n..(mi + 1) * n],
            );
        }
    } else if m >= threads {
        parallel_rows(m, n, threads, 0, 1, out, |m0, chunk| {
            for lm in 0..chunk.len() / n {
                let mi = m0 + lm;
                matvec_q8_0_unrolled(
                    w_q8,
                    &all_s[mi * nb..(mi + 1) * nb],
                    &all_q[mi * k..(mi + 1) * k],
                    bias,
                    n,
                    k,
                    &mut chunk[lm * n..(lm + 1) * n],
                );
            }
        });
    } else {
        let cols_per = n.div_ceil(threads).div_ceil(4) * 4;
        for mi in 0..m {
            let (ms, mq) = (&all_s[mi * nb..(mi + 1) * nb], &all_q[mi * k..(mi + 1) * k]);
            std::thread::scope(|s| {
                for (ci, yc) in out[mi * n..(mi + 1) * n].chunks_mut(cols_per).enumerate() {
                    let ns = ci * cols_per;
                    s.spawn(move || {
                        matvec_q8_0_unrolled(
                            &w_q8[ns * rb..(ns + yc.len()) * rb],
                            ms,
                            mq,
                            bias.map(|b| &b[ns..ns + yc.len()]),
                            yc.len(),
                            k,
                            yc,
                        )
                    });
                }
            });
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[optimize(speed)]
fn matmul_f32_cpu(
    x: &[f32],
    w_bytes: &[u8],
    bias: Option<&[f32]>,
    m: usize,
    n: usize,
    k: usize,
    out: &mut [f32],
    threads: usize,
) {
    let rb = k * 4;
    parallel_rows(m, n, threads, 262_144, m * n * k, out, |m0, chunk| {
        for lm in 0..chunk.len() / n {
            let (x_chunks, x_rem) = x[(m0 + lm) * k..(m0 + lm + 1) * k].as_chunks::<8>();
            for (ni, yv) in chunk[lm * n..(lm + 1) * n].iter_mut().enumerate() {
                let (w_chunks, w_rem) = w_bytes[ni * rb..(ni + 1) * rb].as_chunks::<32>();
                let mut acc_v = f32x8::splat(0.0);
                for (xc, wc) in x_chunks.iter().zip(w_chunks) {
                    let wf = wc.as_chunks::<4>().0;
                    let wv = f32x8::from_array(std::array::from_fn(|i| f32::from_le_bytes(wf[i])));
                    acc_v = f32x8::from_array(*xc).mul_add(wv, acc_v);
                }
                let mut acc = bias.map_or(0.0, |b| b[ni]) + acc_v.reduce_sum();
                for (&xi, &wb) in x_rem.iter().zip(w_rem.as_chunks::<4>().0) {
                    acc += xi * f32::from_le_bytes(wb);
                }
                *yv = acc;
            }
        }
    });
}

#[allow(clippy::too_many_arguments)]
pub fn matmul_f16_cpu(
    x: &[f32],
    w_bytes: &[u8],
    bias: Option<&[f32]>,
    m: usize,
    n: usize,
    k: usize,
    out: &mut [f32],
    threads: usize,
) {
    matmul_dense_cpu(x, w_bytes, bias, m, n, k, out, threads, 2, read_f16_le);
}

#[allow(clippy::too_many_arguments)]
#[optimize(speed)]
fn matmul_dense_cpu(
    x: &[f32],
    w_bytes: &[u8],
    bias: Option<&[f32]>,
    m: usize,
    n: usize,
    k: usize,
    out: &mut [f32],
    threads: usize,
    elem_bytes: usize,
    decode: fn(&[u8]) -> f32,
) {
    let rb = k * elem_bytes;
    parallel_rows(m, n, threads, 262_144, m * n * k, out, |m0, chunk| {
        for lm in 0..chunk.len() / n {
            let xr = &x[(m0 + lm) * k..(m0 + lm + 1) * k];
            for (ni, yv) in chunk[lm * n..(lm + 1) * n].iter_mut().enumerate() {
                let mut acc = bias.map_or(0.0, |b| b[ni]);
                for (&xi, wb) in xr.iter().zip(w_bytes[ni * rb..(ni + 1) * rb].chunks_exact(elem_bytes)) {
                    acc += xi * decode(wb);
                }
                *yv = acc;
            }
        }
    });
}

/// 128-byte Apple Silicon cache-line padded wrapper to prevent false sharing between atomics.
#[repr(align(128))]
struct CachePadded<T>(T);

struct DecodeJob {
    w_ptr: *const u8,
    b_ptr: *const f32,
    has_bias: bool,
    s_ptr: *const f32,
    s_len: usize,
    q_ptr: *const i8,
    q_len: usize,
    out_ptr: *mut f32,
    n: usize,
    k: usize,
}
impl Default for DecodeJob {
    fn default() -> Self {
        Self {
            w_ptr: std::ptr::null(),
            b_ptr: std::ptr::null(),
            has_bias: false,
            s_ptr: std::ptr::null(),
            s_len: 0,
            q_ptr: std::ptr::null(),
            q_len: 0,
            out_ptr: std::ptr::null_mut(),
            n: 0,
            k: 0,
        }
    }
}

/// Exclusive `!Sync` handle to a scoped `DecodeMatvecPool`, statically preventing concurrent `run_q8_0` races.
pub struct DecodeMatvecHandle<'a> {
    pool: &'a DecodeMatvecPool,
    _not_sync: PhantomData<*mut ()>,
}

/// Scoped zero-alloc atomic worker pool for low-latency multi-core transducer Q8_0 matvecs.
pub struct DecodeMatvecPool {
    n_threads: usize,
    epoch: CachePadded<AtomicUsize>,
    done: CachePadded<AtomicUsize>,
    stop: CachePadded<AtomicBool>,
    job: CachePadded<UnsafeCell<DecodeJob>>,
}
// SAFETY: `job` is written only by the single `&mut DecodeMatvecHandle` owner before incrementing
// `epoch` (Release), read-only by workers after observing `epoch` (Acquire), and `WaitWorkers`
// guarantees all workers finish before returning or unwinding.
unsafe impl Sync for DecodeMatvecPool {}

impl DecodeMatvecPool {
    pub fn with_scoped<R>(n_threads: usize, f: impl FnOnce(&mut DecodeMatvecHandle<'_>) -> R) -> R {
        let n_threads = n_threads.max(2);
        let pool = Self {
            n_threads,
            epoch: CachePadded(AtomicUsize::new(0)),
            done: CachePadded(AtomicUsize::new(0)),
            stop: CachePadded(AtomicBool::new(false)),
            job: CachePadded(UnsafeCell::new(DecodeJob::default())),
        };
        struct StopGuard<'a>(&'a DecodeMatvecPool);
        impl Drop for StopGuard<'_> {
            fn drop(&mut self) {
                self.0.stop.0.store(true, Ordering::Release);
                self.0.epoch.0.fetch_add(1, Ordering::Release);
            }
        }
        std::thread::scope(|s| {
            for wid in 1..n_threads {
                let p = &pool;
                s.spawn(move || {
                    let mut seen = 0usize;
                    loop {
                        while p.epoch.0.load(Ordering::Acquire) == seen {
                            std::hint::spin_loop();
                        }
                        seen = p.epoch.0.load(Ordering::Acquire);
                        if p.stop.0.load(Ordering::Acquire) {
                            break;
                        }
                        unsafe { p.exec_slice(wid) };
                        p.done.0.fetch_add(1, Ordering::Release);
                    }
                });
            }
            let _guard = StopGuard(&pool);
            let mut handle = DecodeMatvecHandle {
                pool: &pool,
                _not_sync: PhantomData,
            };
            f(&mut handle)
        })
    }

    unsafe fn exec_slice(&self, tid: usize) {
        unsafe {
            let j = &*self.job.0.get();
            let rows_per = j.n.div_ceil(self.n_threads).div_ceil(4) * 4;
            let (r0, r1) = ((tid * rows_per).min(j.n), (tid * rows_per + rows_per).min(j.n));
            if r0 >= r1 {
                return;
            }
            let (cnt, rb) = (r1 - r0, (j.k / 32) * 34);
            let w_sub = std::slice::from_raw_parts(j.w_ptr.add(r0 * rb), cnt * rb);
            let scales = std::slice::from_raw_parts(j.s_ptr, j.s_len);
            let quants = std::slice::from_raw_parts(j.q_ptr, j.q_len);
            let b_sub = j.has_bias.then(|| std::slice::from_raw_parts(j.b_ptr.add(r0), cnt));
            let out_sub = std::slice::from_raw_parts_mut(j.out_ptr.add(r0), cnt);
            matvec_q8_0_unrolled(w_sub, scales, quants, b_sub, cnt, j.k, out_sub);
        }
    }
}

impl DecodeMatvecHandle<'_> {
    #[allow(clippy::too_many_arguments)]
    #[optimize(speed)]
    pub fn run_q8_0(
        &mut self,
        w: &[u8],
        scales: &[f32],
        quants: &[i8],
        bias: Option<&[f32]>,
        n: usize,
        k: usize,
        out: &mut [f32],
    ) {
        if n == 0 {
            return;
        }
        let rb = (k / 32) * 34;
        assert!(
            k.is_multiple_of(32) && w.len() >= n * rb && out.len() >= n && scales.len() >= k / 32 && quants.len() >= k
        );
        if let Some(b) = bias {
            assert!(b.len() >= n);
        }
        let p = self.pool;
        unsafe {
            *p.job.0.get() = DecodeJob {
                w_ptr: w.as_ptr(),
                b_ptr: bias.map_or(std::ptr::null(), <[f32]>::as_ptr),
                has_bias: bias.is_some(),
                s_ptr: scales.as_ptr(),
                s_len: scales.len(),
                q_ptr: quants.as_ptr(),
                q_len: quants.len(),
                out_ptr: out.as_mut_ptr(),
                n,
                k,
            };
        }
        struct WaitWorkers<'a>(&'a DecodeMatvecPool);
        impl Drop for WaitWorkers<'_> {
            fn drop(&mut self) {
                while self.0.done.0.load(Ordering::Acquire) < self.0.n_threads - 1 {
                    std::hint::spin_loop();
                }
            }
        }
        p.done.0.store(0, Ordering::Relaxed);
        p.epoch.0.fetch_add(1, Ordering::Release);
        let _wait = WaitWorkers(p);
        unsafe { p.exec_slice(0) };
    }
}
