//! Exact NeMo log-mel spectrogram frontend (16 kHz, pre-emphasis 0.97, centered Hann window,
//! 512-pt two-frame-packed real radix-2 FFT, 400 win, 160 hop, Slaney mel filterbank).
//! Optimized with interior fast-path slicing, `std::simd` mel dot & sequential normalization,
//! and multi-threaded frame evaluation for long clips.

use crate::error::{Error, Result};
use std::f32::consts::PI;
use std::simd::StdFloat;
use std::simd::prelude::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MelNormalize {
    PerFeature,
    None,
}

#[derive(Debug, Clone)]
pub struct MelConfig {
    pub sample_rate: u32,
    pub n_fft: usize,
    pub win_length: usize,
    pub hop_length: usize,
    pub n_mels: usize,
    pub preemph: f32,
    pub log_zero_guard: f32,
    pub normalize: MelNormalize,
    pub f_min: f32,
    pub f_max: f32,
    pub periodic_window: bool,
}

impl Default for MelConfig {
    fn default() -> Self {
        Self {
            sample_rate: 16_000,
            n_fft: 512,
            win_length: 400,
            hop_length: 160,
            n_mels: 128,
            preemph: 0.97,
            log_zero_guard: 5.960_464_5e-8,
            normalize: MelNormalize::PerFeature,
            f_min: 0.0,
            f_max: 8_000.0,
            periodic_window: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct MelSpectrogram {
    pub data: Vec<f32>,
    pub n_frames: usize,
    pub valid_frames: usize,
    pub n_mels: usize,
}

struct MelFilterRow {
    start_bin: usize,
    weights: Vec<f32>,
}

pub struct MelFrontend {
    pub cfg: MelConfig,
    window: Vec<f32>,
    filters: Vec<MelFilterRow>,
    bit_rev: Vec<usize>,
    stage_tw: Vec<(Vec<f32>, Vec<f32>)>,
}

impl MelFrontend {
    pub fn new(cfg: MelConfig) -> Result<Self> {
        if !cfg.n_fft.is_power_of_two()
            || cfg.n_fft < 16
            || cfg.win_length > cfg.n_fft
            || cfg.hop_length == 0
            || cfg.n_mels == 0
        {
            return Err(Error::Model("invalid mel frontend geometry".into()));
        }
        let mut window = vec![0.0f32; cfg.n_fft];
        let pad_left = (cfg.n_fft - cfg.win_length) / 2;
        let denom = if cfg.periodic_window {
            cfg.win_length
        } else {
            cfg.win_length.saturating_sub(1).max(1)
        } as f64;
        for i in 0..cfg.win_length {
            window[pad_left + i] = (0.5 * (1.0 - (2.0 * std::f64::consts::PI * (i as f64) / denom).cos())) as f32;
        }
        let filters = build_slaney_filterbank(cfg.sample_rate, cfg.n_fft, cfg.n_mels, cfg.f_min, cfg.f_max);
        let log2_n = cfg.n_fft.trailing_zeros();
        let bit_rev = (0..cfg.n_fft)
            .map(|i| i.reverse_bits() >> (usize::BITS - log2_n))
            .collect();

        let mut stage_tw = Vec::with_capacity(log2_n as usize);
        let mut size = 2usize;
        while size <= cfg.n_fft {
            let half = size / 2;
            let (mut wr, mut wi) = (Vec::with_capacity(half), Vec::with_capacity(half));
            for j in 0..half {
                let a = -2.0 * PI * (j as f32) / (size as f32);
                wr.push(a.cos());
                wi.push(a.sin());
            }
            stage_tw.push((wr, wi));
            size <<= 1;
        }
        Ok(Self {
            cfg,
            window,
            filters,
            bit_rev,
            stage_tw,
        })
    }

    #[optimize(speed)]
    pub fn compute(&self, audio: &[f32]) -> MelSpectrogram {
        let n_mels = self.cfg.n_mels;
        if audio.is_empty() {
            return MelSpectrogram {
                data: Vec::new(),
                n_frames: 0,
                valid_frames: 0,
                n_mels,
            };
        }

        let mut pre = Vec::with_capacity(audio.len());
        pre.push(audio[0]);
        let pe = self.cfg.preemph;
        for &[prev, cur] in audio.array_windows::<2>() {
            pre.push(cur - pe * prev);
        }

        let hop = self.cfg.hop_length;
        let n_frames = 1 + audio.len() / hop;
        let valid_frames = (audio.len() / hop).min(n_frames);
        let mut mel_out = vec![0.0f32; n_frames * n_mels];

        if valid_frames >= 256 {
            let n_threads = 4usize;
            let pairs_per = valid_frames.div_ceil(2).div_ceil(n_threads);
            let frames_per = pairs_per * 2;
            std::thread::scope(|s| {
                for (ci, chunk) in mel_out[..valid_frames * n_mels]
                    .chunks_mut(frames_per * n_mels)
                    .enumerate()
                {
                    let t_start = ci * frames_per;
                    let pre_ref = &pre;
                    s.spawn(move || self.compute_frame_range(pre_ref, t_start, chunk));
                }
            });
        } else {
            self.compute_frame_range(&pre, 0, &mut mel_out[..valid_frames * n_mels]);
        }

        // Sequential `f`-outer PerFeature normalization (L1-friendly across all `n_mels`).
        if self.cfg.normalize == MelNormalize::PerFeature && valid_frames > 0 {
            let inv_n = 1.0f64 / (valid_frames as f64);
            let denom = valid_frames.saturating_sub(1).max(1) as f64;
            let mut sums = vec![0.0f64; n_mels];
            for row in mel_out[..valid_frames * n_mels].chunks_exact(n_mels) {
                for (s, &v) in sums.iter_mut().zip(row) {
                    *s += f64::from(v);
                }
            }
            let means: Vec<f64> = sums.iter().map(|&s| s * inv_n).collect();
            let mut vars = vec![0.0f64; n_mels];
            for row in mel_out[..valid_frames * n_mels].chunks_exact(n_mels) {
                for ((v_acc, &mean), &val) in vars.iter_mut().zip(&means).zip(row) {
                    let d = f64::from(val) - mean;
                    *v_acc += d * d;
                }
            }
            let means_f: Vec<f32> = means.iter().map(|&m| m as f32).collect();
            let inv_stds: Vec<f32> = vars
                .iter()
                .map(|&v| (1.0 / ((v / denom).sqrt() + 1e-5)) as f32)
                .collect();
            for row in mel_out[..valid_frames * n_mels].chunks_exact_mut(n_mels) {
                let (r8, r_tail) = row.as_chunks_mut::<8>();
                let (m8, m_tail) = means_f.as_chunks::<8>();
                let (s8, s_tail) = inv_stds.as_chunks::<8>();
                for ((rc, &mc), &sc) in r8.iter_mut().zip(m8).zip(s8) {
                    let v = (f32x8::from_array(*rc) - f32x8::from_array(mc)) * f32x8::from_array(sc);
                    *rc = v.to_array();
                }
                for ((r, &m), &s) in r_tail.iter_mut().zip(m_tail).zip(s_tail) {
                    *r = (*r - m) * s;
                }
            }
        }
        mel_out[valid_frames * n_mels..].fill(0.0);
        MelSpectrogram {
            data: mel_out,
            n_frames,
            valid_frames,
            n_mels,
        }
    }

    #[optimize(speed)]
    fn compute_frame_range(&self, pre: &[f32], t_start: usize, out: &mut [f32]) {
        let (n_fft, hop, n_mels) = (self.cfg.n_fft, self.cfg.hop_length, self.cfg.n_mels);
        let (pad, half_fft, n_bins) = (n_fft / 2, n_fft / 2, n_fft / 2 + 1);
        let count = out.len() / n_mels;
        let (mut re, mut im) = (vec![0.0f32; n_fft], vec![0.0f32; n_fft]);
        let (mut pow0, mut pow1) = (vec![0.0f32; n_bins], vec![0.0f32; n_bins]);
        let (guard, len_i) = (self.cfg.log_zero_guard, pre.len() as isize);

        // Pack 2 real frames into (re, im) of ONE complex FFT -> 2x fewer FFTs!
        let mut lt = 0usize;
        while lt < count {
            let t = t_start + lt;
            let has_second = lt + 1 < count;
            let s0 = (t * hop) as isize - pad as isize;
            if has_second {
                let s1 = ((t + 1) * hop) as isize - pad as isize;
                if s0 >= 0 && (s1 as usize) + n_fft <= pre.len() {
                    // Interior fast path: direct contiguous slice indexing, zero modulo!
                    let p0 = &pre[s0 as usize..s0 as usize + n_fft];
                    let p1 = &pre[s1 as usize..s1 as usize + n_fft];
                    for i in 0..n_fft {
                        let rev = self.bit_rev[i];
                        let w = self.window[i];
                        re[rev] = p0[i] * w;
                        im[rev] = p1[i] * w;
                    }
                } else {
                    for i in 0..n_fft {
                        let rev = self.bit_rev[i];
                        let w = self.window[i];
                        re[rev] = pre[reflect_index(s0 + i as isize, len_i)] * w;
                        im[rev] = pre[reflect_index(s1 + i as isize, len_i)] * w;
                    }
                }
            } else if s0 >= 0 && (s0 as usize) + n_fft <= pre.len() {
                let p0 = &pre[s0 as usize..s0 as usize + n_fft];
                for i in 0..n_fft {
                    let rev = self.bit_rev[i];
                    re[rev] = p0[i] * self.window[i];
                    im[rev] = 0.0;
                }
            } else {
                for i in 0..n_fft {
                    let rev = self.bit_rev[i];
                    re[rev] = pre[reflect_index(s0 + i as isize, len_i)] * self.window[i];
                    im[rev] = 0.0;
                }
            }

            self.fft_in_place(&mut re, &mut im);

            if has_second {
                pow0[0] = re[0] * re[0];
                pow1[0] = im[0] * im[0];
                pow0[half_fft] = re[half_fft] * re[half_fft];
                pow1[half_fft] = im[half_fft] * im[half_fft];
                for k in 1..half_fft {
                    let nk = n_fft - k;
                    let (rk, ik, rnk, ink) = (re[k], im[k], re[nk], im[nk]);
                    let (x0r, x0i) = (0.5 * (rk + rnk), 0.5 * (ik - ink));
                    let (x1r, x1i) = (0.5 * (ik + ink), 0.5 * (rnk - rk));
                    pow0[k] = x0r * x0r + x0i * x0i;
                    pow1[k] = x1r * x1r + x1i * x1i;
                }
                self.apply_mel_row(&pow0, guard, &mut out[lt * n_mels..(lt + 1) * n_mels]);
                self.apply_mel_row(&pow1, guard, &mut out[(lt + 1) * n_mels..(lt + 2) * n_mels]);
                lt += 2;
            } else {
                for k in 0..n_bins {
                    pow0[k] = re[k] * re[k] + im[k] * im[k];
                }
                self.apply_mel_row(&pow0, guard, &mut out[lt * n_mels..(lt + 1) * n_mels]);
                lt += 1;
            }
        }
    }

    #[inline]
    #[optimize(speed)]
    fn apply_mel_row(&self, power: &[f32], guard: f32, row: &mut [f32]) {
        for (dst, filt) in row.iter_mut().zip(&self.filters) {
            let p = &power[filt.start_bin..filt.start_bin + filt.weights.len()];
            let (p8, p_rem) = p.as_chunks::<8>();
            let (w8, w_rem) = filt.weights.as_chunks::<8>();
            let mut acc_v = f32x8::splat(0.0);
            for (pc, wc) in p8.iter().zip(w8) {
                acc_v = f32x8::from_array(*pc).mul_add(f32x8::from_array(*wc), acc_v);
            }
            let mut sum = acc_v.reduce_sum();
            for (&pv, &wv) in p_rem.iter().zip(w_rem) {
                sum += pv * wv;
            }
            *dst = (sum + guard).ln();
        }
    }

    #[inline]
    #[optimize(speed)]
    fn fft_in_place(&self, re: &mut [f32], im: &mut [f32]) {
        let n = self.cfg.n_fft;
        for (stage_idx, (wr_s, wi_s)) in self.stage_tw.iter().enumerate() {
            let half = 1usize << stage_idx;
            let size = half << 1;
            let mut start = 0usize;
            while start < n {
                for j in 0..half {
                    let (wr, wi) = (wr_s[j], wi_s[j]);
                    let a = start + j;
                    let b = a + half;
                    let (rb, ib) = (re[b], im[b]);
                    let tr = wr * rb - wi * ib;
                    let ti = wr * ib + wi * rb;
                    let (ra, ia) = (re[a], im[a]);
                    re[b] = ra - tr;
                    im[b] = ia - ti;
                    re[a] = ra + tr;
                    im[a] = ia + ti;
                }
                start += size;
            }
        }
    }
}

pub fn fft_real_power_spectrum(frame: &[f32]) -> Vec<f32> {
    let n = frame.len();
    let log2_n = n.trailing_zeros();
    let (mut re, mut im) = (vec![0.0f32; n], vec![0.0f32; n]);
    for (i, &x) in frame.iter().enumerate() {
        re[i.reverse_bits() >> (usize::BITS - log2_n)] = x;
    }
    let mut size = 2usize;
    while size <= n {
        let (half, step) = (size / 2, -2.0 * PI / (size as f32));
        for start in (0..n).step_by(size) {
            for j in 0..half {
                let (wr, wi) = ((step * j as f32).cos(), (step * j as f32).sin());
                let (a, b) = (start + j, start + j + half);
                let (tr, ti) = (wr * re[b] - wi * im[b], wr * im[b] + wi * re[b]);
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
            }
        }
        size <<= 1;
    }
    (0..=n / 2).map(|k| re[k] * re[k] + im[k] * im[k]).collect()
}

#[inline]
fn reflect_index(mut idx: isize, len: isize) -> usize {
    if len <= 1 {
        return 0;
    }
    let period = 2 * (len - 1);
    idx = idx.rem_euclid(period);
    (if idx >= len { period - idx } else { idx }) as usize
}

fn hz_to_mel_slaney(f: f64) -> f64 {
    if f >= 1000.0 {
        15.0 + (f / 1000.0).ln() / ((6.4f64).ln() / 27.0)
    } else {
        f / (200.0 / 3.0)
    }
}

fn mel_to_hz_slaney(m: f64) -> f64 {
    if m >= 15.0 {
        1000.0 * (((6.4f64).ln() / 27.0) * (m - 15.0)).exp()
    } else {
        m * (200.0 / 3.0)
    }
}

fn build_slaney_filterbank(sr: u32, n_fft: usize, n_mels: usize, f_min: f32, f_max: f32) -> Vec<MelFilterRow> {
    let (n_bins, sr_f) = (n_fft / 2 + 1, f64::from(sr));
    let f_hi = if f_max <= 0.0 { sr_f * 0.5 } else { f64::from(f_max) };
    let (m_min, m_max, n_pts) = (hz_to_mel_slaney(f64::from(f_min)), hz_to_mel_slaney(f_hi), n_mels + 2);
    let mel_f: Vec<f64> = (0..n_pts)
        .map(|i| mel_to_hz_slaney(m_min + (m_max - m_min) * (i as f64) / ((n_pts - 1) as f64)))
        .collect();
    let fft_f: Vec<f64> = (0..n_bins).map(|k| (k as f64) * sr_f / (n_fft as f64)).collect();

    (0..n_mels)
        .map(|m| {
            let (fl, fc, fr) = (mel_f[m], mel_f[m + 1], mel_f[m + 2]);
            let (enorm, dl, dr) = (2.0 / (fr - fl), (fc - fl).max(1e-12), (fr - fc).max(1e-12));
            let (mut s, mut e, mut dense) = (n_bins, 0, vec![0.0f32; n_bins]);
            for (k, &fk) in fft_f.iter().enumerate() {
                let w = ((fk - fl) / dl).min((fr - fk) / dr).max(0.0) * enorm;
                if w > 0.0 {
                    dense[k] = w as f32;
                    if s == n_bins {
                        s = k;
                    }
                    e = k + 1;
                }
            }
            if s < e {
                MelFilterRow {
                    start_bin: s,
                    weights: dense[s..e].to_vec(),
                }
            } else {
                MelFilterRow {
                    start_bin: 0,
                    weights: Vec::new(),
                }
            }
        })
        .collect()
}
