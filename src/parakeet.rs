//! Parakeet FastConformer encoder + RNN-T / TDT / CTC greedy decoder.
//! Single-command-buffer Metal execution (pre_encode + GPU rel-pos + 24 Conformer blocks + joint.enc)
//! + lazy on-demand `pred.embed` rows + cache-line-padded multi-core SIMD transducer decode.

use crate::accel::{BackendKind, ComputeContext, DecodeMatvecHandle, DecodeMatvecPool};
use crate::error::{Error, Result};
use crate::gguf::{GgmlType, GgufFile, TensorView};
use crate::mel::{MelConfig, MelFrontend, MelNormalize, MelSpectrogram};
use std::hint::{likely, unlikely};
#[cfg(target_os = "macos")]
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeadKind {
    Tdt,
    Rnnt,
    Ctc,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConvNormType {
    BatchNorm,
    LayerNorm,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttContextStyle {
    Regular,
    ChunkedLimited,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JointActivation {
    Relu,
    Sigmoid,
    Tanh,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct ParakeetHparams {
    pub variant: String,
    pub head_kind: HeadKind,
    pub mel: MelConfig,
    pub n_layers: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub d_ff: usize,
    pub conv_kernel_size: usize,
    pub subsampling_factor: usize,
    pub subsampling_channels: usize,
    pub use_bias: bool,
    pub xscaling: bool,
    pub conv_norm_type: ConvNormType,
    pub att_context_style: AttContextStyle,
    pub att_context_left: isize,
    pub att_context_right: isize,
    pub conv_context_left: isize,
    pub conv_context_right: isize,
    pub pred_hidden: usize,
    pub pred_n_layers: usize,
    pub joint_hidden: usize,
    pub joint_activation: JointActivation,
    pub tdt_durations: Vec<usize>,
    pub tdt_max_symbols: usize,
    pub tdt_global_budget: bool,
    pub vocab: Vec<String>,
    pub blank_id: usize,
}

impl ParakeetHparams {
    pub fn from_gguf(g: &GgufFile) -> Result<Self> {
        let u = |ks: &[&str], def: usize| ks.iter().find_map(|k| g.get_usize(k)).unwrap_or(def);
        let f = |ks: &[&str], def: f32| ks.iter().find_map(|k| g.get_f32(k)).unwrap_or(def);
        let i = |k: &str, def: isize| g.get_i64(k).map_or(def, |v| v as isize);

        let variant = g
            .get_str("stt.variant")
            .or_else(|| g.get_str("general.name"))
            .unwrap_or("parakeet")
            .to_string();
        let head_kind = match g.get_str("stt.parakeet.head_kind") {
            Some("rnnt") => HeadKind::Rnnt,
            Some("ctc") => HeadKind::Ctc,
            Some("tdt") => HeadKind::Tdt,
            None if g.tensor_opt("head.ctc.weight").is_some()
                && g.tensor_opt("joint.out.weight").is_none()
                && g.tensor_opt("joint.joint_net.2.weight").is_none() =>
            {
                HeadKind::Ctc
            }
            None if g.get_i32_array("stt.parakeet.tdt.durations").is_some() => HeadKind::Tdt,
            None => HeadKind::Rnnt,
            Some(other) => return Err(Error::Model(format!("unsupported stt.parakeet.head_kind={other}"))),
        };
        let sample_rate = u(&["stt.frontend.sample_rate"], 16_000) as u32;
        let mel = MelConfig {
            sample_rate,
            n_fft: u(&["stt.frontend.n_fft"], 512),
            win_length: u(&["stt.frontend.win_length", "stt.frontend.window_size"], 400),
            hop_length: u(&["stt.frontend.hop_length"], 160),
            n_mels: u(&["stt.frontend.num_mels", "stt.frontend.n_mels"], 128),
            preemph: f(
                &[
                    "stt.frontend.pre_emphasis",
                    "stt.frontend.preemph",
                    "stt.frontend.preemphasis",
                ],
                0.97,
            ),
            log_zero_guard: f(&["stt.frontend.log_zero_guard"], 5.960_464_5e-8),
            normalize: if matches!(g.get_str("stt.frontend.normalize"), Some("none" | "NA")) {
                MelNormalize::None
            } else {
                MelNormalize::PerFeature
            },
            f_min: f(&["stt.frontend.f_min"], 0.0),
            f_max: f(&["stt.frontend.f_max"], sample_rate as f32 * 0.5),
            periodic_window: matches!(
                g.get_str("stt.frontend.window"),
                Some("hann_periodic" | "periodic_hann")
            ),
        };
        let (d_model, n_heads) = (
            u(&["stt.parakeet.encoder.d_model"], 1024),
            u(&["stt.parakeet.encoder.n_heads"], 8),
        );
        if d_model == 0 || n_heads == 0 || !d_model.is_multiple_of(n_heads) {
            return Err(Error::Model(format!(
                "invalid encoder dims d_model={d_model} n_heads={n_heads}"
            )));
        }
        let d_ff = u(
            &["stt.parakeet.encoder.d_ff"],
            d_model * u(&["stt.parakeet.encoder.ff_expansion_factor"], 4),
        );
        let (att_left, att_right) = (
            i("stt.parakeet.encoder.att_context_left", -1),
            i("stt.parakeet.encoder.att_context_right", -1),
        );
        let att_context_style = match g.get_str("stt.parakeet.encoder.att_context_style") {
            Some("chunked_limited") if att_right >= 0 => AttContextStyle::ChunkedLimited,
            _ => AttContextStyle::Regular,
        };
        let tdt_durations: Vec<usize> = g
            .get_i32_array("stt.parakeet.tdt.durations")
            .map(|v| v.into_iter().map(|d| d.max(0) as usize).collect())
            .unwrap_or_else(|| {
                if head_kind == HeadKind::Tdt {
                    vec![0, 1, 2, 3, 4]
                } else {
                    Vec::new()
                }
            });
        let vocab = g.get_str_array("tokenizer.ggml.tokens").unwrap_or_default();
        let blank_id = u(&["tokenizer.ggml.blank_token_id"], vocab.len().saturating_sub(1));
        Ok(Self {
            variant,
            head_kind,
            mel,
            d_model,
            n_heads,
            d_ff,
            n_layers: u(&["stt.parakeet.encoder.n_layers"], 24),
            conv_kernel_size: u(
                &[
                    "stt.parakeet.encoder.conv_kernel",
                    "stt.parakeet.encoder.conv_kernel_size",
                ],
                9,
            ),
            subsampling_factor: u(&["stt.parakeet.encoder.subsampling_factor"], 8),
            subsampling_channels: u(&["stt.parakeet.encoder.subsampling_channels"], 256),
            use_bias: g
                .get_bool("stt.parakeet.encoder.use_bias")
                .unwrap_or_else(|| g.tensor_opt("enc.blocks.0.ff1.linear1.bias").is_some()),
            xscaling: g.get_bool("stt.parakeet.encoder.xscaling").unwrap_or(true),
            conv_norm_type: if g.get_str("stt.parakeet.encoder.conv_norm_type") == Some("layer_norm") {
                ConvNormType::LayerNorm
            } else {
                ConvNormType::BatchNorm
            },
            att_context_style,
            att_context_left: att_left,
            att_context_right: att_right,
            conv_context_left: i("stt.parakeet.encoder.conv_context_left", -1),
            conv_context_right: i("stt.parakeet.encoder.conv_context_right", -1),
            pred_hidden: u(&["stt.parakeet.predictor.hidden"], 640),
            pred_n_layers: u(&["stt.parakeet.predictor.n_layers"], 2),
            joint_hidden: u(&["stt.parakeet.joint.hidden"], 640),
            joint_activation: match g.get_str("stt.parakeet.joint.activation") {
                Some("sigmoid") => JointActivation::Sigmoid,
                Some("tanh") => JointActivation::Tanh,
                _ => JointActivation::Relu,
            },
            tdt_durations,
            tdt_max_symbols: u(&["stt.parakeet.tdt.max_symbols"], 10),
            tdt_global_budget: g.get_str("stt.parakeet.tdt.symbol_budget") == Some("global"),
            vocab,
            blank_id,
        })
    }
}

#[derive(Debug, Clone)]
pub struct EmittedToken {
    pub id: usize,
    #[expect(dead_code)]
    pub frame: usize,
}
#[derive(Debug, Clone)]
pub struct TranscribeResult {
    pub text: String,
    #[expect(dead_code)]
    pub tokens: Vec<EmittedToken>,
    pub mel_ms: f64,
    pub encode_ms: f64,
    pub decode_ms: f64,
    pub t_mel: usize,
    pub t_enc: usize,
}

#[derive(Clone, Copy)]
struct WeightRef {
    idx: usize,
    offset: usize,
    dtype: GgmlType,
}
struct F32Ref {
    vals: Vec<f32>,
    #[cfg(target_os = "macos")]
    mmap_off: Option<usize>,
}
impl F32Ref {
    fn slice(&self) -> &[f32] {
        &self.vals
    }
}
fn opt_s(r: &Option<F32Ref>) -> Option<&[f32]> {
    r.as_ref().map(F32Ref::slice)
}

struct LnWeights {
    w: F32Ref,
    b: F32Ref,
}
struct FfnW {
    norm: LnWeights,
    w1: WeightRef,
    b1: Option<F32Ref>,
    w2: WeightRef,
    b2: Option<F32Ref>,
}
enum ConvNormCache {
    FusedBn { scale: Vec<f32>, shift: Vec<f32> },
    LayerNorm(LnWeights),
}

struct BlockCache {
    ff: [FfnW; 2],
    norm_attn: LnWeights,
    qkv_w: [WeightRef; 3],
    qkv_b: [Option<F32Ref>; 3],
    attn_wp: WeightRef,
    attn_wo: WeightRef,
    attn_bo: Option<F32Ref>,
    pos_bias: [F32Ref; 2],
    norm_conv: LnWeights,
    conv_pw1: WeightRef,
    conv_pw1_b: Option<F32Ref>,
    conv_dw_w: Vec<f32>,
    conv_dw_b: Option<F32Ref>,
    conv_norm: ConvNormCache,
    conv_pw2: WeightRef,
    conv_pw2_b: Option<F32Ref>,
    norm_out: LnWeights,
}
struct PreEncodeCache {
    conv_w: [F32Ref; 5],
    conv_b: [F32Ref; 5],
    out_w: WeightRef,
    out_b: Option<F32Ref>,
}
struct LstmLayerIdx {
    wx: usize,
    wh: usize,
    bias: Vec<f32>,
}
struct TransducerCache {
    embed_idx: usize,
    lstms: Vec<LstmLayerIdx>,
    j_enc_w: WeightRef,
    j_enc_b: Option<F32Ref>,
    j_pred_idx: usize,
    j_pred_b: Vec<f32>,
    j_out_idx: usize,
    j_out_b: Vec<f32>,
}
struct ModelCache {
    pre: PreEncodeCache,
    blocks: Vec<BlockCache>,
    transducer: Option<TransducerCache>,
    ctc_idx: Option<usize>,
    ctc_b: Option<Vec<f32>>,
}

#[cfg(target_os = "macos")]
#[derive(Clone, Copy)]
struct GpuSlice {
    in_weights: bool,
    offset: usize,
}
#[cfg(target_os = "macos")]
type LnGpu = (GpuSlice, GpuSlice);
#[cfg(target_os = "macos")]
struct FfnGpu {
    norm: LnGpu,
    b1: Option<GpuSlice>,
    b2: Option<GpuSlice>,
}
#[cfg(target_os = "macos")]
struct BlockGpuOffsets {
    ff: [FfnGpu; 2],
    norm_attn: LnGpu,
    qkv_b: [Option<GpuSlice>; 3],
    attn_bo: Option<GpuSlice>,
    pos_bias: [GpuSlice; 2],
    norm_conv: LnGpu,
    conv_pw1_b: Option<GpuSlice>,
    conv_dw_w: GpuSlice,
    conv_dw_b: Option<GpuSlice>,
    conv_bn: Option<LnGpu>,
    conv_ln: Option<LnGpu>,
    conv_pw2_b: Option<GpuSlice>,
    norm_out: LnGpu,
}
#[cfg(target_os = "macos")]
struct PreGpuOffsets {
    conv_w: [GpuSlice; 5],
    conv_b: [GpuSlice; 5],
    out_b: Option<GpuSlice>,
    j_enc_b: Option<GpuSlice>,
}
#[cfg(target_os = "macos")]
struct MetalEncoderState {
    weights_buf: crate::metal::MetalBuffer,
    aux_buf: crate::metal::MetalBuffer,
    pre: PreGpuOffsets,
    blocks: Vec<BlockGpuOffsets>,
    workspace: Mutex<Option<crate::metal::EncoderGpuWorkspace>>,
}
#[cfg(target_os = "macos")]
impl MetalEncoderState {
    #[inline]
    fn res(&self, s: GpuSlice) -> crate::metal::BufSlice<'_> {
        if s.in_weights {
            (&self.weights_buf, s.offset)
        } else {
            (&self.aux_buf, s.offset)
        }
    }
    #[inline]
    fn res_opt(&self, s: Option<GpuSlice>) -> Option<crate::metal::BufSlice<'_>> {
        s.map(|sl| self.res(sl))
    }
}

pub struct ParakeetModel {
    pub gguf: GgufFile,
    pub hp: ParakeetHparams,
    pub mel_frontend: MelFrontend,
    cache: ModelCache,
    #[cfg(target_os = "macos")]
    metal_state: OnceLock<Option<MetalEncoderState>>,
}

impl ParakeetModel {
    pub fn from_gguf(gguf: GgufFile) -> Result<Self> {
        let hp = ParakeetHparams::from_gguf(&gguf)?;
        let mel_frontend = MelFrontend::new(hp.mel.clone())?;
        let cache = build_model_cache(&gguf, &hp)?;
        Ok(Self {
            gguf,
            hp,
            mel_frontend,
            cache,
            #[cfg(target_os = "macos")]
            metal_state: OnceLock::new(),
        })
    }

    #[cfg(target_os = "macos")]
    fn metal_state(&self, ctx: &ComputeContext) -> Option<&MetalEncoderState> {
        let dev = ctx.metal.as_ref()?;
        self.metal_state
            .get_or_init(|| init_metal_encoder_state(&self.gguf, &self.hp, &self.cache, dev).ok())
            .as_ref()
    }
    #[cfg(target_os = "macos")]
    fn resident_weights<'a>(&'a self, ctx: &ComputeContext) -> Option<&'a crate::metal::MetalBuffer> {
        self.metal_state(ctx).map(|s| &s.weights_buf)
    }
    #[cfg(not(target_os = "macos"))]
    fn resident_weights(&self, _ctx: &ComputeContext) -> Option<&()> {
        None
    }

    pub fn transcribe(&self, audio_16k: &[f32], ctx: &ComputeContext) -> Result<TranscribeResult> {
        let timed_mel = || {
            let t = Instant::now();
            (self.mel_frontend.compute(audio_16k), t.elapsed().as_secs_f64() * 1000.0)
        };
        #[cfg(target_os = "macos")]
        let (mel, mel_ms) = if ctx.threads > 1
            && ctx.backend == BackendKind::Metal
            && ctx.metal.is_some()
            && self.metal_state.get().is_none()
        {
            std::thread::scope(|s| {
                let h = s.spawn(timed_mel);
                let _ = self.metal_state(ctx);
                h.join().unwrap_or_else(|_| timed_mel())
            })
        } else {
            timed_mel()
        };
        #[cfg(not(target_os = "macos"))]
        let (mel, mel_ms) = timed_mel();
        self.transcribe_mel(&mel, mel_ms, ctx)
    }

    pub fn transcribe_mel(&self, mel: &MelSpectrogram, mel_ms: f64, ctx: &ComputeContext) -> Result<TranscribeResult> {
        if mel.valid_frames == 0 {
            return Ok(TranscribeResult {
                text: String::new(),
                tokens: Vec::new(),
                mel_ms,
                encode_ms: 0.0,
                decode_ms: 0.0,
                t_mel: mel.n_frames,
                t_enc: 0,
            });
        }
        #[cfg(target_os = "macos")]
        if matches!(self.hp.head_kind, HeadKind::Rnnt | HeadKind::Tdt)
            && ctx.backend == BackendKind::Metal
            && self.hp.d_model / self.hp.n_heads <= 256
            && let (Some(dev), Some(ms)) = (ctx.metal.as_ref(), self.metal_state(ctx))
        {
            let t1 = Instant::now();
            let (enc_proj, t_enc) = self.encode_metal_fused(dev, ms, mel, true)?;
            let (encode_ms, t2) = (t1.elapsed().as_secs_f64() * 1000.0, Instant::now());
            let tokens = self.decode_transducer_from_proj(&enc_proj, t_enc, ctx, self.hp.head_kind == HeadKind::Tdt)?;
            return Ok(TranscribeResult {
                text: detokenize_spm(&tokens, &self.hp.vocab, self.hp.blank_id),
                tokens,
                mel_ms,
                encode_ms,
                decode_ms: t2.elapsed().as_secs_f64() * 1000.0,
                t_mel: mel.n_frames,
                t_enc,
            });
        }
        let t1 = Instant::now();
        let (enc_out, t_enc) = self.encode(mel, ctx)?;
        let (encode_ms, t2) = (t1.elapsed().as_secs_f64() * 1000.0, Instant::now());
        let tokens = match self.hp.head_kind {
            HeadKind::Tdt | HeadKind::Rnnt => {
                let tc = self
                    .cache
                    .transducer
                    .as_ref()
                    .ok_or_else(|| Error::Model("transducer weights not loaded".into()))?;
                let mut enc_proj = vec![0.0f32; t_enc * self.hp.joint_hidden];
                ctx.linear_resident(
                    &enc_out,
                    self.gguf.tensor_by_index(tc.j_enc_w.idx),
                    self.resident_weights(ctx),
                    opt_s(&tc.j_enc_b),
                    t_enc,
                    self.hp.joint_hidden,
                    self.hp.d_model,
                    &mut enc_proj,
                )?;
                self.decode_transducer_from_proj(&enc_proj, t_enc, ctx, self.hp.head_kind == HeadKind::Tdt)?
            }
            HeadKind::Ctc => self.decode_ctc(&enc_out, t_enc, ctx)?,
        };
        Ok(TranscribeResult {
            text: detokenize_spm(&tokens, &self.hp.vocab, self.hp.blank_id),
            tokens,
            mel_ms,
            encode_ms,
            decode_ms: t2.elapsed().as_secs_f64() * 1000.0,
            t_mel: mel.n_frames,
            t_enc,
        })
    }

    pub fn encode(&self, mel: &MelSpectrogram, ctx: &ComputeContext) -> Result<(Vec<f32>, usize)> {
        #[cfg(target_os = "macos")]
        if ctx.backend == BackendKind::Metal
            && self.hp.d_model / self.hp.n_heads <= 256
            && let (Some(dev), Some(ms)) = (ctx.metal.as_ref(), self.metal_state(ctx))
        {
            return self.encode_metal_fused(dev, ms, mel, false);
        }
        let (mut x, t_enc) = self.pre_encode_cpu(mel, ctx)?;
        if t_enc == 0 {
            return Ok((Vec::new(), 0));
        }
        let d = self.hp.d_model;
        if self.hp.xscaling {
            let s = (d as f32).sqrt();
            for v in &mut x {
                *v *= s;
            }
        }
        let (pos_emb, mut ws) = (
            build_rel_pos_encoding(t_enc, d),
            CpuEncoderWorkspace::new(t_enc, d, self.hp.d_ff),
        );
        for layer in 0..self.hp.n_layers {
            self.conformer_block_cpu(layer, &mut x, &mut ws, &pos_emb, t_enc, ctx)?;
        }
        Ok((x, t_enc))
    }

    #[cfg(target_os = "macos")]
    fn encode_metal_fused(
        &self,
        dev: &crate::metal::MetalDevice,
        ms: &MetalEncoderState,
        mel: &MelSpectrogram,
        project_joint: bool,
    ) -> Result<(Vec<f32>, usize)> {
        use crate::metal::MetalBuffer as MB;
        let (c_sub, d, d_ff, k_sz) = (
            self.hp.subsampling_channels,
            self.hp.d_model,
            self.hp.d_ff,
            self.hp.conv_kernel_size,
        );
        let (t0, vt0, f0) = (mel.n_frames, mel.valid_frames.min(mel.n_frames), mel.n_mels);
        let (t1, f1, vt1) = (sub2_len(t0), sub2_len(f0), sub2_len(vt0));
        let (t2, f2, vt2) = (sub2_len(t1), sub2_len(f1), sub2_len(vt1));
        let (t3, f3, vt3) = (sub2_len(t2), sub2_len(f2), sub2_len(vt2));
        let t_enc = vt3.min(t3);
        if t_enc == 0 {
            return Ok((Vec::new(), 0));
        }
        let (flat_dim, pos_len) = (c_sub * f3, 2 * t_enc - 1);
        let pad_left = if self.hp.conv_context_left >= 0 {
            self.hp.conv_context_left
        } else {
            ((k_sz - 1) / 2) as isize
        };
        let att = (
            u32::from(self.hp.att_context_style == AttContextStyle::ChunkedLimited),
            self.hp.att_context_left,
            self.hp.att_context_right,
        );
        let xscale = if self.hp.xscaling { (d as f32).sqrt() } else { 1.0 };

        let mut ws_guard = ms
            .workspace
            .lock()
            .map_err(|_| Error::Platform("Metal workspace mutex poisoned".into()))?;
        let ws = crate::metal::EncoderGpuWorkspace::ensure(
            dev,
            &mut ws_guard,
            [
                t0,
                f0,
                c_sub,
                t_enc,
                d,
                d_ff.max(2 * d).max(flat_dim),
                d.max(self.hp.joint_hidden),
            ],
        )?;
        ws.mel.write_f32(&mel.data)?;

        let (wbuf, batch, po) = (&ms.weights_buf, dev.begin_batch()?, &ms.pre);
        let mat = |wr: WeightRef, x: &MB, b: Option<GpuSlice>, y: &MB, mnk: [usize; 3], sc, silu| {
            batch.encode_matmul(true, wr.dtype, x, (wbuf, wr.offset), ms.res_opt(b), y, mnk, sc, silu)
        };
        let ln = |x: &MB, res: Option<(&MB, f32)>, p: LnGpu, y: &MB| {
            batch.encode_layernorm_h16(x, res, ms.res(p.0), ms.res(p.1), y, t_enc, d, 1e-5)
        };
        let conv = |kind, idx: usize, inp: &MB, out: &MB, dims: [usize; 7]| {
            batch.encode_conv2d_stage(kind, inp, ms.res(po.conv_w[idx]), ms.res(po.conv_b[idx]), out, dims)
        };

        batch.encode_build_rel_pos_h16(&ws.pos, t_enc, d)?;
        conv(0, 0, &ws.mel, &ws.conv[0], [1, c_sub, t0, f0, t1, f1, vt1.min(t1)])?;
        conv(1, 1, &ws.conv[0], &ws.conv[1], [c_sub, c_sub, t1, f1, t2, f2, t2])?;
        conv(
            2,
            2,
            &ws.conv[1],
            &ws.conv[0],
            [c_sub, c_sub, t2, f2, t2, f2, vt2.min(t2)],
        )?;
        conv(1, 3, &ws.conv[0], &ws.conv[1], [c_sub, c_sub, t2, f2, t3, f3, t3])?;
        conv(2, 4, &ws.conv[1], &ws.conv[0], [c_sub, c_sub, t3, f3, t3, f3, t_enc])?;
        batch.encode_pre_flatten_h16(&ws.conv[0], &ws.ff, c_sub, t3, f3, t_enc)?;
        mat(
            self.cache.pre.out_w,
            &ws.ff,
            po.out_b,
            &ws.x[0],
            [t_enc, d, flat_dim],
            xscale,
            false,
        )?;

        let mut cur_i = 0usize;
        for (blk, go) in self.cache.blocks.iter().zip(&ms.blocks) {
            let (cur_x, next_x) = (&ws.x[cur_i], &ws.x[cur_i ^ 1]);
            ln(cur_x, None, go.ff[0].norm, &ws.norm)?;
            mat(blk.ff[0].w1, &ws.norm, go.ff[0].b1, &ws.ff, [t_enc, d_ff, d], 1.0, true)?;
            mat(blk.ff[0].w2, &ws.ff, go.ff[0].b2, &ws.tmp, [t_enc, d, d_ff], 1.0, false)?;
            ln(cur_x, Some((&ws.tmp, 0.5)), go.norm_attn, &ws.norm)?;

            if t_enc >= 8
                && blk.qkv_w.iter().all(|w| w.dtype == GgmlType::Q8_0)
                && go.qkv_b[0].is_some() == go.qkv_b[1].is_some()
                && go.qkv_b[1].is_some() == go.qkv_b[2].is_some()
            {
                let offs = [blk.qkv_w[0].offset, blk.qkv_w[1].offset, blk.qkv_w[2].offset];
                let bs = [
                    ms.res_opt(go.qkv_b[0]),
                    ms.res_opt(go.qkv_b[1]),
                    ms.res_opt(go.qkv_b[2]),
                ];
                batch.encode_qkv_q8_0_h16(&ws.norm, wbuf, offs, bs, &ws.qkv, t_enc, d)?;
            } else {
                for j in 0..3 {
                    mat(
                        blk.qkv_w[j],
                        &ws.norm,
                        go.qkv_b[j],
                        &ws.qkv[j],
                        [t_enc, d, d],
                        1.0,
                        false,
                    )?;
                }
            }
            mat(blk.attn_wp, &ws.pos, None, &ws.p, [pos_len, d, d], 1.0, false)?;
            batch.encode_rel_pos_mhsa_h16(
                &ws.qkv,
                &ws.p,
                [ms.res(go.pos_bias[0]), ms.res(go.pos_bias[1])],
                &ws.ctx,
                t_enc,
                d,
                self.hp.n_heads,
                att,
            )?;
            mat(blk.attn_wo, &ws.ctx, go.attn_bo, &ws.tmp, [t_enc, d, d], 1.0, false)?;
            ln(cur_x, Some((&ws.tmp, 1.0)), go.norm_conv, &ws.norm)?;

            mat(
                blk.conv_pw1,
                &ws.norm,
                go.conv_pw1_b,
                &ws.ff,
                [t_enc, 2 * d, d],
                1.0,
                false,
            )?;
            batch.encode_glu_h16(&ws.ff, &ws.tmp, t_enc, d)?;
            let (dw_w, dw_b) = (ms.res(go.conv_dw_w), ms.res_opt(go.conv_dw_b));
            if let Some((bs, bb)) = go.conv_bn {
                batch.encode_dw_conv1d_h16(
                    &ws.tmp,
                    dw_w,
                    dw_b,
                    Some((ms.res(bs), ms.res(bb))),
                    &ws.norm,
                    t_enc,
                    d,
                    k_sz,
                    pad_left,
                )?;
            } else if let Some(ln_p) = go.conv_ln {
                batch.encode_dw_conv1d_h16(&ws.tmp, dw_w, dw_b, None, &ws.ctx, t_enc, d, k_sz, pad_left)?;
                ln(&ws.ctx, None, ln_p, &ws.norm)?;
                batch.encode_silu_h16(&ws.norm, t_enc * d)?;
            }
            mat(
                blk.conv_pw2,
                &ws.norm,
                go.conv_pw2_b,
                &ws.tmp,
                [t_enc, d, d],
                1.0,
                false,
            )?;
            ln(cur_x, Some((&ws.tmp, 1.0)), go.ff[1].norm, &ws.norm)?;

            mat(blk.ff[1].w1, &ws.norm, go.ff[1].b1, &ws.ff, [t_enc, d_ff, d], 1.0, true)?;
            mat(blk.ff[1].w2, &ws.ff, go.ff[1].b2, &ws.tmp, [t_enc, d, d_ff], 1.0, false)?;
            ln(cur_x, Some((&ws.tmp, 0.5)), go.norm_out, next_x)?;
            cur_i ^= 1;
        }

        let final_x = &ws.x[cur_i];
        if project_joint && let Some(ref tc) = self.cache.transducer {
            mat(
                tc.j_enc_w,
                final_x,
                po.j_enc_b,
                &ws.tmp,
                [t_enc, self.hp.joint_hidden, d],
                1.0,
                false,
            )?;
            batch.commit_and_wait();
            return Ok((ws.tmp.read_f16_to_f32_vec(t_enc * self.hp.joint_hidden)?, t_enc));
        }
        batch.commit_and_wait();
        Ok((final_x.read_f16_to_f32_vec(t_enc * d)?, t_enc))
    }

    fn pre_encode_cpu(&self, mel: &MelSpectrogram, ctx: &ComputeContext) -> Result<(Vec<f32>, usize)> {
        let (pre, c_sub) = (&self.cache.pre, self.hp.subsampling_channels);
        let (t0, vt0, f0) = (mel.n_frames, mel.valid_frames.min(mel.n_frames), mel.n_mels);
        let (mut cur, t1, f1) = conv2d_k3_s2_p1(
            &mel.data,
            1,
            c_sub,
            t0,
            f0,
            &pre.conv_w[0].vals,
            &pre.conv_b[0].vals,
            false,
            ctx.threads,
        );
        let vt1 = sub2_len(vt0).min(t1);
        relu_and_mask_tail(&mut cur, c_sub, t1, f1, vt1);

        let (dw1, t2, f2) = conv2d_k3_s2_p1(
            &cur,
            c_sub,
            c_sub,
            t1,
            f1,
            &pre.conv_w[1].vals,
            &pre.conv_b[1].vals,
            true,
            1,
        );
        let vt2 = sub2_len(vt1).min(t2);
        let mut pw1 = conv2d_pw_1x1(
            &dw1,
            c_sub,
            c_sub,
            t2,
            f2,
            &pre.conv_w[2].vals,
            &pre.conv_b[2].vals,
            ctx.threads,
        );
        relu_and_mask_tail(&mut pw1, c_sub, t2, f2, vt2);

        let (dw2, t3, f3) = conv2d_k3_s2_p1(
            &pw1,
            c_sub,
            c_sub,
            t2,
            f2,
            &pre.conv_w[3].vals,
            &pre.conv_b[3].vals,
            true,
            1,
        );
        let vt3 = sub2_len(vt2).min(t3);
        let mut pw2 = conv2d_pw_1x1(
            &dw2,
            c_sub,
            c_sub,
            t3,
            f3,
            &pre.conv_w[4].vals,
            &pre.conv_b[4].vals,
            ctx.threads,
        );
        relu_and_mask_tail(&mut pw2, c_sub, t3, f3, vt3);
        if vt3 == 0 {
            return Ok((Vec::new(), 0));
        }

        let flat_dim = c_sub * f3;
        let mut flat = vec![0.0f32; vt3 * flat_dim];
        for t in 0..vt3 {
            for c in 0..c_sub {
                flat[t * flat_dim + c * f3..t * flat_dim + (c + 1) * f3]
                    .copy_from_slice(&pw2[(c * t3 + t) * f3..(c * t3 + t + 1) * f3]);
            }
        }
        let mut enc_in = vec![0.0f32; vt3 * self.hp.d_model];
        ctx.linear_cpu(
            &flat,
            self.gguf.tensor_by_index(pre.out_w.idx),
            opt_s(&pre.out_b),
            vt3,
            self.hp.d_model,
            flat_dim,
            &mut enc_in,
        )?;
        Ok((enc_in, vt3))
    }

    fn conformer_block_cpu(
        &self,
        layer: usize,
        x: &mut [f32],
        ws: &mut CpuEncoderWorkspace,
        pos_emb: &[f32],
        t_enc: usize,
        ctx: &ComputeContext,
    ) -> Result<()> {
        let (blk, d, d_ff) = (&self.cache.blocks[layer], self.hp.d_model, self.hp.d_ff);
        let run_ff = |ff: &FfnW, x: &mut [f32], ws: &mut CpuEncoderWorkspace| -> Result<()> {
            layernorm_rows(x, &ff.norm.w.vals, &ff.norm.b.vals, &mut ws.norm, t_enc, d, 1e-5);
            let h = &mut ws.ff[..t_enc * d_ff];
            ctx.linear_cpu(
                &ws.norm,
                self.gguf.tensor_by_index(ff.w1.idx),
                opt_s(&ff.b1),
                t_enc,
                d_ff,
                d,
                h,
            )?;
            silu_inplace(h);
            ctx.linear_cpu(
                h,
                self.gguf.tensor_by_index(ff.w2.idx),
                opt_s(&ff.b2),
                t_enc,
                d,
                d_ff,
                &mut ws.tmp,
            )?;
            add_scaled_inplace(x, &ws.tmp, 0.5);
            Ok(())
        };
        run_ff(&blk.ff[0], x, ws)?;
        layernorm_rows(
            x,
            &blk.norm_attn.w.vals,
            &blk.norm_attn.b.vals,
            &mut ws.norm,
            t_enc,
            d,
            1e-5,
        );
        self.rel_pos_mhsa_cpu(blk, ws, pos_emb, t_enc, ctx)?;
        add_scaled_inplace(x, &ws.tmp, 1.0);
        layernorm_rows(
            x,
            &blk.norm_conv.w.vals,
            &blk.norm_conv.b.vals,
            &mut ws.norm,
            t_enc,
            d,
            1e-5,
        );
        self.conv_module_cpu(blk, ws, t_enc, ctx)?;
        add_scaled_inplace(x, &ws.tmp, 1.0);
        run_ff(&blk.ff[1], x, ws)?;
        layernorm_rows(
            x,
            &blk.norm_out.w.vals,
            &blk.norm_out.b.vals,
            &mut ws.norm,
            t_enc,
            d,
            1e-5,
        );
        x.copy_from_slice(&ws.norm);
        Ok(())
    }

    fn rel_pos_mhsa_cpu(
        &self,
        blk: &BlockCache,
        ws: &mut CpuEncoderWorkspace,
        pos_emb: &[f32],
        t_enc: usize,
        ctx: &ComputeContext,
    ) -> Result<()> {
        let (d, n_heads) = (self.hp.d_model, self.hp.n_heads);
        let (d_head, pos_len) = (d / n_heads, 2 * t_enc - 1);
        let lin = |x: &[f32], idx: usize, b: Option<&[f32]>, m: usize, out: &mut [f32]| {
            ctx.linear_cpu(x, self.gguf.tensor_by_index(idx), b, m, d, d, out)
        };
        lin(&ws.norm, blk.qkv_w[0].idx, opt_s(&blk.qkv_b[0]), t_enc, &mut ws.q)?;
        lin(&ws.norm, blk.qkv_w[1].idx, opt_s(&blk.qkv_b[1]), t_enc, &mut ws.k)?;
        lin(&ws.norm, blk.qkv_w[2].idx, opt_s(&blk.qkv_b[2]), t_enc, &mut ws.v)?;
        lin(pos_emb, blk.attn_wp.idx, None, pos_len, &mut ws.p)?;

        let (scale, q_ref, k_ref, v_ref, p_ref) = (1.0 / (d_head as f32).sqrt(), &ws.q, &ws.k, &ws.v, &ws.p);
        let compute_head = |head: usize| -> Vec<f32> {
            let h_off = head * d_head;
            let (bu, bv_h) = (
                &blk.pos_bias[0].vals[h_off..h_off + d_head],
                &blk.pos_bias[1].vals[h_off..h_off + d_head],
            );
            let (mut head_out, mut scores, mut qu, mut qv) = (
                vec![0.0f32; t_enc * d_head],
                vec![0.0f32; t_enc],
                vec![0.0f32; d_head],
                vec![0.0f32; d_head],
            );
            for qt in 0..t_enc {
                let q_row = &q_ref[qt * d + h_off..qt * d + h_off + d_head];
                for i in 0..d_head {
                    (qu[i], qv[i]) = (q_row[i] + bu[i], q_row[i] + bv_h[i]);
                }
                let mut max_s = f32::NEG_INFINITY;
                for (kt, slot) in scores.iter_mut().enumerate().take(t_enc) {
                    if !self.is_att_allowed(qt, kt) {
                        *slot = f32::NEG_INFINITY;
                        continue;
                    }
                    let (k_row, p_row) = (
                        &k_ref[kt * d + h_off..kt * d + h_off + d_head],
                        &p_ref[((t_enc - 1) + kt - qt) * d + h_off..((t_enc - 1) + kt - qt) * d + h_off + d_head],
                    );
                    let (mut ac, mut bd) = (0.0f32, 0.0f32);
                    for i in 0..d_head {
                        ac += qu[i] * k_row[i];
                        bd += qv[i] * p_row[i];
                    }
                    let s = (ac + bd) * scale;
                    *slot = s;
                    max_s = max_s.max(s);
                }
                let out_slice = &mut head_out[qt * d_head..(qt + 1) * d_head];
                if !max_s.is_finite() {
                    continue;
                }
                let mut sum_exp = 0.0f32;
                for s in &mut scores {
                    if s.is_finite() {
                        *s = (*s - max_s).exp();
                        sum_exp += *s;
                    } else {
                        *s = 0.0;
                    }
                }
                if sum_exp <= 0.0 || !sum_exp.is_finite() {
                    continue;
                }
                let inv = 1.0 / sum_exp;
                for (kt, &pr) in scores.iter().enumerate() {
                    let prob = pr * inv;
                    if prob == 0.0 {
                        continue;
                    }
                    let v_row = &v_ref[kt * d + h_off..kt * d + h_off + d_head];
                    for i in 0..d_head {
                        out_slice[i] += prob * v_row[i];
                    }
                }
            }
            head_out
        };

        let head_outputs: Vec<Vec<f32>> = if ctx.threads <= 1 {
            (0..n_heads).map(compute_head).collect()
        } else {
            std::thread::scope(|s| {
                (0..n_heads)
                    .map(|h| s.spawn(move || compute_head(h)))
                    .collect::<Vec<_>>()
                    .into_iter()
                    .map(|h| h.join().expect("attention thread panicked"))
                    .collect()
            })
        };
        for (head, ho) in head_outputs.iter().enumerate() {
            let h_off = head * d_head;
            for qt in 0..t_enc {
                ws.ctx[qt * d + h_off..qt * d + h_off + d_head].copy_from_slice(&ho[qt * d_head..(qt + 1) * d_head]);
            }
        }
        lin(&ws.ctx, blk.attn_wo.idx, opt_s(&blk.attn_bo), t_enc, &mut ws.tmp)
    }

    fn is_att_allowed(&self, qt: usize, kt: usize) -> bool {
        match self.hp.att_context_style {
            AttContextStyle::Regular => {
                !(self.hp.att_context_left >= 0 && (kt as isize) < (qt as isize) - self.hp.att_context_left)
                    && !(self.hp.att_context_right >= 0 && (kt as isize) > (qt as isize) + self.hp.att_context_right)
            }
            AttContextStyle::ChunkedLimited => {
                let chunk = (self.hp.att_context_right + 1).max(1) as usize;
                let (lc, qc, kc) = (
                    (self.hp.att_context_left.max(0) as usize) / chunk,
                    qt / chunk,
                    kt / chunk,
                );
                kc <= qc && kc + lc >= qc
            }
        }
    }

    fn conv_module_cpu(
        &self,
        blk: &BlockCache,
        ws: &mut CpuEncoderWorkspace,
        t_enc: usize,
        ctx: &ComputeContext,
    ) -> Result<()> {
        let (d, k_sz) = (self.hp.d_model, self.hp.conv_kernel_size);
        let pw1 = &mut ws.ff[..t_enc * 2 * d];
        ctx.linear_cpu(
            &ws.norm,
            self.gguf.tensor_by_index(blk.conv_pw1.idx),
            opt_s(&blk.conv_pw1_b),
            t_enc,
            2 * d,
            d,
            pw1,
        )?;
        for t in 0..t_enc {
            let src = &pw1[t * 2 * d..(t + 1) * 2 * d];
            for c in 0..d {
                ws.q[t * d + c] = src[c] * sigmoid(src[c + d]);
            }
        }
        let pad_left = if self.hp.conv_context_left >= 0 {
            self.hp.conv_context_left
        } else {
            ((k_sz - 1) / 2) as isize
        };
        let dw_b = opt_s(&blk.conv_dw_b);
        for t in 0..t_enc {
            for c in 0..d {
                let mut acc = dw_b.map_or(0.0, |b| b[c]);
                for (ki, &wt) in blk.conv_dw_w[c * k_sz..(c + 1) * k_sz].iter().enumerate().take(k_sz) {
                    let st = (t as isize) + (ki as isize) - pad_left;
                    if st >= 0 && (st as usize) < t_enc {
                        acc += ws.q[(st as usize) * d + c] * wt;
                    }
                }
                ws.ctx[t * d + c] = acc;
            }
        }
        let pw2_in = match &blk.conv_norm {
            ConvNormCache::FusedBn { scale, shift } => {
                for t in 0..t_enc {
                    for (c, v) in ws.ctx[t * d..(t + 1) * d].iter_mut().enumerate() {
                        *v = silu(*v * scale[c] + shift[c]);
                    }
                }
                &ws.ctx
            }
            ConvNormCache::LayerNorm(ln) => {
                layernorm_rows(&ws.ctx, &ln.w.vals, &ln.b.vals, &mut ws.k, t_enc, d, 1e-5);
                silu_inplace(&mut ws.k);
                &ws.k
            }
        };
        ctx.linear_cpu(
            pw2_in,
            self.gguf.tensor_by_index(blk.conv_pw2.idx),
            opt_s(&blk.conv_pw2_b),
            t_enc,
            d,
            d,
            &mut ws.tmp,
        )
    }

    fn decode_transducer_from_proj(
        &self,
        enc_proj: &[f32],
        t_enc: usize,
        ctx: &ComputeContext,
        is_tdt: bool,
    ) -> Result<Vec<EmittedToken>> {
        let tc = self
            .cache
            .transducer
            .as_ref()
            .ok_or_else(|| Error::Model("transducer weights not loaded".into()))?;
        let (pred_h, pred_layers, joint_h, blank_id) = (
            self.hp.pred_hidden,
            self.hp.pred_n_layers,
            self.hp.joint_hidden,
            self.hp.blank_id,
        );
        let (vpb, joint_out_dim) = (
            blank_id + 1,
            blank_id + 1 + if is_tdt { self.hp.tdt_durations.len() } else { 0 },
        );

        let embed_tv = self.gguf.tensor_by_index(tc.embed_idx);
        let lstm_views: Vec<_> = tc
            .lstms
            .iter()
            .map(|l| {
                (
                    self.gguf.tensor_by_index(l.wx),
                    self.gguf.tensor_by_index(l.wh),
                    l.bias.as_slice(),
                )
            })
            .collect();
        let (j_pred_w, j_out_w) = (
            self.gguf.tensor_by_index(tc.j_pred_idx),
            self.gguf.tensor_by_index(tc.j_out_idx),
        );
        let has_q8 = j_out_w.info.dtype == GgmlType::Q8_0
            || lstm_views
                .iter()
                .any(|(wx, wh, _)| wx.info.dtype == GgmlType::Q8_0 || wh.info.dtype == GgmlType::Q8_0);
        let n_threads =
            if has_q8 && ctx.threads >= 3 && t_enc >= 8 && pred_h.is_multiple_of(32) && joint_h.is_multiple_of(32) {
                ctx.threads.min(4)
            } else {
                1
            };

        let (mut h_state, mut c_state) = (
            vec![vec![0.0f32; pred_h]; pred_layers],
            vec![vec![0.0f32; pred_h]; pred_layers],
        );
        let (mut next_h, mut next_c) = (h_state.clone(), c_state.clone());
        let (mut pred_out, mut pred_proj, mut cur_in) =
            (vec![0.0f32; pred_h], vec![0.0f32; joint_h], vec![0.0f32; pred_h]);
        let (mut gx, mut gh) = (vec![0.0f32; 4 * pred_h], vec![0.0f32; 4 * pred_h]);
        let (mut qs, mut qq) = (
            Vec::with_capacity(pred_h.max(joint_h) / 32),
            Vec::with_capacity(pred_h.max(joint_h)),
        );
        let (mut emitted, mut joint_act, mut logits) = (Vec::new(), vec![0.0f32; joint_h], vec![0.0f32; joint_out_dim]);
        let (max_sym, max_steps) = (
            self.hp.tdt_max_symbols.max(1),
            (t_enc * self.hp.tdt_max_symbols.max(1)).max(16),
        );

        let mut run_decode = |mut pool: Option<&mut DecodeMatvecHandle<'_>>| -> Result<()> {
            #[allow(clippy::too_many_arguments)]
            fn mv(
                ctx: &ComputeContext,
                pool: &mut Option<&mut DecodeMatvecHandle<'_>>,
                x: &[f32],
                w: TensorView<'_>,
                bias: Option<&[f32]>,
                n: usize,
                k: usize,
                out: &mut [f32],
                qs: &mut Vec<f32>,
                qq: &mut Vec<i8>,
            ) -> Result<()> {
                if let Some(p) = pool.as_deref_mut()
                    && w.info.dtype == GgmlType::Q8_0
                    && n >= 512
                {
                    crate::accel::quantize_activation_q8_into(&x[..k], qs, qq);
                    p.run_q8_0(w.data, qs, qq, bias, n, k, out);
                    return Ok(());
                }
                ctx.matvec_cpu_fast(x, w, bias, n, k, out, qs, qq)
            }
            let mut advance_pred = |tok: usize,
                                    proj_out: &mut [f32],
                                    qs: &mut Vec<f32>,
                                    qq: &mut Vec<i8>,
                                    pool: &mut Option<&mut DecodeMatvecHandle<'_>>|
             -> Result<()> {
                embed_tv.read_f32_row(tok, pred_h, &mut cur_in)?;
                for (l, &(wx, wh, bias)) in lstm_views.iter().enumerate() {
                    mv(ctx, pool, &cur_in, wx, Some(bias), 4 * pred_h, pred_h, &mut gx, qs, qq)?;
                    mv(ctx, pool, &h_state[l], wh, None, 4 * pred_h, pred_h, &mut gh, qs, qq)?;
                    for j in 0..pred_h {
                        let (ig, fg) = (sigmoid(gx[j] + gh[j]), sigmoid(gx[pred_h + j] + gh[pred_h + j]));
                        let (gg, og) = (
                            (gx[2 * pred_h + j] + gh[2 * pred_h + j]).tanh(),
                            sigmoid(gx[3 * pred_h + j] + gh[3 * pred_h + j]),
                        );
                        let cn = fg * c_state[l][j] + ig * gg;
                        let hn = og * cn.tanh();
                        (next_c[l][j], next_h[l][j], cur_in[j]) = (cn, hn, hn);
                    }
                }
                pred_out.copy_from_slice(&cur_in);
                std::mem::swap(&mut h_state, &mut next_h);
                std::mem::swap(&mut c_state, &mut next_c);
                mv(
                    ctx,
                    pool,
                    &pred_out,
                    j_pred_w,
                    Some(&tc.j_pred_b),
                    joint_h,
                    pred_h,
                    proj_out,
                    qs,
                    qq,
                )
            };

            advance_pred(blank_id, &mut pred_proj, &mut qs, &mut qq, &mut pool)?;
            let (mut t, mut sym, mut steps) = (0usize, 0usize, 0usize);
            while t < t_enc && steps < max_steps {
                steps += 1;
                let ep = &enc_proj[t * joint_h..(t + 1) * joint_h];
                for i in 0..joint_h {
                    let s = ep[i] + pred_proj[i];
                    joint_act[i] = match self.hp.joint_activation {
                        JointActivation::Relu => s.max(0.0),
                        JointActivation::Sigmoid => sigmoid(s),
                        JointActivation::Tanh => s.tanh(),
                    };
                }
                mv(
                    ctx,
                    &mut pool,
                    &joint_act,
                    j_out_w,
                    Some(&tc.j_out_b),
                    joint_out_dim,
                    joint_h,
                    &mut logits,
                    &mut qs,
                    &mut qq,
                )?;
                let tok = argmax(&logits[..vpb]);
                if is_tdt {
                    let dur = self
                        .hp
                        .tdt_durations
                        .get(argmax(&logits[vpb..joint_out_dim]))
                        .copied()
                        .unwrap_or(1);
                    if unlikely(tok != blank_id) {
                        emitted.push(EmittedToken { id: tok, frame: t });
                        advance_pred(tok, &mut pred_proj, &mut qs, &mut qq, &mut pool)?;
                        sym += 1;
                    }
                    if (tok == blank_id && dur == 0) || (dur == 0 && !self.hp.tdt_global_budget && sym >= max_sym) {
                        (t, sym) = (t + 1, 0);
                    } else if likely(dur > 0) {
                        (t, sym) = (t + dur, 0);
                    }
                } else if likely(tok == blank_id) {
                    (t, sym) = (t + 1, 0);
                } else {
                    emitted.push(EmittedToken { id: tok, frame: t });
                    advance_pred(tok, &mut pred_proj, &mut qs, &mut qq, &mut pool)?;
                    sym += 1;
                    if sym >= max_sym {
                        (t, sym) = (t + 1, 0);
                    }
                }
            }
            Ok(())
        };
        if n_threads <= 1 {
            run_decode(None)?;
        } else {
            DecodeMatvecPool::with_scoped(n_threads, |p| run_decode(Some(p)))?;
        }
        Ok(emitted)
    }

    fn decode_ctc(&self, enc_out: &[f32], t_enc: usize, ctx: &ComputeContext) -> Result<Vec<EmittedToken>> {
        let ctc_idx = self
            .cache
            .ctc_idx
            .ok_or_else(|| Error::Model("CTC head not loaded".into()))?;
        let classes = self.hp.blank_id + 1;
        let mut logits = vec![0.0f32; t_enc * classes];
        ctx.linear_resident(
            enc_out,
            self.gguf.tensor_by_index(ctc_idx),
            self.resident_weights(ctx),
            self.cache.ctc_b.as_deref(),
            t_enc,
            classes,
            self.hp.d_model,
            &mut logits,
        )?;
        let (mut out, mut prev) = (Vec::new(), self.hp.blank_id);
        for t in 0..t_enc {
            let tok = argmax(&logits[t * classes..(t + 1) * classes]);
            if tok != self.hp.blank_id && tok != prev {
                out.push(EmittedToken { id: tok, frame: t });
            }
            prev = tok;
        }
        Ok(out)
    }
}

#[cfg(target_os = "macos")]
impl Drop for ParakeetModel {
    fn drop(&mut self) {
        let _ = self.metal_state.take();
    }
}

struct CpuEncoderWorkspace {
    norm: Vec<f32>,
    ff: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    p: Vec<f32>,
    ctx: Vec<f32>,
    tmp: Vec<f32>,
}
impl CpuEncoderWorkspace {
    fn new(t_enc: usize, d: usize, d_ff: usize) -> Self {
        Self {
            norm: vec![0.0; t_enc * d],
            ff: vec![0.0; t_enc * d_ff.max(2 * d)],
            q: vec![0.0; t_enc * d],
            k: vec![0.0; t_enc * d],
            v: vec![0.0; t_enc * d],
            p: vec![0.0; (2 * t_enc - 1) * d],
            ctx: vec![0.0; t_enc * d],
            tmp: vec![0.0; t_enc * d],
        }
    }
}

#[cfg(target_os = "macos")]
fn init_metal_encoder_state(
    gguf: &GgufFile,
    hp: &ParakeetHparams,
    cache: &ModelCache,
    dev: &crate::metal::MetalDevice,
) -> Result<MetalEncoderState> {
    let raw = gguf.raw_bytes();
    let weights_buf = if gguf.is_shared_mmap() {
        match unsafe { dev.wrap_mmap_nocopy(raw) } {
            Some(b) => b,
            None => dev.alloc_shared_mt_copy(raw)?,
        }
    } else {
        dev.alloc_shared_mt_copy(raw)?
    };

    struct AuxPacker(Vec<u8>);
    impl AuxPacker {
        fn push_f32(&mut self, vals: &[f32]) -> GpuSlice {
            self.0.resize((self.0.len() + 15) & !15, 0);
            let off = self.0.len();
            #[cfg(target_endian = "little")]
            self.0.extend_from_slice(unsafe {
                std::slice::from_raw_parts(vals.as_ptr().cast::<u8>(), size_of_val(vals))
            });
            #[cfg(not(target_endian = "little"))]
            for &v in vals {
                self.0.extend_from_slice(&v.to_le_bytes());
            }
            GpuSlice {
                in_weights: false,
                offset: off,
            }
        }
        fn bind(&mut self, t: &F32Ref) -> GpuSlice {
            t.mmap_off.map_or_else(
                || self.push_f32(&t.vals),
                |offset| GpuSlice {
                    in_weights: true,
                    offset,
                },
            )
        }
        fn bind_opt(&mut self, t: Option<&F32Ref>) -> Option<GpuSlice> {
            t.map(|r| self.bind(r))
        }
        fn bind_ln(&mut self, ln: &LnWeights) -> LnGpu {
            (self.bind(&ln.w), self.bind(&ln.b))
        }
        fn bind_ff(&mut self, f: &FfnW) -> FfnGpu {
            FfnGpu {
                norm: self.bind_ln(&f.norm),
                b1: self.bind_opt(f.b1.as_ref()),
                b2: self.bind_opt(f.b2.as_ref()),
            }
        }
    }

    let mut pk = AuxPacker(Vec::with_capacity(cache.blocks.len() * 64 * 1024));
    let pre = PreGpuOffsets {
        conv_w: std::array::from_fn(|i| pk.bind(&cache.pre.conv_w[i])),
        conv_b: std::array::from_fn(|i| pk.bind(&cache.pre.conv_b[i])),
        out_b: pk.bind_opt(cache.pre.out_b.as_ref()),
        j_enc_b: pk.bind_opt(cache.transducer.as_ref().and_then(|t| t.j_enc_b.as_ref())),
    };
    let (d, k_sz) = (hp.d_model, hp.conv_kernel_size);
    let mut dw_t = vec![0.0f32; k_sz * d];
    let mut blocks = Vec::with_capacity(cache.blocks.len());
    for blk in &cache.blocks {
        for c in 0..d {
            for ki in 0..k_sz {
                dw_t[ki * d + c] = blk.conv_dw_w[c * k_sz + ki];
            }
        }
        let conv_dw_w = pk.push_f32(&dw_t);
        let (conv_bn, conv_ln) = match &blk.conv_norm {
            ConvNormCache::FusedBn { scale, shift } => (Some((pk.push_f32(scale), pk.push_f32(shift))), None),
            ConvNormCache::LayerNorm(ln) => (None, Some(pk.bind_ln(ln))),
        };
        blocks.push(BlockGpuOffsets {
            ff: [pk.bind_ff(&blk.ff[0]), pk.bind_ff(&blk.ff[1])],
            norm_attn: pk.bind_ln(&blk.norm_attn),
            qkv_b: std::array::from_fn(|i| pk.bind_opt(blk.qkv_b[i].as_ref())),
            attn_bo: pk.bind_opt(blk.attn_bo.as_ref()),
            pos_bias: [pk.bind(&blk.pos_bias[0]), pk.bind(&blk.pos_bias[1])],
            norm_conv: pk.bind_ln(&blk.norm_conv),
            conv_pw1_b: pk.bind_opt(blk.conv_pw1_b.as_ref()),
            conv_dw_w,
            conv_dw_b: pk.bind_opt(blk.conv_dw_b.as_ref()),
            conv_bn,
            conv_ln,
            conv_pw2_b: pk.bind_opt(blk.conv_pw2_b.as_ref()),
            norm_out: pk.bind_ln(&blk.norm_out),
        });
    }
    Ok(MetalEncoderState {
        weights_buf,
        aux_buf: dev.buffer_from_bytes_untracked(&pk.0)?,
        pre,
        blocks,
        workspace: Mutex::new(None),
    })
}

fn load_f32_ref(tv: TensorView<'_>, len: usize) -> Result<F32Ref> {
    let tv = tv.check_len(len)?;
    Ok(F32Ref {
        vals: tv.to_f32_vec()?,
        #[cfg(target_os = "macos")]
        mmap_off: (tv.info.dtype == GgmlType::F32 && tv.file_offset.is_multiple_of(16)).then_some(tv.file_offset),
    })
}

fn build_model_cache(gguf: &GgufFile, hp: &ParakeetHparams) -> Result<ModelCache> {
    let (c_sub, d, d_ff, k_sz) = (hp.subsampling_channels, hp.d_model, hp.d_ff, hp.conv_kernel_size);
    let f_out = sub2_len(sub2_len(sub2_len(hp.mel.n_mels)));
    let load_ref = |name: &str, len: usize| load_f32_ref(gguf.tensor_by_name(name)?, len);
    let load_vec = |name: &str, len: usize| gguf.tensor_by_name(name)?.check_len(len)?.to_f32_vec();

    let (mut cw, mut cb) = (Vec::with_capacity(5), Vec::with_capacity(5));
    for (idx, wlen) in [
        ("0", c_sub * 9),
        ("2", c_sub * 9),
        ("3", c_sub * c_sub),
        ("5", c_sub * 9),
        ("6", c_sub * c_sub),
    ] {
        cw.push(load_ref(&format!("enc.pre_encode.conv.{idx}.weight"), wlen)?);
        cb.push(load_ref(&format!("enc.pre_encode.conv.{idx}.bias"), c_sub)?);
    }
    let pre_out = gguf
        .tensor_by_name("enc.pre_encode.out.weight")?
        .check_linear(c_sub * f_out, d)?;
    let pre = PreEncodeCache {
        conv_w: cw.try_into().ok().unwrap(),
        conv_b: cb.try_into().ok().unwrap(),
        out_w: WeightRef {
            idx: pre_out.index,
            offset: pre_out.file_offset,
            dtype: pre_out.info.dtype,
        },
        out_b: gguf
            .tensor_opt("enc.pre_encode.out.bias")
            .map(|t| load_f32_ref(t, d))
            .transpose()?,
    };

    let mut blocks = Vec::with_capacity(hp.n_layers);
    for l in 0..hp.n_layers {
        let p = format!("enc.blocks.{l}");
        let ln = |s: &str| {
            Ok::<_, Error>(LnWeights {
                w: load_ref(&format!("{p}.{s}.weight"), d)?,
                b: load_ref(&format!("{p}.{s}.bias"), d)?,
            })
        };
        let lin = |sufs: &[&str], k: usize, n: usize| -> Result<WeightRef> {
            let ns: Vec<String> = sufs.iter().map(|s| format!("{p}.{s}")).collect();
            let tv = gguf
                .tensor_first_of(&ns.iter().map(String::as_str).collect::<Vec<_>>())?
                .check_linear(k, n)?;
            Ok(WeightRef {
                idx: tv.index,
                offset: tv.file_offset,
                dtype: tv.info.dtype,
            })
        };
        let opt_b = |sufs: &[&str], n: usize| -> Result<Option<F32Ref>> {
            let ns: Vec<String> = sufs.iter().map(|s| format!("{p}.{s}")).collect();
            gguf.tensor_first_of_opt(&ns.iter().map(String::as_str).collect::<Vec<_>>())
                .map(|t| load_f32_ref(t, n))
                .transpose()
        };
        let load_ff = |tag: &str, norm_tag: &str| -> Result<FfnW> {
            Ok(FfnW {
                norm: ln(norm_tag)?,
                w1: lin(&[&format!("{tag}.linear1.weight")], d, d_ff)?,
                b1: opt_b(&[&format!("{tag}.linear1.bias")], d_ff)?,
                w2: lin(&[&format!("{tag}.linear2.weight")], d_ff, d)?,
                b2: opt_b(&[&format!("{tag}.linear2.bias")], d)?,
            })
        };

        let conv_dw_w = gguf
            .tensor_first_of(&[&format!("{p}.conv.depthwise.weight"), &format!("{p}.conv.dw.weight")])?
            .check_len(d * k_sz)?
            .to_f32_vec()?;
        let bn_ln = ln("conv.bn")?;
        let conv_norm = match hp.conv_norm_type {
            ConvNormType::BatchNorm => {
                let (mean, var) = (
                    load_vec(&format!("{p}.conv.bn.running_mean"), d)?,
                    load_vec(&format!("{p}.conv.bn.running_var"), d)?,
                );
                let (mut scale, mut shift) = (Vec::with_capacity(d), Vec::with_capacity(d));
                for c in 0..d {
                    let s = bn_ln.w.vals[c] / (var[c] + 1e-5).sqrt();
                    scale.push(s);
                    shift.push(bn_ln.b.vals[c] - mean[c] * s);
                }
                ConvNormCache::FusedBn { scale, shift }
            }
            ConvNormType::LayerNorm => ConvNormCache::LayerNorm(bn_ln),
        };
        blocks.push(BlockCache {
            ff: [load_ff("ff1", "norm_ff1")?, load_ff("ff2", "norm_ff2")?],
            norm_attn: ln("norm_attn")?,
            qkv_w: [
                lin(&["attn.linear_q.weight", "attn.q.weight"], d, d)?,
                lin(&["attn.linear_k.weight", "attn.k.weight"], d, d)?,
                lin(&["attn.linear_v.weight", "attn.v.weight"], d, d)?,
            ],
            qkv_b: [
                opt_b(&["attn.linear_q.bias", "attn.q.bias"], d)?,
                opt_b(&["attn.linear_k.bias", "attn.k.bias"], d)?,
                opt_b(&["attn.linear_v.bias", "attn.v.bias"], d)?,
            ],
            attn_wp: lin(&["attn.linear_pos.weight", "attn.pos.weight"], d, d)?,
            attn_wo: lin(&["attn.linear_out.weight", "attn.out.weight"], d, d)?,
            attn_bo: opt_b(&["attn.linear_out.bias", "attn.out.bias"], d)?,
            pos_bias: [
                load_ref(&format!("{p}.attn.pos_bias_u"), d)?,
                load_ref(&format!("{p}.attn.pos_bias_v"), d)?,
            ],
            norm_conv: ln("norm_conv")?,
            conv_pw1: lin(&["conv.pointwise1.weight", "conv.pw1.weight"], d, 2 * d)?,
            conv_pw1_b: opt_b(&["conv.pointwise1.bias", "conv.pw1.bias"], 2 * d)?,
            conv_dw_w,
            conv_dw_b: opt_b(&["conv.depthwise.bias", "conv.dw.bias"], d)?,
            conv_norm,
            conv_pw2: lin(&["conv.pointwise2.weight", "conv.pw2.weight"], d, d)?,
            conv_pw2_b: opt_b(&["conv.pointwise2.bias", "conv.pw2.bias"], d)?,
            norm_out: ln("norm_out")?,
        });
    }

    let (transducer, ctc_idx, ctc_b) = match hp.head_kind {
        HeadKind::Tdt | HeadKind::Rnnt => {
            let (pred_h, joint_h, vpb) = (hp.pred_hidden, hp.joint_hidden, hp.blank_id + 1);
            let j_out_dim = vpb
                + if hp.head_kind == HeadKind::Tdt {
                    hp.tdt_durations.len()
                } else {
                    0
                };
            let embed_idx = gguf
                .tensor_first_of(&["pred.embed.weight", "dec.embed.weight"])?
                .check_linear(pred_h, vpb)?
                .index;
            let mut lstms = Vec::with_capacity(hp.pred_n_layers);
            for l in 0..hp.pred_n_layers {
                let wx = gguf
                    .tensor_first_of(&[
                        &format!("pred.lstm.{l}.Wx"),
                        &format!("dec.lstm.{l}.weight_ih"),
                        &format!("dec.lstm.weight_ih_l{l}"),
                    ])?
                    .check_linear(pred_h, 4 * pred_h)?
                    .index;
                let wh = gguf
                    .tensor_first_of(&[
                        &format!("pred.lstm.{l}.Wh"),
                        &format!("dec.lstm.{l}.weight_hh"),
                        &format!("dec.lstm.weight_hh_l{l}"),
                    ])?
                    .check_linear(pred_h, 4 * pred_h)?
                    .index;
                let bias = if let Some(b) = gguf.tensor_opt(&format!("pred.lstm.{l}.bias")) {
                    b.check_len(4 * pred_h)?.to_f32_vec()?
                } else {
                    let bi = gguf
                        .tensor_first_of(&[&format!("dec.lstm.{l}.bias_ih"), &format!("dec.lstm.bias_ih_l{l}")])?
                        .check_len(4 * pred_h)?
                        .to_f32_vec()?;
                    let bh = gguf
                        .tensor_first_of(&[&format!("dec.lstm.{l}.bias_hh"), &format!("dec.lstm.bias_hh_l{l}")])?
                        .check_len(4 * pred_h)?
                        .to_f32_vec()?;
                    bi.into_iter().zip(bh).map(|(a, b)| a + b).collect()
                };
                lstms.push(LstmLayerIdx { wx, wh, bias });
            }
            let je = gguf.tensor_by_name("joint.enc.weight")?.check_linear(d, joint_h)?;
            let j_enc_w = WeightRef {
                idx: je.index,
                offset: je.file_offset,
                dtype: je.info.dtype,
            };
            let j_enc_b = gguf
                .tensor_opt("joint.enc.bias")
                .map(|t| load_f32_ref(t, joint_h))
                .transpose()?;
            let j_pred_idx = gguf
                .tensor_by_name("joint.pred.weight")?
                .check_linear(pred_h, joint_h)?
                .index;
            let j_pred_b = gguf
                .tensor_opt("joint.pred.bias")
                .map(|t| t.check_len(joint_h)?.to_f32_vec())
                .transpose()?
                .unwrap_or_else(|| vec![0.0; joint_h]);
            let j_out_idx = gguf
                .tensor_first_of(&["joint.out.weight", "joint.joint_net.2.weight"])?
                .check_linear(joint_h, j_out_dim)?
                .index;
            let j_out_b = gguf
                .tensor_first_of_opt(&["joint.out.bias", "joint.joint_net.2.bias"])
                .map(|t| t.check_len(j_out_dim)?.to_f32_vec())
                .transpose()?
                .unwrap_or_else(|| vec![0.0; j_out_dim]);
            (
                Some(TransducerCache {
                    embed_idx,
                    lstms,
                    j_enc_w,
                    j_enc_b,
                    j_pred_idx,
                    j_pred_b,
                    j_out_idx,
                    j_out_b,
                }),
                None,
                None,
            )
        }
        HeadKind::Ctc => {
            let classes = hp.blank_id + 1;
            let idx = gguf.tensor_by_name("head.ctc.weight")?.check_linear(d, classes)?.index;
            (
                None,
                Some(idx),
                gguf.tensor_opt("head.ctc.bias")
                    .map(|t| t.check_len(classes)?.to_f32_vec())
                    .transpose()?,
            )
        }
    };
    Ok(ModelCache {
        pre,
        blocks,
        transducer,
        ctc_idx,
        ctc_b,
    })
}

#[inline]
fn sub2_len(len: usize) -> usize {
    if len == 0 { 0 } else { (len - 1) / 2 + 1 }
}

fn relu_and_mask_tail(buf: &mut [f32], channels: usize, t_len: usize, f_len: usize, valid_t: usize) {
    for c in 0..channels {
        let base = c * t_len * f_len;
        for v in &mut buf[base..base + valid_t * f_len] {
            if *v < 0.0 {
                *v = 0.0;
            }
        }
        buf[base + valid_t * f_len..base + t_len * f_len].fill(0.0);
    }
}

pub fn detokenize_spm(tokens: &[EmittedToken], vocab: &[String], blank_id: usize) -> String {
    let mut raw = String::new();
    for tok in tokens {
        if tok.id != blank_id
            && let Some(p) = vocab.get(tok.id)
            && !(p.starts_with('<') && p.ends_with('>'))
        {
            raw.push_str(p);
        }
    }
    raw.replace('\u{2581}', " ").trim().to_string()
}

pub fn build_rel_pos_encoding(t_len: usize, d_model: usize) -> Vec<f32> {
    let (pos_len, half) = (2 * t_len - 1, d_model / 2);
    let mut pe = vec![0.0f32; pos_len * d_model];
    let div: Vec<f64> = (0..half)
        .map(|i| (-(2.0 * (i as f64)) * 10_000.0f64.ln() / (d_model as f64)).exp())
        .collect();
    for idx in 0..pos_len {
        let (pos, row) = (
            ((t_len as isize) - 1 - (idx as isize)) as f64,
            &mut pe[idx * d_model..(idx + 1) * d_model],
        );
        for i in 0..half {
            let a = pos * div[i];
            (row[2 * i], row[2 * i + 1]) = (a.sin() as f32, a.cos() as f32);
        }
    }
    pe
}

fn parallel_channels(
    c_out: usize,
    hw: usize,
    threads: usize,
    out: &mut [f32],
    work: impl Fn(usize, &mut [f32]) + Sync,
) {
    if threads <= 1 || c_out < 16 || hw < 64 {
        work(0, out);
    } else {
        let per = c_out.div_ceil(threads);
        std::thread::scope(|s| {
            for (i, ch) in out.chunks_mut(per * hw).enumerate() {
                let w = &work;
                s.spawn(move || w(i * per, ch));
            }
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn conv2d_k3_s2_p1(
    input: &[f32],
    c_in: usize,
    c_out: usize,
    h_in: usize,
    w_in: usize,
    weight: &[f32],
    bias: &[f32],
    depthwise: bool,
    threads: usize,
) -> (Vec<f32>, usize, usize) {
    let (h_out, w_out) = (sub2_len(h_in), sub2_len(w_in));
    let hw = h_out * w_out;
    let mut out = vec![0.0f32; c_out * hw];
    parallel_channels(c_out, hw, threads, &mut out, |oc0, chunk| {
        for lc in 0..chunk.len() / hw {
            let (oc, dst) = (oc0 + lc, &mut chunk[lc * hw..(lc + 1) * hw]);
            let (ic_lo, ic_hi) = if depthwise { (oc, oc + 1) } else { (0, c_in) };
            for oh in 0..h_out {
                let ih0 = (oh * 2) as isize - 1;
                for ow in 0..w_out {
                    let (iw0, mut acc) = ((ow * 2) as isize - 1, bias[oc]);
                    for ic in ic_lo..ic_hi {
                        let (wb, ib) = (if depthwise { oc * 9 } else { (oc * c_in + ic) * 9 }, ic * h_in * w_in);
                        for kh in 0..3isize {
                            let ih = ih0 + kh;
                            if ih < 0 || (ih as usize) >= h_in {
                                continue;
                            }
                            for kw in 0..3isize {
                                let iw = iw0 + kw;
                                if iw >= 0 && (iw as usize) < w_in {
                                    acc += input[ib + (ih as usize) * w_in + (iw as usize)]
                                        * weight[wb + (kh as usize) * 3 + (kw as usize)];
                                }
                            }
                        }
                    }
                    dst[oh * w_out + ow] = acc;
                }
            }
        }
    });
    (out, h_out, w_out)
}

#[allow(clippy::too_many_arguments)]
fn conv2d_pw_1x1(
    input: &[f32],
    c_in: usize,
    c_out: usize,
    h: usize,
    w: usize,
    weight: &[f32],
    bias: &[f32],
    threads: usize,
) -> Vec<f32> {
    let hw = h * w;
    let mut out = vec![0.0f32; c_out * hw];
    parallel_channels(c_out, hw, threads, &mut out, |oc0, chunk| {
        for lc in 0..chunk.len() / hw {
            let (oc, dst) = (oc0 + lc, &mut chunk[lc * hw..(lc + 1) * hw]);
            dst.fill(bias[oc]);
            for (ic, &wv) in weight[oc * c_in..(oc + 1) * c_in].iter().enumerate() {
                let src = &input[ic * hw..(ic + 1) * hw];
                for i in 0..hw {
                    dst[i] += wv * src[i];
                }
            }
        }
    });
    out
}

fn layernorm_rows(x: &[f32], w: &[f32], b: &[f32], out: &mut [f32], rows: usize, d: usize, eps: f32) {
    let inv_d = 1.0 / (d as f32);
    for r in 0..rows {
        let (xr, yr) = (&x[r * d..(r + 1) * d], &mut out[r * d..(r + 1) * d]);
        let mean = xr.iter().sum::<f32>() * inv_d;
        let inv_std = 1.0 / (xr.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() * inv_d + eps).sqrt();
        for i in 0..d {
            yr[i] = (xr[i] - mean) * inv_std * w[i] + b[i];
        }
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
#[inline]
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}
fn silu_inplace(buf: &mut [f32]) {
    for v in buf {
        *v = silu(*v);
    }
}
fn add_scaled_inplace(dst: &mut [f32], src: &[f32], scale: f32) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d += scale * s;
    }
}
fn argmax(vals: &[f32]) -> usize {
    vals.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(i, _)| i)
}
