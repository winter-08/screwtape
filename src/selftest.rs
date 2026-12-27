//! Built-in self-test suite (`screwtape self-test`) and kernel benchmarks (`screwtape bench-kernels`).

use crate::accel::{
    BackendKind, ComputeContext, bf16_to_f32, dot_q8_0_f32_exact, dot_q8_0_row, f16_to_f32, f32_to_f16, matmul_f16_cpu,
    matmul_q8_0_cpu, quantize_activation_q8, quantize_row_q8_0,
};
use crate::config::Config;
use crate::download;
use crate::error::{Error, Result};
use crate::gguf::{GgmlType, GgufBuilder, GgufFile, GgufValue};
use crate::history::{HistoryStore, sanitize_fts5_query};
use crate::hud_render;
use crate::ipc::{IpcCommand, IpcServer, send_command};
use crate::mel::{MelConfig, MelFrontend, MelNormalize, fft_real_power_spectrum};
use crate::parakeet::ParakeetModel;
use crate::platform::HudPosition;
use crate::wav::{parse_wav_bytes, resample_to_16k, write_wav_pcm16};
use std::f32::consts::PI;
use std::fs;
use std::path::PathBuf;
use std::thread;
use std::time::Instant;

macro_rules! check {
    ($cond:expr, $($arg:tt)*) => {{ let ok: bool = $cond; if !ok { return Err(Error::Other(format!($($arg)*))); } }};
}

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
    }
}

type SelfTestEntry = (&'static str, fn() -> Result<String>);

#[optimize(size)]
pub fn run_self_test(cpu_only_flag: bool) -> Result<()> {
    let total_t0 = Instant::now();
    let cpu_only = cpu_only_flag
        || std::env::var_os("NIX_BUILD_TOP").is_some()
        || std::env::var_os("SCREWTAPE_CPU_ONLY").is_some();

    let mut tests: Vec<SelfTestEntry> = vec![
        ("f16/bf16/q8_0 numerical & SIMD dot accuracy", test_quant_and_dot),
        ("gguf v3 mmap round-trip & validation", test_gguf_roundtrip),
        ("wav pcm16 + 48k->16k sinc resampler", test_wav_and_resample),
        ("fft parseval + nemo 128-mel spectrogram", test_fft_and_mel),
        (
            "fastconformer + tdt & rnnt end-to-end forward",
            test_parakeet_end_to_end,
        ),
    ];
    #[cfg(target_os = "macos")]
    if !cpu_only {
        tests.push(("metal simdgroup q8_0/f16 + bounds + fused enc", test_metal_and_fused));
    }
    tests.extend([
        (
            "sqlite3 fts5 bm25 ranking & snippets",
            test_sqlite_fts5 as fn() -> Result<String>,
        ),
        ("config toml + unix ipc round-trip", test_config_and_ipc),
        (
            "download + fips 180-4 sha256 catalog",
            download::self_test_download_catalog,
        ),
        ("hud_render sdf pill + tray cassette", test_hud_render),
    ]);

    println!(
        "Running {} screwtape self-tests{}...",
        tests.len(),
        if cpu_only { " (cpu-only)" } else { "" }
    );
    for (name, f) in &tests {
        let t0 = Instant::now();
        match f() {
            Ok(d) => println!(
                "  [PASS] {:<48} ({:>6.2} ms) — {d}",
                name,
                t0.elapsed().as_secs_f64() * 1000.0
            ),
            Err(err) => {
                println!("  [FAIL] {name}: {err}");
                return Err(Error::Other(format!("self-test '{name}' failed: {err}")));
            }
        }
    }
    println!(
        "All {} self-tests passed in {:.2} ms.",
        tests.len(),
        total_t0.elapsed().as_secs_f64() * 1000.0
    );
    Ok(())
}

fn test_hud_render() -> Result<String> {
    hud_render::self_check_hud_render()?;
    Ok("368x96 HUD + 40x32 tray cassette ok".into())
}

fn test_quant_and_dot() -> Result<String> {
    for &v in &[0.0f32, -0.0, 1.0, -1.0, 0.5, 65504.0, 6.1035e-5, 1e-6, -2.75] {
        let back = f16_to_f32(f32_to_f16(v));
        check!(
            (back - v).abs() <= (v.abs() * 1e-3).max(1e-6),
            "f16 roundtrip failed for {v}: {back}"
        );
    }
    let hs = 2.0f32.powi(-25);
    check!(
        f32_to_f16(hs) == 0 && f32_to_f16(hs * 1.01) == 1 && f32_to_f16(-hs * 1.01) == 0x8001,
        "f16 subnormal fail"
    );
    check!((bf16_to_f32(0x3F80) - 1.0).abs() <= 1e-7, "bf16 mismatch");

    let mut rng = Rng(0xDEAD_BEEF_CAFE_BABE);
    let (w, x): (Vec<f32>, Vec<f32>) = (
        (0..1024).map(|_| rng.next_f32()).collect(),
        (0..1024).map(|_| rng.next_f32()).collect(),
    );
    let mut w_q8 = vec![0u8; 32 * 34];
    quantize_row_q8_0(&w, &mut w_q8);
    let qx = quantize_activation_q8(&x);
    let ref_dot: f32 = w.iter().zip(&x).map(|(a, b)| a * b).sum();
    let (ex_e, simd_e) = (
        (dot_q8_0_f32_exact(&w_q8, &x) - ref_dot).abs(),
        (dot_q8_0_row(&w_q8, &qx.scales, &qx.quants) - ref_dot).abs(),
    );
    check!(ex_e <= 0.25 && simd_e <= 0.35, "q8_0 drift: exact={ex_e} simd={simd_e}");
    Ok(format!(
        "f16 subnormals ok, ref={ref_dot:.3}, simd_err={simd_e:.4}, exact_err={ex_e:.4}"
    ))
}

fn test_gguf_roundtrip() -> Result<String> {
    let mut b = GgufBuilder::new();
    let kvs = [
        ("general.architecture", GgufValue::Str("parakeet".into())),
        ("stt.parakeet.encoder.d_model", GgufValue::U32(64)),
        ("stt.parakeet.encoder.use_bias", GgufValue::Bool(true)),
        ("stt.frontend.pre_emphasis", GgufValue::F32(0.97)),
        (
            "stt.parakeet.tdt.durations",
            GgufValue::Array(vec![GgufValue::I32(0), GgufValue::I32(1)]),
        ),
        (
            "tokenizer.ggml.tokens",
            GgufValue::Array(vec![
                GgufValue::Str("\u{2581}hi".into()),
                GgufValue::Str("<blank>".into()),
            ]),
        ),
    ];
    for (k, v) in kvs {
        b.add_kv(k, v);
    }
    let w_vals: Vec<f32> = (0..64).map(|i| (i as f32) * 0.125 - 4.0).collect();
    b.add_f32_tensor("test.f32", vec![64], &w_vals);
    let mut q8 = vec![0u8; 68];
    quantize_row_q8_0(&w_vals, &mut q8);
    b.add_raw_tensor("test.q8", vec![64], GgmlType::Q8_0, q8);

    let tmp = temp_file_path("gguf-roundtrip.gguf");
    fs::write(&tmp, b.build()).map_err(|e| Error::io("write temp gguf", e))?;
    let g = GgufFile::open(&tmp)?;
    let _ = fs::remove_file(&tmp);

    check!(
        g.version == 3
            && g.get_str("general.architecture") == Some("parakeet")
            && g.get_usize("stt.parakeet.encoder.d_model") == Some(64),
        "GGUF meta mismatch"
    );
    check!(
        g.tensor_by_name("test.f32")?.to_f32_vec()? == w_vals,
        "GGUF F32 mismatch"
    );
    let max_e = g
        .tensor_by_name("test.q8")?
        .to_f32_vec()?
        .iter()
        .zip(&w_vals)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    check!(
        max_e <= 0.05
            && GgmlType::Q8_0.checked_byte_len(31).is_err()
            && GgmlType::Unknown.checked_byte_len(32).is_err(),
        "GGUF Q8_0/len fail"
    );
    Ok(format!("v3 mmap ok, {} bytes, q8 max_err={max_e:.4}", g.file_size()))
}

fn test_wav_and_resample() -> Result<String> {
    let sr = 48_000u32;
    let s: Vec<f32> = (0..sr as usize)
        .map(|i| 0.5 * (2.0 * PI * 440.0 * (i as f32) / (sr as f32)).sin())
        .collect();
    let parsed = parse_wav_bytes(&write_wav_pcm16(&s, sr))?;
    let resampled = resample_to_16k(&parsed.samples, parsed.sample_rate);
    check!(
        resampled.len() == 16_000,
        "expected 16000 samples, got {}",
        resampled.len()
    );
    let pow = fft_real_power_spectrum(&resampled[4000..4512]);
    let peak = pow
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(i, _)| i);
    check!((13..=15).contains(&peak), "unexpected 440 Hz peak bin {peak}");
    Ok(format!("48k->16k len={}, 440Hz peak bin={peak}", resampled.len()))
}

fn test_fft_and_mel() -> Result<String> {
    let mut rng = Rng(0x1234_5678_9ABC_DEF0);
    let frame: Vec<f32> = (0..512).map(|_| rng.next_f32()).collect();
    let te: f32 = frame.iter().map(|x| x * x).sum();
    let pow = fft_real_power_spectrum(&frame);
    let rel = (te - (pow[0] + pow[256] + 2.0 * pow[1..256].iter().sum::<f32>()) / 512.0).abs() / te;
    check!(rel <= 1e-5, "FFT Parseval rel={rel}");
    let audio: Vec<f32> = (0..16_000)
        .map(|i| {
            let t = i as f32 / 16_000.0;
            0.3 * (2.0 * PI * 300.0 * t).sin() + 0.2 * (2.0 * PI * 1200.0 * t).sin()
        })
        .collect();
    let mel = MelFrontend::new(MelConfig::default())?.compute(&audio);
    check!(
        mel.n_frames == 101
            && mel.valid_frames == 100
            && mel.n_mels == 128
            && mel.data[100 * 128..].iter().all(|&v| v == 0.0),
        "mel shape/tail fail"
    );
    let mean32: f32 = (0..100).map(|t| mel.data[t * 128 + 32]).sum::<f32>() / 100.0;
    check!(mean32.abs() <= 1e-4, "expected zero mean, got {mean32}");
    let raw = MelFrontend::new(MelConfig {
        normalize: MelNormalize::None,
        ..MelConfig::default()
    })?
    .compute(&audio);
    check!(raw.data.iter().all(|v| v.is_finite()), "non-finite raw log-mel");
    Ok(format!(
        "Parseval rel={rel:.2e}, mel=[{}x{}] valid={}",
        mel.n_frames, mel.n_mels, mel.valid_frames
    ))
}

fn build_synthetic_parakeet_gguf(head_kind: &str) -> Vec<u8> {
    let mut b = GgufBuilder::new();
    let (nl, d, nh, dff, ksz, cs, nm, fo, ph, pl, jh, bid) = (
        2usize, 64usize, 4usize, 128usize, 5usize, 8usize, 32usize, 4usize, 32usize, 2usize, 32usize, 2usize,
    );
    let (vocab, durs, is_tdt) = (
        ["\u{2581}hello", "\u{2581}world", "<blank>"],
        [0i32, 1, 2, 3, 4],
        head_kind == "tdt",
    );
    let j_out = (bid + 1) + if is_tdt { durs.len() } else { 0 };

    for (k, v) in [
        ("general.architecture", GgufValue::Str("parakeet".into())),
        ("stt.variant", GgufValue::Str(format!("synthetic-{head_kind}"))),
        ("stt.parakeet.head_kind", GgufValue::Str(head_kind.into())),
        ("stt.frontend.num_mels", GgufValue::U32(nm as u32)),
        ("stt.frontend.pre_emphasis", GgufValue::F32(0.97)),
        ("stt.parakeet.encoder.n_layers", GgufValue::U32(nl as u32)),
        ("stt.parakeet.encoder.d_model", GgufValue::U32(d as u32)),
        ("stt.parakeet.encoder.n_heads", GgufValue::U32(nh as u32)),
        ("stt.parakeet.encoder.d_ff", GgufValue::U32(dff as u32)),
        ("stt.parakeet.encoder.conv_kernel", GgufValue::U32(ksz as u32)),
        ("stt.parakeet.encoder.subsampling_channels", GgufValue::U32(cs as u32)),
        ("stt.parakeet.encoder.use_bias", GgufValue::Bool(true)),
        ("stt.parakeet.encoder.xscaling", GgufValue::Bool(true)),
        ("stt.parakeet.predictor.hidden", GgufValue::U32(ph as u32)),
        ("stt.parakeet.predictor.n_layers", GgufValue::U32(pl as u32)),
        ("stt.parakeet.joint.hidden", GgufValue::U32(jh as u32)),
        ("stt.parakeet.joint.activation", GgufValue::Str("relu".into())),
        ("tokenizer.ggml.blank_token_id", GgufValue::U32(bid as u32)),
    ] {
        b.add_kv(k, v);
    }
    if is_tdt {
        b.add_kv(
            "stt.parakeet.tdt.durations",
            GgufValue::Array(durs.iter().map(|&x| GgufValue::I32(x)).collect()),
        );
    }
    b.add_kv(
        "tokenizer.ggml.tokens",
        GgufValue::Array(vocab.iter().map(|&s| GgufValue::Str(s.into())).collect()),
    );

    let mut rng = Rng(0x00C0_FFEE_1234_5678);
    let mut small = |n: usize, s: f32| -> Vec<f32> { (0..n).map(|_| rng.next_f32() * s).collect() };
    let add_q8 = |b: &mut GgufBuilder, name: &str, rows: usize, cols: usize, vals: &[f32]| {
        let rb = (cols / 32) * 34;
        let mut raw = vec![0u8; rows * rb];
        for r in 0..rows {
            quantize_row_q8_0(&vals[r * cols..(r + 1) * cols], &mut raw[r * rb..(r + 1) * rb]);
        }
        b.add_raw_tensor(name, vec![cols, rows], GgmlType::Q8_0, raw);
    };

    for (idx, dims, n) in [
        ("0", vec![3, 3, 1, cs], cs * 9),
        ("2", vec![3, 3, 1, cs], cs * 9),
        ("3", vec![1, 1, cs, cs], cs * cs),
        ("5", vec![3, 3, 1, cs], cs * 9),
        ("6", vec![1, 1, cs, cs], cs * cs),
    ] {
        b.add_f32_tensor(format!("enc.pre_encode.conv.{idx}.weight"), dims, &small(n, 0.1));
        b.add_f32_tensor(format!("enc.pre_encode.conv.{idx}.bias"), vec![cs], &vec![0.0; cs]);
    }
    add_q8(
        &mut b,
        "enc.pre_encode.out.weight",
        d,
        cs * fo,
        &small(d * cs * fo, 0.1),
    );
    b.add_f32_tensor("enc.pre_encode.out.bias", vec![d], &vec![0.0; d]);

    let (ones, zeros) = (vec![1.0f32; d], vec![0.0f32; d]);
    for l in 0..nl {
        let p = format!("enc.blocks.{l}");
        for ln in ["norm_ff1", "norm_attn", "norm_conv", "norm_ff2", "norm_out"] {
            b.add_f32_tensor(format!("{p}.{ln}.weight"), vec![d], &ones);
            b.add_f32_tensor(format!("{p}.{ln}.bias"), vec![d], &zeros);
        }
        for ff in ["ff1", "ff2"] {
            add_q8(
                &mut b,
                &format!("{p}.{ff}.linear1.weight"),
                dff,
                d,
                &small(dff * d, 0.08),
            );
            b.add_f32_tensor(format!("{p}.{ff}.linear1.bias"), vec![dff], &vec![0.0; dff]);
            add_q8(
                &mut b,
                &format!("{p}.{ff}.linear2.weight"),
                d,
                dff,
                &small(d * dff, 0.08),
            );
            b.add_f32_tensor(format!("{p}.{ff}.linear2.bias"), vec![d], &zeros);
        }
        for proj in ["linear_q", "linear_k", "linear_v", "linear_out"] {
            add_q8(&mut b, &format!("{p}.attn.{proj}.weight"), d, d, &small(d * d, 0.08));
            b.add_f32_tensor(format!("{p}.attn.{proj}.bias"), vec![d], &zeros);
        }
        add_q8(
            &mut b,
            &format!("{p}.attn.linear_pos.weight"),
            d,
            d,
            &small(d * d, 0.08),
        );
        for pb in ["pos_bias_u", "pos_bias_v"] {
            b.add_f32_tensor(format!("{p}.attn.{pb}"), vec![d / nh, nh], &small(d, 0.05));
        }
        b.add_f16_tensor(
            format!("{p}.conv.pointwise1.weight"),
            vec![1, d, 2 * d],
            &small(2 * d * d, 0.08),
        );
        b.add_f32_tensor(format!("{p}.conv.pointwise1.bias"), vec![2 * d], &vec![0.0; 2 * d]);
        b.add_f32_tensor(
            format!("{p}.conv.depthwise.weight"),
            vec![ksz, 1, d],
            &small(d * ksz, 0.1),
        );
        b.add_f32_tensor(format!("{p}.conv.depthwise.bias"), vec![d], &zeros);
        for (suf, vals) in [
            ("weight", &ones),
            ("bias", &zeros),
            ("running_mean", &zeros),
            ("running_var", &ones),
        ] {
            b.add_f32_tensor(format!("{p}.conv.bn.{suf}"), vec![d], vals);
        }
        b.add_f16_tensor(
            format!("{p}.conv.pointwise2.weight"),
            vec![1, d, d],
            &small(d * d, 0.08),
        );
        b.add_f32_tensor(format!("{p}.conv.pointwise2.bias"), vec![d], &zeros);
    }

    let mut embed = vec![0.0f32; 3 * ph];
    (embed[2 * ph], embed[1], embed[ph + 2]) = (1.0, 1.0, 1.0);
    b.add_f32_tensor("pred.embed.weight", vec![ph, 3], &embed);
    for l in 0..pl {
        let (mut w_ih, mut bs) = (vec![0.0f32; 4 * ph * ph], vec![0.0f32; 4 * ph]);
        for j in 0..ph {
            (bs[j], bs[ph + j], bs[3 * ph + j], w_ih[(2 * ph + j) * ph + j]) = (6.0, -6.0, 6.0, 4.0);
        }
        b.add_f32_tensor(format!("pred.lstm.{l}.Wx"), vec![ph, 4 * ph], &w_ih);
        b.add_f32_tensor(format!("pred.lstm.{l}.Wh"), vec![ph, 4 * ph], &vec![0.0; 4 * ph * ph]);
        b.add_f32_tensor(format!("pred.lstm.{l}.bias"), vec![4 * ph], &bs);
    }

    b.add_f32_tensor("joint.enc.weight", vec![d, jh], &small(jh * d, 1e-4));
    b.add_f32_tensor("joint.enc.bias", vec![jh], &vec![0.0; jh]);
    let mut jpw = vec![0.0f32; jh * ph];
    for j in 0..3 {
        jpw[j * ph + j] = 1.0;
    }
    b.add_f32_tensor("joint.pred.weight", vec![ph, jh], &jpw);
    b.add_f32_tensor("joint.pred.bias", vec![jh], &vec![0.0; jh]);
    let (mut jow, mut job) = (vec![0.0f32; j_out * jh], vec![0.0f32; j_out]);
    (jow[0], jow[jh + 1], jow[2 * jh + 2]) = (10.0, 10.0, 10.0);
    if is_tdt {
        job[(bid + 1) + 1] = 5.0;
    }
    b.add_f32_tensor("joint.out.weight", vec![jh, j_out], &jow);
    b.add_f32_tensor("joint.out.bias", vec![j_out], &job);
    b.build()
}

fn test_parakeet_end_to_end() -> Result<String> {
    let audio: Vec<f32> = (0..6400)
        .map(|i| 0.4 * (2.0 * PI * 440.0 * (i as f32) / 16_000.0).sin())
        .collect();
    let ctx = ComputeContext::new(BackendKind::Cpu, 1);
    for kind in ["tdt", "rnnt"] {
        let res = ParakeetModel::from_gguf(GgufFile::from_bytes(build_synthetic_parakeet_gguf(kind))?)?
            .transcribe(&audio, &ctx)?;
        check!(
            res.text == "hello world",
            "synthetic {kind} expected 'hello world', got '{}'",
            res.text
        );
    }
    Ok("both TDT & RNN-T 2-layer FastConformer (1T CPU) decoded 'hello world'".into())
}

#[cfg(target_os = "macos")]
fn test_metal_and_fused() -> Result<String> {
    let dev = crate::metal::MetalDevice::new()?;
    let probe = dev.buffer_from_bytes(&[1u8, 2, 3, 4])?;
    check!(
        probe.as_u8_slice()? == [1u8, 2, 3, 4],
        "MetalBuffer::as_u8_slice mismatch"
    );
    check!(
        dev.matmul_resident(GgmlType::Q8_0, &[0.0; 32], &probe, 0, None, 1, 32, 32, &mut [0.0; 32])
            .is_err(),
        "OOB weight not rejected"
    );
    check!(
        dev.matmul_resident(
            GgmlType::F32,
            &[0.0; 4],
            &dev.alloc_shared(64)?,
            0,
            Some(&[0.0; 2]),
            1,
            4,
            4,
            &mut [0.0; 4]
        )
        .is_err(),
        "short bias not rejected"
    );

    let mut rng = Rng(0xABCD_1234_EF56_7890);
    let (mut wq8, mut wf16) = (0.0f32, 0.0f32);
    for &(m, k, n) in &[(1usize, 1024usize, 512usize), (37, 1024, 528), (70, 1024, 528)] {
        let x: Vec<f32> = (0..m * k).map(|_| rng.next_f32() * 0.5).collect();
        let wf: Vec<f32> = (0..n * k).map(|_| rng.next_f32() * 0.5).collect();
        let bias: Vec<f32> = (0..n).map(|_| rng.next_f32() * 0.1).collect();
        let rb = (k / 32) * 34;
        let mut w_q8 = vec![0u8; n * rb];
        for r in 0..n {
            quantize_row_q8_0(&wf[r * k..(r + 1) * k], &mut w_q8[r * rb..(r + 1) * rb]);
        }
        let mut ym = vec![0.0f32; m * n];
        dev.matmul_bytes(GgmlType::Q8_0, &x, &w_q8, Some(&bias), m, n, k, &mut ym)?;
        for mi in 0..m {
            for ni in 0..n {
                let ex = dot_q8_0_f32_exact(&w_q8[ni * rb..(ni + 1) * rb], &x[mi * k..(mi + 1) * k]) + bias[ni];
                wq8 = wq8.max((ym[mi * n + ni] - ex).abs());
            }
        }
        let w_f16: Vec<u8> = wf.iter().flat_map(|&v| f32_to_f16(v).to_le_bytes()).collect();
        let (mut yf_m, mut yf_c) = (vec![0.0f32; m * n], vec![0.0f32; m * n]);
        dev.matmul_bytes(GgmlType::F16, &x, &w_f16, Some(&bias), m, n, k, &mut yf_m)?;
        matmul_f16_cpu(&x, &w_f16, Some(&bias), m, n, k, &mut yf_c, 4);
        for (a, b) in yf_m.iter().zip(&yf_c) {
            wf16 = wf16.max((a - b).abs());
        }
    }
    check!(wq8 <= 1e-2 && wf16 <= 1e-2, "Metal matmul drift: q8={wq8} f16={wf16}");

    let audio: Vec<f32> = (0..6400)
        .map(|i| 0.4 * (2.0 * PI * 440.0 * (i as f32) / 16_000.0).sin())
        .collect();
    let model = ParakeetModel::from_gguf(GgufFile::from_bytes(build_synthetic_parakeet_gguf("rnnt"))?)?;
    let mel = model.mel_frontend.compute(&audio);
    let (enc_c, tc) = model.encode(&mel, &ComputeContext::new(BackendKind::Cpu, 2))?;
    let (enc_g, tg) = model.encode(&mel, &ComputeContext::new(BackendKind::Metal, 2))?;
    check!(tc == tg, "fused Metal t_enc mismatch: {tg} vs {tc}");
    let diff = enc_c
        .iter()
        .zip(&enc_g)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    check!(diff <= 0.05, "fused Metal vs CPU encoder max_abs={diff} > 0.05");
    Ok(format!(
        "GPU='{}', q8={wq8:.1e}, f16={wf16:.1e}, fused_enc_diff={diff:.2e}",
        dev.name()
    ))
}

fn test_sqlite_fts5() -> Result<String> {
    let store = HistoryStore::open_in_memory()?;
    store.insert("The quick brown fox jumps over the lazy dog", "parakeet", 1200)?;
    store.insert(
        "Parakeet FastConformer quantized inference on Apple Silicon Metal",
        "parakeet",
        850,
    )?;
    store.insert(
        "Parakeet Metal shaders run quantized inference fast on Apple Silicon",
        "parakeet",
        910,
    )?;
    let hits = store.search_bm25(&sanitize_fts5_query("Parakeet Metal"), 10)?;
    check!(
        store.count()? == 3 && hits.len() == 2 && hits[0].snippet.contains('['),
        "FTS5 hit/snippet fail"
    );
    check!(
        store
            .search_bm25(&sanitize_fts5_query("nonexistent_zxq99"), 10)?
            .is_empty(),
        "expected 0 hits"
    );
    Ok(format!("hits={}, snippet=\"{}\"", hits.len(), hits[0].snippet))
}

fn test_config_and_ipc() -> Result<String> {
    use crate::config::TriggerMode;
    use crate::platform::{HotkeyEvent, TriggerAction, TriggerStateMachine};
    use std::time::Duration;

    let cfg = Config::parse_toml(
        "[engine]\nbackend = \"cpu\"\nthreads = 6\n[input]\nauto_paste = false\ntrigger_mode = \"both\"\ntap_threshold_ms = 250\n[ui]\nhud_position = \"bottom\"\n[replacements]\n\"screw tape\" = \"screwtape\"\n",
    );
    check!(
        cfg.backend == BackendKind::Cpu
            && cfg.threads == 6
            && !cfg.auto_paste
            && cfg.trigger_mode == TriggerMode::Both
            && cfg.hud_position == HudPosition::Bottom
            && cfg.apply_replacements("hi screw tape") == "hi screwtape",
        "TOML mismatch"
    );
    let (mut sm, t0) = (TriggerStateMachine::new(TriggerMode::Both, 250), Instant::now());
    check!(
        sm.on_event(HotkeyEvent::Pressed, t0) == TriggerAction::StartRecording
            && sm.on_event(HotkeyEvent::Released, t0 + Duration::from_millis(400)) == TriggerAction::StopAndTranscribe
            && sm.on_event(HotkeyEvent::Pressed, t0) == TriggerAction::StartRecording
            && sm.on_event(HotkeyEvent::Released, t0 + Duration::from_millis(80)) == TriggerAction::None
            && sm.is_recording()
            && sm.on_event(HotkeyEvent::Pressed, t0 + Duration::from_millis(500)) == TriggerAction::StopAndTranscribe,
        "FSM failed"
    );
    let sock = temp_file_path("ipc-test.sock");
    let server = IpcServer::bind(&sock)?;
    let sock_c = sock.clone();
    let h = thread::spawn(move || {
        Ok::<_, Error>((
            send_command(&sock_c, IpcCommand::Status)?,
            send_command(&sock_c, IpcCommand::Toggle)?,
        ))
    });
    for _ in 0..2 {
        server.accept_and_handle_timeout(Duration::from_secs(2), |c| {
            if IpcCommand::parse(c) == Some(IpcCommand::Status) {
                "idle".into()
            } else {
                "recording".into()
            }
        })?;
    }
    let (r1, r2) = h.join().map_err(|_| Error::Other("IPC thread panicked".into()))??;
    check!(r1 == "idle" && r2 == "recording", "IPC mismatch: {r1}/{r2}");
    Ok("TOML + replacements + hold/tap FSM + Unix IPC ok".into())
}

fn temp_file_path(suffix: &str) -> PathBuf {
    std::env::temp_dir().join(format!("screwtape-{}-{suffix}", std::process::id()))
}

#[optimize(size)]
pub fn run_bench_kernels(iters: usize, fts_rows: usize) -> Result<()> {
    let n_cpus = thread::available_parallelism().map(usize::from).unwrap_or(4);
    println!("=== screwtape kernel benchmarks (iters={iters}, cpus={n_cpus}) ===");
    #[cfg(target_os = "macos")]
    let metal_dev = crate::metal::MetalDevice::new().ok();
    let mut rng = Rng(0xFEED_FACE_1234_9999);

    println!("\n[1] Q8_0 Matrix Multiply (SIMD CPU vs Metal simdgroup GPU):");
    for (label, m, k, n) in [
        ("MatVec (1x1024x4096)", 1usize, 1024usize, 4096usize),
        ("FFN-up (138x1024x4096)", 138, 1024, 4096),
        ("FFN-dn (138x4096x1024)", 138, 4096, 1024),
    ] {
        let x: Vec<f32> = (0..m * k).map(|_| rng.next_f32() * 0.5).collect();
        let rb = (k / 32) * 34;
        let (mut w_q8, mut tmp, mut y) = (vec![0u8; n * rb], vec![0.0f32; k], vec![0.0f32; m * n]);
        for r in 0..n {
            for v in &mut tmp {
                *v = rng.next_f32() * 0.5;
            }
            quantize_row_q8_0(&tmp, &mut w_q8[r * rb..(r + 1) * rb]);
        }
        let (flops, wb) = (2.0 * (m * n * k) as f64, (n * rb) as f64);
        let mut bcpu = |th| {
            matmul_q8_0_cpu(&x, &w_q8, None, m, n, k, &mut y, th);
            let t0 = Instant::now();
            for _ in 0..iters {
                matmul_q8_0_cpu(&x, &w_q8, None, m, n, k, &mut y, th);
            }
            (t0.elapsed().as_secs_f64() * 1000.0) / iters as f64
        };
        let (c1, cmt) = (bcpu(1), bcpu(n_cpus));
        println!(
            "  {label}: CPU 1T={c1:.3}ms ({:.1} GF/s) | {n_cpus}T={cmt:.3}ms ({:.1} GF/s)",
            flops / (c1 * 1e6),
            flops / (cmt * 1e6)
        );
        #[cfg(target_os = "macos")]
        if let Some(ref dev) = metal_dev {
            let bn = iters.max(16);
            let (xb, wb_m, yb) = (
                dev.buffer_from_f32(&x)?,
                dev.buffer_from_bytes(&w_q8)?,
                dev.alloc_shared(m * n * 4)?,
            );
            let _ = dev.dispatch_q8_bench(false, &xb, &wb_m, None, &yb, m, n, k, 1)?;
            let mms = dev.dispatch_q8_bench(false, &xb, &wb_m, None, &yb, m, n, k, bn)?;
            let (mut xh, yh) = (dev.alloc_shared(m * k * 2)?, dev.alloc_shared(m * n * 2)?);
            xh.write_f32_as_f16(&x)?;
            let _ = dev.dispatch_q8_bench(true, &xh, &wb_m, None, &yh, m, n, k, 1)?;
            let hms = dev.dispatch_q8_bench(true, &xh, &wb_m, None, &yh, m, n, k, bn)?;
            println!(
                "    Metal ({}): F32={mms:.3}ms ({:.1} GB/s) | F16={hms:.3}ms ({:.1} GB/s, {:.2}x vs CPU)",
                dev.name(),
                wb / (mms * 1e6),
                wb / (hms * 1e6),
                cmt / hms
            );
        }
    }

    println!("\n[2] NeMo 128-bin Mel Spectrogram:");
    let fe = MelFrontend::new(MelConfig::default())?;
    for (name, dur_s) in [("11.0s", 11.0f64), ("35.332s", 35.332f64)] {
        let audio: Vec<f32> = (0..(dur_s * 16_000.0).round() as usize)
            .map(|i| ((i as f32) * 0.05).sin() * 0.3)
            .collect();
        let _ = fe.compute(&audio);
        let (t0, mut frames) = (Instant::now(), 0);
        for _ in 0..5 {
            frames = fe.compute(&audio).n_frames;
        }
        println!(
            "  {name:<8}: {:>6.2} ms (frames={frames})",
            t0.elapsed().as_secs_f64() * 200.0
        );
    }

    println!("\n[3] SQLite3 FTS5 BM25 ({fts_rows} rows):");
    let db_path = temp_file_path("bench-fts5.sqlite3");
    let _ = fs::remove_file(&db_path);
    let store = HistoryStore::open(&db_path)?;
    let phrases = [
        "Parakeet FastConformer quantized encoder design review",
        "Apple Silicon Metal shader bandwidth vs NEON sdot",
        "Nix flake build Cranelift dev and LLVM LTO release",
        "SQLite FTS5 BM25 dictation history latency check",
    ];
    let owned: Vec<String> = (0..fts_rows)
        .map(|i| {
            if i == fts_rows / 2 {
                format!("{} needle_parakeet_quantum_anchor row_{i}", phrases[i % phrases.len()])
            } else {
                format!("{} s{} t{}", phrases[i % phrases.len()], i / 16, i % 97)
            }
        })
        .collect();
    let refs: Vec<_> = owned
        .iter()
        .enumerate()
        .map(|(i, s)| (1_700_000_000 + i as i64, 1500, "parakeet", s.as_str()))
        .collect();
    let t_ins = Instant::now();
    store.insert_bulk(&refs)?;
    println!(
        "  Bulk insert {fts_rows} rows: {:.2} ms",
        t_ins.elapsed().as_secs_f64() * 1000.0
    );
    for (lbl, raw_q) in [
        ("rare", "needle_parakeet_quantum_anchor"),
        ("multi", "Apple Silicon Metal NEON"),
        ("broad", "FastConformer"),
        ("miss", "xylophone_quasar_99"),
    ] {
        let q = sanitize_fts5_query(raw_q);
        let mut hits = store.search_bm25(&q, 20)?.len();
        let mut times: Vec<f64> = (0..200)
            .map(|_| {
                let ts = Instant::now();
                hits = store.search_bm25(&q, 20).map_or(0, |v| v.len());
                ts.elapsed().as_secs_f64() * 1000.0
            })
            .collect();
        times.sort_by(f64::total_cmp);
        println!(
            "  {lbl:<6}: hits={hits:<2} | p50={:.3} ms | p95={:.3} ms",
            times[100], times[190]
        );
    }

    if let (Ok(mp), Ok(wp)) = (
        std::env::var("SCREWTAPE_BENCH_MODEL"),
        std::env::var("SCREWTAPE_BENCH_WAV"),
    ) {
        println!("\n[4] Real Parakeet GGUF Cold vs Warm:");
        let t_load = Instant::now();
        let model = ParakeetModel::from_gguf(GgufFile::open(std::path::Path::new(&mp))?)?;
        let (load_ms, audio) = (
            t_load.elapsed().as_secs_f64() * 1000.0,
            crate::wav::read_wav_16k_mono(std::path::Path::new(&wp))?,
        );
        let (audio_s, ctx) = (
            audio.len() as f64 / 16_000.0,
            ComputeContext::new(BackendKind::Metal, n_cpus),
        );
        let runs = [
            ("COLD ", model.transcribe(&audio, &ctx)?),
            ("WARM1", model.transcribe(&audio, &ctx)?),
            ("WARM2", model.transcribe(&audio, &ctx)?),
            ("WARM3", model.transcribe(&audio, &ctx)?),
        ];
        println!(
            "  audio={audio_s:.2}s load={load_ms:.1}ms backend={}",
            ctx.backend_label()
        );
        for (tag, r) in &runs[..3] {
            let tot = r.mel_ms + r.encode_ms + r.decode_ms;
            println!(
                "  {tag}: mel={:.2}ms enc={:.1}ms dec={:.1}ms tot={tot:.1}ms ({:.1}x RT)",
                r.mel_ms,
                r.encode_ms,
                r.decode_ms,
                audio_s * 1000.0 / tot
            );
        }
        let best = runs[1..]
            .iter()
            .map(|(_, r)| r.mel_ms + r.encode_ms + r.decode_ms)
            .fold(f64::INFINITY, f64::min);
        println!(
            "  BEST : tot={best:.1}ms ({:.1}x RT) | \"{}\"",
            audio_s * 1000.0 / best,
            runs[1].1.text
        );
    }

    drop(store);
    for suf in ["", "-wal", "-shm"] {
        let _ = fs::remove_file(format!("{}{suf}", db_path.display()));
    }
    Ok(())
}
