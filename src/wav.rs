//! Pure-Rust WAV reader (PCM16/24/32 + F32 + WAVE_FORMAT_EXTENSIBLE),
//! mono mixdown, and windowed-sinc resampler to 16 kHz.

use crate::error::{Error, Result};
use std::f32::consts::PI;
use std::fs;
use std::path::Path;

pub const TARGET_SAMPLE_RATE: u32 = 16_000;

#[derive(Debug, Clone)]
pub struct WavAudio {
    pub sample_rate: u32,
    pub samples: Vec<f32>,
}

/// Convert a 16 kHz mono sample count to rounded milliseconds.
pub fn duration_ms(n_samples: usize) -> i64 {
    ((n_samples as f64) * 1000.0 / f64::from(TARGET_SAMPLE_RATE)).round() as i64
}

pub fn read_wav_file(path: &Path) -> Result<WavAudio> {
    let bytes = fs::read(path).map_err(|e| Error::io(format!("failed to read {}", path.display()), e))?;
    parse_wav_bytes(&bytes)
}

pub fn read_wav_16k_mono(path: &Path) -> Result<Vec<f32>> {
    let wav = read_wav_file(path)?;
    Ok(resample_to_16k(&wav.samples, wav.sample_rate))
}

pub fn parse_wav_bytes(data: &[u8]) -> Result<WavAudio> {
    if data.len() < 12 || &data[0..4] != b"RIFF" || &data[8..12] != b"WAVE" {
        return Err(Error::Wav("invalid WAV header (missing RIFF/WAVE)".into()));
    }

    let mut pos = 12usize;
    let mut audio_format: Option<u16> = None;
    let mut channels: u16 = 0;
    let mut sample_rate: u32 = 0;
    let mut bits_per_sample: u16 = 0;
    let mut raw_data: Option<&[u8]> = None;

    while pos + 8 <= data.len() {
        let chunk_id = &data[pos..pos + 4];
        let chunk_size = u32::from_le_bytes(data[pos + 4..pos + 8].try_into().unwrap()) as usize;
        pos += 8;

        let end = pos.saturating_add(chunk_size).min(data.len());
        let payload = &data[pos..end];

        if chunk_id == b"fmt " {
            if payload.len() < 16 {
                return Err(Error::Wav("truncated WAV fmt chunk".into()));
            }
            let mut fmt = u16::from_le_bytes([payload[0], payload[1]]);
            channels = u16::from_le_bytes([payload[2], payload[3]]);
            sample_rate = u32::from_le_bytes(payload[4..8].try_into().unwrap());
            bits_per_sample = u16::from_le_bytes([payload[14], payload[15]]);

            // WAVE_FORMAT_EXTENSIBLE (0xFFFE): actual format tag is at SubFormat[0..2] (offset 24).
            if fmt == 0xFFFE && payload.len() >= 26 {
                fmt = u16::from_le_bytes([payload[24], payload[25]]);
            }
            audio_format = Some(fmt);
        } else if chunk_id == b"data" {
            raw_data = Some(payload);
        }

        // RIFF chunks are word-aligned (even byte boundary).
        pos = end + (chunk_size & 1);
    }

    let fmt = audio_format.ok_or_else(|| Error::Wav("WAV missing fmt chunk".into()))?;
    let payload = raw_data.ok_or_else(|| Error::Wav("WAV missing data chunk".into()))?;
    if channels == 0 || sample_rate == 0 {
        return Err(Error::Wav("invalid WAV channels or sample rate".into()));
    }

    let ch = usize::from(channels);
    let inv_ch = 1.0f32 / (ch as f32);
    let bytes_per_sample = match (fmt, bits_per_sample) {
        (1, 16) => 2usize,
        (1, 24) => 3usize,
        (1, 32) | (3, 32) => 4usize,
        _ => {
            return Err(Error::Wav(format!(
                "unsupported WAV format tag={fmt} bits={bits_per_sample}"
            )));
        }
    };
    let frame_bytes = bytes_per_sample * ch;
    let mut mono = Vec::with_capacity(payload.len() / frame_bytes);

    match (fmt, bits_per_sample) {
        (1, 16) => {
            for frame in payload.chunks_exact(frame_bytes) {
                let (samples, _) = frame.as_chunks::<2>();
                let sum: f32 = samples
                    .iter()
                    .map(|&b| f32::from(i16::from_le_bytes(b)) / 32768.0)
                    .sum();
                mono.push(sum * inv_ch);
            }
        }
        (1, 24) => {
            for frame in payload.chunks_exact(frame_bytes) {
                let (samples, _) = frame.as_chunks::<3>();
                let sum: f32 = samples
                    .iter()
                    .map(|&[b0, b1, b2]| {
                        let v = i32::from(b0) | (i32::from(b1) << 8) | (i32::from(b2 as i8) << 16);
                        (v as f32) / 8_388_608.0
                    })
                    .sum();
                mono.push(sum * inv_ch);
            }
        }
        (1, 32) => {
            for frame in payload.chunks_exact(frame_bytes) {
                let (samples, _) = frame.as_chunks::<4>();
                let sum: f32 = samples
                    .iter()
                    .map(|&b| (f64::from(i32::from_le_bytes(b)) / 2_147_483_648.0) as f32)
                    .sum();
                mono.push(sum * inv_ch);
            }
        }
        (3, 32) => {
            for frame in payload.chunks_exact(frame_bytes) {
                let (samples, _) = frame.as_chunks::<4>();
                let sum: f32 = samples.iter().map(|&b| f32::from_le_bytes(b)).sum();
                mono.push(sum * inv_ch);
            }
        }
        _ => unreachable!(),
    }

    Ok(WavAudio {
        sample_rate,
        samples: mono,
    })
}

/// Anti-aliased Hann-windowed sinc resampler to 16 kHz.
pub fn resample_to_16k(samples: &[f32], src_rate: u32) -> Vec<f32> {
    if src_rate == TARGET_SAMPLE_RATE || samples.is_empty() {
        return samples.to_vec();
    }

    let ratio = f64::from(TARGET_SAMPLE_RATE) / f64::from(src_rate);
    let out_len = ((samples.len() as f64) * ratio).round() as usize;
    if out_len == 0 {
        return Vec::new();
    }

    let cutoff = ratio.min(1.0) as f32;
    let half_width: i32 = if ratio < 1.0 {
        ((16.0 / ratio).ceil() as i32).min(64)
    } else {
        16
    };
    let hw_f = half_width as f32;
    let n_in = samples.len() as i32;

    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let center = (i as f64) / ratio;
        let center_i = center.floor() as i32;
        let start = (center_i - half_width + 1).max(0);
        let end = (center_i + half_width).min(n_in - 1);

        let mut acc = 0.0f32;
        let mut wsum = 0.0f32;
        for j in start..=end {
            let x = (f64::from(j) - center) as f32;
            let sinc = if x.abs() < 1e-6 {
                cutoff
            } else {
                (PI * x * cutoff).sin() / (PI * x)
            };
            let win = 0.5 * (1.0 + (PI * x / hw_f).cos());
            let w = sinc * win;
            acc += samples[j as usize] * w;
            wsum += w;
        }
        out.push(if wsum.abs() > 1e-12 { acc / wsum } else { 0.0 });
    }
    out
}

/// Encode mono f32 [-1, 1] samples into a standard PCM16 WAV byte buffer.
pub fn write_wav_pcm16(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    let data_bytes = u32::try_from(samples.len().saturating_mul(2)).unwrap_or(u32::MAX - 36);
    let riff_size = 36u32.saturating_add(data_bytes);
    let byte_rate = sample_rate * 2;

    let mut buf = Vec::with_capacity(44 + data_bytes as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&riff_size.to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&byte_rate.to_le_bytes());
    buf.extend_from_slice(&2u16.to_le_bytes());
    buf.extend_from_slice(&16u16.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples.iter().take((data_bytes / 2) as usize) {
        let clamped = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        buf.extend_from_slice(&clamped.to_le_bytes());
    }
    buf
}
