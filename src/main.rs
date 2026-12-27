//! `screwtape`: minimal, pure-Rust local voice dictation engine.
#![feature(f16, portable_simd, likely_unlikely, try_blocks)]

mod accel;
mod cli;
mod config;
mod daemon;
mod download;
mod error;
mod gguf;
mod history;
mod hud_render;
mod ipc;
mod mel;
#[cfg(target_os = "macos")]
mod metal;
mod parakeet;
mod platform;
mod selftest;
mod wav;

use crate::accel::ComputeContext;
use crate::cli::{Command, HELP_TEXT, parse_args};
use crate::config::Config;
use crate::daemon::FramePacer;
use crate::error::{Error, Result};
use crate::gguf::GgufFile;
use crate::history::HistoryStore;
use crate::ipc::{IpcCommand, send_command};
use crate::parakeet::{ParakeetHparams, ParakeetModel};
use crate::platform::{HudOverlay, HudState, NativeHudOverlay};
use crate::wav::{duration_ms, read_wav_16k_mono};
use std::collections::BTreeMap;
use std::path::Path;
use std::process::ExitCode;
use std::time::{Duration, Instant};

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

#[optimize(size)]
fn run() -> Result<()> {
    let cmd = parse_args(std::env::args())?;
    let cfg = Config::load_default();

    match cmd {
        Command::Help => {
            print!("{HELP_TEXT}");
            Ok(())
        }
        Command::Inspect { model } => cmd_inspect(&model),
        Command::Transcribe {
            wav,
            model,
            backend,
            threads,
            no_history,
        } => {
            let model_path = model
                .or_else(|| cfg.model_path.clone())
                .ok_or_else(|| Error::Cli("missing --model <model.gguf> (or set `model` in config.toml)".into()))?;
            let req_backend = backend.unwrap_or(cfg.backend);
            let n_threads = threads.unwrap_or(cfg.threads);
            // Overlap Metal/GPU device init with GGUF mmap + prefault + WAV decode + Mel spectrogram.
            let (ctx, loaded) = std::thread::scope(|s| {
                let h = s.spawn(|| -> Result<_> {
                    let t_load = Instant::now();
                    let gguf = GgufFile::open(&model_path)?;
                    gguf.advise_willneed();
                    let parakeet = ParakeetModel::from_gguf(gguf)?;
                    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
                    let audio = read_wav_16k_mono(&wav)?;
                    let dur_ms = duration_ms(audio.len());
                    let t_mel = Instant::now();
                    let mel = parakeet.mel_frontend.compute(&audio);
                    let mel_ms = t_mel.elapsed().as_secs_f64() * 1000.0;
                    Ok((parakeet, load_ms, dur_ms, mel, mel_ms))
                });
                let ctx = ComputeContext::new(req_backend, n_threads);
                let loaded = h
                    .join()
                    .map_err(|_| Error::Other("model/mel loader thread panicked".into()))?;
                Ok::<_, Error>((ctx, loaded?))
            })?;
            let (parakeet, load_ms, dur_ms, mel, mel_ms) = loaded;
            let res = parakeet.transcribe_mel(&mel, mel_ms, &ctx)?;
            let final_text = cfg.apply_replacements(&res.text);
            println!("{final_text}");
            eprintln!(
                "[screwtape] backend={} variant={} load={:.1}ms mel={:.2}ms encode={:.1}ms decode={:.1}ms (t_mel={} t_enc={})",
                ctx.backend_label(),
                parakeet.hp.variant,
                load_ms,
                res.mel_ms,
                res.encode_ms,
                res.decode_ms,
                res.t_mel,
                res.t_enc
            );
            if !no_history && !final_text.is_empty() {
                match HistoryStore::open(&cfg.db_path) {
                    Ok(store) => {
                        if let Err(e) = store.insert(&final_text, &parakeet.hp.variant, dur_ms) {
                            eprintln!("[screwtape] history insert error: {e}");
                        }
                    }
                    Err(e) => eprintln!("[screwtape] history open error: {e}"),
                }
            }
            Ok(())
        }
        Command::History { search, add, limit, db } => {
            let db_path = db.unwrap_or(cfg.db_path);
            if let Some(text) = add {
                let id = HistoryStore::open(&db_path)?.insert(&text, "manual", 0)?;
                println!("added history entry #{id}");
                return Ok(());
            }
            let store = HistoryStore::open_readonly(&db_path)?;
            if let Some(query) = search {
                for h in store.search_raw(&query, limit)? {
                    println!(
                        "#{:<5} [{:>7.3}] {} — {}",
                        h.entry.id, h.bm25_score, h.entry.model, h.snippet
                    );
                }
            } else {
                for e in store.list(limit)? {
                    println!("#{:<5} [{}] {}", e.id, e.model, e.text);
                }
            }
            Ok(())
        }
        Command::Ipc { action, socket } => {
            println!("{}", send_command(&socket.unwrap_or(cfg.socket_path), action)?);
            Ok(())
        }
        Command::Daemon { model, backend, socket } => {
            let sock = socket.unwrap_or_else(|| cfg.socket_path.clone());
            if send_command(&sock, IpcCommand::Ping).is_ok() {
                eprintln!("[screwtape] daemon already running on {}", sock.display());
                return Ok(());
            }
            let ctx = ComputeContext::new(backend.unwrap_or(cfg.backend), cfg.threads);
            let loaded_model = match model.or_else(|| cfg.model_path.clone()) {
                Some(p) => Some(ParakeetModel::from_gguf(GgufFile::open(&p)?)?),
                None => None,
            };
            daemon::run_daemon(&sock, cfg, loaded_model, &ctx)
        }
        Command::Download {
            model,
            list,
            dir,
            force,
        } => {
            let Some(model_id) = model.filter(|_| !list) else {
                print!("{}", download::format_catalog());
                return Ok(());
            };
            let path = download::download_model(&model_id, dir.as_deref(), force)?;
            println!("ready: {}", path.display());
            Ok(())
        }
        Command::InitConfig { path, force } => {
            let written = Config::write_starter_config(&path.unwrap_or_else(Config::default_path), force)?;
            println!("wrote {}", written.display());
            Ok(())
        }
        Command::HudDemo => cmd_hud_demo(&cfg),
        Command::SelfTest { cpu_only } => selftest::run_self_test(cpu_only),
        Command::BenchKernels { iters, rows } => selftest::run_bench_kernels(iters, rows),
    }
}

#[optimize(size)]
fn cmd_inspect(path: &Path) -> Result<()> {
    let gguf = GgufFile::open(path)?;
    println!(
        "File      : {} ({:.2} MiB)",
        path.display(),
        gguf.file_size() as f64 / (1024.0 * 1024.0)
    );
    println!(
        "GGUF      : v{} (alignment={}, data_offset={})",
        gguf.version, gguf.alignment, gguf.data_offset
    );
    println!("Metadata  : {} keys", gguf.metadata.len());
    for k in &gguf.metadata_order {
        if let Some(v) = gguf.metadata.get(k) {
            println!("  {k} = {}", v.summary());
        }
    }
    if let Ok(hp) = ParakeetHparams::from_gguf(&gguf) {
        println!(
            "\nParakeet HParams:\n  variant={} head={:?} layers={} d_model={} heads={} mels={} use_bias={} vocab={} blank={}",
            hp.variant,
            hp.head_kind,
            hp.n_layers,
            hp.d_model,
            hp.n_heads,
            hp.mel.n_mels,
            hp.use_bias,
            hp.vocab.len(),
            hp.blank_id
        );
    }
    let mut by_dtype: BTreeMap<&'static str, (usize, usize)> = BTreeMap::new();
    for t in &gguf.tensors {
        let e = by_dtype.entry(t.dtype.name()).or_insert((0, 0));
        e.0 += 1;
        e.1 += t.n_bytes;
    }
    println!("\nTensors   : {} total", gguf.tensors.len());
    for (dtype, (cnt, bytes)) in by_dtype {
        println!(
            "  {dtype:<8}: {cnt:>4} tensors ({:.2} MiB)",
            bytes as f64 / (1024.0 * 1024.0)
        );
    }
    Ok(())
}

#[optimize(size)]
fn cmd_hud_demo(cfg: &Config) -> Result<()> {
    let mut hud = NativeHudOverlay::default();
    hud.set_position(cfg.hud_position);
    let fps = hud.target_fps().max(60);
    eprintln!("[screwtape] hud-demo: {fps} Hz ({:?})", cfg.hud_position);

    let mut run_phase = |state: HudState, dur_ms: u64, level_fn: &dyn Fn(f32) -> f32| {
        hud.show_state(state);
        let t0 = Instant::now();
        let mut pacer = FramePacer::new(fps);
        let dur = Duration::from_millis(dur_ms);
        while t0.elapsed() < dur {
            let dt = pacer.next_dt();
            hud.tick_frame(dt, level_fn(t0.elapsed().as_secs_f32()));
            pacer.wait_until_deadline();
        }
    };

    eprintln!("[screwtape] hud-demo: calm hover (0.7s)...");
    run_phase(HudState::Listening, 700, &|_| 0.0);
    eprintln!("[screwtape] hud-demo: copperplate speech cadence (2.4s)...");
    run_phase(HudState::Listening, 2400, &|t| {
        let phrase = if (1.05..1.28).contains(&t) { 0.08 } else { 1.0 };
        let syll = (0.5 + 0.5 * (t * 8.4).sin()).powf(1.4) * (0.65 + 0.35 * (t * 3.1 + 0.7).cos());
        (0.03 + 0.21 * syll) * phrase
    });
    eprintln!("[screwtape] hud-demo: sealing crimson wax (0.6s)...");
    run_phase(HudState::Transcribing, 600, &|_| 0.0);
    eprintln!("[screwtape] hud-demo: stamped checkmark + gold halo (1.0s)...");
    run_phase(HudState::Done, 1000, &|_| 0.0);
    run_phase(HudState::Hidden, 100, &|_| 0.0);
    Ok(())
}
