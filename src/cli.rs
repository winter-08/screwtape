//! Hand-rolled zero-dependency CLI argument parser.

use crate::accel::BackendKind;
use crate::error::{Error, Result};
use crate::ipc::IpcCommand;
use std::path::PathBuf;

#[derive(Debug)]
pub enum Command {
    Help,
    Inspect {
        model: PathBuf,
    },
    Transcribe {
        wav: PathBuf,
        model: Option<PathBuf>,
        backend: Option<BackendKind>,
        threads: Option<usize>,
        no_history: bool,
    },
    History {
        search: Option<String>,
        add: Option<String>,
        limit: usize,
        db: Option<PathBuf>,
    },
    Ipc {
        action: IpcCommand,
        socket: Option<PathBuf>,
    },
    Daemon {
        model: Option<PathBuf>,
        backend: Option<BackendKind>,
        socket: Option<PathBuf>,
    },
    Download {
        model: Option<String>,
        list: bool,
        dir: Option<PathBuf>,
        force: bool,
    },
    InitConfig {
        path: Option<PathBuf>,
        force: bool,
    },
    HudDemo,
    SelfTest {
        cpu_only: bool,
    },
    BenchKernels {
        iters: usize,
        rows: usize,
    },
}

pub const HELP_TEXT: &str = "\
screwtape — minimal pure-Rust local voice dictation engine (Parakeet GGUF + Metal/SIMD + SQLite FTS5)

USAGE:
  screwtape <command> [options]

COMMANDS:
  inspect <model.gguf>
      Inspect GGUF metadata, Parakeet hyperparameters, and tensor inventory.

  transcribe <audio.wav> --model <model.gguf> [--backend metal|cpu|auto] [--threads N] [--no-history]
      Transcribe a WAV file using the FastConformer + RNN-T/TDT/CTC engine.

  history [--search <query>] [--add <text>] [--limit N] [--db <path>]
      List, add, or BM25 full-text search dictation history (SQLite FTS5).

  toggle | start | stop | cancel | paste-last | status [--socket <path>]
      Control recording, query status, or re-paste the last dictation via the running daemon.

  daemon [--model <model.gguf>] [--backend metal|cpu|auto] [--socket <path>]
      Run dictation daemon with global hotkeys, floating pill HUD, tray icon, and Unix socket IPC.

  download [<model-id>|--list] [--dir <path>] [--force]
      List or download SHA-256 verified Parakeet GGUF models.

  init-config [--path <path>] [--force]
      Write a starter ~/.config/screwtape/config.toml file.

  hud-demo
      Preview the native floating pill HUD lifecycle (Listening -> Transcribing -> Done).

  self-test [--cpu-only]
      Run numerical, GGUF, FFT/Mel, FastConformer+TDT/RNN-T, Metal, FTS5, SHA-256, HUD, and IPC checks.

  bench-kernels [--iters N] [--rows N]
      Benchmark SIMD vs Metal Q8_0 matmul (Parakeet 1024x4096), Mel frontend, and SQLite FTS5 (default 13,624 rows).
";

fn next_arg(it: &mut impl Iterator<Item = String>, flag: &str, what: &str) -> Result<String> {
    it.next().ok_or_else(|| Error::Cli(format!("{flag} requires {what}")))
}

fn next_usize(it: &mut impl Iterator<Item = String>, flag: &str) -> Result<usize> {
    let v = next_arg(it, flag, "an integer")?;
    v.parse::<usize>()
        .map_err(|_| Error::Cli(format!("invalid {flag} value: {v}")))
}

#[optimize(size)]
pub fn parse_args<I: IntoIterator<Item = String>>(args: I) -> Result<Command> {
    let mut it = args.into_iter();
    let bin = it.next().unwrap_or_default();
    let launched_as_app = bin.contains(".app/Contents/MacOS/");
    let Some(sub) = it.find(|a| !a.starts_with("-psn_")) else {
        return Ok(if launched_as_app {
            Command::Daemon {
                model: None,
                backend: None,
                socket: None,
            }
        } else {
            Command::Help
        });
    };

    match sub.as_str() {
        "-h" | "--help" | "help" => Ok(Command::Help),
        "inspect" => {
            let model = it
                .next()
                .ok_or_else(|| Error::Cli("usage: screwtape inspect <model.gguf>".into()))?;
            if let Some(extra) = it.next() {
                return Err(Error::Cli(format!("unexpected argument to inspect: {extra}")));
            }
            Ok(Command::Inspect {
                model: PathBuf::from(model),
            })
        }
        "transcribe" => {
            let mut wav: Option<PathBuf> = None;
            let mut model: Option<PathBuf> = None;
            let mut backend: Option<BackendKind> = None;
            let mut threads: Option<usize> = None;
            let mut no_history = false;

            while let Some(arg) = it.next() {
                match arg.as_str() {
                    "--model" | "-m" => {
                        model = Some(PathBuf::from(next_arg(&mut it, "--model", "a path")?));
                    }
                    "--backend" | "-b" => {
                        let v = next_arg(&mut it, "--backend", "metal|cpu|auto")?;
                        backend = Some(v.parse()?);
                    }
                    "--threads" | "-t" => {
                        threads = Some(next_usize(&mut it, "--threads")?);
                    }
                    "--no-history" => no_history = true,
                    other if other.starts_with('-') => {
                        return Err(Error::Cli(format!("unknown transcribe flag: {other}")));
                    }
                    pos => {
                        if wav.is_none() {
                            wav = Some(PathBuf::from(pos));
                        } else {
                            return Err(Error::Cli(format!("unexpected positional argument: {pos}")));
                        }
                    }
                }
            }
            let wav =
                wav.ok_or_else(|| Error::Cli("usage: screwtape transcribe <audio.wav> --model <model.gguf>".into()))?;
            Ok(Command::Transcribe {
                wav,
                model,
                backend,
                threads,
                no_history,
            })
        }
        "history" => {
            let mut search: Option<String> = None;
            let mut add: Option<String> = None;
            let mut limit = 20usize;
            let mut db: Option<PathBuf> = None;

            while let Some(arg) = it.next() {
                match arg.as_str() {
                    "--search" | "-s" => {
                        search = Some(next_arg(&mut it, "--search", "a query")?);
                    }
                    "--add" | "-a" => {
                        add = Some(next_arg(&mut it, "--add", "text")?);
                    }
                    "--limit" | "-n" => {
                        limit = next_usize(&mut it, "--limit")?;
                    }
                    "--db" => {
                        db = Some(PathBuf::from(next_arg(&mut it, "--db", "a path")?));
                    }
                    other => return Err(Error::Cli(format!("unknown history flag: {other}"))),
                }
            }
            Ok(Command::History { search, add, limit, db })
        }
        "toggle" | "start" | "stop" | "cancel" | "paste-last" | "status" => {
            let action = IpcCommand::parse(&sub).unwrap();
            let mut socket = None;
            while let Some(arg) = it.next() {
                if arg == "--socket" {
                    socket = Some(PathBuf::from(next_arg(&mut it, "--socket", "a path")?));
                } else {
                    return Err(Error::Cli(format!("unknown {sub} flag: {arg}")));
                }
            }
            Ok(Command::Ipc { action, socket })
        }
        "daemon" => {
            let mut model = None;
            let mut backend = None;
            let mut socket = None;
            while let Some(arg) = it.next() {
                match arg.as_str() {
                    "--model" | "-m" => {
                        model = Some(PathBuf::from(next_arg(&mut it, "--model", "a path")?));
                    }
                    "--backend" | "-b" => {
                        let v = next_arg(&mut it, "--backend", "metal|cpu|auto")?;
                        backend = Some(v.parse()?);
                    }
                    "--socket" => {
                        socket = Some(PathBuf::from(next_arg(&mut it, "--socket", "a path")?));
                    }
                    other => return Err(Error::Cli(format!("unknown daemon flag: {other}"))),
                }
            }
            Ok(Command::Daemon { model, backend, socket })
        }
        "download" => {
            let mut model: Option<String> = None;
            let mut list = false;
            let mut dir: Option<PathBuf> = None;
            let mut force = false;
            while let Some(arg) = it.next() {
                match arg.as_str() {
                    "--list" | "-l" => list = true,
                    "--dir" => {
                        dir = Some(PathBuf::from(next_arg(&mut it, "--dir", "a path")?));
                    }
                    "--force" | "-f" => force = true,
                    other if other.starts_with('-') => {
                        return Err(Error::Cli(format!("unknown download flag: {other}")));
                    }
                    pos => {
                        if model.is_none() {
                            model = Some(pos.to_string());
                        } else {
                            return Err(Error::Cli(format!("unexpected positional argument: {pos}")));
                        }
                    }
                }
            }
            Ok(Command::Download {
                model,
                list,
                dir,
                force,
            })
        }
        "init-config" => {
            let mut path: Option<PathBuf> = None;
            let mut force = false;
            while let Some(arg) = it.next() {
                match arg.as_str() {
                    "--path" => {
                        path = Some(PathBuf::from(next_arg(&mut it, "--path", "a path")?));
                    }
                    "--force" | "-f" => force = true,
                    other => return Err(Error::Cli(format!("unknown init-config flag: {other}"))),
                }
            }
            Ok(Command::InitConfig { path, force })
        }
        "hud-demo" => {
            if let Some(extra) = it.next() {
                return Err(Error::Cli(format!("unexpected argument to hud-demo: {extra}")));
            }
            Ok(Command::HudDemo)
        }
        "self-test" => {
            let mut cpu_only = false;
            for arg in it {
                match arg.as_str() {
                    "--cpu-only" => cpu_only = true,
                    other => return Err(Error::Cli(format!("unknown self-test flag: {other}"))),
                }
            }
            Ok(Command::SelfTest { cpu_only })
        }
        "bench-kernels" => {
            let mut iters = 10usize;
            let mut rows = 13_624usize;
            while let Some(arg) = it.next() {
                match arg.as_str() {
                    "--iters" => iters = next_usize(&mut it, "--iters")?,
                    "--rows" => rows = next_usize(&mut it, "--rows")?,
                    other => {
                        return Err(Error::Cli(format!("unknown bench-kernels flag: {other}")));
                    }
                }
            }
            Ok(Command::BenchKernels {
                iters: iters.max(1),
                rows: rows.max(1),
            })
        }
        other => Err(Error::Cli(format!(
            "unknown command '{other}' (try `screwtape --help`)"
        ))),
    }
}
