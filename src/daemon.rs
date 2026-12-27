//! Dictation daemon orchestration: hotkey/tray/IPC event loop, non-blocking transcription
//! worker, live config reloading, and unified display-rate `FramePacer`.

use crate::accel::ComputeContext;
use crate::config::{Config, ConfigWatcher};
use crate::error::{Error, Result};
use crate::history::HistoryStore;
use crate::ipc::{IpcCommand, IpcServer};
use crate::parakeet::ParakeetModel;
use crate::platform::{
    self, AudioCapture, HotkeyListener, HudOverlay, HudState, NativeAudioCapture, NativeHotkeyListener,
    NativeHudOverlay, NativeTextInjector, NativeTrayIcon, TextInjector, TrayAction, TrayIcon, TriggerAction,
    TriggerStateMachine,
};
use crate::wav::duration_ms;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

const DONE_HOLD_DURATION: Duration = Duration::from_millis(1220);

/// Drift-free frame pacer shared by the live daemon HUD and `hud-demo`.
pub struct FramePacer {
    frame_dur: Duration,
    last_tick: Instant,
    next_deadline: Instant,
}

impl FramePacer {
    pub fn new(fps: u32) -> Self {
        let (frame_dur, now) = (Duration::from_secs_f64(1.0 / f64::from(fps.max(60))), Instant::now());
        Self {
            frame_dur,
            last_tick: now,
            next_deadline: now + frame_dur,
        }
    }
    pub fn update_fps(&mut self, fps: u32) {
        self.frame_dur = Duration::from_secs_f64(1.0 / f64::from(fps.max(60)));
    }
    pub fn reset(&mut self) {
        let now = Instant::now();
        (self.last_tick, self.next_deadline) = (now, now + self.frame_dur);
    }
    pub fn next_dt(&mut self) -> f32 {
        let now = Instant::now();
        let dt = now.duration_since(self.last_tick).as_secs_f32().clamp(0.001, 0.05);
        self.last_tick = now;
        dt
    }
    fn advance(&mut self) {
        self.next_deadline += self.frame_dur;
        let after = Instant::now();
        if self.next_deadline < after {
            self.next_deadline = after;
        }
    }
    pub fn pace_and_pump(&mut self) {
        platform::pump_events(self.next_deadline.saturating_duration_since(Instant::now()));
        self.advance();
    }
    pub fn wait_until_deadline(&mut self) {
        loop {
            platform::pump_events(self.next_deadline.saturating_duration_since(Instant::now()));
            if Instant::now() >= self.next_deadline {
                break;
            }
        }
        self.advance();
    }
}

pub struct Daemon<'a> {
    cfg: Config,
    model: Option<ParakeetModel>,
    ctx: &'a ComputeContext,
    store: HistoryStore,
    watcher: ConfigWatcher,
    fsm: TriggerStateMachine,
    audio: NativeAudioCapture,
    injector: NativeTextInjector,
    hud: NativeHudOverlay,
    tray: NativeTrayIcon,
    hotkey: NativeHotkeyListener,
    hud_state: HudState,
    done_since: Option<Instant>,
    pacer: FramePacer,
    running: bool,
}

#[optimize(size)]
pub fn run_daemon(socket_path: &Path, cfg: Config, model: Option<ParakeetModel>, ctx: &ComputeContext) -> Result<()> {
    crate::ipc::install_signal_handlers()?;
    let (server, store, watcher) = (
        IpcServer::bind(socket_path)?,
        HistoryStore::open(&cfg.db_path)?,
        ConfigWatcher::new(Config::default_path()),
    );
    let (fsm, audio, mut hud, mut tray) = (
        TriggerStateMachine::new(cfg.trigger_mode, cfg.tap_threshold_ms),
        NativeAudioCapture::with_device(cfg.audio_device.clone()),
        NativeHudOverlay::default(),
        NativeTrayIcon::default(),
    );
    hud.set_position(cfg.hud_position);
    if cfg.show_tray {
        tray.set_state(HudState::Hidden);
    }
    let (hotkey, pacer) = (
        NativeHotkeyListener::new(&cfg.hotkey),
        FramePacer::new(hud.target_fps()),
    );
    eprintln!(
        "[screwtape] daemon listening on {} (backend={}, model={}, hotkey={})",
        socket_path.display(),
        ctx.backend_label(),
        model.as_ref().map_or("none", |m| m.hp.variant.as_str()),
        cfg.hotkey
    );
    let mut daemon = Daemon {
        cfg,
        model,
        ctx,
        store,
        watcher,
        fsm,
        audio,
        injector: NativeTextInjector,
        hud,
        tray,
        hotkey,
        hud_state: HudState::Hidden,
        done_since: None,
        pacer,
        running: true,
    };
    daemon.run(&server);
    Ok(())
}

impl Daemon<'_> {
    #[optimize(size)]
    fn run(&mut self, server: &IpcServer) {
        while self.running && !crate::ipc::shutdown_requested() {
            if let Some(updated) = self.watcher.poll_reload() {
                self.apply_reload(updated);
            }

            while let Some(ev) = self.hotkey.poll_event() {
                match self.fsm.on_event(ev, Instant::now()) {
                    TriggerAction::None => {}
                    TriggerAction::StartRecording => {
                        if let Err(e) = self.start_recording() {
                            eprintln!("[screwtape] hotkey start error: {e}");
                        }
                        self.fsm.sync_recording(self.audio.is_recording());
                    }
                    TriggerAction::StopAndTranscribe => {
                        if self.audio.is_recording()
                            && let Err(e) = self.finish_recording()
                        {
                            eprintln!("[screwtape] hotkey transcription error: {e}");
                        }
                        self.fsm.sync_recording(self.audio.is_recording());
                    }
                }
            }

            while let Some(action) = self.tray.poll_action() {
                match action {
                    TrayAction::ToggleDictation => {
                        if let Err(e) = self.toggle_recording() {
                            eprintln!("[screwtape] tray toggle error: {e}");
                        }
                        self.fsm.sync_recording(self.audio.is_recording());
                    }
                    TrayAction::ReloadConfig => {
                        self.apply_reload(Config::load_default());
                        self.hotkey.retry_if_needed();
                    }
                    TrayAction::Quit => {
                        crate::ipc::request_shutdown();
                        self.running = false;
                    }
                }
            }

            let ipc_to = if self.cfg.show_hud && self.hud_state != HudState::Hidden {
                Duration::ZERO
            } else {
                Duration::from_millis(100)
            };
            if let Err(e) = server.accept_and_handle_timeout(ipc_to, |raw| match IpcCommand::parse(raw) {
                Some(cmd) => self.handle_ipc_mut(cmd),
                None => format!("error: unknown command '{raw}'"),
            }) {
                eprintln!("[screwtape] IPC error: {e}");
            }

            if self.done_since.is_some_and(|t| t.elapsed() >= DONE_HOLD_DURATION) {
                (self.done_since, self.hud_state) = (None, HudState::Hidden);
                if self.cfg.show_hud {
                    self.hud.show_state(HudState::Hidden);
                }
            }

            if self.audio.is_recording() {
                self.audio.poll_health();
                if !self.audio.is_recording() {
                    self.set_ui(HudState::Hidden);
                    self.fsm.sync_recording(false);
                }
            }

            if self.cfg.show_hud && self.hud_state != HudState::Hidden {
                let dt = self.pacer.next_dt();
                self.hud.tick_frame(dt, self.audio.current_level());
                self.pacer.pace_and_pump();
            } else {
                self.pacer.reset();
                platform::pump_events(Duration::ZERO);
            }
        }
        self.hud.show_state(HudState::Hidden);
        self.tray.set_visible(false);
    }

    fn set_ui(&mut self, state: HudState) {
        self.hud_state = if self.cfg.show_hud { state } else { HudState::Hidden };
        self.done_since = (state == HudState::Done).then(Instant::now);
        if self.cfg.show_hud {
            self.hud.show_state(state);
            if state != HudState::Hidden {
                self.pacer.update_fps(self.hud.target_fps());
            }
        }
        if self.cfg.show_tray {
            self.tray.set_state(state);
        }
    }

    fn toggle_recording(&mut self) -> Result<String> {
        if self.audio.is_recording() {
            self.finish_recording()
        } else {
            self.start_recording()
        }
    }

    fn start_recording(&mut self) -> Result<String> {
        if self.audio.is_recording() {
            return Ok("recording".into());
        }
        self.audio.start()?;
        self.set_ui(HudState::Listening);
        Ok("recording".into())
    }

    fn finish_recording(&mut self) -> Result<String> {
        self.set_ui(HudState::Transcribing);
        let samples = self
            .audio
            .stop_and_drain()
            .inspect_err(|_| self.set_ui(HudState::Hidden))?;
        let dur_ms = duration_ms(samples.len());
        let Some(ref model) = self.model else {
            self.set_ui(HudState::Hidden);
            return Ok(format!(
                "captured {} samples ({dur_ms} ms; no model loaded)",
                samples.len()
            ));
        };

        let (done_flag, ctx, cfg, injector, hud, pacer) = (
            AtomicBool::new(false),
            self.ctx,
            &self.cfg,
            &self.injector,
            &mut self.hud,
            &mut self.pacer,
        );
        let worker_res = std::thread::scope(|s| {
            let flag = &done_flag;
            let h = s.spawn(move || {
                let out = model.transcribe(&samples, ctx).map(|res| {
                    let text = cfg.apply_replacements(&res.text);
                    if !text.is_empty()
                        && cfg.auto_paste
                        && let Err(e) = injector.inject_text(&text, cfg.restore_clipboard)
                    {
                        eprintln!("[screwtape] paste error: {e}");
                    }
                    (res, text)
                });
                flag.store(true, Ordering::Release);
                out
            });
            pacer.reset();
            while !done_flag.load(Ordering::Acquire) {
                let dt = pacer.next_dt();
                if cfg.show_hud {
                    hud.tick_frame(dt, 0.0);
                }
                pacer.pace_and_pump();
            }
            h.join()
                .map_err(|_| Error::Other("transcription worker panicked".into()))?
        });

        match worker_res {
            Ok((res, text)) => {
                if !text.is_empty()
                    && let Err(e) = self.store.insert(&text, &model.hp.variant, dur_ms)
                {
                    eprintln!("[screwtape] history insert error: {e}");
                }
                eprintln!(
                    "[screwtape] audio={dur_ms}ms mel={:.1}ms enc={:.1}ms dec={:.1}ms chars={}",
                    res.mel_ms,
                    res.encode_ms,
                    res.decode_ms,
                    text.len()
                );
                self.set_ui(HudState::Done);
                Ok(format!("ok: {text}"))
            }
            Err(e) => {
                self.set_ui(HudState::Hidden);
                Err(e)
            }
        }
    }

    fn sync_resp(&mut self, res: Result<String>) -> String {
        self.fsm.sync_recording(self.audio.is_recording());
        res.unwrap_or_else(|e| format!("error: {e}"))
    }

    fn handle_ipc_mut(&mut self, cmd: IpcCommand) -> String {
        match cmd {
            IpcCommand::Start => {
                let r = self.start_recording();
                self.sync_resp(r)
            }
            IpcCommand::Stop => {
                let r = if self.audio.is_recording() {
                    self.finish_recording()
                } else {
                    Ok("idle".into())
                };
                self.sync_resp(r)
            }
            IpcCommand::Toggle => {
                let r = self.toggle_recording();
                self.sync_resp(r)
            }
            IpcCommand::Cancel => {
                if self.audio.is_recording() {
                    if let Err(e) = self.audio.stop_and_drain() {
                        eprintln!("[screwtape] cancel drain error: {e}");
                    }
                    self.set_ui(HudState::Hidden);
                    self.fsm.sync_recording(false);
                    "cancelled".into()
                } else {
                    "idle".into()
                }
            }
            IpcCommand::PasteLast => match self.store.list(1) {
                Ok(e) if !e.is_empty() => match self.injector.inject_text(&e[0].text, self.cfg.restore_clipboard) {
                    Ok(()) => format!("ok: {}", e[0].text),
                    Err(err) => format!("error: {err}"),
                },
                Ok(_) => "empty".into(),
                Err(e) => format!("error: {e}"),
            },
            IpcCommand::Ping => "pong".into(),
            IpcCommand::Status => {
                if self.audio.is_recording() {
                    "recording".into()
                } else {
                    "idle".into()
                }
            }
            IpcCommand::Quit => {
                crate::ipc::request_shutdown();
                self.running = false;
                "stopping".into()
            }
        }
    }

    fn apply_reload(&mut self, updated: Config) {
        let (hk_chg, dev_chg, tr_chg, pos_chg) = (
            updated.hotkey != self.cfg.hotkey,
            updated.audio_device != self.cfg.audio_device,
            updated.show_tray != self.cfg.show_tray,
            updated.hud_position != self.cfg.hud_position,
        );
        self.fsm = TriggerStateMachine::new(updated.trigger_mode, updated.tap_threshold_ms);
        self.fsm.sync_recording(self.audio.is_recording());
        self.cfg = updated;
        if dev_chg {
            self.audio.set_device(self.cfg.audio_device.clone());
        }
        if hk_chg {
            self.hotkey = NativeHotkeyListener::new(&self.cfg.hotkey);
        }
        if pos_chg {
            self.hud.set_position(self.cfg.hud_position);
        }
        if !self.cfg.show_hud {
            self.hud.show_state(HudState::Hidden);
            (self.hud_state, self.done_since) = (HudState::Hidden, None);
        } else if self.audio.is_recording() && self.hud_state == HudState::Hidden {
            self.hud_state = HudState::Listening;
            self.hud.show_state(HudState::Listening);
            self.pacer.update_fps(self.hud.target_fps());
        }
        if tr_chg {
            self.tray.set_visible(self.cfg.show_tray);
        }
    }
}
