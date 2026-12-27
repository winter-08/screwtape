//! Cross-platform OS integration traits, sound SPSC ring buffer, trigger state machine,
//! and native platform facade.

use crate::config::TriggerMode;
use crate::error::Result;
#[cfg(any(target_os = "macos", test))]
use std::cell::UnsafeCell;
#[cfg(any(target_os = "macos", test))]
use std::marker::PhantomData;
#[cfg(any(target_os = "macos", test))]
use std::sync::Arc;
#[cfg(any(target_os = "macos", test))]
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

#[cfg(target_os = "macos")]
pub mod darwin;
#[cfg(target_os = "linux")]
pub mod linux;

#[cfg(target_os = "macos")]
pub use darwin::{
    DarwinAudioCapture as NativeAudioCapture, DarwinHotkeyListener as NativeHotkeyListener,
    DarwinHudOverlay as NativeHudOverlay, DarwinTextInjector as NativeTextInjector, DarwinTrayIcon as NativeTrayIcon,
};
#[cfg(target_os = "linux")]
pub use linux::{
    LinuxAudioCapture as NativeAudioCapture, LinuxHotkeyListener as NativeHotkeyListener,
    LinuxHudOverlay as NativeHudOverlay, LinuxTextInjector as NativeTextInjector, LinuxTrayIcon as NativeTrayIcon,
};

/// Pump platform UI events or sleep for up to `timeout`.
pub fn pump_events(timeout: Duration) {
    #[cfg(target_os = "macos")]
    darwin::pump_app_events(timeout.as_secs_f64());
    #[cfg(not(target_os = "macos"))]
    if !timeout.is_zero() {
        std::thread::sleep(timeout);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HotkeyEvent {
    Pressed,
    Released,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HudState {
    Hidden,
    Listening,
    Transcribing,
    Done,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HudPosition {
    Top,
    Bottom,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrayAction {
    ToggleDictation,
    ReloadConfig,
    Quit,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TriggerAction {
    None,
    StartRecording,
    StopAndTranscribe,
}

#[cfg(any(target_os = "macos", test))]
struct SpscInner {
    buf: Box<[UnsafeCell<f32>]>,
    mask: usize,
    head: AtomicUsize,
    tail: AtomicUsize,
    dropped: AtomicUsize,
    level_bits: AtomicU32,
}

// SAFETY: Concurrent access is statically enforced by splitting into a single `!Sync`
// `SpscProducer` (writes `[tail, head + cap)`, stores `tail` Release) and a single `!Sync`
// `SpscConsumer` (reads `[head, tail)`, stores `head` Release).
#[cfg(any(target_os = "macos", test))]
unsafe impl Send for SpscInner {}
#[cfg(any(target_os = "macos", test))]
unsafe impl Sync for SpscInner {}

/// RT-safe, lock-free, allocation-free producer half (`Send + !Sync`).
#[cfg(any(target_os = "macos", test))]
pub struct SpscProducer {
    inner: Arc<SpscInner>,
    _not_sync: PhantomData<*mut ()>,
}
#[cfg(any(target_os = "macos", test))]
unsafe impl Send for SpscProducer {}

/// Consumer half paired with `SpscProducer` (`Send + !Sync`).
#[cfg(any(target_os = "macos", test))]
pub struct SpscConsumer {
    inner: Arc<SpscInner>,
    _not_sync: PhantomData<*mut ()>,
}
#[cfg(any(target_os = "macos", test))]
unsafe impl Send for SpscConsumer {}

/// Allocate a power-of-two lock-free SPSC channel holding at least `min_capacity` f32 samples.
#[cfg(any(target_os = "macos", test))]
pub fn spsc_channel(min_capacity: usize) -> (SpscProducer, SpscConsumer) {
    let cap = min_capacity.max(256).next_power_of_two();
    let inner = Arc::new(SpscInner {
        buf: (0..cap).map(|_| UnsafeCell::new(0.0)).collect(),
        mask: cap - 1,
        head: AtomicUsize::new(0),
        tail: AtomicUsize::new(0),
        dropped: AtomicUsize::new(0),
        level_bits: AtomicU32::new(0),
    });
    (
        SpscProducer {
            inner: Arc::clone(&inner),
            _not_sync: PhantomData,
        },
        SpscConsumer {
            inner,
            _not_sync: PhantomData,
        },
    )
}

#[cfg(any(target_os = "macos", test))]
impl SpscProducer {
    #[inline]
    fn push_map<T: Copy>(&mut self, src: &[T], map: impl Fn(T) -> f32) -> usize {
        let tail = self.inner.tail.load(Ordering::Relaxed);
        let head = self.inner.head.load(Ordering::Acquire);
        let free = self.inner.buf.len().saturating_sub(tail.wrapping_sub(head));
        let n = src.len().min(free);
        let mut sum_sq = 0.0f32;
        for (i, &v) in src.iter().take(n).enumerate() {
            let s = map(v);
            sum_sq += s * s;
            let slot = tail.wrapping_add(i) & self.inner.mask;
            // SAFETY: Exclusive `&mut self` producer owns slots in `[tail, tail + free)`.
            unsafe { *self.inner.buf[slot].get() = s };
        }
        if n > 0 {
            let rms = (sum_sq / n as f32).sqrt();
            self.inner.level_bits.store(rms.to_bits(), Ordering::Relaxed);
        }
        self.inner.tail.store(tail.wrapping_add(n), Ordering::Release);
        if n < src.len() {
            self.inner.dropped.fetch_add(src.len() - n, Ordering::Relaxed);
        }
        n
    }

    #[inline]
    pub fn push_pcm16(&mut self, pcm: &[i16]) -> usize {
        self.push_map(pcm, |s| f32::from(s) / 32768.0)
    }
}

#[cfg(any(target_os = "macos", test))]
impl SpscConsumer {
    pub fn drain_vec(&mut self) -> Vec<f32> {
        let head = self.inner.head.load(Ordering::Relaxed);
        let tail = self.inner.tail.load(Ordering::Acquire);
        let avail = tail.wrapping_sub(head);
        let mut out = Vec::with_capacity(avail);
        for i in 0..avail {
            let slot = head.wrapping_add(i) & self.inner.mask;
            // SAFETY: Exclusive `&mut self` consumer owns `[head, tail)` after `Acquire` on `tail`.
            out.push(unsafe { *self.inner.buf[slot].get() });
        }
        self.inner.head.store(head.wrapping_add(avail), Ordering::Release);
        out
    }

    pub fn clear(&mut self) {
        let tail = self.inner.tail.load(Ordering::Acquire);
        self.inner.head.store(tail, Ordering::Release);
        self.inner.dropped.store(0, Ordering::Relaxed);
        self.inner.level_bits.store(0, Ordering::Relaxed);
    }

    #[inline]
    pub fn level(&self) -> f32 {
        f32::from_bits(self.inner.level_bits.load(Ordering::Relaxed))
    }

    pub fn dropped(&self) -> usize {
        self.inner.dropped.load(Ordering::Relaxed)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TriggerState {
    Idle,
    Holding { pressed_at: Instant },
    Latched,
}

/// Unified hold-to-talk + tap-to-toggle state machine (batch-on-release).
pub struct TriggerStateMachine {
    mode: TriggerMode,
    tap_threshold: Duration,
    state: TriggerState,
}

impl TriggerStateMachine {
    pub fn new(mode: TriggerMode, tap_threshold_ms: u64) -> Self {
        Self {
            mode,
            tap_threshold: Duration::from_millis(tap_threshold_ms),
            state: TriggerState::Idle,
        }
    }

    /// Synchronize FSM state when recording is toggled externally via IPC or tray menu.
    pub fn sync_recording(&mut self, recording: bool) {
        self.state = if recording {
            TriggerState::Latched
        } else {
            TriggerState::Idle
        };
    }

    pub fn on_event(&mut self, ev: HotkeyEvent, now: Instant) -> TriggerAction {
        match (self.state, ev) {
            (TriggerState::Idle, HotkeyEvent::Pressed) => {
                self.state = if self.mode == TriggerMode::Toggle {
                    TriggerState::Latched
                } else {
                    TriggerState::Holding { pressed_at: now }
                };
                TriggerAction::StartRecording
            }
            (TriggerState::Latched, HotkeyEvent::Pressed) => {
                self.state = TriggerState::Idle;
                TriggerAction::StopAndTranscribe
            }
            (TriggerState::Holding { pressed_at }, HotkeyEvent::Released) => {
                let held = now.saturating_duration_since(pressed_at);
                match self.mode {
                    TriggerMode::Hold => {
                        self.state = TriggerState::Idle;
                        TriggerAction::StopAndTranscribe
                    }
                    TriggerMode::Both if held >= self.tap_threshold => {
                        self.state = TriggerState::Idle;
                        TriggerAction::StopAndTranscribe
                    }
                    TriggerMode::Both => {
                        self.state = TriggerState::Latched;
                        TriggerAction::None
                    }
                    TriggerMode::Toggle => TriggerAction::None,
                }
            }
            _ => TriggerAction::None,
        }
    }

    pub fn is_recording(&self) -> bool {
        self.state != TriggerState::Idle
    }
}

pub trait AudioCapture {
    fn start(&mut self) -> Result<()>;
    fn stop_and_drain(&mut self) -> Result<Vec<f32>>;
    fn is_recording(&self) -> bool;
    fn current_level(&self) -> f32 {
        0.0
    }
    fn poll_health(&mut self) {}
    fn set_device(&mut self, _device: Option<String>) {}
}

pub trait HotkeyListener {
    fn poll_event(&mut self) -> Option<HotkeyEvent>;
    fn retry_if_needed(&mut self) {}
}

pub trait TextInjector {
    fn inject_text(&self, text: &str, restore_clipboard: bool) -> Result<()>;
}

pub trait HudOverlay {
    fn show_state(&mut self, state: HudState);
    fn tick_frame(&mut self, _dt_secs: f32, _level: f32) {}
    fn target_fps(&self) -> u32 {
        60
    }
    fn set_position(&mut self, _pos: HudPosition) {}
}

pub trait TrayIcon {
    fn set_state(&mut self, state: HudState);
    fn set_visible(&mut self, _visible: bool) {}
    fn poll_action(&mut self) -> Option<TrayAction> {
        None
    }
}
