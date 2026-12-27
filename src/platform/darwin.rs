//! macOS platform integration (strictly public Apple frameworks: AudioToolbox, AppKit,
//! CoreGraphics, CoreFoundation, ApplicationServices). ObjC `BOOL` is `i8`, CF `Boolean` is `u8`,
//! every ObjC return is nil-checked, CoreAudio capture uses an exclusive lock-free `SpscProducer`,
//! hotkeys auto-recover when Accessibility is granted, and pasteboard restores all item types.

use super::{
    AudioCapture, HotkeyEvent, HotkeyListener, HudOverlay, HudPosition, HudState, SpscConsumer, SpscProducer,
    TextInjector, TrayAction, TrayIcon, spsc_channel,
};
use crate::error::{Error, Result};
use crate::hud_render::{
    HUD_PT_H, HUD_PT_W, HUD_PX_H, HUD_PX_W, HudAnimator, TRAY_PT_H, TRAY_PT_W, TRAY_PX_H, TRAY_PX_W, render_tray_icon,
};
use std::ffi::{CStr, CString, c_char, c_void};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Once, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

type Id = *mut c_void;
type Sel = *mut c_void;
type Cls = *mut c_void;

const K_AUDIO_LPCM: u32 = u32::from_be_bytes(*b"lpcm");
const K_AUDIO_FLAGS: u32 = (1 << 2) | (1 << 3); // SignedInt | Packed
const K_AQ_PROP_IS_RUNNING: u32 = u32::from_be_bytes(*b"aqrn");
const K_AQ_PROP_DEVICE: u32 = u32::from_be_bytes(*b"aqcd");
const K_AQ_PROP_ENABLE_METERING: u32 = u32::from_be_bytes(*b"aqme");
const K_AQ_PROP_CURRENT_METER_DB: u32 = u32::from_be_bytes(*b"aqmd");
const K_AQ_PROP_CONVERTER_ERR: u32 = u32::from_be_bytes(*b"qcve");
const AQ_BUFFER_COUNT: usize = 8;
const AQ_BUFFER_BYTES: u32 = 3200; // 100 ms @ 16 kHz PCM16 (800 ms total headroom for Bluetooth HFP)
const AQ_STALL_GRACE: Duration = Duration::from_millis(1500);
const AQ_SILENCE_RESTART_SAMPLES: usize = 24_000; // 1.5 s of bit-exact zeros after live audio
const AQ_MAX_RESTARTS: u32 = 3;
const AUDIO_RING_CAP: usize = 1 << 21; // ~131 s @ 16 kHz mono

const K_CG_KEY_DOWN: u32 = 10;
const K_CG_KEY_UP: u32 = 11;
const K_CG_FLAGS_CHANGED: u32 = 12;
const K_CG_TAP_TIMEOUT: u32 = 0xFFFF_FFFE;
const K_CG_TAP_USER: u32 = 0xFFFF_FFFF;
const MASK_CAPS: u64 = 1 << 16;
const MASK_SHIFT: u64 = 1 << 17;
const MASK_CTRL: u64 = 1 << 18;
const MASK_ALT: u64 = 1 << 19;
const MASK_CMD: u64 = 1 << 20;
const MASK_FN: u64 = 1 << 23;
const ALL_MODS: u64 = MASK_CMD | MASK_ALT | MASK_CTRL | MASK_SHIFT | MASK_FN;
const NS_STATUS_WINDOW_LEVEL: isize = 25;

#[repr(C)]
#[derive(Clone, Copy)]
struct NSPoint {
    x: f64,
    y: f64,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct NSSize {
    width: f64,
    height: f64,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct NSRect {
    origin: NSPoint,
    size: NSSize,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AudioStreamBasicDescription {
    sample_rate: f64,
    format_id: u32,
    format_flags: u32,
    bytes_per_packet: u32,
    frames_per_packet: u32,
    bytes_per_frame: u32,
    channels_per_frame: u32,
    bits_per_channel: u32,
    reserved: u32,
}
#[repr(C)]
struct AudioQueueBuffer {
    cap: u32,
    data: *mut c_void,
    byte_size: u32,
    user_data: *mut c_void,
    pkt_cap: u32,
    pkt_descs: *mut c_void,
    pkt_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AudioQueueLevelMeterState {
    average_power: f32,
    peak_power: f32,
}

type AqCallback = unsafe extern "C" fn(*mut c_void, Id, *mut AudioQueueBuffer, *const c_void, u32, *const c_void);
type TapCallback = unsafe extern "C" fn(*mut c_void, u32, Id, *mut c_void) -> Id;

#[link(name = "AudioToolbox", kind = "framework")]
unsafe extern "C" {
    fn AudioQueueNewInput(
        fmt: *const AudioStreamBasicDescription,
        cb: AqCallback,
        ud: *mut c_void,
        rl: Id,
        mode: Id,
        flags: u32,
        out: *mut Id,
    ) -> i32;
    fn AudioQueueAllocateBuffer(aq: Id, sz: u32, out: *mut *mut AudioQueueBuffer) -> i32;
    fn AudioQueueEnqueueBuffer(aq: Id, buf: *mut AudioQueueBuffer, n: u32, d: *const c_void) -> i32;
    fn AudioQueueGetProperty(aq: Id, prop: u32, out_val: *mut c_void, io_sz: *mut u32) -> i32;
    fn AudioQueueSetProperty(aq: Id, prop: u32, val: *const c_void, sz: u32) -> i32;
    fn AudioQueueStart(aq: Id, t: *const c_void) -> i32;
    fn AudioQueueStop(aq: Id, imm: u8) -> i32;
    fn AudioQueueDispose(aq: Id, imm: u8) -> i32;
}
#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {
    fn CGEventSourceCreate(state_id: i32) -> Id;
    fn CGEventSourceFlagsState(state_id: i32) -> u64;
    fn CGEventCreateKeyboardEvent(src: Id, kc: u16, down: u8) -> Id;
    fn CGEventSetFlags(ev: Id, flags: u64);
    fn CGEventPost(tap: u32, ev: Id);
    fn CGEventTapCreate(tap: u32, place: u32, opts: u32, mask: u64, cb: TapCallback, ud: *mut c_void) -> Id;
    fn CGEventTapEnable(tap: Id, enable: u8);
    fn CGEventGetIntegerValueField(ev: Id, field: u32) -> i64;
    fn CGEventGetFlags(ev: Id) -> u64;
    fn CGColorSpaceCreateDeviceRGB() -> Id;
    fn CGColorSpaceRelease(space: Id);
    fn CGBitmapContextCreate(data: *mut c_void, w: usize, h: usize, bpc: usize, bpr: usize, cs: Id, info: u32) -> Id;
    fn CGBitmapContextCreateImage(ctx: Id) -> Id;
    fn CGContextRelease(ctx: Id);
    fn CGImageRelease(img: Id);
}
#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    static kCFRunLoopCommonModes: Id;
    fn CFRetain(cf: Id) -> Id;
    fn CFRelease(cf: Id);
    fn CFMachPortCreateRunLoopSource(alloc: Id, port: Id, order: isize) -> Id;
    fn CFMachPortInvalidate(port: Id);
    fn CFRunLoopGetCurrent() -> Id;
    fn CFRunLoopAddSource(rl: Id, src: Id, mode: Id);
    fn CFRunLoopRun();
    fn CFRunLoopStop(rl: Id);
}
#[link(name = "ApplicationServices", kind = "framework")]
unsafe extern "C" {
    fn AXIsProcessTrusted() -> u8;
}
#[link(name = "Foundation", kind = "framework")]
unsafe extern "C" {
    static NSDefaultRunLoopMode: Id;
}
#[link(name = "AppKit", kind = "framework")]
unsafe extern "C" {}
#[link(name = "QuartzCore", kind = "framework")]
unsafe extern "C" {}
#[link(name = "objc")]
unsafe extern "C" {
    fn objc_getClass(name: *const c_char) -> Cls;
    fn objc_allocateClassPair(super_cls: Cls, name: *const c_char, extra: usize) -> Cls;
    fn objc_registerClassPair(cls: Cls);
    fn class_addMethod(cls: Cls, name: Sel, imp: *const c_void, types: *const c_char) -> i8;
    fn sel_registerName(name: *const c_char) -> Sel;
    fn objc_msgSend();
    #[cfg(target_arch = "x86_64")]
    fn objc_msgSend_stret();
    fn objc_autoreleasePoolPush() -> *mut c_void;
    fn objc_autoreleasePoolPop(pool: *mut c_void);
}
unsafe extern "C" {
    static mut _dispatch_main_q: c_void;
    fn dispatch_async_f(q: *mut c_void, ctx: *mut c_void, work: unsafe extern "C" fn(*mut c_void));
    fn pthread_main_np() -> i32;
}

#[inline]
fn nz(p: Id) -> Option<Id> {
    (!p.is_null()).then_some(p)
}
#[inline]
unsafe fn sel(name: &CStr) -> Sel {
    unsafe { sel_registerName(name.as_ptr()) }
}
#[inline]
unsafe fn cls(name: &CStr) -> Option<Cls> {
    nz(unsafe { objc_getClass(name.as_ptr()) })
}

macro_rules! objc_msg {
    ($obj:expr, $sel:expr => $ret:ty) => {{
        let f: unsafe extern "C" fn(Id, Sel) -> $ret = std::mem::transmute(objc_msgSend as *const ());
        f($obj, sel($sel))
    }};
    ($obj:expr, $sel:expr, $($arg:expr => $ty:ty),+ => $ret:ty) => {{
        let f: unsafe extern "C" fn(Id, Sel, $($ty),+) -> $ret = std::mem::transmute(objc_msgSend as *const ());
        f($obj, sel($sel), $($arg),+)
    }};
}

#[inline]
unsafe fn msg_rect(obj: Id, s: &CStr) -> NSRect {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        let f: unsafe extern "C" fn(*mut NSRect, Id, Sel) = std::mem::transmute(objc_msgSend_stret as *const ());
        let mut out = NSRect {
            origin: NSPoint { x: 0.0, y: 0.0 },
            size: NSSize {
                width: 0.0,
                height: 0.0,
            },
        };
        f(&mut out, obj, sel(s));
        out
    }
    #[cfg(not(target_arch = "x86_64"))]
    unsafe {
        objc_msg!(obj, s => NSRect)
    }
}

struct AutoreleasePool(*mut c_void);
impl AutoreleasePool {
    #[inline]
    unsafe fn new() -> Self {
        Self(unsafe { objc_autoreleasePoolPush() })
    }
}
impl Drop for AutoreleasePool {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { objc_autoreleasePoolPop(self.0) };
        }
    }
}

#[inline]
unsafe fn nsstr_c(c: &CStr) -> Option<Id> {
    let cl = unsafe { cls(c"NSString")? };
    nz(unsafe { objc_msg!(cl, c"stringWithUTF8String:", c.as_ptr() => *const c_char => Id) })
}
unsafe fn nsstr(s: &str) -> Option<Id> {
    CString::new(s).ok().and_then(|c| unsafe { nsstr_c(&c) })
}
unsafe fn alloc_init(c: Cls) -> Option<Id> {
    let a = nz(unsafe { objc_msg!(c, c"alloc" => Id) })?;
    nz(unsafe { objc_msg!(a, c"init" => Id) })
}
#[inline]
unsafe fn set_bool(obj: Id, s: &CStr, v: bool) {
    unsafe { objc_msg!(obj, s, i8::from(v) => i8 => ()) };
}
#[inline]
unsafe fn general_pb() -> Option<Id> {
    nz(unsafe { objc_msg!(cls(c"NSPasteboard")?, c"generalPasteboard" => Id) })
}

unsafe extern "C" fn gcd_trampoline(ctx: *mut c_void) {
    if !ctx.is_null() {
        let work: Box<Box<dyn FnOnce() + Send>> = unsafe { Box::from_raw(ctx.cast()) };
        let _pool = unsafe { AutoreleasePool::new() };
        work();
    }
}

fn on_main_thread<F: FnOnce() + Send + 'static>(f: F) {
    unsafe {
        if pthread_main_np() != 0 {
            let _pool = AutoreleasePool::new();
            f();
        } else {
            let boxed: Box<Box<dyn FnOnce() + Send>> = Box::new(Box::new(f));
            dispatch_async_f(&raw mut _dispatch_main_q, Box::into_raw(boxed).cast(), gcd_trampoline);
        }
    }
}

fn with_main_lock<T: Send + 'static>(inner: &Arc<Mutex<T>>, f: impl FnOnce(&mut T) + Send + 'static) {
    let inner = Arc::clone(inner);
    on_main_thread(move || {
        if let Ok(mut g) = inner.lock() {
            f(&mut g);
        }
    });
}

static NSAPP_INIT: AtomicBool = AtomicBool::new(false);

unsafe fn ensure_nsapp_on_main() -> Option<Id> {
    unsafe {
        let app = nz(objc_msg!(cls(c"NSApplication")?, c"sharedApplication" => Id))?;
        if !NSAPP_INIT.swap(true, Ordering::AcqRel) {
            let _ = objc_msg!(app, c"setActivationPolicy:", 1isize => isize => i8);
            objc_msg!(app, c"finishLaunching" => ());
        }
        Some(app)
    }
}

pub fn pump_app_events(timeout_secs: f64) {
    unsafe {
        if pthread_main_np() == 0 || NSDefaultRunLoopMode.is_null() {
            return;
        }
        let _pool = AutoreleasePool::new();
        let (Some(app), Some(date_cls)) = (ensure_nsapp_on_main(), cls(c"NSDate")) else {
            return;
        };
        let mut deadline = if timeout_secs <= 0.0 {
            objc_msg!(date_cls, c"distantPast" => Id)
        } else {
            objc_msg!(date_cls, c"dateWithTimeIntervalSinceNow:", timeout_secs => f64 => Id)
        };
        while !deadline.is_null() {
            let ev = objc_msg!(app, c"nextEventMatchingMask:untilDate:inMode:dequeue:",
                usize::MAX => usize, deadline => Id, NSDefaultRunLoopMode => Id, 1i8 => i8 => Id);
            if ev.is_null() {
                break;
            }
            objc_msg!(app, c"sendEvent:", ev => Id => ());
            deadline = objc_msg!(date_cls, c"distantPast" => Id);
        }
        objc_msg!(app, c"updateWindows" => ());
    }
}

// 1. REAL-TIME LOCK-FREE COREAUDIO CAPTURE (EXCLUSIVE SPSC PRODUCER + BLUETOOTH HFP RECOVERY)
struct AudioCbCtx {
    producer: SpscProducer,
    active: Arc<AtomicBool>,
    cb_count: AtomicU64,
    zero_streak: AtomicUsize,
    had_nonzero: AtomicBool,
    enq_err: AtomicI32,
}

pub struct DarwinAudioCapture {
    device: Option<String>,
    queue: Id,
    consumer: SpscConsumer,
    producer: Option<SpscProducer>,
    active: Arc<AtomicBool>,
    cb_ctx: *mut AudioCbCtx,
    recording: bool,
    metering_enabled: bool,
    started_at: Instant,
    last_health_check: Instant,
    last_cb_seen: u64,
    last_cb_at: Instant,
    last_debug_log: Instant,
    restarts: u32,
    debug_audio: bool,
}
impl Default for DarwinAudioCapture {
    fn default() -> Self {
        Self::with_device(None)
    }
}

impl DarwinAudioCapture {
    pub fn with_device(device: Option<String>) -> Self {
        let (producer, consumer) = spsc_channel(AUDIO_RING_CAP);
        let now = Instant::now();
        let debug_audio = std::env::var_os("SCREWTAPE_DEBUG_AUDIO").is_some_and(|v| !v.is_empty() && v != "0");
        Self {
            device,
            queue: ptr::null_mut(),
            consumer,
            producer: Some(producer),
            active: Arc::new(AtomicBool::new(false)),
            cb_ctx: ptr::null_mut(),
            recording: false,
            metering_enabled: false,
            started_at: now,
            last_health_check: now,
            last_cb_seen: 0,
            last_cb_at: now,
            last_debug_log: now,
            restarts: 0,
            debug_audio,
        }
    }

    fn abort_start(&mut self, aq: Id, ctx_ptr: *mut AudioCbCtx, msg: String) -> Result<()> {
        self.active.store(false, Ordering::Release);
        unsafe {
            if !aq.is_null() {
                AudioQueueDispose(aq, 1);
            }
            self.producer = Some(Box::from_raw(ctx_ptr).producer);
        }
        Err(Error::Platform(msg))
    }

    fn open_queue(&mut self) -> Result<()> {
        let producer = self
            .producer
            .take()
            .ok_or_else(|| Error::Platform("audio SPSC producer unavailable".into()))?;
        self.active.store(true, Ordering::Release);

        let fmt = AudioStreamBasicDescription {
            sample_rate: 16_000.0,
            format_id: K_AUDIO_LPCM,
            format_flags: K_AUDIO_FLAGS,
            bytes_per_packet: 2,
            frames_per_packet: 1,
            bytes_per_frame: 2,
            channels_per_frame: 1,
            bits_per_channel: 16,
            reserved: 0,
        };
        let ctx_ptr = Box::into_raw(Box::new(AudioCbCtx {
            producer,
            active: Arc::clone(&self.active),
            cb_count: AtomicU64::new(0),
            zero_streak: AtomicUsize::new(0),
            had_nonzero: AtomicBool::new(false),
            enq_err: AtomicI32::new(0),
        }));
        let mut aq: Id = ptr::null_mut();
        let st = unsafe {
            AudioQueueNewInput(
                &fmt,
                audio_queue_cb,
                ctx_ptr.cast(),
                ptr::null_mut(),
                ptr::null_mut(),
                0,
                &mut aq,
            )
        };
        if st != 0 || aq.is_null() {
            return self.abort_start(
                ptr::null_mut(),
                ctx_ptr,
                format!("AudioQueueNewInput failed (OSStatus={st})"),
            );
        }
        if let Some(ref uid) = self.device {
            unsafe {
                let _pool = AutoreleasePool::new();
                if let Some(cf_uid) = nsstr(uid) {
                    let s = AudioQueueSetProperty(
                        aq,
                        K_AQ_PROP_DEVICE,
                        ptr::addr_of!(cf_uid).cast(),
                        std::mem::size_of::<Id>() as u32,
                    );
                    if s != 0 {
                        eprintln!(
                            "[screwtape] warning: AudioQueue device '{uid}' failed (OSStatus={s}), using default"
                        );
                    }
                }
            }
        }
        let meter_on: u32 = 1;
        let metering_enabled = unsafe {
            AudioQueueSetProperty(
                aq,
                K_AQ_PROP_ENABLE_METERING,
                ptr::addr_of!(meter_on).cast(),
                std::mem::size_of::<u32>() as u32,
            ) == 0
        };
        for _ in 0..AQ_BUFFER_COUNT {
            let mut buf: *mut AudioQueueBuffer = ptr::null_mut();
            let s = unsafe {
                let s1 = AudioQueueAllocateBuffer(aq, AQ_BUFFER_BYTES, &mut buf);
                if s1 == 0 && !buf.is_null() {
                    AudioQueueEnqueueBuffer(aq, buf, 0, ptr::null())
                } else if s1 == 0 {
                    -1
                } else {
                    s1
                }
            };
            if s != 0 {
                return self.abort_start(aq, ctx_ptr, format!("AudioQueue buffer setup failed (OSStatus={s})"));
            }
        }
        let s = unsafe { AudioQueueStart(aq, ptr::null()) };
        if s != 0 {
            return self.abort_start(aq, ctx_ptr, format!("AudioQueueStart failed (OSStatus={s})"));
        }
        let now = Instant::now();
        self.queue = aq;
        self.cb_ctx = ctx_ptr;
        self.recording = true;
        self.metering_enabled = metering_enabled;
        self.started_at = now;
        self.last_health_check = now;
        self.last_cb_seen = 0;
        self.last_cb_at = now;
        self.last_debug_log = now;
        Ok(())
    }

    fn close_queue(&mut self) {
        self.active.store(false, Ordering::Release);
        unsafe {
            if !self.queue.is_null() {
                AudioQueueStop(self.queue, 1);
                AudioQueueDispose(self.queue, 1);
            }
            if !self.cb_ctx.is_null() {
                self.producer = Some(Box::from_raw(self.cb_ctx).producer);
                self.cb_ctx = ptr::null_mut();
            }
        }
        self.queue = ptr::null_mut();
        self.metering_enabled = false;
    }

    fn query_u32_prop(&self, prop: u32) -> Option<u32> {
        if self.queue.is_null() {
            return None;
        }
        let mut val: u32 = 0;
        let mut sz = std::mem::size_of::<u32>() as u32;
        let st = unsafe { AudioQueueGetProperty(self.queue, prop, ptr::addr_of_mut!(val).cast(), &mut sz) };
        (st == 0).then_some(val)
    }

    fn query_meter_rms(&self) -> Option<f32> {
        if !self.metering_enabled || self.queue.is_null() {
            return None;
        }
        let mut ms = AudioQueueLevelMeterState {
            average_power: -160.0,
            peak_power: -160.0,
        };
        let mut sz = std::mem::size_of::<AudioQueueLevelMeterState>() as u32;
        let st = unsafe {
            AudioQueueGetProperty(
                self.queue,
                K_AQ_PROP_CURRENT_METER_DB,
                ptr::addr_of_mut!(ms).cast(),
                &mut sz,
            )
        };
        if st != 0 || !ms.average_power.is_finite() {
            return None;
        }
        Some(if ms.average_power <= -120.0 {
            0.0
        } else {
            10.0f32.powf(ms.average_power.min(0.0) * 0.05)
        })
    }
}

/// Trim leading bit-exact zero warmup samples (e.g. Bluetooth HFP activation silence) down to a 100 ms pad.
fn trim_leading_digital_zeros(samples: &mut Vec<f32>) -> usize {
    const KEEP_PAD: usize = 1600; // 100 ms @ 16 kHz
    const MIN_TRIM_TRIGGER: usize = 2400; // 150 ms
    let lead = samples.iter().take_while(|&&s| s == 0.0).count();
    if lead >= MIN_TRIM_TRIGGER && lead < samples.len() {
        let drop_n = lead - KEEP_PAD;
        samples.drain(..drop_n);
    }
    lead
}

unsafe extern "C" fn audio_queue_cb(
    ud: *mut c_void,
    aq: Id,
    buf: *mut AudioQueueBuffer,
    _: *const c_void,
    _: u32,
    _: *const c_void,
) {
    if ud.is_null() || buf.is_null() {
        return;
    }
    // SAFETY: CoreAudio serializes callbacks per AudioQueue; `AudioCbCtx` owns `SpscProducer` exclusively.
    let ctx = unsafe { &mut *ud.cast::<AudioCbCtx>() };
    if !ctx.active.load(Ordering::Acquire) {
        return;
    }
    ctx.cb_count.fetch_add(1, Ordering::Relaxed);
    let b = unsafe { &*buf };
    if b.byte_size >= 2 && !b.data.is_null() {
        let pcm = unsafe { std::slice::from_raw_parts(b.data.cast::<i16>(), b.byte_size as usize / 2) };
        if pcm.iter().all(|&s| s == 0) {
            ctx.zero_streak.fetch_add(pcm.len(), Ordering::Relaxed);
        } else {
            ctx.had_nonzero.store(true, Ordering::Release);
            ctx.zero_streak.store(0, Ordering::Relaxed);
        }
        let _ = ctx.producer.push_pcm16(pcm);
    }
    if ctx.active.load(Ordering::Acquire) {
        let st = unsafe { AudioQueueEnqueueBuffer(aq, buf, 0, ptr::null()) };
        if st != 0 {
            ctx.enq_err.store(st, Ordering::Relaxed);
        }
    }
}

impl AudioCapture for DarwinAudioCapture {
    fn start(&mut self) -> Result<()> {
        if self.recording {
            return Ok(());
        }
        self.consumer.clear();
        self.restarts = 0;
        self.open_queue()
    }

    fn stop_and_drain(&mut self) -> Result<Vec<f32>> {
        if !self.recording {
            return Ok(Vec::new());
        }
        self.close_queue();
        self.recording = false;
        let dropped = self.consumer.dropped();
        if dropped > 0 {
            eprintln!("[screwtape] warning: dropped {dropped} audio samples (recording exceeded ~131s ring)");
        }
        let mut samples = self.consumer.drain_vec();
        let raw_ms = samples.len() * 1000 / 16_000;
        let tail_zeros = samples.iter().rev().take_while(|&&s| s == 0.0).count();
        let peak = samples.iter().fold(0.0f32, |acc, &s| acc.max(s.abs()));
        let lead_zeros = trim_leading_digital_zeros(&mut samples);
        let (lead_ms, tail_ms) = (lead_zeros * 1000 / 16_000, tail_zeros * 1000 / 16_000);
        if self.debug_audio || self.restarts > 0 || tail_ms >= 1000 || (raw_ms >= 500 && peak == 0.0) {
            eprintln!(
                "[screwtape] audio stats: raw={raw_ms}ms peak={peak:.3} lead_zero={lead_ms}ms tail_zero={tail_ms}ms restarts={}",
                self.restarts
            );
        }
        Ok(samples)
    }

    fn is_recording(&self) -> bool {
        self.recording
    }

    fn current_level(&self) -> f32 {
        if !self.recording {
            return 0.0;
        }
        self.query_meter_rms().unwrap_or_else(|| self.consumer.level())
    }

    fn poll_health(&mut self) {
        if !self.recording || self.cb_ctx.is_null() {
            return;
        }
        let now = Instant::now();
        if now.duration_since(self.last_health_check) < Duration::from_millis(250) {
            return;
        }
        self.last_health_check = now;

        let (cbs, zero_streak, had_nonzero, enq_err) = unsafe {
            let ctx = &*self.cb_ctx;
            (
                ctx.cb_count.load(Ordering::Relaxed),
                ctx.zero_streak.load(Ordering::Relaxed),
                ctx.had_nonzero.load(Ordering::Acquire),
                ctx.enq_err.load(Ordering::Relaxed),
            )
        };
        if cbs != self.last_cb_seen {
            self.last_cb_seen = cbs;
            self.last_cb_at = now;
        }

        let running = self.query_u32_prop(K_AQ_PROP_IS_RUNNING).unwrap_or(1);
        let conv_err = self.query_u32_prop(K_AQ_PROP_CONVERTER_ERR).unwrap_or(0);

        if self.debug_audio && now.duration_since(self.last_debug_log) >= Duration::from_secs(1) {
            self.last_debug_log = now;
            eprintln!(
                "[screwtape] audio debug: cbs={cbs} running={running} conv_err={conv_err} enq_err={enq_err} zero_streak={}ms level={:.4} restarts={}",
                zero_streak * 1000 / 16_000,
                self.current_level(),
                self.restarts
            );
        }

        let elapsed = now.duration_since(self.started_at);
        let stall_reason = if enq_err != 0 {
            Some(format!("AudioQueueEnqueueBuffer OSStatus={enq_err}"))
        } else if conv_err != 0 {
            Some(format!("AudioQueue converter error={conv_err}"))
        } else if elapsed >= AQ_STALL_GRACE && running == 0 {
            Some("AudioQueue IsRunning=0".into())
        } else if now.duration_since(self.last_cb_at) >= AQ_STALL_GRACE {
            Some(format!(
                "no callbacks for {}ms",
                now.duration_since(self.last_cb_at).as_millis()
            ))
        } else if had_nonzero && zero_streak >= AQ_SILENCE_RESTART_SAMPLES {
            Some(format!("digital silence streak ({}ms)", zero_streak * 1000 / 16_000))
        } else {
            None
        };

        if let Some(reason) = stall_reason
            && self.restarts < AQ_MAX_RESTARTS
        {
            self.restarts += 1;
            eprintln!(
                "[screwtape] audio stall detected ({reason}) — restarting AudioQueue (#{}/{AQ_MAX_RESTARTS})",
                self.restarts
            );
            self.close_queue();
            if let Err(e) = self.open_queue() {
                eprintln!("[screwtape] AudioQueue restart failed: {e}");
                self.recording = false;
            }
        }
    }

    fn set_device(&mut self, device: Option<String>) {
        self.device = device;
    }
}
impl Drop for DarwinAudioCapture {
    fn drop(&mut self) {
        if self.recording {
            let _ = self.stop_and_drain();
        }
    }
}

// 2. FULL-FIDELITY PASTEBOARD SNAPSHOT + CMD+V TEXT INJECTION
type ClipboardSnapshot = Vec<Vec<(String, Vec<u8>)>>;

pub struct DarwinTextInjector;
impl DarwinTextInjector {
    pub fn is_accessibility_trusted() -> bool {
        unsafe { AXIsProcessTrusted() != 0 }
    }

    /// Snapshot all `NSPasteboardItem`s and their raw UTI representations (images, rich text, URLs, etc.).
    fn snapshot_pasteboard() -> Option<ClipboardSnapshot> {
        unsafe {
            let _pool = AutoreleasePool::new();
            let items = nz(objc_msg!(general_pb()?, c"pasteboardItems" => Id))?;
            let n_items = objc_msg!(items, c"count" => usize);
            let mut snap = Vec::with_capacity(n_items);
            for i in 0..n_items {
                let Some(item) = nz(objc_msg!(items, c"objectAtIndex:", i => usize => Id)) else {
                    continue;
                };
                let Some(types) = nz(objc_msg!(item, c"types" => Id)) else {
                    continue;
                };
                let n_types = objc_msg!(types, c"count" => usize);
                let mut reps = Vec::with_capacity(n_types);
                for j in 0..n_types {
                    let Some(ty) = nz(objc_msg!(types, c"objectAtIndex:", j => usize => Id)) else {
                        continue;
                    };
                    let ty_c = objc_msg!(ty, c"UTF8String" => *const c_char);
                    let Some(data) = nz(objc_msg!(item, c"dataForType:", ty => Id => Id)) else {
                        continue;
                    };
                    if ty_c.is_null() {
                        continue;
                    }
                    let (len, ptr) = (
                        objc_msg!(data, c"length" => usize),
                        objc_msg!(data, c"bytes" => *const u8),
                    );
                    let bytes = if len > 0 && !ptr.is_null() {
                        std::slice::from_raw_parts(ptr, len).to_vec()
                    } else {
                        Vec::new()
                    };
                    reps.push((CStr::from_ptr(ty_c).to_string_lossy().into_owned(), bytes));
                }
                if !reps.is_empty() {
                    snap.push(reps);
                }
            }
            (!snap.is_empty()).then_some(snap)
        }
    }

    fn restore_pasteboard(snap: &ClipboardSnapshot) {
        unsafe {
            let _pool = AutoreleasePool::new();
            let (Some(pb), Some(item_cls), Some(data_cls), Some(arr_cls)) = (
                general_pb(),
                cls(c"NSPasteboardItem"),
                cls(c"NSData"),
                cls(c"NSMutableArray"),
            ) else {
                return;
            };
            let Some(arr) = nz(objc_msg!(arr_cls, c"arrayWithCapacity:", snap.len() => usize => Id)) else {
                return;
            };
            for reps in snap {
                let Some(item) = alloc_init(item_cls) else { continue };
                for (uti, bytes) in reps {
                    let ns_data = nz(objc_msg!(data_cls, c"dataWithBytes:length:",
                        bytes.as_ptr().cast::<c_void>() => *const c_void, bytes.len() => usize => Id));
                    if let (Some(u), Some(d)) = (nsstr(uti), ns_data) {
                        let _ = objc_msg!(item, c"setData:forType:", d => Id, u => Id => i8);
                    }
                }
                objc_msg!(arr, c"addObject:", item => Id => ());
                objc_msg!(item, c"release" => ());
            }
            let _ = objc_msg!(pb, c"clearContents" => isize);
            let _ = objc_msg!(pb, c"writeObjects:", arr => Id => i8);
        }
    }

    /// Write `text` to the general pasteboard and return the new `changeCount`.
    pub fn set_clipboard_string(text: &str) -> Result<isize> {
        let c_text = CString::new(text).map_err(|_| Error::Platform("NUL byte in clipboard text".into()))?;
        unsafe {
            let _pool = AutoreleasePool::new();
            let (Some(pb), Some(ns_t), Some(uti)) =
                (general_pb(), nsstr_c(&c_text), nsstr_c(c"public.utf8-plain-text"))
            else {
                return Err(Error::Platform("NSPasteboard or NSString returned null".into()));
            };
            let cc = objc_msg!(pb, c"clearContents" => isize);
            if objc_msg!(pb, c"setString:forType:", ns_t => Id, uti => Id => i8) != 0 {
                Ok(cc)
            } else {
                Err(Error::Platform("NSPasteboard setString:forType: failed".into()))
            }
        }
    }

    fn pasteboard_change_count() -> isize {
        unsafe {
            let _pool = AutoreleasePool::new();
            general_pb().map_or(0, |pb| objc_msg!(pb, c"changeCount" => isize))
        }
    }

    fn wait_for_modifiers_released() {
        for _ in 0..50 {
            if (unsafe { CGEventSourceFlagsState(1) } & ALL_MODS) == 0 {
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
    }

    fn post_cmd_v() {
        unsafe {
            let src = CGEventSourceCreate(-1); // kCGEventSourceStatePrivate
            for (idx, down) in [1u8, 0u8].into_iter().enumerate() {
                if idx == 1 {
                    thread::sleep(Duration::from_millis(8));
                }
                if let Some(ev) = nz(CGEventCreateKeyboardEvent(src, 9, down)) {
                    CGEventSetFlags(ev, MASK_CMD);
                    CGEventPost(1, ev);
                    CFRelease(ev);
                }
            }
            if !src.is_null() {
                CFRelease(src);
            }
        }
    }
}

impl TextInjector for DarwinTextInjector {
    fn inject_text(&self, text: &str, restore_clipboard: bool) -> Result<()> {
        let prev = restore_clipboard.then(Self::snapshot_pasteboard).flatten();
        let written_cc = Self::set_clipboard_string(text)?;
        if Self::is_accessibility_trusted() {
            Self::wait_for_modifiers_released();
            thread::sleep(Duration::from_millis(15));
            Self::post_cmd_v();
            if let Some(old) = prev {
                let _ = thread::Builder::new()
                    .name("screwtape-clip-restore".into())
                    .spawn(move || {
                        thread::sleep(Duration::from_millis(350));
                        if Self::pasteboard_change_count() == written_cc {
                            Self::restore_pasteboard(&old);
                        }
                    });
            }
        }
        Ok(())
    }
}

// 3. GLOBAL HOTKEY LISTENER (CGEventTapCreate + AUTO-RECOVERY + SOUND BOX OWNERSHIP)
#[derive(Clone, Copy)]
enum HotkeyTrigger {
    Modifier { keycode: i64, generic: u64, device: u64 },
    KeyCombo { keycode: i64, mods: u64 },
}
const DEFAULT_TRIGGER: HotkeyTrigger = HotkeyTrigger::Modifier {
    keycode: 61,
    generic: MASK_ALT,
    device: 0x0040,
};
#[rustfmt::skip]
const MOD_KEYS: &[(&[&str], i64, u64, u64)] = &[
    (&["rightoption", "roption", "rightalt", "ralt"], 61, MASK_ALT, 0x0040),
    (&["leftoption", "loption", "leftalt", "lalt", "option", "alt"], 58, MASK_ALT, 0x0020),
    (&["rightcommand", "rcommand", "rightcmd", "rcmd"], 54, MASK_CMD, 0x0010),
    (&["leftcommand", "lcommand", "leftcmd", "lcmd", "command", "cmd"], 55, MASK_CMD, 0x0008),
    (&["rightcontrol", "rcontrol", "rightctrl", "rctrl"], 62, MASK_CTRL, 0x2000),
    (&["leftcontrol", "lcontrol", "leftctrl", "lctrl", "control", "ctrl"], 59, MASK_CTRL, 0x0001),
    (&["rightshift", "rshift"], 60, MASK_SHIFT, 0x0004), (&["leftshift", "lshift", "shift"], 56, MASK_SHIFT, 0x0002),
    (&["fn", "globe", "function"], 63, MASK_FN, 0), (&["capslock", "caps"], 57, MASK_CAPS, 0),
];
#[rustfmt::skip]
const KEYCODES: &[(&str, i64)] = &[
    ("a", 0), ("s", 1), ("d", 2), ("f", 3), ("h", 4), ("g", 5), ("z", 6), ("x", 7), ("c", 8), ("v", 9),
    ("b", 11), ("q", 12), ("w", 13), ("e", 14), ("r", 15), ("y", 16), ("t", 17), ("1", 18), ("2", 19),
    ("3", 20), ("4", 21), ("6", 22), ("5", 23), ("9", 25), ("7", 26), ("8", 28), ("0", 29), ("o", 31),
    ("u", 32), ("i", 34), ("p", 35), ("return", 36), ("enter", 36), ("l", 37), ("j", 38), ("k", 40),
    ("n", 45), ("m", 46), ("tab", 48), ("space", 49), ("grave", 50), ("`", 50), ("escape", 53), ("esc", 53),
    ("f5", 96), ("f6", 97), ("f7", 98), ("f3", 99), ("f8", 100), ("f9", 101), ("f11", 103), ("f13", 105),
    ("f14", 107), ("f10", 109), ("f12", 111), ("f15", 113), ("f4", 118), ("f2", 120), ("f1", 122),
];

fn parse_darwin_hotkey(spec: &str) -> HotkeyTrigger {
    let t = spec.trim();
    if t.is_empty() {
        return DEFAULT_TRIGGER;
    }
    if !t.contains('+') {
        let norm: String = t
            .chars()
            .filter(|c| !matches!(c, '_' | '-' | ' '))
            .map(|c| c.to_ascii_lowercase())
            .collect();
        if let Some(&(_, keycode, generic, device)) = MOD_KEYS.iter().find(|r| r.0.contains(&norm.as_str())) {
            return HotkeyTrigger::Modifier {
                keycode,
                generic,
                device,
            };
        }
    }
    let (mut mods, mut kc) = (0u64, None);
    for part in t.split('+') {
        match part.trim().to_ascii_lowercase().as_str() {
            "cmd" | "command" | "super" | "meta" => mods |= MASK_CMD,
            "opt" | "option" | "alt" => mods |= MASK_ALT,
            "ctrl" | "control" => mods |= MASK_CTRL,
            "shift" => mods |= MASK_SHIFT,
            "fn" | "globe" => mods |= MASK_FN,
            other => {
                if let Some(&(_, code)) = KEYCODES.iter().find(|&&(k, _)| k == other) {
                    kc = Some(code);
                }
            }
        }
    }
    kc.map_or(DEFAULT_TRIGGER, |keycode| HotkeyTrigger::KeyCombo { keycode, mods })
}

struct TapContext {
    trigger: HotkeyTrigger,
    tx: mpsc::Sender<HotkeyEvent>,
    pressed: AtomicBool,
    tap_port: AtomicPtr<c_void>,
}

unsafe extern "C" fn hotkey_tap_cb(_: *mut c_void, kind: u32, ev: Id, ud: *mut c_void) -> Id {
    if ud.is_null() {
        return ev;
    }
    let ctx = unsafe { &*ud.cast::<TapContext>() };
    if kind == K_CG_TAP_TIMEOUT || kind == K_CG_TAP_USER {
        let port = ctx.tap_port.load(Ordering::Acquire);
        if !port.is_null() {
            unsafe { CGEventTapEnable(port, 1) };
        }
        return ev;
    }
    if ev.is_null() {
        return ev;
    }
    let (kc, flags) = unsafe { (CGEventGetIntegerValueField(ev, 9), CGEventGetFlags(ev)) };
    match ctx.trigger {
        HotkeyTrigger::Modifier {
            keycode,
            generic,
            device,
        } if kind == K_CG_FLAGS_CHANGED && kc == keycode => {
            let was = ctx.pressed.load(Ordering::Relaxed);
            let down = if device == 0 {
                (flags & generic) != 0
            } else if (flags & device) != 0 {
                true
            } else if (flags & generic) == 0 {
                false
            } else {
                !was
            };
            if down != was {
                ctx.pressed.store(down, Ordering::Relaxed);
                let _ = ctx.tx.send(if down {
                    HotkeyEvent::Pressed
                } else {
                    HotkeyEvent::Released
                });
            }
        }
        HotkeyTrigger::KeyCombo { keycode, mods } => {
            let exact = (flags & ALL_MODS) == mods;
            match kind {
                K_CG_KEY_DOWN if kc == keycode && exact => {
                    if unsafe { CGEventGetIntegerValueField(ev, 8) } == 0 && !ctx.pressed.swap(true, Ordering::Relaxed)
                    {
                        let _ = ctx.tx.send(HotkeyEvent::Pressed);
                    }
                    return ptr::null_mut();
                }
                K_CG_KEY_UP if kc == keycode && ctx.pressed.swap(false, Ordering::Relaxed) => {
                    let _ = ctx.tx.send(HotkeyEvent::Released);
                    return ptr::null_mut();
                }
                K_CG_FLAGS_CHANGED if !exact && ctx.pressed.swap(false, Ordering::Relaxed) => {
                    let _ = ctx.tx.send(HotkeyEvent::Released);
                }
                _ => {}
            }
        }
        _ => {}
    }
    ev
}

struct TapControl {
    run_loop: AtomicPtr<c_void>,
    stop: AtomicBool,
    done: AtomicBool,
}

pub struct DarwinHotkeyListener {
    hotkey: String,
    rx: mpsc::Receiver<HotkeyEvent>,
    ctrl: Arc<TapControl>,
    active: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
    last_retry: Instant,
    warned: bool,
}

impl DarwinHotkeyListener {
    pub fn new(hotkey: &str) -> Self {
        let (_tx, rx) = mpsc::channel();
        let mut this = Self {
            hotkey: hotkey.to_string(),
            rx,
            ctrl: Arc::new(TapControl {
                run_loop: AtomicPtr::new(ptr::null_mut()),
                stop: AtomicBool::new(false),
                done: AtomicBool::new(true),
            }),
            active: Arc::new(AtomicBool::new(false)),
            thread: None,
            last_retry: Instant::now(),
            warned: false,
        };
        this.try_start(false);
        this
    }

    fn stop_thread(&mut self) {
        self.ctrl.stop.store(true, Ordering::SeqCst);
        let mut rl = self.ctrl.run_loop.swap(ptr::null_mut(), Ordering::SeqCst);
        for _ in 0..500 {
            if rl.is_null() {
                rl = self.ctrl.run_loop.swap(ptr::null_mut(), Ordering::SeqCst);
            }
            if !rl.is_null() {
                unsafe { CFRunLoopStop(rl) };
            }
            if self.ctrl.done.load(Ordering::SeqCst) {
                break;
            }
            thread::sleep(Duration::from_millis(2));
        }
        if let Some(h) = self.thread.take()
            && self.ctrl.done.load(Ordering::SeqCst)
        {
            let _ = h.join();
        }
        if !rl.is_null() {
            unsafe { CFRelease(rl) };
        }
    }

    fn try_start(&mut self, recovered: bool) {
        if self.active.load(Ordering::Acquire) {
            return;
        }
        if !DarwinTextInjector::is_accessibility_trusted() {
            if !self.warned {
                self.warned = true;
                eprintln!(
                    "[screwtape] Accessibility permission not granted — global hotkey disabled (auto-enables once granted, or use `screwtape toggle`)"
                );
            }
            return;
        }
        self.stop_thread();

        let (tx, rx) = mpsc::channel();
        let ctrl = Arc::new(TapControl {
            run_loop: AtomicPtr::new(ptr::null_mut()),
            stop: AtomicBool::new(false),
            done: AtomicBool::new(false),
        });
        let active = Arc::new(AtomicBool::new(false));
        let trigger = parse_darwin_hotkey(&self.hotkey);
        let (init_tx, init_rx) = mpsc::channel::<std::result::Result<(), String>>();
        let (t_ctrl, t_active) = (Arc::clone(&ctrl), Arc::clone(&active));

        let handle = thread::Builder::new()
            .name("screwtape-hotkey".into())
            .spawn(move || unsafe {
                let mask: u64 = (1 << K_CG_KEY_DOWN) | (1 << K_CG_KEY_UP) | (1 << K_CG_FLAGS_CHANGED);
                // Transfer exclusive ownership before CGEventTapCreate (sound under Stacked Borrows).
                let ctx_ptr = Box::into_raw(Box::new(TapContext {
                    trigger,
                    tx,
                    pressed: AtomicBool::new(false),
                    tap_port: AtomicPtr::new(ptr::null_mut()),
                }));
                let tap = CGEventTapCreate(
                    1,
                    0,
                    u32::from(!matches!(trigger, HotkeyTrigger::KeyCombo { .. })),
                    mask,
                    hotkey_tap_cb,
                    ctx_ptr.cast(),
                );
                if tap.is_null() {
                    drop(Box::from_raw(ctx_ptr));
                    t_ctrl.done.store(true, Ordering::SeqCst);
                    let _ = init_tx.send(Err(
                        "CGEventTapCreate returned null (check Accessibility / Input Monitoring)".into(),
                    ));
                    return;
                }
                (*ctx_ptr).tap_port.store(tap, Ordering::Release);
                let (src, rl) = (
                    CFMachPortCreateRunLoopSource(ptr::null_mut(), tap, 0),
                    CFRunLoopGetCurrent(),
                );
                if src.is_null() || rl.is_null() {
                    if !src.is_null() {
                        CFRelease(src);
                    }
                    CFMachPortInvalidate(tap);
                    CFRelease(tap);
                    drop(Box::from_raw(ctx_ptr));
                    t_ctrl.done.store(true, Ordering::SeqCst);
                    let _ = init_tx.send(Err("failed to attach CGEventTap to CFRunLoop".into()));
                    return;
                }
                t_ctrl.run_loop.store(CFRetain(rl), Ordering::SeqCst);
                CFRunLoopAddSource(rl, src, kCFRunLoopCommonModes);
                CGEventTapEnable(tap, 1);
                t_active.store(true, Ordering::Release);
                let _ = init_tx.send(Ok(()));
                if !t_ctrl.stop.load(Ordering::SeqCst) {
                    CFRunLoopRun();
                }
                t_active.store(false, Ordering::Release);
                CGEventTapEnable(tap, 0);
                CFMachPortInvalidate(tap);
                CFRelease(src);
                CFRelease(tap);
                drop(Box::from_raw(ctx_ptr));
                let rem = t_ctrl.run_loop.swap(ptr::null_mut(), Ordering::SeqCst);
                if !rem.is_null() {
                    CFRelease(rem);
                }
                t_ctrl.done.store(true, Ordering::SeqCst);
            });

        let Ok(handle) = handle else {
            eprintln!("[screwtape] failed to spawn hotkey CFRunLoop thread");
            return;
        };
        match init_rx.recv_timeout(Duration::from_secs(2)) {
            Ok(Ok(())) => {
                if recovered || self.warned {
                    eprintln!(
                        "[screwtape] Accessibility detected — global hotkey ({}) enabled",
                        self.hotkey
                    );
                }
                self.warned = false;
            }
            Ok(Err(e)) => eprintln!("[screwtape] {e}"),
            Err(_) => eprintln!("[screwtape] timed out initializing macOS CGEventTap hotkey thread"),
        }
        (self.rx, self.ctrl, self.active, self.thread) = (rx, ctrl, active, Some(handle));
    }
}

impl HotkeyListener for DarwinHotkeyListener {
    fn poll_event(&mut self) -> Option<HotkeyEvent> {
        if !self.active.load(Ordering::Acquire) && self.last_retry.elapsed() >= Duration::from_secs(2) {
            self.last_retry = Instant::now();
            self.try_start(true);
        }
        self.rx.try_recv().ok()
    }
    fn retry_if_needed(&mut self) {
        if !self.active.load(Ordering::Acquire) {
            self.last_retry = Instant::now();
            self.try_start(true);
        }
    }
}
impl Drop for DarwinHotkeyListener {
    fn drop(&mut self) {
        self.stop_thread();
    }
}

// 4. NATIVE FLOATING HUD (NSStatusWindowLevel + LAYER-HOSTING NSView + MULTI-MONITOR)
struct HudHandles {
    panel: Id,
    layer: Id,
    color_space: Id,
    cg_ctx: Id,
    pixels: Box<[u8]>,
    animator: HudAnimator,
    position: HudPosition,
    visible: bool,
}
// SAFETY: ObjC/CG pointers in `HudHandles` are only ever touched inside `on_main_thread`.
unsafe impl Send for HudHandles {}

pub struct DarwinHudOverlay {
    state: HudState,
    inner: Arc<Mutex<HudHandles>>,
}
impl Default for DarwinHudOverlay {
    fn default() -> Self {
        Self::new()
    }
}
impl DarwinHudOverlay {
    pub fn new() -> Self {
        Self {
            state: HudState::Hidden,
            inner: Arc::new(Mutex::new(HudHandles {
                panel: ptr::null_mut(),
                layer: ptr::null_mut(),
                color_space: ptr::null_mut(),
                cg_ctx: ptr::null_mut(),
                pixels: vec![0u8; HUD_PX_W * HUD_PX_H * 4].into_boxed_slice(),
                animator: HudAnimator::new(),
                position: HudPosition::Top,
                visible: false,
            })),
        }
    }
}

unsafe fn set_layer_contents_no_anim(layer: Id, contents: Id) {
    if layer.is_null() {
        return;
    }
    unsafe {
        let tx = cls(c"CATransaction");
        if let Some(c) = tx {
            objc_msg!(c, c"begin" => ());
            objc_msg!(c, c"setDisableActions:", 1i8 => i8 => ());
        }
        objc_msg!(layer, c"setContents:", contents => Id => ());
        if let Some(c) = tx {
            objc_msg!(c, c"commit" => ());
        }
    }
}

unsafe fn destroy_hud_handles(h: &mut HudHandles) {
    unsafe {
        if !h.layer.is_null() {
            set_layer_contents_no_anim(h.layer, ptr::null_mut());
            objc_msg!(h.layer, c"release" => ());
            h.layer = ptr::null_mut();
        }
        if !h.panel.is_null() {
            objc_msg!(h.panel, c"orderOut:", ptr::null_mut() => Id => ());
            objc_msg!(h.panel, c"close" => ());
            objc_msg!(h.panel, c"release" => ());
            h.panel = ptr::null_mut();
        }
        if !h.cg_ctx.is_null() {
            CGContextRelease(h.cg_ctx);
            h.cg_ctx = ptr::null_mut();
        }
        if !h.color_space.is_null() {
            CGColorSpaceRelease(h.color_space);
            h.color_space = ptr::null_mut();
        }
    }
    h.visible = false;
}

unsafe fn create_hud_on_main(h: &mut HudHandles) -> bool {
    if !h.panel.is_null() && !h.cg_ctx.is_null() {
        return true;
    }
    unsafe {
        if ensure_nsapp_on_main().is_none() {
            return false;
        }
        let (Some(p_cls), Some(c_cls), Some(l_cls)) = (cls(c"NSPanel"), cls(c"NSColor"), cls(c"CALayer")) else {
            return false;
        };
        let Some(alloc) = nz(objc_msg!(p_cls, c"alloc" => Id)) else {
            return false;
        };
        let rect = NSRect {
            origin: NSPoint { x: 0.0, y: 0.0 },
            size: NSSize {
                width: HUD_PT_W as f64,
                height: HUD_PT_H as f64,
            },
        };
        let Some(panel) = nz(
            objc_msg!(alloc, c"initWithContentRect:styleMask:backing:defer:", rect => NSRect, 1usize << 7 => usize, 2usize => usize, 0i8 => i8 => Id),
        ) else {
            return false;
        };
        objc_msg!(panel, c"setLevel:", NS_STATUS_WINDOW_LEVEL => isize => ());
        for (s, v) in [
            (c"setFloatingPanel:", true),
            (c"setHidesOnDeactivate:", false),
            (c"setOpaque:", false),
            (c"setHasShadow:", false),
            (c"setIgnoresMouseEvents:", true),
            (c"setReleasedWhenClosed:", false),
        ] {
            set_bool(panel, s, v);
        }
        objc_msg!(panel, c"setCollectionBehavior:", (1usize << 0) | (1 << 4) | (1 << 8) => usize => ());
        if let Some(clear) = nz(objc_msg!(c_cls, c"clearColor" => Id)) {
            objc_msg!(panel, c"setBackgroundColor:", clear => Id => ());
        }
        let (cv, layer) = (nz(objc_msg!(panel, c"contentView" => Id)), alloc_init(l_cls));
        let (Some(cv), Some(layer)) = (cv, layer) else {
            if let Some(l) = layer {
                objc_msg!(l, c"release" => ());
            }
            objc_msg!(panel, c"release" => ());
            return false;
        };
        // Layer-hosting view: setLayer: BEFORE setWantsLayer:YES so AppKit never overwrites contents.
        objc_msg!(layer, c"setContentsScale:", 2.0f64 => f64 => ());
        set_bool(layer, c"setOpaque:", false);
        objc_msg!(cv, c"setLayer:", layer => Id => ());
        set_bool(cv, c"setWantsLayer:", true);
        let cs = nz(CGColorSpaceCreateDeviceRGB());
        let cg_ctx = cs.and_then(|c| {
            nz(CGBitmapContextCreate(
                h.pixels.as_mut_ptr().cast(),
                HUD_PX_W,
                HUD_PX_H,
                8,
                HUD_PX_W * 4,
                c,
                1,
            ))
        });
        let (Some(cs), Some(cg_ctx)) = (cs, cg_ctx) else {
            if let Some(c) = cs {
                CGColorSpaceRelease(c);
            }
            objc_msg!(layer, c"release" => ());
            objc_msg!(panel, c"release" => ());
            return false;
        };
        (h.panel, h.layer, h.color_space, h.cg_ctx) = (panel, layer, cs, cg_ctx);
        true
    }
}

unsafe fn blit_hud_on_main(h: &mut HudHandles) {
    if h.cg_ctx.is_null() || h.layer.is_null() {
        return;
    }
    h.animator.render_frame(HUD_PX_W, HUD_PX_H, &mut h.pixels);
    unsafe {
        if let Some(img) = nz(CGBitmapContextCreateImage(h.cg_ctx)) {
            set_layer_contents_no_anim(h.layer, img);
            CGImageRelease(img);
        }
    }
}

unsafe fn active_screen_on_main() -> Option<Id> {
    unsafe {
        let scr_cls = cls(c"NSScreen")?;
        let list = nz(objc_msg!(scr_cls, c"screens" => Id));
        if let (Some(ev_cls), Some(list)) = (cls(c"NSEvent"), list) {
            let m = objc_msg!(ev_cls, c"mouseLocation" => NSPoint);
            for i in 0..objc_msg!(list, c"count" => usize) {
                let Some(scr) = nz(objc_msg!(list, c"objectAtIndex:", i => usize => Id)) else {
                    continue;
                };
                let f = msg_rect(scr, c"frame");
                if m.x >= f.origin.x
                    && m.x < f.origin.x + f.size.width
                    && m.y >= f.origin.y
                    && m.y < f.origin.y + f.size.height
                {
                    return Some(scr);
                }
            }
        }
        nz(objc_msg!(scr_cls, c"mainScreen" => Id))
            .or_else(|| list.and_then(|l| nz(objc_msg!(l, c"firstObject" => Id))))
    }
}

unsafe fn query_screen_max_fps_on_main() -> u32 {
    unsafe {
        if ensure_nsapp_on_main().is_none() {
            return 60;
        }
        let Some(scr) = active_screen_on_main() else { return 60 };
        if objc_msg!(scr, c"respondsToSelector:", sel(c"maximumFramesPerSecond") => Sel => i8) == 0 {
            return 60;
        }
        let raw = objc_msg!(scr, c"maximumFramesPerSecond" => isize);
        if raw > 0 { (raw as u32).clamp(60, 240) } else { 60 }
    }
}

unsafe fn position_hud_on_main(panel: Id, pos: HudPosition) {
    unsafe {
        if let Some(scr) = active_screen_on_main() {
            let vf = msg_rect(scr, c"visibleFrame");
            let x = vf.origin.x + (vf.size.width - HUD_PT_W as f64) * 0.5;
            let y = match pos {
                HudPosition::Top => vf.origin.y + vf.size.height - HUD_PT_H as f64 - 10.0,
                HudPosition::Bottom => vf.origin.y + 18.0,
            };
            objc_msg!(panel, c"setFrameOrigin:", NSPoint { x, y } => NSPoint => ());
        }
    }
}

impl HudOverlay for DarwinHudOverlay {
    fn show_state(&mut self, state: HudState) {
        self.state = state;
        with_main_lock(&self.inner, move |h| unsafe {
            h.animator.set_state(state);
            if state == HudState::Hidden {
                h.visible = false;
                if !h.layer.is_null() {
                    set_layer_contents_no_anim(h.layer, ptr::null_mut());
                }
                if !h.panel.is_null() {
                    objc_msg!(h.panel, c"orderOut:", ptr::null_mut() => Id => ());
                }
                return;
            }
            if !create_hud_on_main(h) {
                return;
            }
            let newly_shown = !h.visible;
            if newly_shown {
                position_hud_on_main(h.panel, h.position);
            }
            blit_hud_on_main(h);
            if newly_shown {
                objc_msg!(h.panel, c"orderFrontRegardless" => ());
                h.visible = true;
            }
        });
    }

    fn tick_frame(&mut self, dt_secs: f32, level: f32) {
        if self.state == HudState::Hidden {
            return;
        }
        with_main_lock(&self.inner, move |h| unsafe {
            if !h.visible || h.cg_ctx.is_null() {
                return;
            }
            h.animator.set_level(level);
            h.animator.tick(dt_secs);
            blit_hud_on_main(h);
        });
    }

    fn target_fps(&self) -> u32 {
        unsafe {
            if pthread_main_np() != 0 {
                let _p = AutoreleasePool::new();
                return query_screen_max_fps_on_main();
            }
        }
        60
    }

    fn set_position(&mut self, pos: HudPosition) {
        with_main_lock(&self.inner, move |h| unsafe {
            h.position = pos;
            if h.visible && !h.panel.is_null() {
                position_hud_on_main(h.panel, pos);
            }
        });
    }
}
impl Drop for DarwinHudOverlay {
    fn drop(&mut self) {
        with_main_lock(&self.inner, |h| unsafe {
            destroy_hud_handles(h);
        });
    }
}

// 5. NATIVE MENU-BAR TRAY ICON (INSTANCE-GUARDED, ZERO SETTINGS WINDOW)
static TRAY_CLASS_ONCE: Once = Once::new();
static TRAY_NEXT_ID: AtomicU64 = AtomicU64::new(1);
static TRAY_ACTION_TX: Mutex<Option<(u64, mpsc::Sender<TrayAction>)>> = Mutex::new(None);

fn emit_tray(a: TrayAction) {
    if let Ok(g) = TRAY_ACTION_TX.lock()
        && let Some((_, ref tx)) = *g
    {
        let _ = tx.send(a);
    }
}
unsafe extern "C" fn tray_toggle(_: Id, _: Sel, _: Id) {
    emit_tray(TrayAction::ToggleDictation);
}
unsafe extern "C" fn tray_reload(_: Id, _: Sel, _: Id) {
    emit_tray(TrayAction::ReloadConfig);
}
unsafe extern "C" fn tray_quit(_: Id, _: Sel, _: Id) {
    emit_tray(TrayAction::Quit);
}

unsafe fn get_tray_target_class() -> Option<Cls> {
    TRAY_CLASS_ONCE.call_once(|| unsafe {
        let Some(sup) = cls(c"NSObject") else { return };
        let Some(c) = nz(objc_allocateClassPair(sup, c"ScrewtapeTrayTarget".as_ptr(), 0)) else {
            return;
        };
        for (name, imp) in [
            (c"toggleDictation:", tray_toggle as *const c_void),
            (c"reloadConfig:", tray_reload as *const c_void),
            (c"quitScrewtape:", tray_quit as *const c_void),
        ] {
            let _ = class_addMethod(c, sel(name), imp, c"v@:@".as_ptr());
        }
        objc_registerClassPair(c);
    });
    unsafe { cls(c"ScrewtapeTrayTarget") }
}

struct TrayHandles {
    status_item: Id,
    menu: Id,
    status_row: Id,
    target: Id,
}
// SAFETY: `TrayHandles` ObjC pointers are only ever touched on the main thread.
unsafe impl Send for TrayHandles {}

pub struct DarwinTrayIcon {
    id: u64,
    state: HudState,
    inner: Arc<Mutex<TrayHandles>>,
    rx: mpsc::Receiver<TrayAction>,
}
impl Default for DarwinTrayIcon {
    fn default() -> Self {
        Self::new()
    }
}
impl DarwinTrayIcon {
    pub fn new() -> Self {
        let id = TRAY_NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = mpsc::channel();
        if let Ok(mut g) = TRAY_ACTION_TX.lock() {
            *g = Some((id, tx));
        }
        Self {
            id,
            state: HudState::Hidden,
            rx,
            inner: Arc::new(Mutex::new(TrayHandles {
                status_item: ptr::null_mut(),
                menu: ptr::null_mut(),
                status_row: ptr::null_mut(),
                target: ptr::null_mut(),
            })),
        }
    }
}

unsafe fn add_menu_item(menu: Id, title: &str, action: Option<Sel>, target: Id, enabled: bool) -> Option<Id> {
    unsafe {
        let alloc = nz(objc_msg!(cls(c"NSMenuItem")?, c"alloc" => Id))?;
        let (Some(ns_t), Some(ns_e)) = (nsstr(title), nsstr_c(c"")) else {
            objc_msg!(alloc, c"release" => ());
            return None;
        };
        let mi = nz(
            objc_msg!(alloc, c"initWithTitle:action:keyEquivalent:", ns_t => Id, action.unwrap_or(ptr::null_mut()) => Sel, ns_e => Id => Id),
        )?;
        if !target.is_null() && action.is_some() {
            objc_msg!(mi, c"setTarget:", target => Id => ());
        }
        set_bool(mi, c"setEnabled:", enabled);
        objc_msg!(menu, c"addItem:", mi => Id => ());
        objc_msg!(mi, c"release" => ());
        Some(mi)
    }
}

unsafe fn destroy_tray_handles(h: &mut TrayHandles) {
    unsafe {
        if !h.status_item.is_null() {
            if let Some(bar) = cls(c"NSStatusBar").and_then(|c| nz(objc_msg!(c, c"systemStatusBar" => Id))) {
                objc_msg!(bar, c"removeStatusItem:", h.status_item => Id => ());
            }
            objc_msg!(h.status_item, c"release" => ());
            h.status_item = ptr::null_mut();
        }
        for slot in [&mut h.status_row, &mut h.menu, &mut h.target] {
            if !slot.is_null() {
                objc_msg!(*slot, c"release" => ());
                *slot = ptr::null_mut();
            }
        }
    }
}

unsafe fn create_tray_on_main(h: &mut TrayHandles) -> bool {
    if !h.status_item.is_null() {
        return true;
    }
    unsafe {
        if ensure_nsapp_on_main().is_none() {
            return false;
        }
        let (Some(b_cls), Some(m_cls), Some(i_cls), Some(t_cls)) = (
            cls(c"NSStatusBar"),
            cls(c"NSMenu"),
            cls(c"NSMenuItem"),
            get_tray_target_class(),
        ) else {
            return false;
        };
        let Some(bar) = nz(objc_msg!(b_cls, c"systemStatusBar" => Id)) else {
            return false;
        };
        let Some(si_auto) = nz(objc_msg!(bar, c"statusItemWithLength:", -1.0f64 => f64 => Id)) else {
            return false;
        };
        let Some(si) = nz(objc_msg!(si_auto, c"retain" => Id)) else {
            return false;
        };
        let (target, menu) = (alloc_init(t_cls), alloc_init(m_cls));
        let (Some(target), Some(menu)) = (target, menu) else {
            h.status_item = si;
            if let Some(t) = target {
                h.target = t;
            }
            if let Some(m) = menu {
                h.menu = m;
            }
            destroy_tray_handles(h);
            return false;
        };
        set_bool(menu, c"setAutoenablesItems:", false);
        let status_row = add_menu_item(menu, "Screwtape: Idle", None, ptr::null_mut(), false)
            .map_or(ptr::null_mut(), |r| objc_msg!(r, c"retain" => Id));
        let add_sep = || {
            if let Some(s) = nz(objc_msg!(i_cls, c"separatorItem" => Id)) {
                objc_msg!(menu, c"addItem:", s => Id => ());
            }
        };
        add_sep();
        let _ = add_menu_item(menu, "Toggle Dictation", Some(sel(c"toggleDictation:")), target, true);
        let _ = add_menu_item(menu, "Reload Config", Some(sel(c"reloadConfig:")), target, true);
        add_sep();
        let _ = add_menu_item(menu, "Quit Screwtape", Some(sel(c"quitScrewtape:")), target, true);
        objc_msg!(si, c"setMenu:", menu => Id => ());
        (h.status_item, h.menu, h.status_row, h.target) = (si, menu, status_row, target);
        true
    }
}

unsafe fn tray_cassette_image(state: HudState, dark_bar: bool) -> Option<Id> {
    let mut px = [0u8; TRAY_PX_W * TRAY_PX_H * 4];
    render_tray_icon(state, dark_bar, &mut px);
    unsafe {
        let cs = nz(CGColorSpaceCreateDeviceRGB())?;
        let ctx = nz(CGBitmapContextCreate(
            px.as_mut_ptr().cast(),
            TRAY_PX_W,
            TRAY_PX_H,
            8,
            TRAY_PX_W * 4,
            cs,
            1,
        ));
        let cg_img = ctx.and_then(|c| nz(CGBitmapContextCreateImage(c)));
        if let Some(c) = ctx {
            CGContextRelease(c);
        }
        CGColorSpaceRelease(cs);
        let cg_img = cg_img?;
        let img = cls(c"NSImage")
            .and_then(|c| nz(objc_msg!(c, c"alloc" => Id)))
            .and_then(|a| nz(objc_msg!(a, c"initWithCGImage:size:", cg_img => Id, NSSize { width: TRAY_PT_W as f64, height: TRAY_PT_H as f64 } => NSSize => Id)));
        CGImageRelease(cg_img);
        if let Some(i) = img {
            set_bool(
                i,
                c"setTemplate:",
                !matches!(state, HudState::Listening | HudState::Transcribing),
            );
        }
        img
    }
}

impl TrayIcon for DarwinTrayIcon {
    fn set_state(&mut self, state: HudState) {
        self.state = state;
        with_main_lock(&self.inner, move |h| unsafe {
            if !create_tray_on_main(h) {
                return;
            }
            let label = match state {
                HudState::Hidden | HudState::Done => "Screwtape: Idle",
                HudState::Listening => "Screwtape: Listening",
                HudState::Transcribing => "Screwtape: Transcribing",
            };
            if let Some(btn) = nz(objc_msg!(h.status_item, c"button" => Id)) {
                let name =
                    nz(objc_msg!(btn, c"effectiveAppearance" => Id)).and_then(|a| nz(objc_msg!(a, c"name" => Id)));
                let dark = match (name, nsstr_c(c"Dark")) {
                    (Some(n), Some(d)) => objc_msg!(n, c"containsString:", d => Id => i8) != 0,
                    _ => true,
                };
                if let Some(img) = tray_cassette_image(state, dark) {
                    if let Some(e) = nsstr_c(c"") {
                        objc_msg!(btn, c"setTitle:", e => Id => ());
                    }
                    objc_msg!(btn, c"setImage:", img => Id => ());
                    objc_msg!(img, c"release" => ());
                }
                if let Some(t) = nsstr(label) {
                    objc_msg!(btn, c"setToolTip:", t => Id => ());
                }
            }
            if !h.status_row.is_null()
                && let Some(l) = nsstr(label)
            {
                objc_msg!(h.status_row, c"setTitle:", l => Id => ());
            }
        });
    }

    fn set_visible(&mut self, visible: bool) {
        if visible {
            self.set_state(self.state);
        } else {
            with_main_lock(&self.inner, |h| unsafe {
                destroy_tray_handles(h);
            });
        }
    }

    fn poll_action(&mut self) -> Option<TrayAction> {
        self.rx.try_recv().ok()
    }
}

impl Drop for DarwinTrayIcon {
    fn drop(&mut self) {
        if let Ok(mut g) = TRAY_ACTION_TX.lock()
            && g.as_ref().is_some_and(|(cur, _)| *cur == self.id)
        {
            *g = None;
        }
        with_main_lock(&self.inner, |h| unsafe {
            destroy_tray_handles(h);
        });
    }
}

#[cfg(test)]
mod tests {
    use super::trim_leading_digital_zeros;

    #[test]
    fn trim_leading_digital_zeros_preserves_pad_and_handles_edge_cases() {
        let mut short_lead = vec![0.0; 1000];
        short_lead.extend_from_slice(&[0.25, -0.25]);
        assert_eq!(trim_leading_digital_zeros(&mut short_lead), 1000);
        assert_eq!(short_lead.len(), 1002);

        let mut bt_warmup = vec![0.0; 13_120]; // 820 ms
        bt_warmup.extend_from_slice(&[0.5, -0.5, 0.25]);
        assert_eq!(trim_leading_digital_zeros(&mut bt_warmup), 13_120);
        assert_eq!(bt_warmup.len(), 1603);
        assert_eq!(&bt_warmup[1600..], &[0.5, -0.5, 0.25]);

        let mut all_zero = vec![0.0; 8000];
        assert_eq!(trim_leading_digital_zeros(&mut all_zero), 8000);
        assert_eq!(all_zero.len(), 8000);
    }
}
