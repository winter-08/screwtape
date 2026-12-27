//! Linux platform integration (`#[cfg(target_os = "linux")]`), zero external crates.
//! PipeWire (`pw-record --raw`) / ALSA (`arecord`) capture with live RMS & capped ring,
//! Wayland/X11 async-restore text injection, native `zwlr_layer_shell_v1` + `wl_shm` HUD
//! with atomic TX, `damage_buffer`, `wl_buffer.release`, disconnect recovery, and `notify-send` fallback.

use super::{
    AudioCapture, HotkeyEvent, HotkeyListener, HudOverlay, HudPosition, HudState, TextInjector, TrayAction, TrayIcon,
};
use crate::error::{Error, Result};
use crate::hud_render::{HUD_PT_H, HUD_PT_W, HUD_PX_H, HUD_PX_W, HudAnimator};
use std::env;
use std::ffi::{c_char, c_int, c_void};
use std::fs;
use std::io::{self, ErrorKind, Read, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::io::{AsRawFd, RawFd};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const SIGINT: c_int = 2;
const SOL_SOCKET: c_int = 1;
const SCM_RIGHTS: c_int = 1;
const MSG_NOSIGNAL: c_int = 0x4000;
const PROT_RW: c_int = 3;
const MAP_SHARED: c_int = 1;
const MFD_CLOEXEC: u32 = 1;
const AUDIO_RING_CAP: usize = 1 << 21; // ~131 s @ 16 kHz mono

#[repr(C)]
struct Iovec {
    iov_base: *mut c_void,
    iov_len: usize,
}
#[repr(C)]
struct Msghdr {
    msg_name: *mut c_void,
    msg_namelen: u32,
    msg_iov: *mut Iovec,
    msg_iovlen: usize,
    msg_control: *mut c_void,
    msg_controllen: usize,
    msg_flags: c_int,
}
#[repr(C)]
struct Cmsghdr {
    cmsg_len: usize,
    cmsg_level: c_int,
    cmsg_type: c_int,
}

unsafe extern "C" {
    fn kill(pid: c_int, sig: c_int) -> c_int;
    fn geteuid() -> u32;
    fn memfd_create(name: *const c_char, flags: u32) -> c_int;
    fn ftruncate(fd: c_int, length: i64) -> c_int;
    fn close(fd: c_int) -> c_int;
    fn mmap(addr: *mut c_void, len: usize, prot: c_int, flags: c_int, fd: c_int, off: i64) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> c_int;
    fn sendmsg(sockfd: c_int, msg: *const Msghdr, flags: c_int) -> isize;
}

/// PipeWire (`pw-record --raw`) / ALSA (`arecord`) 16 kHz mono PCM16 capture with live RMS.
pub struct LinuxAudioCapture {
    device: Option<String>,
    child: Option<Child>,
    reader: Option<JoinHandle<Vec<f32>>>,
    level_bits: Arc<AtomicU32>,
}
impl Default for LinuxAudioCapture {
    fn default() -> Self {
        Self::with_device(None)
    }
}

impl LinuxAudioCapture {
    pub fn with_device(device: Option<String>) -> Self {
        Self {
            device,
            child: None,
            reader: None,
            level_bits: Arc::new(AtomicU32::new(0)),
        }
    }

    fn spawn_arecord(&self, pw_err: &str) -> Result<Child> {
        let mut arec = Command::new("arecord");
        arec.args(["-q", "-f", "S16_LE", "-r", "16000", "-c", "1", "-t", "raw"]);
        if let Some(ref dev) = self.device {
            arec.args(["-D", dev]);
        }
        arec.arg("-")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| {
                Error::Platform(format!(
                    "failed to spawn audio capture (`pw-record`: {pw_err}; ALSA `arecord`: {e})"
                ))
            })
    }

    fn spawn_capture_process(&self) -> Result<Child> {
        let mut pw = Command::new("pw-record");
        pw.args(["--rate", "16000", "--channels", "1", "--format", "s16", "--raw"]);
        if let Some(ref dev) = self.device {
            pw.args(["--target", dev]);
        }
        match pw
            .arg("-")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
        {
            Ok(mut child) => {
                thread::sleep(Duration::from_millis(15));
                match child.try_wait() {
                    Ok(Some(st)) => self.spawn_arecord(&format!("exited immediately with {st}")),
                    _ => Ok(child),
                }
            }
            Err(pw_err) => self.spawn_arecord(&pw_err.to_string()),
        }
    }
}

fn read_pcm16_stream<R: Read>(mut reader: R, level_bits: Arc<AtomicU32>) -> Vec<f32> {
    let (mut samples, mut buf, mut pending, mut cap_warned) =
        (Vec::with_capacity(16_000 * 5), [0u8; 4096], None::<u8>, false);
    loop {
        match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                let (mut idx, mut sum_sq, mut cnt) = (0usize, 0.0f32, 0usize);
                let mut push_sample = |bytes: [u8; 2]| {
                    let s = f32::from(i16::from_le_bytes(bytes)) / 32768.0;
                    if samples.len() < AUDIO_RING_CAP {
                        samples.push(s);
                    } else if !cap_warned {
                        cap_warned = true;
                        eprintln!("[screwtape] warning: Linux capture hit ~131s ring cap; truncating tail");
                    }
                    sum_sq += s * s;
                    cnt += 1;
                };
                if let Some(lo) = pending.take() {
                    push_sample([lo, buf[0]]);
                    idx = 1;
                }
                let (pairs, rem) = buf[idx..n].as_chunks::<2>();
                for &ch in pairs {
                    push_sample(ch);
                }
                if cnt > 0 {
                    level_bits.store((sum_sq / cnt as f32).sqrt().to_bits(), Ordering::Relaxed);
                }
                pending = rem.first().copied();
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
    level_bits.store(0, Ordering::Relaxed);
    samples
}

impl AudioCapture for LinuxAudioCapture {
    fn start(&mut self) -> Result<()> {
        if self.child.is_some() {
            return Ok(());
        }
        let mut child = self.spawn_capture_process()?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| Error::Platform("failed to capture audio stdout pipe".into()))?;
        self.level_bits.store(0, Ordering::Relaxed);
        let lvl = Arc::clone(&self.level_bits);
        let reader = thread::Builder::new()
            .name("screwtape-audio-reader".into())
            .spawn(move || read_pcm16_stream(stdout, lvl))
            .map_err(|e| {
                let _ = child.kill();
                let _ = child.wait();
                Error::io("failed to spawn audio reader thread", e)
            })?;
        (self.child, self.reader) = (Some(child), Some(reader));
        Ok(())
    }

    fn stop_and_drain(&mut self) -> Result<Vec<f32>> {
        let Some(mut child) = self.child.take() else {
            return Ok(Vec::new());
        };
        let reader = self.reader.take();
        if let Ok(pid) = c_int::try_from(child.id())
            && pid > 0
        {
            unsafe {
                let _ = kill(pid, SIGINT);
            }
        }
        let deadline = Instant::now() + Duration::from_millis(600);
        let mut exited = false;
        while Instant::now() < deadline {
            match child.try_wait() {
                Ok(Some(_)) => {
                    exited = true;
                    break;
                }
                Ok(None) => thread::sleep(Duration::from_millis(10)),
                Err(_) => break,
            }
        }
        if !exited {
            let _ = child.kill();
            let _ = child.wait();
        }
        Ok(reader.and_then(|h| h.join().ok()).unwrap_or_default())
    }

    fn is_recording(&self) -> bool {
        self.child.is_some()
    }
    fn current_level(&self) -> f32 {
        if self.child.is_some() {
            f32::from_bits(self.level_bits.load(Ordering::Relaxed))
        } else {
            0.0
        }
    }
    fn set_device(&mut self, device: Option<String>) {
        self.device = device;
    }
}
impl Drop for LinuxAudioCapture {
    fn drop(&mut self) {
        if self.child.is_some() {
            let _ = self.stop_and_drain();
        }
    }
}

pub struct LinuxTextInjector;

fn run_stdin_cmd(prog: &str, args: &[&str], input: &[u8]) -> bool {
    let Ok(mut c) = Command::new(prog)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
    else {
        return false;
    };
    if let Some(mut s) = c.stdin.take() {
        let _ = s.write_all(input);
    }
    c.wait().map(|s| s.success()).unwrap_or(false)
}
fn run_stdout_cmd(prog: &str, args: &[&str]) -> Option<Vec<u8>> {
    let out = Command::new(prog)
        .args(args)
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    out.status.success().then_some(out.stdout)
}
fn run_status_cmd(prog: &str, args: &[&str]) -> bool {
    Command::new(prog)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}
fn spawn_clip_restore(old: Option<Vec<u8>>, restore_fn: fn(&[u8]) -> bool) {
    if let Some(old) = old {
        let _ = thread::Builder::new()
            .name("screwtape-clip-restore".into())
            .spawn(move || {
                thread::sleep(Duration::from_millis(300));
                let _ = restore_fn(&old);
            });
    }
}

impl LinuxTextInjector {
    fn wl_set_clip(b: &[u8]) -> bool {
        run_stdin_cmd("wl-copy", &[], b)
    }
    fn x11_get_clip() -> Option<Vec<u8>> {
        run_stdout_cmd("xclip", &["-o", "-selection", "clipboard"]).or_else(|| run_stdout_cmd("xsel", &["-ob"]))
    }
    fn x11_set_clip(b: &[u8]) -> bool {
        run_stdin_cmd("xclip", &["-i", "-selection", "clipboard"], b) || run_stdin_cmd("xsel", &["-ib"], b)
    }

    fn inject_wayland(text: &str, restore: bool) -> Result<()> {
        if run_status_cmd("wtype", &["--", text]) {
            return Ok(());
        }
        let prev = restore.then(|| run_stdout_cmd("wl-paste", &["--no-newline"])).flatten();
        if !Self::wl_set_clip(text.as_bytes()) {
            return Err(Error::Platform(
                "Wayland text injection requires `wtype` or `wl-copy`".into(),
            ));
        }
        if run_status_cmd("ydotool", &["key", "29:1", "47:1", "47:0", "29:0"])
            || run_status_cmd("wtype", &["-M", "ctrl", "-k", "v", "-m", "ctrl"])
        {
            spawn_clip_restore(prev, Self::wl_set_clip);
        }
        Ok(())
    }

    fn inject_x11(text: &str, restore: bool) -> Result<()> {
        let prev = restore.then(Self::x11_get_clip).flatten();
        if Self::x11_set_clip(text.as_bytes()) && run_status_cmd("xdotool", &["key", "--clearmodifiers", "ctrl+v"]) {
            spawn_clip_restore(prev, Self::x11_set_clip);
            return Ok(());
        }
        if run_status_cmd("xdotool", &["type", "--clearmodifiers", "--", text]) {
            return Ok(());
        }
        Err(Error::Platform(
            "X11 text injection requires `xdotool` (and optionally `xclip`/`xsel`)".into(),
        ))
    }
}

impl TextInjector for LinuxTextInjector {
    fn inject_text(&self, text: &str, restore_clipboard: bool) -> Result<()> {
        if env::var_os("WAYLAND_DISPLAY").is_some() {
            Self::inject_wayland(text, restore_clipboard)
        } else {
            Self::inject_x11(text, restore_clipboard)
        }
    }
}

#[derive(Default)]
pub struct LinuxHotkeyListener {
    _hotkey: String,
}
impl LinuxHotkeyListener {
    pub fn new(hotkey: &str) -> Self {
        Self {
            _hotkey: hotkey.to_string(),
        }
    }
}
impl HotkeyListener for LinuxHotkeyListener {
    fn poll_event(&mut self) -> Option<HotkeyEvent> {
        None
    }
}

fn runtime_state_path(filename: &str) -> PathBuf {
    if let Ok(dir) = env::var("XDG_RUNTIME_DIR")
        && !dir.is_empty()
    {
        return PathBuf::from(dir).join(filename);
    }
    let dir = PathBuf::from(format!("/tmp/screwtape-{}", unsafe { geteuid() }));
    let _ = fs::create_dir_all(&dir);
    let _ = fs::set_permissions(&dir, fs::Permissions::from_mode(0o700));
    dir.join(filename)
}

fn write_atomic_text(path: &Path, content: &str) {
    let tmp = path.with_extension("tmp");
    if fs::write(&tmp, content).is_ok() {
        let _ = fs::rename(&tmp, path);
    }
}

// NATIVE WAYLAND `zwlr_layer_shell_v1` + `wl_shm` HUD CLIENT (ZERO EXTERNAL CRATES)
const WL_DISPLAY: u32 = 1;
const WL_REGISTRY: u32 = 2;
const WL_SYNC_CB: u32 = 3;
const WL_COMPOSITOR: u32 = 4;
const WL_SHM: u32 = 5;
const WL_LAYER_SHELL: u32 = 6;
const WL_SHM_POOL: u32 = 7;
const WL_BUF0: u32 = 8;
const WL_BUF1: u32 = 9;
const WL_SURFACE: u32 = 10;
const WL_REGION: u32 = 11;

fn wl_push_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&((s.len() + 1) as u32).to_ne_bytes());
    buf.extend_from_slice(s.as_bytes());
    buf.push(0);
    while !buf.len().is_multiple_of(4) {
        buf.push(0);
    }
}
fn wl_append_msg(dst: &mut Vec<u8>, obj: u32, op: u16, payload: &[u8]) {
    dst.extend_from_slice(&obj.to_ne_bytes());
    dst.extend_from_slice(&((((8 + payload.len()) as u32) << 16) | u32::from(op)).to_ne_bytes());
    dst.extend_from_slice(payload);
}
fn wl_msg(obj: u32, op: u16, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + payload.len());
    wl_append_msg(&mut out, obj, op, payload);
    out
}
fn wl_u32s(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_ne_bytes()).collect()
}

fn send_with_fd(sock: RawFd, data: &[u8], fd: RawFd) -> bool {
    let mut iov = Iovec {
        iov_base: data.as_ptr() as *mut c_void,
        iov_len: data.len(),
    };
    let (hdr_len, align) = (std::mem::size_of::<Cmsghdr>(), std::mem::size_of::<usize>());
    let cmsg_len = hdr_len + std::mem::size_of::<RawFd>();
    let cmsg_space = (cmsg_len + align - 1) & !(align - 1);
    #[repr(C, align(8))]
    struct Ctrl([u8; 32]);
    let mut ctrl = Ctrl([0u8; 32]);
    unsafe {
        let ch = ctrl.0.as_mut_ptr().cast::<Cmsghdr>();
        ((*ch).cmsg_len, (*ch).cmsg_level, (*ch).cmsg_type) = (cmsg_len, SOL_SOCKET, SCM_RIGHTS);
        ptr::copy_nonoverlapping(ptr::addr_of!(fd).cast::<u8>(), ctrl.0.as_mut_ptr().add(hdr_len), 4);
        let msg = Msghdr {
            msg_name: ptr::null_mut(),
            msg_namelen: 0,
            msg_iov: &mut iov,
            msg_iovlen: 1,
            msg_control: ctrl.0.as_mut_ptr().cast(),
            msg_controllen: cmsg_space,
            msg_flags: 0,
        };
        loop {
            let n = sendmsg(sock, &msg, MSG_NOSIGNAL);
            if n < 0 && io::Error::last_os_error().kind() == ErrorKind::Interrupted {
                continue;
            }
            return n == data.len() as isize;
        }
    }
}

struct WaylandHud {
    stream: UnixStream,
    tx_buf: Vec<u8>,
    rx_buf: Vec<u8>,
    shm_ptr: *mut u8,
    shm_len: usize,
    px_w: usize,
    px_h: usize,
    use_damage_buffer: bool,
    buf_busy: [bool; 2],
    buf_slot: usize,
    next_id: u32,
    layer_surface: Option<u32>,
    configured: bool,
    frame_cb: Option<u32>,
    frame_ready: bool,
    rgba: Vec<u8>,
    dead: bool,
}

impl WaylandHud {
    fn queue_msg(&mut self, obj: u32, op: u16, payload: &[u8]) {
        if !self.dead {
            wl_append_msg(&mut self.tx_buf, obj, op, payload);
        }
    }
    fn queue(&mut self, obj: u32, op: u16, words: &[u32]) {
        self.queue_msg(obj, op, &wl_u32s(words));
    }

    fn flush(&mut self) {
        if self.dead || self.tx_buf.is_empty() {
            return;
        }
        let mut written = 0usize;
        while written < self.tx_buf.len() {
            match self.stream.write(&self.tx_buf[written..]) {
                Ok(0) => {
                    self.dead = true;
                    break;
                }
                Ok(n) => written += n,
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) if e.kind() == ErrorKind::WouldBlock => {
                    if self.tx_buf.len() - written > 65_536 {
                        self.dead = true;
                    }
                    break;
                }
                Err(_) => {
                    self.dead = true;
                    break;
                }
            }
        }
        if written > 0 {
            self.tx_buf.drain(..written);
        }
    }

    fn alloc_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id = if id >= 0xFE00_0000 { 12 } else { id + 1 };
        id
    }

    fn connect() -> Option<Self> {
        let disp = env::var_os("WAYLAND_DISPLAY")?;
        let path = if Path::new(&disp).is_absolute() {
            PathBuf::from(disp)
        } else {
            PathBuf::from(env::var_os("XDG_RUNTIME_DIR")?).join(disp)
        };
        let mut stream = UnixStream::connect(path).ok()?;
        let _ = stream.set_read_timeout(Some(Duration::from_millis(200)));
        stream
            .write_all(&wl_msg(WL_DISPLAY, 1, &wl_u32s(&[WL_REGISTRY])))
            .ok()?;
        stream.write_all(&wl_msg(WL_DISPLAY, 0, &wl_u32s(&[WL_SYNC_CB]))).ok()?;

        let (mut comp, mut shm, mut lsh, mut rx_buf, mut synced, mut tmp) =
            (None, None, None, Vec::with_capacity(4096), false, [0u8; 4096]);
        while !synced {
            let n = stream.read(&mut tmp).ok()?;
            if n == 0 {
                return None;
            }
            rx_buf.extend_from_slice(&tmp[..n]);
            let mut proto_err = false;
            Self::parse_events(&mut rx_buf, &mut proto_err, |obj, op, body| {
                if obj == WL_SYNC_CB && op == 0 {
                    synced = true;
                }
                if obj == WL_REGISTRY && op == 0 && body.len() >= 12 {
                    let name = u32::from_ne_bytes(body[0..4].try_into().unwrap());
                    let slen = u32::from_ne_bytes(body[4..8].try_into().unwrap()) as usize;
                    let pad = (slen + 3) & !3;
                    if slen > 0 && 8 + pad + 4 <= body.len() {
                        let ver = u32::from_ne_bytes(body[8 + pad..12 + pad].try_into().unwrap());
                        match std::str::from_utf8(&body[8..8 + slen - 1]).unwrap_or("") {
                            "wl_compositor" => comp = Some((name, ver)),
                            "wl_shm" => shm = Some((name, ver)),
                            "zwlr_layer_shell_v1" => lsh = Some((name, ver)),
                            _ => {}
                        }
                    }
                }
            });
            if proto_err {
                return None;
            }
        }
        let ((cn, cv), (sn, _), (ln, lv)) = (comp?, shm?, lsh?);
        let (bind_c, hidpi, use_damage_buffer) = (cv.min(4), cv >= 3, cv >= 4);
        let (px_w, px_h) = if hidpi {
            (HUD_PX_W, HUD_PX_H)
        } else {
            (HUD_PT_W, HUD_PT_H)
        };
        let bind = |n: u32, i: &str, v: u32, id: u32| {
            let mut p = wl_u32s(&[n]);
            wl_push_str(&mut p, i);
            p.extend_from_slice(&wl_u32s(&[v, id]));
            wl_msg(WL_REGISTRY, 0, &p)
        };
        stream
            .write_all(&bind(cn, "wl_compositor", bind_c, WL_COMPOSITOR))
            .ok()?;
        stream.write_all(&bind(sn, "wl_shm", 1, WL_SHM)).ok()?;
        stream
            .write_all(&bind(ln, "zwlr_layer_shell_v1", lv.min(4), WL_LAYER_SHELL))
            .ok()?;

        let (frame_bytes, shm_len) = (px_w * px_h * 4, px_w * px_h * 8);
        let fd = unsafe { memfd_create(c"screwtape-hud".as_ptr(), MFD_CLOEXEC) };
        if fd < 0 {
            return None;
        }
        let shm_ptr = if unsafe { ftruncate(fd, shm_len as i64) == 0 } {
            unsafe { mmap(ptr::null_mut(), shm_len, PROT_RW, MAP_SHARED, fd, 0) }
        } else {
            usize::MAX as *mut c_void
        };
        if shm_ptr == (usize::MAX as *mut c_void) {
            unsafe { close(fd) };
            return None;
        }
        let sent = send_with_fd(
            stream.as_raw_fd(),
            &wl_msg(WL_SHM, 0, &wl_u32s(&[WL_SHM_POOL, shm_len as u32])),
            fd,
        );
        unsafe { close(fd) };
        if !sent {
            unsafe { munmap(shm_ptr, shm_len) };
            return None;
        }

        let mut hud = Self {
            stream,
            tx_buf: Vec::with_capacity(512),
            rx_buf,
            shm_ptr: shm_ptr.cast(),
            shm_len,
            px_w,
            px_h,
            use_damage_buffer,
            buf_busy: [false, false],
            buf_slot: 0,
            next_id: 12,
            layer_surface: None,
            configured: false,
            frame_cb: None,
            frame_ready: true,
            rgba: vec![0u8; frame_bytes],
            dead: false,
        };
        for (i, id) in [WL_BUF0, WL_BUF1].into_iter().enumerate() {
            hud.queue(
                WL_SHM_POOL,
                0,
                &[
                    id,
                    (i * frame_bytes) as u32,
                    px_w as u32,
                    px_h as u32,
                    (px_w * 4) as u32,
                    0,
                ],
            );
        }
        hud.queue(WL_SHM_POOL, 1, &[]);
        hud.queue(WL_COMPOSITOR, 0, &[WL_SURFACE]);
        hud.queue(WL_COMPOSITOR, 1, &[WL_REGION]);
        // wl_surface::set_input_region (opcode 5) with empty wl_region -> click-through overlay
        hud.queue(WL_SURFACE, 5, &[WL_REGION]);
        hud.queue(WL_REGION, 0, &[]);
        if hidpi {
            hud.queue(WL_SURFACE, 8, &[2]);
        }
        hud.flush();
        let _ = hud.stream.set_nonblocking(true);
        (!hud.dead).then_some(hud)
    }

    fn parse_events(rx_buf: &mut Vec<u8>, dead: &mut bool, mut cb: impl FnMut(u32, u16, &[u8])) {
        let mut off = 0usize;
        while rx_buf.len().saturating_sub(off) >= 8 {
            let obj = u32::from_ne_bytes(rx_buf[off..off + 4].try_into().unwrap());
            let w1 = u32::from_ne_bytes(rx_buf[off + 4..off + 8].try_into().unwrap());
            let (size, op) = ((w1 >> 16) as usize, (w1 & 0xFFFF) as u16);
            if size < 8 || !size.is_multiple_of(4) || (obj == WL_DISPLAY && op == 0) {
                *dead = true;
                break;
            }
            if off + size > rx_buf.len() {
                break;
            }
            cb(obj, op, &rx_buf[off + 8..off + size]);
            off += size;
        }
        if off > 0 {
            rx_buf.drain(..off);
        }
    }

    fn poll_events(&mut self) {
        if self.dead {
            return;
        }
        self.flush();
        let mut tmp = [0u8; 2048];
        loop {
            match self.stream.read(&mut tmp) {
                Ok(0) => {
                    self.dead = true;
                    return;
                }
                Ok(n) => self.rx_buf.extend_from_slice(&tmp[..n]),
                Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted) => break,
                Err(_) => {
                    self.dead = true;
                    return;
                }
            }
        }
        let (ls_id, fb_id) = (self.layer_surface, self.frame_cb);
        let (mut ack, mut closed, mut frame_done, mut rel) = (None, false, false, [false; 2]);
        Self::parse_events(&mut self.rx_buf, &mut self.dead, |obj, op, body| {
            if Some(obj) == ls_id {
                if op == 0 && body.len() >= 4 {
                    ack = Some(u32::from_ne_bytes(body[0..4].try_into().unwrap()));
                }
                if op == 1 {
                    closed = true;
                }
            } else if Some(obj) == fb_id && op == 0 {
                frame_done = true;
            } else if obj == WL_BUF0 && op == 0 {
                rel[0] = true;
            } else if obj == WL_BUF1 && op == 0 {
                rel[1] = true;
            }
        });
        for i in 0..2 {
            if rel[i] {
                self.buf_busy[i] = false;
            }
        }
        if let (Some(id), Some(serial)) = (ls_id, ack) {
            self.queue(id, 6, &[serial]);
            self.flush();
            self.configured = true;
        }
        if frame_done {
            (self.frame_cb, self.frame_ready) = (None, true);
        }
        if closed {
            (self.layer_surface, self.configured, self.frame_cb, self.frame_ready) = (None, false, None, true);
        }
    }

    fn ensure_mapped(&mut self, pos: HudPosition) {
        if self.dead || self.layer_surface.is_some() {
            return;
        }
        let id = self.alloc_id();
        let mut p = wl_u32s(&[id, WL_SURFACE, 0, 3]);
        wl_push_str(&mut p, "screwtape-hud");
        self.queue_msg(WL_LAYER_SHELL, 0, &p);
        self.queue(id, 0, &[HUD_PT_W as u32, HUD_PT_H as u32]);
        let (anchor, margins) = match pos {
            HudPosition::Top => (1u32, [12u32, 0, 0, 0]),
            HudPosition::Bottom => (2u32, [0u32, 0, 18, 0]),
        };
        self.queue(id, 1, &[anchor]);
        self.queue(id, 2, &[0]);
        self.queue(id, 3, &margins);
        self.queue(id, 4, &[0]);
        self.queue(WL_SURFACE, 6, &[]);
        self.flush();
        (self.layer_surface, self.configured, self.frame_cb, self.frame_ready) = (Some(id), false, None, true);
        for _ in 0..10 {
            self.poll_events();
            if self.configured || self.dead {
                break;
            }
            thread::sleep(Duration::from_millis(2));
        }
    }

    fn unmap(&mut self) {
        if let Some(id) = self.layer_surface.take() {
            // Destroy layer_surface role BEFORE detaching buffer (wlroots/niri protocol).
            self.queue(id, 7, &[]);
            self.queue(WL_SURFACE, 1, &[0, 0, 0]);
            self.queue(WL_SURFACE, 6, &[]);
            self.flush();
        }
        (self.configured, self.frame_cb, self.frame_ready) = (false, None, true);
    }

    fn blit(&mut self, anim: &mut HudAnimator, force: bool) {
        self.poll_events();
        if self.dead || self.layer_surface.is_none() || !self.configured || (!force && !self.frame_ready) {
            return;
        }
        let slot = if !self.buf_busy[self.buf_slot] {
            self.buf_slot
        } else if !self.buf_busy[self.buf_slot ^ 1] {
            self.buf_slot ^ 1
        } else {
            return;
        };
        anim.render_frame(self.px_w, self.px_h, &mut self.rgba);
        let fb = self.px_w * self.px_h * 4;
        let dst = unsafe { std::slice::from_raw_parts_mut(self.shm_ptr.add(slot * fb), fb) };
        for (d, s) in dst.as_chunks_mut::<4>().0.iter_mut().zip(self.rgba.as_chunks::<4>().0) {
            *d = [s[2], s[1], s[0], s[3]];
        }
        self.buf_busy[slot] = true;
        self.buf_slot = slot ^ 1;
        let cb_id = self.alloc_id();
        self.queue(WL_SURFACE, 3, &[cb_id]);
        (self.frame_cb, self.frame_ready) = (Some(cb_id), false);
        self.queue(WL_SURFACE, 1, &[if slot == 0 { WL_BUF0 } else { WL_BUF1 }, 0, 0]);
        if self.use_damage_buffer {
            self.queue(WL_SURFACE, 9, &[0, 0, self.px_w as u32, self.px_h as u32]);
        } else {
            self.queue(WL_SURFACE, 2, &[0, 0, HUD_PT_W as u32, HUD_PT_H as u32]);
        }
        self.queue(WL_SURFACE, 6, &[]);
        self.flush();
    }
}

impl Drop for WaylandHud {
    fn drop(&mut self) {
        self.unmap();
        self.queue(WL_SURFACE, 0, &[]);
        self.flush();
        unsafe {
            munmap(self.shm_ptr.cast(), self.shm_len);
        }
    }
}

pub struct LinuxHudOverlay {
    state: HudState,
    position: HudPosition,
    status_path: PathBuf,
    animator: HudAnimator,
    wayland: Option<WaylandHud>,
    last_connect_attempt: Option<Instant>,
    notify_children: Vec<Child>,
}
impl Default for LinuxHudOverlay {
    fn default() -> Self {
        Self {
            state: HudState::Hidden,
            position: HudPosition::Top,
            status_path: runtime_state_path("screwtape-hud.json"),
            animator: HudAnimator::new(),
            wayland: None,
            last_connect_attempt: None,
            notify_children: Vec::new(),
        }
    }
}

impl LinuxHudOverlay {
    fn reap_notify(&mut self) {
        self.notify_children.retain_mut(|c| matches!(c.try_wait(), Ok(None)));
    }
    fn ensure_wayland(&mut self) {
        if self.wayland.as_ref().is_some_and(|w| w.dead) {
            self.wayland = None;
        }
        if self.wayland.is_none()
            && self
                .last_connect_attempt
                .is_none_or(|t| t.elapsed() >= Duration::from_secs(5))
        {
            self.last_connect_attempt = Some(Instant::now());
            self.wayland = WaylandHud::connect();
        }
    }
}

impl HudOverlay for LinuxHudOverlay {
    fn show_state(&mut self, state: HudState) {
        self.state = state;
        self.animator.set_state(state);
        self.reap_notify();
        if state != HudState::Hidden {
            self.ensure_wayland();
        }
        if let Some(ref mut wl) = self.wayland {
            if state == HudState::Hidden {
                wl.unmap();
            } else {
                wl.ensure_mapped(self.position);
                wl.blit(&mut self.animator, true);
            }
            if wl.dead {
                self.wayland = None;
            }
        }
        let (label, class, notify) = match state {
            HudState::Hidden => ("", "hidden", None),
            HudState::Listening => ("● Listening", "listening", Some("● Listening")),
            HudState::Transcribing => ("… Transcribing", "transcribing", Some("… Transcribing")),
            HudState::Done => ("✓ Done", "done", None),
        };
        write_atomic_text(
            &self.status_path,
            &format!(
                "{{\"text\":\"{label}\",\"class\":\"{class}\",\"visible\":{}}}\n",
                state != HudState::Hidden
            ),
        );
        if self.wayland.is_none()
            && let Some(msg) = notify
        {
            if let Ok(child) = Command::new("notify-send")
                .args([
                    "--app-name=screwtape",
                    "--transient",
                    "--expire-time=1500",
                    "--replace-id=74219",
                    "Screwtape",
                    msg,
                ])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
            {
                self.notify_children.push(child);
            }
        }
    }

    fn tick_frame(&mut self, dt_secs: f32, level: f32) {
        if self.state == HudState::Hidden {
            return;
        }
        self.reap_notify();
        if let Some(ref mut wl) = self.wayland {
            self.animator.set_level(level);
            self.animator.tick(dt_secs);
            wl.blit(&mut self.animator, false);
            if wl.dead {
                self.wayland = None;
            }
        }
    }

    fn target_fps(&self) -> u32 {
        if self.wayland.is_some() || (self.last_connect_attempt.is_none() && env::var_os("WAYLAND_DISPLAY").is_some()) {
            120
        } else {
            60
        }
    }

    fn set_position(&mut self, pos: HudPosition) {
        if self.position == pos {
            return;
        }
        self.position = pos;
        if let Some(ref mut wl) = self.wayland
            && self.state != HudState::Hidden
        {
            wl.unmap();
            wl.ensure_mapped(pos);
            wl.blit(&mut self.animator, true);
        }
    }
}
impl Drop for LinuxHudOverlay {
    fn drop(&mut self) {
        for mut c in self.notify_children.drain(..) {
            if matches!(c.try_wait(), Ok(None)) {
                let _ = c.kill();
                let _ = c.wait();
            }
        }
        let _ = fs::remove_file(&self.status_path);
    }
}

pub struct LinuxTrayIcon {
    state: HudState,
    status_path: PathBuf,
}
impl Default for LinuxTrayIcon {
    fn default() -> Self {
        Self {
            state: HudState::Hidden,
            status_path: runtime_state_path("screwtape-tray.json"),
        }
    }
}
impl TrayIcon for LinuxTrayIcon {
    fn set_state(&mut self, state: HudState) {
        self.state = state;
        let (g, c, tip) = match state {
            HudState::Hidden | HudState::Done => ("●", "idle", "Screwtape: Idle"),
            HudState::Listening => ("◉", "listening", "Screwtape: Listening"),
            HudState::Transcribing => ("◎", "transcribing", "Screwtape: Transcribing"),
        };
        write_atomic_text(
            &self.status_path,
            &format!("{{\"text\":\"{g}\",\"class\":\"{c}\",\"tooltip\":\"{tip}\"}}\n"),
        );
    }
    fn set_visible(&mut self, visible: bool) {
        if visible {
            self.set_state(self.state);
        } else {
            let _ = fs::remove_file(&self.status_path);
        }
    }
    fn poll_action(&mut self) -> Option<TrayAction> {
        None
    }
}
impl Drop for LinuxTrayIcon {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.status_path);
    }
}
