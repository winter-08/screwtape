//! Minimal Unix domain socket IPC for daemon control (`toggle`, `start`, `stop`, `cancel`,
//! `paste-last`, `status`, `ping`, `quit`), POSIX `SIGINT`/`SIGTERM` shutdown handling,
//! and `poll(2)`-based timed accept on a non-blocking `0600` socket.

use crate::error::{Error, Result};
use std::ffi::{c_int, c_short};
use std::fs;
use std::io::{self, BufRead, BufReader, ErrorKind, Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

const SIGINT: c_int = 2;
const SIGTERM: c_int = 15;
const POLLIN: c_short = 0x0001;
const MAX_IPC_LINE_BYTES: u64 = 1024;

#[cfg(target_os = "macos")]
type NfdsT = u32;
#[cfg(not(target_os = "macos"))]
type NfdsT = std::ffi::c_ulong;

#[repr(C)]
struct PollFd {
    fd: c_int,
    events: c_short,
    revents: c_short,
}

#[cfg(target_os = "macos")]
#[repr(C)]
struct SigAction {
    sa_handler: usize,
    sa_mask: u32,
    sa_flags: c_int,
}

#[cfg(all(target_os = "linux", target_env = "musl"))]
#[repr(C)]
struct SigAction {
    sa_handler: usize,
    sa_flags: usize,
    sa_restorer: usize,
    sa_mask: [u64; 16],
}

#[cfg(all(target_os = "linux", not(target_env = "musl")))]
#[repr(C)]
struct SigAction {
    sa_handler: usize,
    sa_mask: [u64; 16],
    sa_flags: c_int,
    sa_restorer: usize,
}

unsafe extern "C" {
    fn poll(fds: *mut PollFd, nfds: NfdsT, timeout: c_int) -> c_int;
    fn sigaction(signum: c_int, act: *const SigAction, oldact: *mut SigAction) -> c_int;
}

static SHUTDOWN_REQUESTED: AtomicBool = AtomicBool::new(false);

extern "C" fn handle_shutdown_signal(_sig: c_int) {
    SHUTDOWN_REQUESTED.store(true, Ordering::SeqCst);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IpcCommand {
    Toggle,
    Start,
    Stop,
    Cancel,
    PasteLast,
    Status,
    Ping,
    Quit,
}

impl IpcCommand {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Toggle => "toggle",
            Self::Start => "start",
            Self::Stop => "stop",
            Self::Cancel => "cancel",
            Self::PasteLast => "paste-last",
            Self::Status => "status",
            Self::Ping => "ping",
            Self::Quit => "quit",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim() {
            "toggle" => Some(Self::Toggle),
            "start" => Some(Self::Start),
            "stop" => Some(Self::Stop),
            "cancel" => Some(Self::Cancel),
            "paste-last" => Some(Self::PasteLast),
            "status" => Some(Self::Status),
            "ping" => Some(Self::Ping),
            "quit" => Some(Self::Quit),
            _ => None,
        }
    }

    fn client_read_timeout(self) -> Duration {
        match self {
            Self::Stop | Self::Toggle => Duration::from_secs(60),
            _ => Duration::from_secs(5),
        }
    }
}

/// Install POSIX `sigaction` handlers for `SIGINT` and `SIGTERM` without `SA_RESTART`,
/// so blocking syscalls (`poll`/`accept`) wake immediately with `EINTR`.
pub fn install_signal_handlers() -> Result<()> {
    SHUTDOWN_REQUESTED.store(false, Ordering::SeqCst);

    #[cfg(target_os = "macos")]
    let act = SigAction {
        sa_handler: handle_shutdown_signal as *const () as usize,
        sa_mask: 0,
        sa_flags: 0,
    };

    #[cfg(all(target_os = "linux", target_env = "musl"))]
    let act = SigAction {
        sa_handler: handle_shutdown_signal as *const () as usize,
        sa_flags: 0,
        sa_restorer: 0,
        sa_mask: [0u64; 16],
    };

    #[cfg(all(target_os = "linux", not(target_env = "musl")))]
    let act = SigAction {
        sa_handler: handle_shutdown_signal as *const () as usize,
        sa_mask: [0u64; 16],
        sa_flags: 0,
        sa_restorer: 0,
    };

    for (sig, name) in [(SIGINT, "SIGINT"), (SIGTERM, "SIGTERM")] {
        if unsafe { sigaction(sig, &act, ptr::null_mut()) } != 0 {
            return Err(Error::io(
                format!("sigaction({name}) failed"),
                io::Error::last_os_error(),
            ));
        }
    }
    Ok(())
}

pub fn shutdown_requested() -> bool {
    SHUTDOWN_REQUESTED.load(Ordering::SeqCst)
}

pub fn request_shutdown() {
    SHUTDOWN_REQUESTED.store(true, Ordering::SeqCst);
}

#[cfg(test)]
pub fn reset_shutdown_flag() {
    SHUTDOWN_REQUESTED.store(false, Ordering::SeqCst);
}

pub struct IpcServer {
    path: PathBuf,
    listener: UnixListener,
}

impl IpcServer {
    pub fn bind(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        if path.exists() {
            if UnixStream::connect(path).is_ok() {
                return Err(Error::Ipc(format!(
                    "screwtape daemon already listening on {}",
                    path.display()
                )));
            }
            let _ = fs::remove_file(path);
        }
        let listener = UnixListener::bind(path)
            .map_err(|e| Error::io(format!("failed to bind IPC socket {}", path.display()), e))?;
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
        listener
            .set_nonblocking(true)
            .map_err(|e| Error::io("failed to set IPC socket nonblocking", e))?;
        Ok(Self {
            path: path.to_path_buf(),
            listener,
        })
    }

    /// Wait up to `timeout` using POSIX `poll(2)` for an incoming client connection.
    pub fn accept_and_handle_timeout<F>(&self, timeout: Duration, handler: F) -> Result<bool>
    where
        F: FnMut(&str) -> String,
    {
        let timeout_ms = timeout.as_millis().min(c_int::MAX as u128) as c_int;
        let mut pfd = PollFd {
            fd: self.listener.as_raw_fd(),
            events: POLLIN,
            revents: 0,
        };
        let rc = unsafe { poll(&mut pfd, 1, timeout_ms) };
        if rc == 0 {
            return Ok(false);
        }
        if rc < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == ErrorKind::Interrupted {
                return Ok(false);
            }
            return Err(Error::io("IPC poll failed", err));
        }
        if (pfd.revents & POLLIN) != 0 {
            return self.accept_and_handle(handler);
        }
        Ok(false)
    }

    pub fn accept_and_handle<F>(&self, mut handler: F) -> Result<bool>
    where
        F: FnMut(&str) -> String,
    {
        match self.listener.accept() {
            Ok((mut stream, _)) => {
                let _ = stream.set_nonblocking(false);
                let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
                let mut line = String::new();
                let ok = {
                    let mut reader = BufReader::new(&stream).take(MAX_IPC_LINE_BYTES);
                    reader.read_line(&mut line).is_ok()
                };
                if ok {
                    let resp = handler(line.trim());
                    let _ = writeln!(stream, "{resp}");
                }
                Ok(true)
            }
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted) => Ok(false),
            Err(e) => Err(Error::io("IPC accept failed", e)),
        }
    }
}

impl Drop for IpcServer {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

pub fn send_command(socket_path: &Path, command: IpcCommand) -> Result<String> {
    let mut stream = UnixStream::connect(socket_path).map_err(|e| {
        Error::io(
            format!("cannot connect to screwtape daemon at {}", socket_path.display()),
            e,
        )
    })?;
    let _ = stream.set_read_timeout(Some(command.client_read_timeout()));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
    writeln!(stream, "{}", command.as_str()).map_err(|e| Error::io("IPC write failed", e))?;
    let mut reader = BufReader::new(stream).take(64 * 1024);
    let mut resp = String::new();
    reader
        .read_line(&mut resp)
        .map_err(|e| Error::io("IPC read failed", e))?;
    Ok(resp.trim().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    #[test]
    fn poll_timeout_returns_false_and_drop_removes_socket() {
        let sock = std::env::temp_dir().join(format!("screwtape-ipc-poll-{}.sock", std::process::id()));
        let _ = fs::remove_file(&sock);

        {
            let server = IpcServer::bind(&sock).unwrap();
            assert!(sock.exists());
            let handled = server
                .accept_and_handle_timeout(Duration::from_millis(30), |_| "ok".into())
                .unwrap();
            assert!(!handled);

            let sock_c = sock.clone();
            let t = thread::spawn(move || send_command(&sock_c, IpcCommand::Ping).unwrap());
            let handled2 = server
                .accept_and_handle_timeout(Duration::from_millis(500), |c| {
                    if IpcCommand::parse(c) == Some(IpcCommand::Ping) {
                        "pong".into()
                    } else {
                        "err".into()
                    }
                })
                .unwrap();
            assert!(handled2);
            assert_eq!(t.join().unwrap(), "pong");
        }
        assert!(!sock.exists(), "socket file should be removed on Drop");
    }

    #[test]
    fn shutdown_flag_and_sigaction_roundtrip() {
        unsafe extern "C" {
            fn raise(sig: c_int) -> c_int;
        }
        install_signal_handlers().unwrap();
        assert!(!shutdown_requested());
        assert_eq!(unsafe { raise(SIGTERM) }, 0);
        assert!(shutdown_requested());
        reset_shutdown_flag();
        assert!(!shutdown_requested());
        request_shutdown();
        assert!(shutdown_requested());
        reset_shutdown_flag();
    }
}
