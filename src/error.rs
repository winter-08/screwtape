//! Lightweight zero-dependency structured error type for `screwtape`.

use std::ffi::c_int;
use std::fmt;
use std::io;

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug)]
pub enum Error {
    Io { context: String, source: io::Error },
    Sqlite { code: c_int, message: String },
    Cli(String),
    Wav(String),
    Ipc(String),
    Model(String),
    Platform(String),
    Other(String),
}

impl Error {
    pub fn io(context: impl Into<String>, source: io::Error) -> Self {
        Self::Io {
            context: context.into(),
            source,
        }
    }

    pub fn sqlite(code: c_int, message: impl Into<String>) -> Self {
        Self::Sqlite {
            code,
            message: message.into(),
        }
    }

    pub fn is_sqlite_missing_table(&self) -> bool {
        matches!(self, Self::Sqlite { code, message } if *code == 1 && message.contains("no such table"))
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { context, source } => write!(f, "{context}: {source}"),
            Self::Sqlite { message, .. } => f.write_str(message),
            Self::Cli(m) | Self::Wav(m) | Self::Ipc(m) | Self::Model(m) | Self::Platform(m) | Self::Other(m) => {
                f.write_str(m)
            }
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            _ => None,
        }
    }
}

impl From<io::Error> for Error {
    fn from(source: io::Error) -> Self {
        Self::Io {
            context: "I/O error".into(),
            source,
        }
    }
}

impl From<String> for Error {
    fn from(msg: String) -> Self {
        Self::Other(msg)
    }
}

impl From<&str> for Error {
    fn from(msg: &str) -> Self {
        Self::Other(msg.to_string())
    }
}
