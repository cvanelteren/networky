use std::fmt;

use networky::NetworkError;

/// Errors returned while reading, writing, or converting graph files.
#[derive(Debug)]
pub enum IoError {
    /// Underlying I/O error from a reader, writer, or filesystem operation.
    Io(std::io::Error),
    /// Syntactic or semantic error while parsing a graph format.
    Parse {
        /// Canonical short name of the format being parsed (e.g. `"graphml"`, `"json"`).
        format: &'static str,
        /// 1-based line number where the error occurred (0 if unknown).
        line: usize,
        /// Human-readable description of the parse failure.
        message: String,
    },
    /// Unknown or unsupported file format / extension.
    UnsupportedFormat(String),
    /// Error returned by [`networky::Network`] construction.
    Network(NetworkError),
}

impl IoError {
    /// Construct a [`IoError::Parse`] error.
    #[inline]
    pub fn parse(format: &'static str, line: usize, message: impl Into<String>) -> Self {
        Self::Parse {
            format,
            line,
            message: message.into(),
        }
    }
}

impl fmt::Display for IoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "I/O error: {err}"),
            Self::Parse {
                format,
                line,
                message,
            } => {
                if *line > 0 {
                    write!(f, "{format} parse error at line {line}: {message}")
                } else {
                    write!(f, "{format} parse error: {message}")
                }
            }
            Self::UnsupportedFormat(ext) => write!(f, "unsupported graph format: {ext}"),
            Self::Network(err) => write!(f, "network error: {err}"),
        }
    }
}

impl std::error::Error for IoError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::Network(err) => Some(err),
            Self::Parse { .. } | Self::UnsupportedFormat(_) => None,
        }
    }
}

impl From<std::io::Error> for IoError {
    #[inline]
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<NetworkError> for IoError {
    #[inline]
    fn from(err: NetworkError) -> Self {
        Self::Network(err)
    }
}
