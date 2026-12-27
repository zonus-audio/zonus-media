use std::fmt;

/// Why a WAV could not be read or written.
#[derive(Debug)]
pub enum WavError {
    /// The file system said no.
    Io(std::io::Error),
    /// Not a RIFF/RF64 WAVE file at all: some other format, which another decoder may read.
    NotWav,
    /// A WAVE file whose structure is broken: no format chunk, a format chunk too short to read.
    Malformed(&'static str),
    /// A well-formed WAVE file in an encoding this crate does not decode (ADPCM, 64-bit float, ...).
    Unsupported(String),
    /// The caller asked for something impossible: no channels, a block with the wrong channel count.
    InvalidArgument(&'static str),
}

impl fmt::Display for WavError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            WavError::Io(e) => write!(f, "{e}"),
            WavError::NotWav => f.write_str("not a WAV file"),
            WavError::Malformed(what) => write!(f, "malformed WAV file: {what}"),
            WavError::Unsupported(what) => write!(f, "unsupported WAV encoding: {what}"),
            WavError::InvalidArgument(what) => write!(f, "invalid argument: {what}"),
        }
    }
}

impl std::error::Error for WavError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            WavError::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for WavError {
    fn from(e: std::io::Error) -> Self {
        WavError::Io(e)
    }
}
