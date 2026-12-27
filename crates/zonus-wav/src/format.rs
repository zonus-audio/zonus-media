/// How one sample is stored in the data chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SampleFormat {
    /// 8-bit unsigned, offset by 128. Read for the files that still exist; nothing should write it.
    Uint8,
    Int16,
    /// What a project keeps its media in (`writeMediaWav`): the format audio is almost certainly
    /// recorded in, at three quarters of what float costs on disk.
    Int24,
    Int32,
    /// What freezes and render caches use: they are played and exported as they stand, and may sit
    /// above 0 dBFS, so quantising them would change a bounce.
    Float32,
}

impl SampleFormat {
    pub fn bits(self) -> u16 {
        match self {
            SampleFormat::Uint8 => 8,
            SampleFormat::Int16 => 16,
            SampleFormat::Int24 => 24,
            SampleFormat::Int32 | SampleFormat::Float32 => 32,
        }
    }

    pub fn bytes(self) -> usize {
        self.bits() as usize / 8
    }

    pub fn is_float(self) -> bool {
        self == SampleFormat::Float32
    }

    /// The format for a `fmt ` chunk's bit depth and float flag, if this crate decodes it.
    pub(crate) fn from_bits(bits: u16, float: bool) -> Option<Self> {
        match (bits, float) {
            (8, false) => Some(SampleFormat::Uint8),
            (16, false) => Some(SampleFormat::Int16),
            (24, false) => Some(SampleFormat::Int24),
            (32, false) => Some(SampleFormat::Int32),
            (32, true) => Some(SampleFormat::Float32),
            _ => None,
        }
    }
}

/// What a WAV file holds: channels, rate, sample format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WavSpec {
    pub channels: u16,
    /// Whole hertz, as the format chunk stores it. A fractional engine rate is truncated by the
    /// caller.
    pub sample_rate: u32,
    pub format: SampleFormat,
}

impl WavSpec {
    pub fn bytes_per_frame(&self) -> usize {
        self.channels as usize * self.format.bytes()
    }
}
