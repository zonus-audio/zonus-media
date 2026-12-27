//! Writing, streamed or in one go.

use crate::encode::encode;
use crate::header::{self, HEADER_LEN};
use crate::{Bext, WavError, WavSpec};
use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::Path;

/// Write `channels` (planar, one slice per channel) to a new file at `path`, replacing any file
/// there. `bext` is written unless it is empty (see [`Bext::is_empty`]).
pub fn write_file(
    path: impl AsRef<Path>,
    spec: WavSpec,
    bext: Option<&Bext>,
    channels: &[&[f32]],
) -> Result<(), WavError> {
    let mut writer = WavWriter::create(path, spec, bext)?;
    writer.write_planar(channels)?;
    writer.finalize()?;
    Ok(())
}

/// A WAV being written.
///
/// The header is written first and again whenever [`flush`](Self::flush) or
/// [`finalize`](Self::finalize) is called, always 104 bytes plus the `bext` chunk, so the audio
/// never moves: a recording that ends up past 4 GiB is finished as RF64 in place, by rewriting the
/// header. Dropping a writer without finalizing it finishes the file as well as it can.
pub struct WavWriter<W: Write + Seek> {
    inner: Option<W>,
    spec: WavSpec,
    bext: Option<Vec<u8>>,
    /// Where the header starts in `inner`.
    start: u64,
    data_len: u64,
    buf: Vec<u8>,
}

impl WavWriter<BufWriter<File>> {
    /// A writer for a new file at `path`, replacing any file there.
    pub fn create(
        path: impl AsRef<Path>,
        spec: WavSpec,
        bext: Option<&Bext>,
    ) -> Result<Self, WavError> {
        WavWriter::new(
            BufWriter::with_capacity(1 << 18, File::create(path)?),
            spec,
            bext,
        )
    }
}

/// Frames encoded per write: bounds the scratch buffer.
const BLOCK: usize = 1 << 14;

impl<W: Write + Seek> WavWriter<W> {
    /// Start a WAV at `inner`'s current position.
    pub fn new(mut inner: W, spec: WavSpec, bext: Option<&Bext>) -> Result<Self, WavError> {
        if spec.channels == 0 {
            return Err(WavError::InvalidArgument(
                "a WAV needs at least one channel",
            ));
        }
        if spec.sample_rate == 0 {
            return Err(WavError::InvalidArgument("a WAV needs a sample rate"));
        }
        let start = inner.stream_position()?;
        let bext = bext.filter(|b| !b.is_empty()).map(Bext::to_bytes);
        inner.write_all(&header::build(&spec, 0, bext.as_deref()))?;
        Ok(WavWriter {
            inner: Some(inner),
            spec,
            bext,
            start,
            data_len: 0,
            buf: Vec::new(),
        })
    }

    pub fn spec(&self) -> WavSpec {
        self.spec
    }

    pub fn frames_written(&self) -> u64 {
        self.data_len / self.spec.bytes_per_frame() as u64
    }

    fn inner(&mut self) -> &mut W {
        self.inner.as_mut().expect("used after finalize")
    }

    fn data_end(&self) -> u64 {
        let bext = self.bext.as_ref().map_or(0, |b| 8 + b.len() as u64);
        self.start + HEADER_LEN + bext + self.data_len
    }

    fn put(&mut self, frames: usize) -> Result<(), WavError> {
        let buf = std::mem::take(&mut self.buf);
        let result = self.inner().write_all(&buf);
        self.buf = buf;
        result?;
        self.data_len += (frames * self.spec.bytes_per_frame()) as u64;
        Ok(())
    }

    /// Append frames given planar: one slice per channel, all the same length.
    pub fn write_planar(&mut self, channels: &[&[f32]]) -> Result<(), WavError> {
        if channels.len() != self.spec.channels as usize {
            return Err(WavError::InvalidArgument(
                "a block must have one slice per channel",
            ));
        }
        let n = channels[0].len();
        if channels.iter().any(|c| c.len() != n) {
            return Err(WavError::InvalidArgument("channels of different lengths"));
        }
        let format = self.spec.format;
        for at in (0..n).step_by(BLOCK) {
            let frames = (n - at).min(BLOCK);
            self.buf.clear();
            for i in at..at + frames {
                for c in channels {
                    encode(format, c[i], &mut self.buf);
                }
            }
            self.put(frames)?;
        }
        Ok(())
    }

    /// Append interleaved frames.
    pub fn write_interleaved(&mut self, samples: &[f32]) -> Result<(), WavError> {
        let channels = self.spec.channels as usize;
        if !samples.len().is_multiple_of(channels) {
            return Err(WavError::InvalidArgument("not a whole number of frames"));
        }
        let format = self.spec.format;
        for block in samples.chunks(BLOCK * channels) {
            self.buf.clear();
            for &s in block {
                encode(format, s, &mut self.buf);
            }
            self.put(block.len() / channels)?;
        }
        Ok(())
    }

    /// Append `frames` frames of silence without writing them: the writer seeks past them, so on
    /// a file system with sparse files they take no space. All-zero bytes are silence in every
    /// format but 8-bit, where they are full negative scale: refused there.
    pub fn write_silence(&mut self, frames: u64) -> Result<(), WavError> {
        if frames == 0 {
            return Ok(());
        }
        if self.spec.format == crate::SampleFormat::Uint8 {
            return Err(WavError::InvalidArgument("8-bit silence is not zero bytes"));
        }
        let bytes = frames * self.spec.bytes_per_frame() as u64;
        let last = self.data_end() + bytes - 1;
        let inner = self.inner();
        inner.seek(SeekFrom::Start(last))?;
        inner.write_all(&[0])?; // the file reaches its new length even if nothing follows
        self.data_len += bytes;
        Ok(())
    }

    /// Write the header for what has been written so far, so the file is complete as it stands
    /// (what a recorder does now and then, so a crash loses only the tail), then carry on at the
    /// end. An odd data chunk gets its pad byte, which the next write overwrites.
    pub fn flush(&mut self) -> Result<(), WavError> {
        let end = self.data_end();
        self.write_header()?;
        let inner = self.inner();
        inner.seek(SeekFrom::Start(end))?;
        inner.flush()?;
        Ok(())
    }

    fn write_header(&mut self) -> Result<(), WavError> {
        let header = header::build(&self.spec, self.data_len, self.bext.as_deref());
        let odd = self.data_len & 1 == 1;
        let (start, end) = (self.start, self.data_end());
        let inner = self.inner();
        if odd {
            inner.seek(SeekFrom::Start(end))?;
            inner.write_all(&[0])?;
        }
        inner.seek(SeekFrom::Start(start))?;
        inner.write_all(&header)?;
        Ok(())
    }

    /// Finish the file and hand back the output, positioned at its end.
    pub fn finalize(mut self) -> Result<W, WavError> {
        self.finish()?;
        Ok(self.inner.take().expect("finalized once"))
    }

    fn finish(&mut self) -> Result<(), WavError> {
        let end = self.data_end() + (self.data_len & 1);
        self.write_header()?;
        let inner = self.inner();
        inner.seek(SeekFrom::Start(end))?;
        inner.flush()?;
        Ok(())
    }
}

impl<W: Write + Seek> Drop for WavWriter<W> {
    fn drop(&mut self) {
        if self.inner.is_some() {
            let _ = self.finish();
        }
    }
}
