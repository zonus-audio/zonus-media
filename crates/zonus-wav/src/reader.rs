//! Reading through `Read + Seek`: the header alone, block reads, whole files.

use crate::header::{self, WavInfo};
use crate::{WavError, sample};
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

/// A whole file, planar: `channels[c][frame]`.
#[derive(Debug, Clone, PartialEq)]
pub struct WavFile {
    pub info: WavInfo,
    pub channels: Vec<Vec<f32>>,
}

/// The header of the file at `path`, without its samples: what media identity and probing need.
pub fn read_info(path: impl AsRef<Path>) -> Result<WavInfo, WavError> {
    let mut f = BufReader::new(File::open(path)?);
    header::parse(&mut f)
}

/// The whole file at `path`.
pub fn read_file(path: impl AsRef<Path>) -> Result<WavFile, WavError> {
    let mut reader = WavReader::open(path)?;
    let frames = usize::try_from(reader.info.frames)
        .map_err(|_| WavError::InvalidArgument("file too long to hold in memory"))?;
    let mut channels = vec![vec![0.0f32; frames]; reader.info.spec.channels as usize];
    let mut dest: Vec<&mut [f32]> = channels.iter_mut().map(Vec::as_mut_slice).collect();
    reader.read_planar(0, &mut dest)?;
    Ok(WavFile {
        info: reader.info,
        channels,
    })
}

/// Clear `dest` and return the length every channel shares, or refuse a ragged block.
pub(crate) fn prepare(dest: &mut [&mut [f32]]) -> Result<usize, WavError> {
    let n = dest.first().map_or(0, |d| d.len());
    if dest.iter().any(|d| d.len() != n) {
        return Err(WavError::InvalidArgument(
            "destination channels of different lengths",
        ));
    }
    for d in dest.iter_mut() {
        d.fill(0.0);
    }
    Ok(n)
}

/// The frames `[start, start + n)` that hold samples, as `(first, count)`, given how many frames
/// are actually there.
pub(crate) fn overlap(start: u64, n: usize, present: u64) -> Option<(u64, usize)> {
    if start >= present || n == 0 {
        return None;
    }
    Some((start, (present - start).min(n as u64) as usize))
}

/// Block reads from a seekable input. Not for the audio thread (it reads the disk); see
/// [`MappedWav`](crate::MappedWav) for that.
pub struct WavReader<R> {
    inner: R,
    info: WavInfo,
    /// Frames physically in the input, which a file cut short has fewer of than its header says.
    present: u64,
    buf: Vec<u8>,
}

impl WavReader<BufReader<File>> {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, WavError> {
        WavReader::new(BufReader::new(File::open(path)?))
    }
}

impl<R: Read + Seek> WavReader<R> {
    pub fn new(mut inner: R) -> Result<Self, WavError> {
        let info = header::parse(&mut inner)?;
        let len = inner.seek(SeekFrom::End(0))?;
        let bytes = info.data_len.min(len.saturating_sub(info.data_offset));
        let present = bytes / info.spec.bytes_per_frame() as u64;
        Ok(WavReader {
            inner,
            info,
            present,
            buf: Vec::new(),
        })
    }

    pub fn info(&self) -> &WavInfo {
        &self.info
    }

    /// Read the frames from `start` into `dest`, one slice per channel, all the same length.
    ///
    /// Frames past the end are silence, a destination channel the file does not have
    /// is cleared, and a file channel with no destination is skipped.
    pub fn read_planar(&mut self, start: u64, dest: &mut [&mut [f32]]) -> Result<(), WavError> {
        let n = prepare(dest)?;
        let Some((first, count)) = overlap(start, n, self.present.min(self.info.frames)) else {
            return Ok(());
        };
        let spec = self.info.spec;
        let bpf = spec.bytes_per_frame();
        self.inner
            .seek(SeekFrom::Start(self.info.data_offset + first * bpf as u64))?;
        const BLOCK: usize = 1 << 16;
        let mut done = 0;
        while done < count {
            let frames = (count - done).min(BLOCK);
            self.buf.resize(frames * bpf, 0);
            self.inner.read_exact(&mut self.buf)?;
            sample::decode(
                spec.format,
                spec.channels as usize,
                &self.buf,
                frames,
                dest,
                done,
            );
            done += frames;
        }
        Ok(())
    }
}
