//! Reads from a memory-mapped file: what a streamed clip plays from.

use crate::header::{self, WavInfo};
use crate::platform::Mapping;
use crate::reader::{overlap, prepare};
use crate::{WavError, sample};
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

/// A WAV file mapped into memory.
///
/// Reads take `&self`, lock nothing and allocate nothing, so any number of clips over one file can
/// read from any thread. What a read can still do is fault a page in from the disk: the mapping
/// moves the waiting from a read call into the page cache, it does not remove it. The streaming
/// source above this decides what the audio thread touches.
///
/// The file must not be truncated while it is mapped (reading a page that is gone is a bus error).
/// Project media never is: it is written once, under a fresh name, and only ever deleted whole.
pub struct MappedWav {
    map: Option<Mapping>,
    info: WavInfo,
    /// Frames physically in the file (a file cut short has fewer than its header declares).
    present: u64,
}

impl MappedWav {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, WavError> {
        let file = File::open(path)?;
        let info = header::parse(&mut BufReader::new(&file))?;
        let len = file.metadata()?.len();
        let bytes = info.data_len.min(len.saturating_sub(info.data_offset));
        let present = (bytes / info.spec.bytes_per_frame() as u64).min(info.frames);
        let map = if present > 0 {
            Some(Mapping::new(&file, len)?)
        } else {
            None
        };
        Ok(MappedWav { map, info, present })
    }

    pub fn info(&self) -> &WavInfo {
        &self.info
    }

    pub fn frames(&self) -> u64 {
        self.info.frames
    }

    /// The samples from frame `start` to the end of the data that is there.
    fn data(&self, start: u64, frames: usize) -> &[u8] {
        let bpf = self.info.spec.bytes_per_frame();
        let at = (self.info.data_offset + start * bpf as u64) as usize;
        let map = self.map.as_ref().map_or(&[][..], Mapping::bytes);
        &map[at..at + frames * bpf]
    }

    /// Read the frames from `start` into `dest`, one slice per channel, all the same length.
    /// Frames past the end are silence and channels the file does not have are cleared, as in
    /// [`WavReader::read_planar`](crate::WavReader::read_planar). Destination slices of different
    /// lengths are a caller bug: they are cleared and nothing is read.
    pub fn read_planar(&self, start: u64, dest: &mut [&mut [f32]]) {
        let Ok(n) = prepare(dest) else {
            debug_assert!(false, "destination channels of different lengths");
            return;
        };
        if let Some((first, count)) = overlap(start, n, self.present) {
            let spec = self.info.spec;
            sample::decode(
                spec.format,
                spec.channels as usize,
                self.data(first, count),
                count,
                dest,
                0,
            );
        }
    }

    /// One sample; 0 outside the file.
    pub fn sample(&self, channel: usize, frame: u64) -> f32 {
        let spec = self.info.spec;
        if channel >= spec.channels as usize || frame >= self.present {
            return 0.0;
        }
        let mut out = [0.0f32];
        let frame_bytes = self.data(frame, 1);
        let size = spec.format.bytes();
        let one = &frame_bytes[channel * size..(channel + 1) * size];
        sample::decode(spec.format, 1, one, 1, &mut [&mut out], 0);
        out[0]
    }
}
