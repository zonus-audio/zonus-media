//! Summaries of a source for drawing: min/max peaks, band levels, spectrograms, the merged picture
//! of a folder, the trail of a take being recorded, and the reads behind a zoomed-in waveform.

mod bands;
mod detail;
mod folder;
pub mod grid;
mod record;
mod spectrogram;
mod waveform;

pub use bands::{BandPeaks, NUM_BANDS};
pub use detail::{WaveDetailRead, WaveGeometry};
pub use folder::{FolderClip, FolderPeaks};
pub use grid::BUCKET_SAMPLES;
pub use record::RecordPeaks;
pub use spectrogram::{FFT_SIZE, HOP, NUM_BINS, SpectrogramPeaks};
pub use waveform::WaveformPeaks;

use crate::source::AudioSource;
use std::path::Path;

/// Frames read at a time when summarising: a few hundred kB, never the file.
const CHUNK: usize = 1 << 16;

/// Summarise the file at `path` for drawing WITHOUT holding it: read it in chunks, fold each into
/// the peaks, throw the audio away. The one way to get a waveform for audio that is streamed -- a
/// streamed source cannot be scanned, since scanning it yields the silence of unfilled windows.
/// `on_progress` gets 0..1. `None` if the file cannot be read.
pub fn build_peaks_for_file(
    path: &Path,
    on_progress: &mut dyn FnMut(f64),
) -> Option<WaveformPeaks> {
    let mut peaks = WaveformPeaks::default();
    match zonus_wav::WavReader::open(path) {
        Ok(mut reader) => {
            let info = reader.info().clone();
            let (channels, len) = (info.spec.channels as usize, info.frames);
            if channels == 0 || len == 0 {
                return None;
            }
            peaks.begin_build(channels, len);
            let mut block = vec![vec![0.0f32; CHUNK]; channels];
            let mut pos = 0u64;
            while pos < len {
                let n = (CHUNK as u64).min(len - pos) as usize;
                let mut dest: Vec<&mut [f32]> = block.iter_mut().map(|c| &mut c[..n]).collect();
                reader.read_planar(pos, &mut dest).ok()?;
                let parts: Vec<&[f32]> = block.iter().map(|c| &c[..n]).collect();
                peaks.push_block(&parts);
                pos += n as u64;
                on_progress(pos as f64 / len as f64);
            }
            peaks.end_build();
        }
        Err(_) => {
            // Not a WAV: decoded whole, which is what reading a compressed file costs anyway.
            let decoded = crate::import::decode_file(path).ok()?;
            if decoded.channels.first().is_none_or(Vec::is_empty) {
                return None;
            }
            peaks.build(&decoded.channels);
            on_progress(1.0);
        }
    }
    peaks.is_built().then_some(peaks)
}

/// Summarise a SOURCE, in the source's own domain.
///
/// The file-based version above summarises what is on disk, which is only the same thing while the
/// source presents the file's rate. A streamed source may present the engine's rate instead,
/// converting each window as it fills it -- and then the file has 13 511 138 samples where the
/// source has 14 706 001, the sidecar's shape does not match, and every clip draws blank. All 23
/// clips of a real project did exactly that in C++.
///
/// So this reads through `read_offline`, the source's own offline path, in chunks, so a streamed
/// source is never held whole. Never from the audio thread: `read_offline` blocks.
pub fn build_peaks_for_source(
    src: &dyn AudioSource,
    on_progress: &mut dyn FnMut(f64),
) -> Option<WaveformPeaks> {
    let (channels, len) = (src.channels(), src.len());
    if channels == 0 || len == 0 {
        return None;
    }
    let mut peaks = WaveformPeaks::default();
    peaks.begin_build(channels, len as u64);
    let mut block = vec![vec![0.0f32; CHUNK]; channels];
    let mut pos = 0;
    while pos < len {
        let n = CHUNK.min(len - pos);
        let mut dest: Vec<&mut [f32]> = block.iter_mut().map(|c| &mut c[..n]).collect();
        src.read_offline(pos as i64, &mut dest);
        let parts: Vec<&[f32]> = block.iter().map(|c| &c[..n]).collect();
        peaks.push_block(&parts);
        pos += n;
        on_progress(pos as f64 / len as f64);
    }
    peaks.end_build();
    peaks.is_built().then_some(peaks)
}

/// Little-endian fields off the front of a file's bytes; `None` once they run out.
pub(crate) struct Reader<'a>(pub(crate) &'a [u8]);

impl<'a> Reader<'a> {
    pub(crate) fn bytes(&mut self, n: usize) -> Option<&'a [u8]> {
        let (head, rest) = (self.0.get(..n)?, self.0.get(n..)?);
        self.0 = rest;
        Some(head)
    }

    pub(crate) fn i32(&mut self) -> Option<i32> {
        Some(i32::from_le_bytes(self.bytes(4)?.try_into().ok()?))
    }

    pub(crate) fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.bytes(8)?.try_into().ok()?))
    }

    pub(crate) fn f64(&mut self) -> Option<f64> {
        Some(f64::from_le_bytes(self.bytes(8)?.try_into().ok()?))
    }
}
