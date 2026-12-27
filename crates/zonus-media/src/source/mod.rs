//! The immutable audio a clip renders from: in RAM, or streamed from a file.

mod read_ahead;
mod stream;
mod windows;

pub use read_ahead::ReadAhead;
pub(crate) use stream::rates_have_common_grid;
pub use stream::{StreamAudioSource, StreamOpenError};

use std::path::Path;
use std::sync::Arc;

/// The audio a clip renders from.
///
/// **The interface is small because that is all the render path uses.** A clip reads sample by
/// sample (or block by block) rather than taking a pointer, so a source never has to hand out
/// contiguous memory -- which is exactly what a streamed one cannot do.
///
/// **`sample` and `read` are called from the AUDIO THREAD** and must never block, allocate or
/// fail. A streamed source answers from its read-ahead windows and returns 0 for anything not yet
/// in them; what that sounds like is a decision, documented where it is made.
///
/// `ram` is the escape hatch for the places that genuinely need a contiguous buffer -- saving a
/// WAV, offline analysis, the real-time stretch. It is `None` for a stream, and every caller has
/// to say what it does then rather than assuming there is one.
///
/// Positions are `i64` so a caller may ask before the start: everything outside `0..len` is
/// silence.
pub trait AudioSource: Send + Sync {
    fn channels(&self) -> usize;

    /// Length in frames.
    fn len(&self) -> usize;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Audio thread. Out of range -- or not yet streamed in -- is silence, never a wait.
    fn sample(&self, channel: usize, index: i64) -> f32;

    /// Audio thread: frames from `start` into `dest` (one slice per channel, all the same
    /// length), with the same promise as `sample`. Channels the source does not have are cleared.
    fn read(&self, start: i64, dest: &mut [&mut [f32]]) {
        for (c, out) in dest.iter_mut().enumerate() {
            for (i, o) in out.iter_mut().enumerate() {
                *o = self.sample(c, start + i as i64);
            }
        }
    }

    /// Offline: the largest absolute sample of `channel` in `start .. start + n`, the range cut to
    /// the source. May read from disk and may be slow.
    fn magnitude(&self, channel: usize, start: i64, n: usize) -> f32;

    /// Offline: frames from `start` into `dest`. **May block and may read from disk**; never from
    /// the audio thread.
    ///
    /// This is how anything that walks the whole source has to read it. `sample` answers only from
    /// what is resident, which for a stream is the handful of windows around the play position --
    /// so a linear scan through it gets silence for everything else AND drags the read-ahead away
    /// from the playhead on every miss. An offline stretch render did exactly that in C++: 4% of
    /// the audio came out, and the clips that were playing dropped out while it ran.
    ///
    /// The default walks `sample`, which is right for anything already in memory.
    fn read_offline(&self, start: i64, dest: &mut [&mut [f32]]) {
        self.read(start, dest);
    }

    /// The contiguous buffer, planar, or `None` when this is a stream.
    fn ram(&self) -> Option<&[Vec<f32>]> {
        None
    }

    /// The file this audio lives in, when it lives in one. A source with no `ram` has nothing a
    /// caller can write, so the only way to save it is to keep or copy the file it is reading.
    fn file(&self) -> Option<&Path> {
        None
    }
}

/// What a clip holds: shared, immutable, and either kind.
pub type AudioSourcePtr = Arc<dyn AudioSource>;

/// Audio held whole in memory: what a recording, a render and a stretch produce.
pub struct RamAudioSource {
    channels: Vec<Vec<f32>>,
    len: usize,
}

impl RamAudioSource {
    /// Planar audio, one `Vec` per channel. Channels shorter than the longest read as silence past
    /// their end.
    pub fn new(channels: Vec<Vec<f32>>) -> Self {
        let len = channels.iter().map(Vec::len).max().unwrap_or(0);
        RamAudioSource { channels, len }
    }
}

/// Wrap a buffer as a source: the one place a RAM source is made, so the day a recording or a
/// render wants to become something else, there is one call site to change.
pub fn make_ram_source(channels: Vec<Vec<f32>>) -> AudioSourcePtr {
    Arc::new(RamAudioSource::new(channels))
}

/// The part of `start .. start + n` inside `0 .. len`, as (first index, offset into the request,
/// count).
pub(crate) fn clip_range(start: i64, n: usize, len: usize) -> Option<(usize, usize, usize)> {
    let end = start.saturating_add(n as i64).min(len as i64);
    let first = start.max(0);
    (first < end).then(|| {
        (
            first as usize,
            (first - start) as usize,
            (end - first) as usize,
        )
    })
}

impl AudioSource for RamAudioSource {
    fn channels(&self) -> usize {
        self.channels.len()
    }

    fn len(&self) -> usize {
        self.len
    }

    fn sample(&self, channel: usize, index: i64) -> f32 {
        // Bounds-checked here rather than by every caller: a streamed source has to check anyway,
        // so the two behave the same at the edges instead of one of them crashing.
        if index < 0 {
            return 0.0;
        }
        self.channels
            .get(channel)
            .and_then(|c| c.get(index as usize))
            .copied()
            .unwrap_or(0.0)
    }

    fn read(&self, start: i64, dest: &mut [&mut [f32]]) {
        for (c, out) in dest.iter_mut().enumerate() {
            out.fill(0.0);
            let Some(src) = self.channels.get(c) else {
                continue;
            };
            if let Some((first, at, n)) = clip_range(start, out.len(), src.len()) {
                out[at..at + n].copy_from_slice(&src[first..first + n]);
            }
        }
    }

    fn magnitude(&self, channel: usize, start: i64, n: usize) -> f32 {
        let Some(src) = self.channels.get(channel) else {
            return 0.0;
        };
        if n == 0 || src.is_empty() {
            return 0.0;
        }
        // As C++: the start is pulled into the buffer, then the count cut to what is left.
        let from = start.clamp(0, src.len() as i64 - 1) as usize;
        let to = (from + n).min(src.len());
        src[from..to].iter().fold(0.0f32, |m, &v| m.max(v.abs()))
    }

    fn ram(&self) -> Option<&[Vec<f32>]> {
        Some(&self.channels)
    }
}
