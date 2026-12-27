//! The read-ahead windows of a streamed source: written by one thread, read by the audio thread,
//! with no lock and no data race.

use std::sync::atomic::{AtomicI64, AtomicU32, AtomicU64, Ordering, fence};

/// How many windows a source keeps. Several, not one, because splitting or duplicating a clip
/// shares its source: two clips over one file read at two positions, and a single window would be
/// refilled by each in turn and never be ready for either. Four is enough for the overlaps that
/// occur in practice and small enough that a hundred streamed clips is still megabytes.
pub(crate) const NUM_WINDOWS: usize = 4;

/// One window: `len` frames of every channel from `start`.
///
/// A sequence lock guards it. The writer makes `seq` odd, writes, then makes it even again; a
/// reader takes `seq`, reads, and keeps what it read only if `seq` is still the same even number.
/// So a sample read while the window is being refilled is thrown away (and answered as a miss)
/// instead of being half of one window's audio and half of another's -- which in C++, before the
/// fill was locked, showed as a full-scale error a third of the way through a file.
pub(crate) struct Window {
    audio: Vec<AtomicU32>, // channel-major: channel * len + frame, f32 bits
    len: usize,
    start: AtomicI64, // first frame it holds; -1 = nothing
    seq: AtomicU64,
    pub(crate) last_used: AtomicI64,
}

impl Window {
    pub(crate) fn new(channels: usize, len: usize) -> Self {
        Window {
            audio: (0..channels * len).map(|_| AtomicU32::new(0)).collect(),
            len,
            start: AtomicI64::new(-1),
            seq: AtomicU64::new(0),
            last_used: AtomicI64::new(0),
        }
    }

    /// The window's start, if it holds frame `index` and is not being written.
    pub(crate) fn holds(&self, index: i64) -> Option<i64> {
        let seq = self.seq.load(Ordering::Acquire);
        let start = self.start.load(Ordering::Relaxed);
        fence(Ordering::Acquire);
        let ok = seq.is_multiple_of(2)
            && start >= 0
            && index >= start
            && index < start + self.len as i64
            && self.seq.load(Ordering::Relaxed) == seq;
        ok.then_some(start)
    }

    /// Frame `index` of `channel`, if this window holds it and was not rewritten meanwhile.
    pub(crate) fn read(&self, channel: usize, index: i64) -> Option<f32> {
        let seq = self.seq.load(Ordering::Acquire);
        if !seq.is_multiple_of(2) {
            return None;
        }
        let start = self.start.load(Ordering::Relaxed);
        if start < 0 || index < start || index >= start + self.len as i64 {
            return None;
        }
        let bits =
            self.audio[channel * self.len + (index - start) as usize].load(Ordering::Relaxed);
        fence(Ordering::Acquire);
        (self.seq.load(Ordering::Relaxed) == seq).then(|| f32::from_bits(bits))
    }

    /// Copy frames `index ..` of `channel` into `out`, as far as this window reaches; returns how
    /// many, or `None` if the window does not hold `index` or was rewritten meanwhile.
    pub(crate) fn read_run(&self, channel: usize, index: i64, out: &mut [f32]) -> Option<usize> {
        let seq = self.seq.load(Ordering::Acquire);
        if !seq.is_multiple_of(2) {
            return None;
        }
        let start = self.start.load(Ordering::Relaxed);
        if start < 0 || index < start || index >= start + self.len as i64 {
            return None;
        }
        let at = (index - start) as usize;
        let n = out.len().min(self.len - at);
        let src = &self.audio[channel * self.len + at..channel * self.len + at + n];
        for (o, s) in out[..n].iter_mut().zip(src) {
            *o = f32::from_bits(s.load(Ordering::Relaxed));
        }
        fence(Ordering::Acquire);
        (self.seq.load(Ordering::Relaxed) == seq).then_some(n)
    }

    /// Replace the window's contents with `frames` (planar, each at most `len` long; the rest of
    /// the window is cleared) starting at `start`. Only one writer at a time: the caller holds the
    /// source's fill lock.
    pub(crate) fn write(&self, start: i64, frames: &[Vec<f32>], used: i64) {
        let seq = self.seq.load(Ordering::Relaxed);
        self.seq.store(seq + 1, Ordering::Relaxed);
        fence(Ordering::Release);
        for (c, src) in frames.iter().enumerate() {
            let dst = &self.audio[c * self.len..(c + 1) * self.len];
            for (i, d) in dst.iter().enumerate() {
                d.store(src.get(i).map_or(0, |v| v.to_bits()), Ordering::Relaxed);
            }
        }
        self.start.store(start, Ordering::Relaxed);
        self.last_used.store(used, Ordering::Relaxed);
        self.seq.store(seq + 2, Ordering::Release);
    }
}
