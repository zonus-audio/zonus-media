//! The min/max trail of a take while it is being recorded.

use super::grid::{higher, lower};
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

/// How many samples one min/max pair covers, before any halving: ~23 pairs a second at 48 kHz, a
/// few per pixel at ordinary zoom, which is all a waveform needs.
pub const BASE_SAMPLES_PER_PEAK: usize = 2048;

/// ~46 minutes at the base resolution before the first halving. Preallocated once, so the audio
/// thread never allocates.
pub const CAPACITY: usize = 65_536;

/// The min/max trail of a take **while it is being recorded**, so the arrangement can draw a
/// waveform as it arrives rather than a blank block until the file is closed.
///
/// Written by the AUDIO thread, read by the message thread, and lock-free in both directions --
/// the whole design constraint. It works because the writer only ever *appends*, and publishes the
/// new count with a release store: a reader that has seen count N is guaranteed that entries
/// `[0, N)` were written before it. Nothing is rewritten in place except the halving, the one
/// exception, called out where it happens.
///
/// Deliberately NOT `WaveformPeaks`: that is built from a finished file and can seek; this is a
/// forward-only stream with no file to read yet, and a take being recorded has no length.
pub struct RecordPeaks {
    lo: Vec<AtomicU32>,
    hi: Vec<AtomicU32>,
    count: AtomicUsize,
    samples_per_peak: AtomicUsize,
    // The pair being accumulated: the audio thread's alone, kept in atomics only so the type is
    // shareable; relaxed, never contended.
    acc_lo: AtomicU32,
    acc_hi: AtomicU32,
    acc_n: AtomicUsize,
}

impl Default for RecordPeaks {
    fn default() -> Self {
        let zeros = || (0..CAPACITY).map(|_| AtomicU32::new(0)).collect();
        RecordPeaks {
            lo: zeros(),
            hi: zeros(),
            count: AtomicUsize::new(0),
            samples_per_peak: AtomicUsize::new(BASE_SAMPLES_PER_PEAK),
            acc_lo: AtomicU32::new(0),
            acc_hi: AtomicU32::new(0),
            acc_n: AtomicUsize::new(0),
        }
    }
}

fn load(a: &AtomicU32) -> f32 {
    f32::from_bits(a.load(Ordering::Relaxed))
}

fn store(a: &AtomicU32, v: f32) {
    a.store(v.to_bits(), Ordering::Relaxed);
}

impl RecordPeaks {
    /// Message thread, before recording starts.
    pub fn reset(&self) {
        self.count.store(0, Ordering::Release);
        self.samples_per_peak
            .store(BASE_SAMPLES_PER_PEAK, Ordering::Release);
        store(&self.acc_lo, 0.0);
        store(&self.acc_hi, 0.0);
        self.acc_n.store(0, Ordering::Relaxed);
    }

    /// AUDIO THREAD, one writer. Accumulates the block into the open pair and appends it whenever
    /// it is full. Mono-sums nothing: the extremes across channels ARE the extremes to draw.
    pub fn push(&self, channels: &[&[f32]]) {
        let frames = channels.iter().map(|c| c.len()).min().unwrap_or(0);
        let per = self.samples_per_peak.load(Ordering::Relaxed);
        let (mut lo, mut hi, mut n) = (
            load(&self.acc_lo),
            load(&self.acc_hi),
            self.acc_n.load(Ordering::Relaxed),
        );
        for i in 0..frames {
            for c in channels {
                let v = c[i];
                if v < lo {
                    lo = v;
                }
                if v > hi {
                    hi = v;
                }
            }
            n += 1;
            if n >= per {
                self.append(lo, hi);
                (lo, hi, n) = (0.0, 0.0, 0);
            }
        }
        store(&self.acc_lo, lo);
        store(&self.acc_hi, hi);
        self.acc_n.store(n, Ordering::Relaxed);
    }

    /// Message thread: what one pair spans. Read the span FIRST and the count second: a halving
    /// lowers the count and raises the span, so this order can only under-draw for one frame,
    /// never point past the end.
    pub fn samples_per_peak(&self) -> usize {
        self.samples_per_peak.load(Ordering::Acquire)
    }

    /// Message thread: how many pairs are readable.
    pub fn len(&self) -> usize {
        self.count.load(Ordering::Acquire)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Message thread: pair `index`, which must be below the count that was read.
    pub fn get(&self, index: usize) -> (f32, f32) {
        (load(&self.lo[index]), load(&self.hi[index]))
    }

    fn append(&self, l: f32, h: f32) {
        let mut n = self.count.load(Ordering::Relaxed);
        if n >= CAPACITY {
            // Full: halve in place -- merge each adjacent pair and double the span. The cost is one
            // pass every ~46 minutes of continuous recording, and one frame in which a reader may
            // see a half-rewritten trail: a cosmetic flicker, against a waveform that would
            // otherwise just stop.
            for i in 0..CAPACITY / 2 {
                store(
                    &self.lo[i],
                    lower(load(&self.lo[2 * i]), load(&self.lo[2 * i + 1])),
                );
                store(
                    &self.hi[i],
                    higher(load(&self.hi[2 * i]), load(&self.hi[2 * i + 1])),
                );
            }
            n = CAPACITY / 2;
            let span = self.samples_per_peak.load(Ordering::Relaxed);
            self.samples_per_peak.store(span * 2, Ordering::Release);
            self.count.store(n, Ordering::Release);
        }
        store(&self.lo[n], l);
        store(&self.hi[n], h);
        self.count.store(n + 1, Ordering::Release); // publishes the pair written above it
    }
}
