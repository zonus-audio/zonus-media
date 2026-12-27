//! The min/max summary of a source and its `.wfc` sidecar.

use super::grid::{self, BUCKET_SAMPLES, LEVEL_RATIO, MAX_COARSE_LEVELS, higher, lower};
use crate::fnv::Fnv1a64;

/// A compact min/max summary of an immutable audio source, so the timeline can draw a waveform
/// overview without rescanning raw samples on every repaint (the cost that made scrolling and
/// zoomed-out projects with many clips stutter).
///
/// Min/max is kept PER CHANNEL (not folded), so the arrangement can draw one lane per channel. One
/// base resolution of `BUCKET_SAMPLES` samples per bucket: a query over a wide range reads buckets
/// instead of samples. When zoomed in far enough that a column spans less than half a bucket, the
/// caller keeps scanning raw samples (`span_uses_buckets`).
#[derive(Debug, Clone, Default)]
pub struct WaveformPeaks {
    channels: usize,
    buckets: usize,
    mins: Vec<f32>, // channel-major: [ch * buckets + bucket]
    maxs: Vec<f32>,
    pushed: u64,        // frames folded in so far by the incremental build
    source_scale: f64, // summarised samples per source sample; 0 stands for 1 (see adopt_for_source)
    coarse: Vec<Level>, // levels 1..N; level 0 is the two vectors above
}

/// A coarser summary, folded from the level below it. Min/max is EXACTLY foldable -- the max of a
/// run of maxima is that run's maximum -- so a coarse bucket is not an approximation of its
/// samples, only of where its edges fall. That is why the levels are derived rather than stored.
#[derive(Debug, Clone)]
struct Level {
    samples_per_bucket: usize,
    buckets: usize,
    mins: Vec<f32>,
    maxs: Vec<f32>,
}

/// 'ZWF1'.
const FORMAT_MAGIC: u32 = 0x5A57_4631;

impl WaveformPeaks {
    /// Is a column wide enough to read the buckets rather than the raw samples?
    ///
    /// **Half a bucket, not a whole one.** The picture a bucket answers with is at most one bucket
    /// coarse, which at this size is invisible -- but the threshold decides between two reads that
    /// differ by ~270x (measured in C++, Tests_PaintBench). A whole-bucket rule left a band of zooms
    /// (a column spanning 256..511 samples) scanning raw: on a real session the difference between
    /// a folder summary costing 1.7 ms and 10.4 ms.
    pub const MIN_SPAN_FOR_BUCKETS: i64 = (BUCKET_SAMPLES / 2) as i64;

    pub fn span_uses_buckets(span: i64) -> bool {
        span >= Self::MIN_SPAN_FOR_BUCKETS
    }

    /// Scan planar audio once and store per-bucket, per-channel min/max.
    pub fn build(&mut self, src: &[Vec<f32>]) {
        let n = src.iter().map(Vec::len).max().unwrap_or(0);
        self.begin_build(src.len(), n as u64);
        let parts: Vec<&[f32]> = src.iter().map(Vec::as_slice).collect();
        self.push_block(&parts);
        self.end_build();
    }

    // --- incremental build, for audio that is never in RAM all at once --------------------------
    //
    // An imported or streamed file is read in chunks and thrown away again. Same buckets, same
    // numbers -- only fed a piece at a time. Chunks need not align to bucket boundaries.

    /// Start an incremental build of `total` frames across `channels`.
    pub fn begin_build(&mut self, channels: usize, total: u64) {
        self.channels = channels;
        self.buckets = grid::buckets_for(channels, total);
        self.mins = vec![0.0; channels * self.buckets];
        self.maxs = vec![0.0; channels * self.buckets];
        self.coarse.clear();
        self.pushed = 0;
    }

    /// Fold the next frames in: one slice per channel, all the same length. Folding against the
    /// stored value, which starts at zero, is what makes this identical to a whole scan, which also
    /// starts each bucket at zero rather than at the first sample.
    pub fn push_block(&mut self, block: &[&[f32]]) {
        let frames = block.iter().map(|c| c.len()).min().unwrap_or(0);
        if self.buckets == 0 || frames == 0 {
            return;
        }
        for (ch, d) in block.iter().take(self.channels).enumerate() {
            let mn = &mut self.mins[ch * self.buckets..(ch + 1) * self.buckets];
            let mx = &mut self.maxs[ch * self.buckets..(ch + 1) * self.buckets];
            let mut pos = self.pushed as usize;
            let mut i = 0;
            while i < frames {
                let b = pos / BUCKET_SAMPLES;
                if b >= self.buckets {
                    break; // past the length we were told to expect
                }
                let n = (BUCKET_SAMPLES - pos % BUCKET_SAMPLES).min(frames - i);
                let (mut lo, mut hi) = (mn[b], mx[b]);
                for &v in &d[i..i + n] {
                    lo = lower(lo, v);
                    hi = higher(hi, v);
                }
                mn[b] = lo;
                mx[b] = hi;
                i += n;
                pos += n;
            }
        }
        self.pushed += frames as u64;
    }

    /// Finish: derives the coarse levels.
    pub fn end_build(&mut self) {
        self.build_coarse_levels();
    }

    pub fn is_built(&self) -> bool {
        self.buckets > 0 && self.channels > 0
    }

    pub fn channels(&self) -> usize {
        self.channels
    }

    pub fn buckets(&self) -> usize {
        self.buckets
    }

    /// Min/max of ONE channel over source samples [i0, i1), read from the covering buckets at the
    /// coarsest level that still describes the range closely. The range is clamped to the built
    /// extent; an empty or out-of-range query yields (0, 0).
    pub fn query(&self, ch: usize, i0: i64, i1: i64) -> (f32, f32) {
        if !self.is_built() || ch >= self.channels || i1 <= i0 {
            return (0.0, 0.0);
        }
        // The caller indexes the SOURCE; the buckets were built over whatever was summarised. Those
        // are the same until a streamed source presents a rate its file is not in, and then a
        // `.wfc` built from the 44.1 kHz file describes 13 511 138 samples where the source has
        // 14 706 001. Scaling here is what lets that sidecar go on being used -- rebuilding it
        // instead meant reading and resampling a whole 1.2 GB project before its window appeared.
        let (i0, i1) = grid::to_summary(self.source_scale(), i0, i1);
        let level = grid::level_for_span(i1 - i0, self.coarse.len());
        let (spb, nb, mn, mx) = if level > 0 {
            let lv = &self.coarse[level - 1];
            (
                lv.samples_per_bucket,
                lv.buckets,
                &lv.mins[ch * lv.buckets..],
                &lv.maxs[ch * lv.buckets..],
            )
        } else {
            (
                BUCKET_SAMPLES,
                self.buckets,
                &self.mins[ch * self.buckets..],
                &self.maxs[ch * self.buckets..],
            )
        };
        let last = nb as i64 - 1;
        let b0 = (i0 / spb as i64).clamp(0, last) as usize;
        let b1 = ((i1 - 1) / spb as i64).clamp(0, last) as usize;
        let (mut lo, mut hi) = (0.0f32, 0.0f32);
        for b in b0..=b1 {
            lo = lower(lo, mn[b]);
            hi = higher(hi, mx[b]);
        }
        (lo, hi)
    }

    pub fn num_coarse_levels(&self) -> usize {
        self.coarse.len()
    }

    /// Samples per bucket at `level` (0 the base); 0 for a level that was not built.
    pub fn level_bucket_samples(&self, level: usize) -> usize {
        match level {
            0 => BUCKET_SAMPLES,
            l if l <= self.coarse.len() => self.coarse[l - 1].samples_per_bucket,
            _ => 0,
        }
    }

    // --- the `.wfc` sidecar (regenerable) --------------------------------------------------------
    //
    // A compact blob written next to the media, so a reload seeds the summary instead of rescanning
    // every sample. A mismatched or corrupt blob is rejected and the caller rebuilds, so the format
    // is best-effort. Little-endian: magic, bucket size, channels, buckets, then the channel-major
    // mins and maxs as float32. The coarse levels are derived, not stored.

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(16 + 8 * self.mins.len());
        out.extend_from_slice(&FORMAT_MAGIC.to_le_bytes());
        out.extend_from_slice(&(BUCKET_SAMPLES as i32).to_le_bytes());
        out.extend_from_slice(&(self.channels as i32).to_le_bytes());
        out.extend_from_slice(&(self.buckets as i32).to_le_bytes());
        for v in self.mins.iter().chain(&self.maxs) {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    /// Load a summary `to_bytes` wrote; `None` on a bad magic, another bucket size, or a short blob.
    pub fn from_bytes(bytes: &[u8]) -> Option<WaveformPeaks> {
        let int = |i: usize| {
            bytes
                .get(i..i + 4)
                .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
        };
        if int(0)? as u32 != FORMAT_MAGIC || int(4)? != BUCKET_SAMPLES as i32 {
            return None;
        }
        let (nc, nb) = (int(8)?, int(12)?);
        if nc < 0 || nb < 0 {
            return None;
        }
        let total = nc as usize * nb as usize;
        let floats = bytes.get(16..16 + 8 * total)?;
        let mut values = floats
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()));
        let mins: Vec<f32> = values.by_ref().take(total).collect();
        let maxs: Vec<f32> = values.collect();
        let mut p = WaveformPeaks {
            channels: nc as usize,
            buckets: nb as usize,
            mins,
            maxs,
            ..Default::default()
        };
        p.build_coarse_levels();
        Some(p)
    }

    /// True if this summary was built for a source of this shape -- how a stale sidecar whose media
    /// changed under it is caught. From a SHAPE, never from the samples: a streamed clip still has
    /// a sidecar and still has to draw.
    pub fn matches(&self, channels: usize, samples: usize) -> bool {
        self.channels == channels && self.buckets == grid::buckets_for(channels, samples as u64)
    }

    /// How many of the summarised samples there are per SOURCE sample: 1 when built over what the
    /// caller indexes, `file_rate / source_rate` when a streamed source presents another rate.
    pub fn set_source_scale(&mut self, scale: f64) {
        self.source_scale = if scale > 0.0 { scale } else { 1.0 };
    }

    pub fn source_scale(&self) -> f64 {
        if self.source_scale > 0.0 {
            self.source_scale
        } else {
            1.0
        }
    }

    /// Accept this summary for a source of `samples`, whatever domain it was built in, and set the
    /// scale that makes the two agree. Rejects a channel-count change and anything further out than
    /// a plausible rate ratio -- a sidecar for DIFFERENT media must still be rejected.
    pub fn adopt_for_source(&mut self, channels: usize, samples: usize) -> bool {
        if !self.is_built() || channels != self.channels || samples == 0 {
            return false;
        }
        let scale = grid::scale_for(self.buckets, samples);
        if scale <= 0.0 {
            return false;
        }
        self.set_source_scale(scale);
        true
    }

    /// **What audio this is**, as 64 bits: FNV-1a over the shape and every min and max. The name a
    /// spectral analysis file goes by -- by content rather than by the media's file name, because
    /// media held in memory is renamed `clip_N` on every save. Equal audio gives equal summaries and
    /// so the same fingerprint, whichever way it was built or loaded; zero means nothing is built.
    pub fn fingerprint(&self) -> u64 {
        if !self.is_built() {
            return 0;
        }
        let mut h = Fnv1a64::default();
        h.add(&(self.channels as i32).to_le_bytes());
        h.add(&(self.buckets as i32).to_le_bytes());
        for v in self.mins.iter().chain(&self.maxs) {
            h.add(&v.to_le_bytes());
        }
        if h.value == 0 { 1 } else { h.value }
    }

    fn build_coarse_levels(&mut self) {
        self.coarse.clear();
        if !self.is_built() {
            return;
        }
        let (mut prev_buckets, mut prev_spb) = (self.buckets, BUCKET_SAMPLES);
        for _ in 0..MAX_COARSE_LEVELS {
            let nb = prev_buckets.div_ceil(LEVEL_RATIO);
            if nb < 2 {
                break; // a level that no longer summarises anything is only memory
            }
            let (prev_mn, prev_mx) = match self.coarse.last() {
                Some(l) => (&l.mins, &l.maxs),
                None => (&self.mins, &self.maxs),
            };
            let mut lv = Level {
                samples_per_bucket: prev_spb * LEVEL_RATIO,
                buckets: nb,
                mins: vec![0.0; self.channels * nb],
                maxs: vec![0.0; self.channels * nb],
            };
            for ch in 0..self.channels {
                let smn = &prev_mn[ch * prev_buckets..(ch + 1) * prev_buckets];
                let smx = &prev_mx[ch * prev_buckets..(ch + 1) * prev_buckets];
                for b in 0..nb {
                    let s0 = b * LEVEL_RATIO;
                    let s1 = prev_buckets.min(s0 + LEVEL_RATIO);
                    let (mut lo, mut hi) = (0.0f32, 0.0f32);
                    for s in s0..s1 {
                        lo = lower(lo, smn[s]);
                        hi = higher(hi, smx[s]);
                    }
                    lv.mins[ch * nb + b] = lo;
                    lv.maxs[ch * nb + b] = hi;
                }
            }
            prev_buckets = nb;
            prev_spb = lv.samples_per_bucket;
            self.coarse.push(lv);
        }
    }
}
