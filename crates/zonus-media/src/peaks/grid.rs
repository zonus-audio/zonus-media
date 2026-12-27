//! The grid every summary of a source is laid on -- the min/max peaks (`WaveformPeaks`) and the
//! band levels (`BandPeaks`) alike.
//!
//! One grid rather than two that happen to agree: a column asks every summary for the same source
//! range, and a band level that described a different stretch of audio from the outline it colours
//! would tint the wrong transient. So the bucket size, the coarse levels, the rule for which level
//! a query reads and the source-rate scale all live here, once.

/// Source samples per base bucket.
pub const BUCKET_SAMPLES: usize = 512;

/// How many buckets of one level fold into one bucket of the next.
pub const LEVEL_RATIO: usize = 8;

/// 512 -> 4096 -> 32768 -> 262144 samples a bucket. Six seconds a bucket at the top is already
/// past any zoom the arrangement offers.
pub const MAX_COARSE_LEVELS: usize = 3;

/// How many buckets a level must contribute before it is coarse enough to be used. Four bounds the
/// over-coverage at the edges to a quarter of the span in the worst case.
pub const MIN_BUCKETS_PER_QUERY: usize = 4;

/// How many base buckets cover `samples` (0 for no channels or no samples), clamped to `i32` as
/// C++ clamps it to `int`.
pub fn buckets_for(channels: usize, samples: u64) -> usize {
    if channels == 0 || samples == 0 {
        return 0;
    }
    samples.div_ceil(BUCKET_SAMPLES as u64).min(i32::MAX as u64) as usize
}

/// Source samples per bucket at `level` (0 = the base level).
pub fn samples_per_bucket_at(level: usize) -> usize {
    BUCKET_SAMPLES * LEVEL_RATIO.pow(level as u32)
}

/// The coarsest of `coarse_levels` whose bucket still fits `MIN_BUCKETS_PER_QUERY` times in
/// `span` -- the same trade the base level makes against a raw scan, one step further out.
pub fn level_for_span(span: i64, coarse_levels: usize) -> usize {
    let mut level = 0;
    for k in 1..=coarse_levels {
        if (samples_per_bucket_at(k) * MIN_BUCKETS_PER_QUERY) as i64 > span {
            break;
        }
        level = k;
    }
    level
}

/// A SOURCE range in the summary's domain. The two are the same until a streamed source presents a
/// rate its file is not in; then a summary built from the file describes a different number of
/// samples, and `scale` (summarised samples per source sample) maps between them.
pub fn to_summary(scale: f64, i0: i64, i1: i64) -> (i64, i64) {
    if scale == 1.0 {
        return (i0, i1);
    }
    let a = (i0 as f64 * scale).round() as i64;
    let mut b = (i1 as f64 * scale).round() as i64;
    if b <= a {
        b += 1;
    }
    (a, b)
}

/// The scale that lets a summary of `buckets` describe a source of `samples`: exactly 1 when the
/// bucket counts match, else the ratio -- or 0 when that ratio is beyond any rate pair a device
/// produces, which is how a summary of DIFFERENT media is caught.
pub fn scale_for(buckets: usize, samples: usize) -> f64 {
    if buckets == 0 || samples == 0 {
        return 0.0;
    }
    if buckets == buckets_for(1, samples as u64) {
        return 1.0;
    }
    let scale = buckets as f64 * BUCKET_SAMPLES as f64 / samples as f64; // to within a bucket
    if !(0.2..=5.0).contains(&scale) {
        0.0
    } else {
        scale
    }
}

/// The smaller, or `a` where neither is. Not `f32::min`, which may answer either zero for -0 against
/// +0: a sidecar must be the same bytes however its audio was cut into blocks.
#[inline]
pub(crate) fn lower(a: f32, b: f32) -> f32 {
    if b < a { b } else { a }
}

/// The larger, or `a` where neither is.
#[inline]
pub(crate) fn higher(a: f32, b: f32) -> f32 {
    if a < b { b } else { a }
}
