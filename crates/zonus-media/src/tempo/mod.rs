//! Tempo, beat, meter and bar detection from audio (C++'s `TempoDetector` and `TempoAnalysis`).
//!
//! Pipeline (Ellis, "Beat Tracking by Dynamic Programming", 2007):
//!
//! 1. a **spectral-flux onset envelope** (STFT, positive magnitude differences per frame), normalised;
//! 2. a **global tempo** from the envelope's autocorrelation, with a log-Gaussian perceptual weight
//!    (biased to ~120 BPM) to curb octave errors -> a target beat period;
//! 3. **dynamic-programming beat tracking** -- the beat sequence that maximises onset reward plus a
//!    period-consistency penalty `-tightness * ln^2(gap / period)`, which locks onto one consistent
//!    pulse, far more robust on real music than per-window autocorrelation.
//!
//! From the beats: a robust single tempo, a tempo curve, constant-tempo sections, a beat grid, bars.
//! Mono in -- the caller down-mixes. Pure DSP, apart from `analyze_*`, which read the clip's file.

mod analysis;
mod bars;
mod detect;
mod onset;
mod place;

pub use analysis::{
    AnalysisInput, ClipTempoMap, analyze_clip_bars, analyze_clip_beat_grid, analyze_clip_tempo_map,
    detect_leading_pause,
};
pub use bars::{BarGrid, detect_bars, detect_beat_grid, detect_meter_numerator, repair_beat_slips};
pub use detect::{
    detect_beats, detect_tempo, detect_tempo_curve, detect_tempo_segments, fold_to_metrical_base,
    metrical_base,
};
pub use place::{TempoTransition, TransitionPoint, build_tempo_map, refine_tempo_transition};

/// A point of a tempo map, as the model's `TempoMap` holds it: at a musical position (quarter-note
/// beats), a tempo, and whether the tempo ramps linearly from the previous point (`true`) or holds
/// and jumps here (`false`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TempoPoint {
    pub beat: f64,
    pub bpm: f64,
    pub ramp: bool,
}

/// The tempo a map falls back to with nothing to go on (`TempoMap::defaultBpm`).
pub const DEFAULT_BPM: f64 = 120.0;

/// A constant-tempo section: its tempo, and the time (seconds from the clip start) it begins at.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TempoSegment {
    pub start_time: f64,
    pub bpm: f64,
}

/// The bar arithmetic tempo-map placement needs, in quarter-note beats: which bar a beat falls in
/// and where a bar starts. The model's `MeterMap` is the real one; `FixedMeter` serves a single
/// time signature.
pub trait Bars {
    fn bar_for_beat(&self, beat: f64) -> i32;
    fn bar_start_beat(&self, bar: i32) -> f64;
}

/// One time signature from bar 0, with `MeterMap`'s edge rules (nothing before bar 0; a beat a hair
/// under a bar line belongs to the next bar).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FixedMeter {
    /// Bar length in quarter-note beats: 4 for 4/4, 3 for 3/4, 3 for 6/8.
    pub beats_per_bar: f64,
}

impl FixedMeter {
    pub fn four_four() -> Self {
        FixedMeter { beats_per_bar: 4.0 }
    }

    /// `numerator`/`denominator` as a bar length in quarter notes.
    pub fn new(numerator: i32, denominator: i32) -> Self {
        FixedMeter {
            beats_per_bar: numerator as f64 * 4.0 / denominator as f64,
        }
    }
}

const BAR_EPS: f64 = 1e-9;

impl Bars for FixedMeter {
    fn bar_for_beat(&self, beat: f64) -> i32 {
        if beat <= BAR_EPS || self.beats_per_bar <= 0.0 {
            return 0;
        }
        ((beat / self.beats_per_bar + BAR_EPS).floor() as i32).max(0)
    }

    fn bar_start_beat(&self, bar: i32) -> f64 {
        bar.max(0) as f64 * self.beats_per_bar
    }
}

/// C++'s `std::lround` to an integer: half away from zero.
fn lround(x: f64) -> i64 {
    x.round() as i64
}

/// The median of a sorted copy: the element at `len / 2`, as C++ picks it.
fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    s[s.len() / 2]
}
