//! Sample-rate conversion, on rubato.
//!
//! C++ used libsamplerate in four places; a quality check
//! (`tests/resampler_quality.rs`) settled what replaces each:
//!
//! - **offline** ([`Converter`]): import, stream windows and tempo analysis, which used
//!   SINC_MEDIUM and SINC_BEST. A 256-point windowed sinc in f64: better than MEDIUM on every
//!   measure, and better than BEST except in the top kilohertz below 20 kHz, which the user
//!   accepted for tempo analysis (2026-10-19);
//! - **real time** ([`Resampler`]): the multi-clock bridge, which used SINC_FASTEST with a ratio
//!   the drift controller steers. A 128-point sinc in f64: better than FASTEST on every measure.
//!
//! f64, because rubato's f32 arithmetic stops near 105-115 dB, below libsamplerate's.

mod bridge;
mod convert;

pub use bridge::Resampler;
pub use convert::{Converter, converted_len};

use rubato::{SincInterpolationParameters, SincInterpolationType, WindowFunction};

/// Rubato's oversampling of its sinc table. Its output sits 1/OVERSAMPLING of an input sample early
/// (the table is stored one step off), which is the one part of rubato's delay that whole samples
/// cannot cancel: 89 ns at 44.1 kHz.
const OVERSAMPLING: usize = 256;

fn sinc_parameters(len: usize) -> SincInterpolationParameters {
    SincInterpolationParameters::new(len, WindowFunction::BlackmanHarris2)
        .oversampling_factor(OVERSAMPLING)
        .interpolation(SincInterpolationType::Cubic)
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// A rate as the whole number of hertz it is. Every rate the app meets is one; a fractional rate
/// is rounded, which moves it by less than a hertz.
fn whole_hz(rate: f64) -> u64 {
    (rate.round() as u64).max(1)
}
