//! Zonus media: sources, import, peaks, resampling, time-stretch and tempo detection.
//!
//! GPL-3.0-only (Rubber Band is GPL). The WAV layer is `zonus-wav`, which stays MIT/Apache so the
//! devices may use it.

pub mod fnv;
pub mod import;
pub mod peaks;
pub mod resample;
pub mod source;
pub mod spectral;
pub mod stretch;
pub mod tempo;
