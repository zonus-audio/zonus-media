//! Helpers shared by the integration tests.
#![allow(dead_code)]

use std::path::PathBuf;

/// A fresh, empty directory for one test's files.
pub fn temp_dir(test: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(test);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A deterministic test signal: a few sines per channel, with full-scale and over-scale samples
/// mixed in so clipping and the extremes are exercised.
pub fn signal(channels: usize, frames: usize) -> Vec<Vec<f32>> {
    (0..channels)
        .map(|c| {
            (0..frames)
                .map(|i| match i % 97 {
                    0 => 1.0,
                    1 => -1.0,
                    2 => 1.25,
                    3 => -1.5,
                    4 => 0.5,
                    _ => {
                        let t = i as f64 / 48_000.0;
                        let f = 220.0 * (c + 1) as f64;
                        (0.9 * (std::f64::consts::TAU * f * t).sin()) as f32
                    }
                })
                .collect()
        })
        .collect()
}

pub fn as_slices(channels: &[Vec<f32>]) -> Vec<&[f32]> {
    channels.iter().map(Vec::as_slice).collect()
}

/// The oracle corpus, as the other lanes find it: `ZONUS_ORACLE_CORPUS`, or
/// `zonus-oracle-corpus-4` beside this repository (a worktree elsewhere has to set the variable).
pub fn corpus_dir() -> Option<PathBuf> {
    let dir = match std::env::var_os("ZONUS_ORACLE_CORPUS") {
        Some(d) => PathBuf::from(d),
        None => PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../zonus-oracle-corpus-4/2026-10-19"),
    };
    dir.is_dir().then_some(dir)
}

/// What `x` written at `bits` reads back as: the nearest of the format's values.
pub fn quantized(x: f32, bits: u16, float: bool) -> f32 {
    if float {
        return x;
    }
    let full = f64::from(1u32 << (bits - 1));
    let value = (f64::from(x) * full).round().clamp(-full, full - 1.0);
    // Adding zero makes a small negative sample plain silence, as an integer holds it.
    (value as f32) / full as f32 + 0.0
}
