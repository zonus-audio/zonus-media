//! The acceptance test for tempo detection: the user's "True Faith" REAPER session, at a constant
//! 117 BPM in 4/4 (its tempo envelope holds no points), with the drum stem at position 0 and the
//! rendered mix. The files are the user's and stay outside the repository: `ZONUS_TRUE_FAITH` names
//! the session folder.
//!
//! What the session says is asserted: one section at 117 on either file, the meter, the bar tempo,
//! the mix's downbeats on the session grid. The figures are also C++'s: its `ZONUS_ANALYZE_FILE`
//! hook printed the same sections, downbeat counts and first downbeats on these files (zonus
//! f900f2e2, 2026-10-19), so the port is checked on the way.
//!
//! One known limitation is printed, not asserted (the user's decision, 2026-10-19): on the drum
//! stem alone the bar phase is picked one beat early -- the onset accent on 2 and 4 outweighs the
//! bass on 1 and 3 -- and the user aligns such bars by hand.

use std::path::{Path, PathBuf};
use zonus_media::tempo::{AnalysisInput, analyze_clip_bars, analyze_clip_tempo_map};

const SESSION_BPM: f64 = 117.0;

fn session() -> Option<PathBuf> {
    let dir = PathBuf::from(std::env::var_os("ZONUS_TRUE_FAITH")?);
    dir.is_dir().then_some(dir)
}

struct Reading {
    sections: Vec<f64>,
    downbeats: Vec<f64>,
    bar_bpm: f64,
}

fn read(path: &Path) -> Reading {
    let res = analyze_clip_tempo_map(&AnalysisInput::File(path), 0.0, &mut |_| {});
    assert_eq!(res.meter_numerator, 4, "{}: 4/4", path.display());
    let bars = analyze_clip_bars(
        &AnalysisInput::File(path),
        0.0,
        SESSION_BPM,
        4,
        None,
        &mut |_| {},
    );
    let d = &bars.downbeats;
    let bar_bpm = 60.0 * 4.0 * (d.len() - 1) as f64 / (d[d.len() - 1] - d[0]);
    println!(
        "{}: sections {:?}, {} downbeats, first {:?}, bar tempo {bar_bpm:.3}",
        path.file_name().unwrap().to_string_lossy(),
        res.sections,
        d.len(),
        &d[..4]
    );
    Reading {
        sections: res.sections,
        downbeats: bars.downbeats,
        bar_bpm,
    }
}

/// How far each downbeat is from the session's bar lines (k * 4 beats at 117 BPM from 0): the
/// smallest and largest offset, in seconds.
fn grid_offsets(downbeats: &[f64]) -> (f64, f64) {
    let bar = 4.0 * 60.0 / SESSION_BPM;
    downbeats
        .iter()
        .map(|t| t - (t / bar).round() * bar)
        .fold((f64::MAX, f64::MIN), |(lo, hi), o| (lo.min(o), hi.max(o)))
}

fn close(got: &[f64], cpp: &[f64], tol: f64) -> bool {
    got.len() == cpp.len() && got.iter().zip(cpp).all(|(a, b)| (a - b).abs() < tol)
}

#[test]
fn the_true_faith_session() {
    let Some(dir) = session() else {
        println!("SKIPPED: no True Faith session (set ZONUS_TRUE_FAITH)");
        return;
    };

    // The drum stem, as the session places it (position 0, no offset).
    let stem = read(&dir.join("media/True Faith_stems_Drums-001.wav"));
    assert!(
        close(&stem.sections, &[117.0101], 1e-3),
        "one section at the session's 117 (C++ 117.0101): {:?}",
        stem.sections
    );
    assert!(
        close(&stem.downbeats[..4], &[1.53, 3.59, 5.63, 7.68], 0.006),
        "C++'s first downbeats"
    );
    assert_eq!(stem.downbeats.len(), 173, "C++ found 173");
    assert!(
        (stem.bar_bpm - SESSION_BPM).abs() < 0.1,
        "the bar tempo is the session's: {:.3}",
        stem.bar_bpm
    );
    let (lo, hi) = grid_offsets(&stem.downbeats);
    // The known limitation: on the drums alone the phase is one beat early (0.513 s at 117).
    println!(
        "  known limitation: stem downbeats against the session grid {lo:+.3} .. {hi:+.3} s (one beat = 0.513 s)"
    );

    // The rendered mix.
    let mix = read(&dir.join("render/True Faith.wav"));
    assert!(
        close(&mix.sections, &[117.0014], 1e-3),
        "one section at the session's 117 (C++ 117.0014): {:?}",
        mix.sections
    );
    assert!(
        close(&mix.downbeats[..4], &[0.03, 2.08, 4.13, 6.19], 0.006),
        "C++'s first downbeats"
    );
    assert_eq!(mix.downbeats.len(), 160, "C++ found 160");
    assert!(
        (mix.bar_bpm - SESSION_BPM).abs() < 0.1,
        "the bar tempo is the session's: {:.3}",
        mix.bar_bpm
    );
    let (lo, hi) = grid_offsets(&mix.downbeats);
    println!("  mix downbeats against the session grid: {lo:+.3} .. {hi:+.3} s");
    assert!(
        lo > -0.05 && hi < 0.2,
        "the mix's bars sit on the session's bar lines"
    );
}
