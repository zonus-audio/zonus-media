//! Clip -> tempo-map analysis: the whole "Detect Tempo", "Detect Beat Grid" and "Detect Bars"
//! pipelines as pure media code, so the view only gathers the clip's audio and a few project values.

use super::bars::{BarGrid, detect_bars, detect_beat_grid, detect_meter_numerator};
use super::detect::detect_tempo_segments;
use super::place::{build_tempo_map, refine_tempo_transition};
use super::{FixedMeter, TempoPoint};
use crate::import::decode_file;
use crate::resample::{Converter, converted_len};
use std::path::Path;

/// Seconds of leading silence before the first audible onset: the first ~10 ms frame whose peak
/// exceeds `peak_fraction` of the whole buffer's peak (or a -40 dBFS floor). 0 if the audio starts
/// at once or is empty.
pub fn detect_leading_pause(mono: &[f32], sr: f64, peak_fraction: f32) -> f64 {
    if mono.is_empty() || sr <= 0.0 {
        return 0.0;
    }
    let frame = ((0.01 * sr) as usize).max(1);
    let peak = mono.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    let threshold = 0.01f32.max(peak_fraction * peak);
    let mut s = 0;
    while s + frame <= mono.len() {
        if mono[s..s + frame]
            .iter()
            .fold(0.0f32, |m, &v| m.max(v.abs()))
            > threshold
        {
            return s as f64 / sr;
        }
        s += frame;
    }
    0.0
}

/// What to analyse.
pub enum AnalysisInput<'a> {
    /// A mono buffer at its rate, analysed as it is.
    Mono { samples: &'a [f32], rate: f64 },
    /// A whole audio file, down-mixed, at its own rate.
    File(&'a Path),
    /// A clip, as C++'s `analyzeClip*` took it: the engine-rate audio, the clip's window into it
    /// (`window_start`, `window_len`, engine samples), the engine's and the original source's rates
    /// (0: unknown, analysed at 44.1 kHz), and the original file when it is still on disk.
    Clip {
        engine_audio: &'a [Vec<f32>],
        window_start: usize,
        window_len: usize,
        engine_rate: f64,
        source_rate: f64,
        source_file: Option<&'a Path>,
    },
}

/// Down-mix planar audio to mono (the channel mean).
fn mono_of(channels: &[Vec<f32>], from: usize, len: usize) -> Vec<f32> {
    let mut mono = vec![0.0f32; len];
    for c in channels {
        for (m, &v) in mono.iter_mut().zip(c.iter().skip(from)) {
            *m += v;
        }
    }
    if channels.len() > 1 {
        let n = channels.len() as f32;
        mono.iter_mut().for_each(|v| *v /= n);
    }
    mono
}

/// The mono analysis buffer and its rate.
///
/// The PRISTINE source file at its native rate is preferred over the playback buffer: the buffer was
/// rate-converted on import, and that round trip can erase fragile detail (a one-beat ritardando)
/// and makes the reading depend on the project rate and the import resampler. The same musical
/// window is read straight from the file when it is on disk; otherwise the engine-rate window is
/// down-mixed and converted once to the source rate.
fn prepare(input: &AnalysisInput<'_>) -> Option<(Vec<f32>, f64)> {
    match *input {
        AnalysisInput::Mono { samples, rate } => Some((samples.to_vec(), rate)),
        AnalysisInput::File(path) => {
            let d = decode_file(path).ok()?;
            let len = d.channels.first()?.len();
            Some((mono_of(&d.channels, 0, len), d.sample_rate as f64))
        }
        AnalysisInput::Clip {
            engine_audio,
            window_start,
            window_len,
            engine_rate,
            source_rate,
            source_file,
        } => {
            if let Some(path) = source_file.filter(|p| p.is_file())
                && let Ok(d) = decode_file(path)
                && d.sample_rate > 0
                && engine_rate > 0.0
            {
                let file_len = d.channels.first().map_or(0, Vec::len) as i64;
                let ratio = d.sample_rate as f64 / engine_rate; // native samples per engine sample
                let n_start = (window_start as f64 * ratio).round() as i64;
                let n_len = ((window_len as f64 * ratio).round() as i64).min(file_len - n_start);
                if n_start >= 0 && n_len >= 2048 {
                    return Some((
                        mono_of(&d.channels, n_start as usize, n_len as usize),
                        d.sample_rate as f64,
                    ));
                }
            }
            let mono = mono_of(engine_audio, window_start, window_len);
            let ana_rate = if source_rate > 0.0 {
                source_rate
            } else {
                44_100.0
            }; // the detector's tuning rate
            if engine_rate > 0.0 && (engine_rate - ana_rate).abs() > 1.0 {
                let out = Converter::new(engine_rate, ana_rate)
                    .process(&mono, converted_len(mono.len(), engine_rate, ana_rate));
                return Some((out, ana_rate));
            }
            Some((mono, engine_rate))
        }
    }
}

/// A clip analysed into a tempo map, with each section's BPM (for a summary) and the meter used.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ClipTempoMap {
    /// The placed tempo map; empty if no tempo was found.
    pub points: Vec<TempoPoint>,
    /// Per-section detected BPM, in order.
    pub sections: Vec<f64>,
    /// The detected beats per bar (3 or 4); the points are placed on that grid.
    pub meter_numerator: i32,
}

/// Analyse a clip into a full tempo map: a leading pause, constant-tempo sections, each boundary
/// phase-corrected against the audio, everything placed on the bar grid of the DETECTED meter.
/// `clip_start_beat` is the clip's start on the project grid. `on_progress` gets 0..1.
pub fn analyze_clip_tempo_map(
    input: &AnalysisInput<'_>,
    clip_start_beat: f64,
    on_progress: &mut dyn FnMut(f64),
) -> ClipTempoMap {
    let mut result = ClipTempoMap {
        meter_numerator: 4,
        ..Default::default()
    };
    let Some((ana, sr)) = prepare(input) else {
        return result;
    };
    if ana.len() < 2048 {
        return result;
    }
    on_progress(0.05);
    // The onset scan inside is the bulk of the wait: it drives 0.05 -> 0.75.
    let segs = detect_tempo_segments(&ana, sr, 60.0, 200.0, &mut |f| on_progress(0.05 + f * 0.70));
    if segs.is_empty() {
        return result;
    }
    let lead = detect_leading_pause(&ana, sr, 0.05);
    result.meter_numerator = detect_meter_numerator(&ana, sr, segs[0].bpm);
    let meter = FixedMeter::new(result.meter_numerator, 4);
    // Phase-correct each boundary against the real local audio: a blind grid computation can land
    // a bar off from where the music is.
    let transitions: Vec<_> = (1..segs.len())
        .map(|i| {
            let t =
                refine_tempo_transition(&ana, sr, segs[i].start_time, segs[i - 1].bpm, segs[i].bpm);
            on_progress(0.75 + 0.22 * i as f64 / (segs.len() - 1).max(1) as f64);
            t
        })
        .collect();
    result.points = build_tempo_map(clip_start_beat, lead, &segs, &transitions, &meter);
    result.sections = segs.iter().map(|s| s.bpm).collect();
    on_progress(1.0);
    result
}

/// A beat-FOLLOWING tempo map for a rubato clip (see `detect_beat_grid`), near `hint_bpm`.
pub fn analyze_clip_beat_grid(
    input: &AnalysisInput<'_>,
    clip_start_beat: f64,
    hint_bpm: f64,
    on_progress: &mut dyn FnMut(f64),
) -> Vec<TempoPoint> {
    let Some((ana, sr)) = prepare(input) else {
        return Vec::new();
    };
    if ana.len() < 2048 {
        return Vec::new();
    }
    on_progress(0.05);
    let pts = detect_beat_grid(&ana, sr, hint_bpm, clip_start_beat, &mut |f| {
        on_progress(0.05 + f * 0.92)
    });
    on_progress(1.0);
    pts
}

/// Bars and downbeats for a clip (see `detect_bars`), near `hint_bpm`. `meter` is the beats per bar
/// to use -- the USER-DECLARED project meter, since auto 3-against-4 is unreliable; 0 detects 3 or 4.
/// `downbeat_hint` (seconds from the clip's visible start) pins the phase.
pub fn analyze_clip_bars(
    input: &AnalysisInput<'_>,
    clip_start_beat: f64,
    hint_bpm: f64,
    meter: usize,
    downbeat_hint: Option<f64>,
    on_progress: &mut dyn FnMut(f64),
) -> BarGrid {
    let Some((ana, sr)) = prepare(input) else {
        return BarGrid::default();
    };
    if ana.len() < 2048 {
        return BarGrid::default();
    }
    on_progress(0.05);
    let meters: &[usize] = if meter > 0 { &[meter] } else { &[3, 4] };
    let grid = detect_bars(
        &ana,
        sr,
        hint_bpm,
        clip_start_beat,
        meters,
        downbeat_hint,
        &mut |f| on_progress(0.05 + f * 0.90),
    );
    on_progress(1.0);
    grid
}
