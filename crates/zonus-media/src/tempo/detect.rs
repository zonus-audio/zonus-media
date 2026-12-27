//! Beats, a single tempo, a tempo curve, metrical folding and constant-tempo sections.

use super::onset::{
    global_bpm, hop_samples, normalise, onset_envelope, track_beats, window_samples,
};
use super::{DEFAULT_BPM, TempoPoint, TempoSegment, lround, median};

/// Estimated beat times (seconds). Empty if the audio is too short or has no clear pulse.
pub fn detect_beats(
    x: &[f32],
    sr: f64,
    min_bpm: f64,
    max_bpm: f64,
    on_progress: &mut dyn FnMut(f64),
) -> Vec<f64> {
    if sr <= 0.0 || x.len() < 4 * window_samples(sr) || max_bpm <= min_bpm {
        return Vec::new();
    }
    let mut onset = onset_envelope(x, sr, on_progress);
    if onset.len() < 16 {
        return Vec::new();
    }
    normalise(&mut onset);
    let frame_rate = sr / hop_samples(sr) as f64;
    let bpm = global_bpm(&onset, frame_rate, min_bpm, max_bpm);
    if bpm <= 0.0 {
        return Vec::new();
    }
    let tau = 60.0 * frame_rate / bpm; // target beat period, in frames
    track_beats(&onset, tau, 20.0)
        .iter()
        .map(|&f| f as f64 / frame_rate)
        .collect()
}

/// A single (median) tempo in BPM, or 0 if none.
pub fn detect_tempo(x: &[f32], sr: f64, min_bpm: f64, max_bpm: f64) -> f64 {
    let beats = detect_beats(x, sr, min_bpm, max_bpm, &mut |_| {});
    if beats.len() < 2 {
        return 0.0;
    }
    let ioi: Vec<f64> = beats.windows(2).map(|w| w[1] - w[0]).collect();
    let med = median(&ioi);
    if med > 0.0 { 60.0 / med } else { 0.0 }
}

/// A time-varying tempo curve (ramp points from beat 0) tracking accelerando and ritardando.
/// Always at least one point.
pub fn detect_tempo_curve(x: &[f32], sr: f64, min_bpm: f64, max_bpm: f64) -> Vec<TempoPoint> {
    let beats = detect_beats(x, sr, min_bpm, max_bpm, &mut |_| {});
    if beats.len() < 4 {
        let g = detect_tempo(x, sr, min_bpm, max_bpm);
        return vec![TempoPoint {
            beat: 0.0,
            bpm: if g > 0.0 { g } else { DEFAULT_BPM },
            ramp: true,
        }];
    }
    // The instantaneous tempo per beat.
    let mut bpm: Vec<f64> = beats.windows(2).map(|w| 60.0 / (w[1] - w[0])).collect();
    let m = bpm.len();
    // Sparse passages (an intro) often track a metrical SUB-level (1/2, 2/3, 3/4 of the beat) rather
    // than a real tempo change: fold each local estimate towards the whole-clip tempo by the nearest
    // common metrical ratio (within 6%), so metrical jumps collapse but a genuine smooth accelerando
    // (not a clean ratio) varies.
    let global = detect_tempo(x, sr, min_bpm, max_bpm);
    if global > 0.0 {
        const RATIOS: [f64; 7] = [0.5, 2.0 / 3.0, 0.75, 1.0, 4.0 / 3.0, 1.5, 2.0];
        for v in &mut bpm {
            let rel = *v / global;
            if let Some(r) = RATIOS.iter().find(|&&r| (rel - r).abs() < 0.06) {
                *v /= r;
            }
        }
    }
    // Wider (7-tap) moving-median smoothing.
    let smooth: Vec<f64> = (0..m)
        .map(|i| median(&bpm[i.saturating_sub(3)..(i + 4).min(m)]))
        .collect();
    // Steady or varying: without a sustained directional trend between the first and last third it
    // is beat-tracking jitter (typical of a steady song, especially vocals) -> one tempo.
    let median_of = |lo: usize, hi: usize| {
        if hi > lo {
            median(&smooth[lo..hi])
        } else {
            0.0
        }
    };
    let third = m / 3;
    let trend = if third >= 2 {
        median_of(m - third, m) - median_of(0, third)
    } else {
        0.0
    };
    if trend.abs() < 5.0 {
        return vec![TempoPoint {
            beat: 0.0,
            bpm: if global > 0.0 {
                global
            } else {
                median_of(0, m)
            },
            ramp: true,
        }];
    }
    // Ramp points at musical beats (beat i = the i-th detected beat): one per > 3 BPM sustained change.
    let mut pts = vec![TempoPoint {
        beat: 0.0,
        bpm: smooth[0],
        ramp: true,
    }];
    let mut last = smooth[0];
    for (i, &s) in smooth.iter().enumerate().skip(1) {
        if (s - last).abs() > 3.0 || i == m - 1 {
            pts.push(TempoPoint {
                beat: i as f64,
                bpm: s,
                ramp: true,
            });
            last = s;
            if pts.len() >= 64 {
                break;
            }
        }
    }
    pts
}

/// Refine a rough section tempo to sub-hop precision. Autocorrelation is capped by the onset-hop
/// resolution (~1 BPM per hop near 77 BPM), so it cannot tell 76.7 from 77.1; a straight-line fit
/// through the section's beat times averages that quantisation (and human jitter) out. The fit is
/// ROBUST: beats far from their predicted grid line are discarded and the line re-fit, so a handful
/// of bad beats cannot drag the slope (a naive fit read 77.6 where the robust one reads 76.67). The
/// edges are trimmed to skip the transition; falls back to `rough` when there are too few clean
/// beats or the fit drifts implausibly far -- it never makes a rough estimate worse.
fn refine_section_tempo(x: &[f32], sr: f64, t0: f64, t1: f64, rough: f64) -> f64 {
    if rough <= 0.0 {
        return rough;
    }
    let (a, b) = (t0 + 3.0, t1 - 3.0);
    if b - a < 10.0 {
        return rough;
    }
    let sa = ((a * sr) as i64).max(0) as usize;
    let sb = ((b * sr) as i64).min(x.len() as i64) as usize;
    if sb <= sa || sb - sa < 4 * window_samples(sr) {
        return rough;
    }
    let beats = detect_beats(&x[sa..sb], sr, rough * 0.6, rough * 1.6, &mut |_| {});
    if beats.len() < 12 {
        return rough;
    }
    let iois: Vec<f64> = beats.windows(2).map(|w| w[1] - w[0]).collect();
    // The seed is the median IOI, which is a whole number of onset frames: up to half a frame off
    // the true period (True Faith: 0.5106 s against 0.5128). Assigning every beat its index from the
    // section start with that seed lets the error accumulate -- a whole beat after ~250 beats -- so
    // the indices slip, the misfits are thrown out as outliers, and the fit converges on the seed:
    // 117.53 BPM from beats whose own span says 117.04. So the fit GROWS: it starts on the first 32
    // beats, where the seed's drift is still a fraction of the outlier margin, and doubles the
    // stretch it fits each time, every pass seeded by the last one's more precise slope.
    let (mut slope, mut intercept) = (median(&iois), beats[0]); // seconds per beat
    let mut kept = 0;
    let mut reach = 32usize;
    loop {
        let stretch = &beats[..reach.min(beats.len())];
        for _ in 0..8 {
            // Iteratively reweighted: assign beat indices, drop outliers, re-fit.
            let (mut sx, mut sy, mut sxx, mut sxy, mut m) = (0.0, 0.0, 0.0, 0.0, 0);
            for &t in stretch {
                let ix = ((t - intercept) / slope).round();
                if (t - (slope * ix + intercept)).abs() > 0.2 * slope {
                    continue; // more than a fifth of a beat off its grid line: an outlier
                }
                sx += ix;
                sy += t;
                sxx += ix * ix;
                sxy += ix * t;
                m += 1;
            }
            let denom = m as f64 * sxx - sx * sx;
            if m < 8 || denom == 0.0 {
                return rough;
            }
            slope = (m as f64 * sxy - sx * sy) / denom;
            intercept = (sy - slope * sx) / m as f64;
            kept = m;
        }
        if reach >= beats.len() {
            break;
        }
        reach *= 2;
    }
    if slope <= 0.0 || kept < 8 {
        return rough;
    }
    let bpm = 60.0 / slope;
    if (bpm - rough).abs() <= 0.06 * rough {
        bpm
    } else {
        rough
    }
}

/// The metrical relatives a tempo can be mistaken for: itself, its dotted 3:2, its octave, its triple.
const METRICAL_RATIOS: [f64; 4] = [1.0, 1.5, 2.0, 3.0];

/// The slower readings of the same beat a window can land on: its 2:3 (globalBpm's 3:2 demotion
/// stepping down one level too far in a sparse passage) and its half.
const SLOWER_RATIOS: [f64; 2] = [2.0 / 3.0, 0.5];

/// Fold `tempo` onto `base` when it is a simple metrical multiple {1, 3/2, 2, 3} of it (the same
/// beat felt at another level); otherwise return it unchanged.
pub fn fold_to_metrical_base(tempo: f64, base: f64, rel_tol: f64) -> f64 {
    if base <= 0.0 {
        return tempo;
    }
    if METRICAL_RATIOS
        .iter()
        .chain(&SLOWER_RATIOS)
        .any(|r| (tempo - base * r).abs() <= rel_tol * (base * r))
    {
        base
    } else {
        tempo
    }
}

/// The base metrical level of a set of tempos: the slowest tempo (>= ~55 BPM) whose simple multiples
/// {1, 3/2, 2, 3} explain the most total weight -- so the dotted 3:2 level is never chosen as the
/// base. `weights` may be empty (each tempo counts 1). 0 for no tempos.
pub fn metrical_base(tempos: &[f64], weights: &[f64], rel_tol: f64) -> f64 {
    let w = |i: usize| weights.get(i).copied().unwrap_or(1.0);
    let (mut best_base, mut best_score) = (0.0, -1.0);
    for &t in tempos {
        for r in METRICAL_RATIOS {
            let cand = t / r;
            if cand < 55.0 {
                continue; // do not fold down into an implausibly slow base
            }
            let (mut score, mut w_base, mut w_sum, mut at_base) = (0.0, 0.0, 0.0, 0.0);
            for (j, &tj) in tempos.iter().enumerate() {
                if let Some(rr) = METRICAL_RATIOS
                    .iter()
                    .find(|&&rr| (tj - cand * rr).abs() <= rel_tol * (cand * rr))
                {
                    let ww = w(j);
                    score += ww;
                    w_base += (tj / rr) * ww; // the base this tempo implies
                    w_sum += ww;
                    if *rr == 1.0 {
                        at_base += ww; // real support AT the base level
                    }
                }
            }
            // A PHANTOM base -- supported only by 3/2 and 2 relatives with nothing at it (a real 87.5
            // would "fold" to 58.3 as its 3:2) -- is refused: a true base is an actual tempo cluster.
            if at_base < 0.2 * score {
                continue;
            }
            if score > best_score {
                best_score = score;
                best_base = if w_sum > 0.0 { w_base / w_sum } else { cand };
            }
        }
    }
    best_base
}

/// Segment a whole clip into piecewise-constant tempo sections -- songs whose parts run at different
/// tempos (a slow verse, a faster chorus). At least one section, the first at t = 0; empty only when
/// no tempo is found at all.
pub fn detect_tempo_segments(
    x: &[f32],
    sr: f64,
    min_bpm: f64,
    max_bpm: f64,
    on_progress: &mut dyn FnMut(f64),
) -> Vec<TempoSegment> {
    if sr <= 0.0 || x.len() < 4 * window_samples(sr) || max_bpm <= min_bpm {
        return Vec::new();
    }
    let whole = |x: &[f32]| {
        let g = detect_tempo(x, sr, min_bpm, max_bpm);
        if g > 0.0 {
            vec![TempoSegment {
                start_time: 0.0,
                bpm: g,
            }]
        } else {
            Vec::new()
        }
    };
    let mut onset = onset_envelope(x, sr, on_progress);
    if onset.len() < 64 {
        return whole(x);
    }
    normalise(&mut onset);
    let frame_rate = sr / hop_samples(sr) as f64;
    let total = onset.len() as i64;
    let win_f = lround(12.0 * frame_rate).max(16); // ~12 s analysis window
    let hop_f = lround(2.0 * frame_rate).max(1); // ~2 s hop: the boundary resolution

    // 1) A local tempo per window, on the one envelope.
    let (mut times, mut bpms) = (Vec::new(), Vec::new());
    let mut s = 0;
    while s + win_f <= total {
        let bpm = global_bpm(
            &onset[s as usize..(s + win_f) as usize],
            frame_rate,
            min_bpm,
            max_bpm,
        );
        if bpm > 0.0 {
            times.push((s + win_f / 2) as f64 / frame_rate);
            bpms.push(bpm);
        }
        s += hop_f;
    }
    if bpms.is_empty() {
        return whole(x);
    }

    // 1b) Metrical-level commitment: on ambiguous material the per-window tempo flips between a base
    //     and its octave and 3:2 relatives (75 <-> 112 <-> 150), which would split the song into
    //     spurious sections. Fold every window that is a simple multiple of the dominant base onto
    //     it. A no-op for one level and for unrelated tempos (87.5 and 77 do not fold into each other).
    let base = metrical_base(&bpms, &[], 0.06);
    if base > 0.0 {
        for b in &mut bpms {
            *b = fold_to_metrical_base(*b, base, 0.06);
        }
    }

    // 2) 5-tap median: removes single-window blips at section boundaries.
    let w = bpms.len();
    let sm: Vec<f64> = (0..w)
        .map(|i| median(&bpms[i.saturating_sub(2)..(i + 3).min(w)]))
        .collect();

    // 3) Merge consecutive windows whose tempo matches (within 6%) into segments.
    const REL_TOL: f64 = 0.06;
    let mut segs: Vec<TempoSegment> = Vec::new();
    for i in 0..w {
        if segs
            .last()
            .is_none_or(|l| (sm[i] - l.bpm).abs() / l.bpm > REL_TOL)
        {
            let start_time = if i == 0 {
                0.0
            } else {
                0.5 * (times[i] + times[i - 1])
            };
            segs.push(TempoSegment {
                start_time,
                bpm: sm[i],
            });
        }
    }

    // 4) Drop too-short sections (< 12 s: boundary transients), then re-merge matching neighbours.
    let clip_dur = x.len() as f64 / sr;
    loop {
        if segs.len() <= 1 {
            break;
        }
        let dur = |k: usize, segs: &[TempoSegment]| {
            segs.get(k + 1).map_or(clip_dur, |n| n.start_time) - segs[k].start_time
        };
        match (0..segs.len()).find(|&k| dur(k, &segs) < 12.0) {
            Some(k) => {
                segs.remove(k);
            }
            None => break,
        }
    }
    for k in (1..segs.len()).rev() {
        if (segs[k].bpm - segs[k - 1].bpm).abs() / segs[k - 1].bpm < REL_TOL {
            segs.remove(k);
        }
    }

    // 5) Refine each internal boundary: the coarse one is only window-accurate (a 12 s window sees a
    //    change early). Slide it +-8 s and pick the split where the PREVIOUS section's tempo best
    //    explains the audio just before it and the NEXT one's just after it (comb strength at each
    //    section's period, normalised by energy).
    let comb_strength = |a: i64, b: i64, tempo: f64| -> f64 {
        let l = lround(60.0 * frame_rate / tempo);
        if l < 1 || b - a < 3 * l + 1 {
            return 0.0;
        }
        let (a, b, l) = (a as usize, b as usize, l as usize);
        let lag = |k: usize| {
            (a..b.saturating_sub(k * l))
                .map(|t| onset[t] as f64 * onset[t + k * l] as f64)
                .sum::<f64>()
        };
        let e: f64 = (a..b).map(|t| onset[t] as f64 * onset[t] as f64).sum();
        if e > 0.0 {
            (lag(1) + 0.5 * lag(2) + 0.34 * lag(3)) / e
        } else {
            0.0
        }
    };
    let wf = lround(6.0 * frame_rate).max(8); // 6 s side windows
    let search_f = lround(8.0 * frame_rate); // +-8 s
    let step_f = lround(0.1 * frame_rate).max(1); // 0.1 s steps
    for i in 1..segs.len() {
        let bf = lround(segs[i].start_time * frame_rate);
        let (tl, tr) = (segs[i - 1].bpm, segs[i].bpm);
        let (mut best_s, mut best_score) = (bf, -1.0);
        let mut s = wf.max(bf - search_f);
        while s <= (total - wf).min(bf + search_f) {
            let sc = comb_strength(s - wf, s, tl) + comb_strength(s, s + wf, tr);
            if sc > best_score {
                (best_score, best_s) = (sc, s);
            }
            s += step_f;
        }
        segs[i].start_time = best_s as f64 / frame_rate;
    }

    // 6) Each section's tempo to sub-hop precision (see refine_section_tempo).
    for i in 0..segs.len() {
        let t1 = segs.get(i + 1).map_or(clip_dur, |n| n.start_time);
        segs[i].bpm = refine_section_tempo(x, sr, segs[i].start_time, t1, segs[i].bpm);
    }
    if let Some(first) = segs.first_mut() {
        first.start_time = 0.0; // the first section always anchors the clip start
    }
    segs
}
