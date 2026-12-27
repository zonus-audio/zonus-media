//! Meter, beat-slip repair, the beat-following grid and bar detection.

use super::detect::detect_beats;
use super::onset::{Stft, normalise, onset_envelope};
use super::{TempoPoint, lround, median};
use std::f64::consts::PI;

/// Beats per bar: 3 (triple) or 4 (duple/quadruple). Beats are found at `base_bpm` (pass the
/// DETECTED tempo: the raw detector's 120 BPM prior can lock a wrong octave), a bass-band (~150 Hz)
/// accent is taken per beat (the downbeat carries the kick and the bass), and that accent's
/// beat-level autocorrelation at lag 3 against lag 4 decides it. 4 when the audio is too short or
/// the pulse too weak; 3 only on a clear margin.
pub fn detect_meter_numerator(mono: &[f32], sr: f64, base_bpm: f64) -> i32 {
    if mono.is_empty() || sr <= 0.0 || base_bpm <= 0.0 {
        return 4;
    }
    let win = mono.len().min((240.0 * sr) as usize); // up to ~4 min: many chunks to vote over
    let beats = detect_beats(
        &mono[..win],
        sr,
        base_bpm * 0.7,
        base_bpm * 1.4,
        &mut |_| {},
    );
    if beats.len() < 12 {
        return 4;
    }
    let lp = low_pass_150(&mono[..win], sr);
    let raw: Vec<f64> = beats
        .windows(2)
        .map(|w| {
            let (a, b) = ((w[0] * sr) as usize, ((w[1] * sr) as usize).min(win));
            lp[a.min(b)..b].iter().map(|&v| v as f64 * v as f64).sum()
        })
        .collect();
    if raw.len() < 24 {
        return 4;
    }
    // Vote over ~40-beat chunks (10-13 bars each) instead of one global correlation: one ACF over the
    // whole song lets the LOUDEST section dominate -- the same track read 3/4 over 90 s and 4/4 over
    // 120 s. Each chunk is mean-subtracted locally and votes by its own accent ACF; the majority wins.
    const CHUNK: usize = 40;
    let (mut votes3, mut votes4) = (0, 0);
    let mut c = 0;
    while c + 24 <= raw.len() {
        let e = raw.len().min(c + CHUNK);
        let m = raw[c..e].iter().sum::<f64>() / (e - c) as f64;
        let lacf = |lag: usize| {
            let den: f64 = raw[c..e].iter().map(|v| (v - m) * (v - m)).sum();
            let num: f64 = (c..e.saturating_sub(lag))
                .map(|i| (raw[i] - m) * (raw[i + lag] - m))
                .sum();
            if den > 0.0 { num / den } else { 0.0 }
        };
        if lacf(3) > lacf(4) + 0.03 {
            votes3 += 1; // triple only on a clear margin
        } else {
            votes4 += 1;
        }
        c += CHUNK;
    }
    if votes3 > votes4 { 3 } else { 4 }
}

/// A one-pole ~150 Hz low-pass: the bass band the downbeat accent is read in.
fn low_pass_150(x: &[f32], sr: f64) -> Vec<f32> {
    let alpha = 2.0 * PI * 150.0 / sr;
    let mut y = 0.0f64;
    x.iter()
        .map(|&v| {
            y += alpha * (v as f64 - y);
            y as f32
        })
        .collect()
}

/// The nearest integer, half to even.
fn round_to_int(x: f64) -> i64 {
    x.round_ties_even() as i64
}

/// Repair metrical-level slips in a beat list whose level is already committed (a tight hint range).
///
/// The DP tracker can lock onto a 4:3 sub-pulse (dotted-eighth syncopation read as beats: runs of
/// ~0.75x IOIs that inflate the bar tempo by 4/3) or onto the OFF-beats (a half-beat phase shift
/// entered and left via ~1.5x gaps) -- both impossible as rubato under the committed level, and both
/// add or shift beats, breaking the downbeat phase for the rest of the song. A stretch of implausible
/// IOIs is rebuilt by EVEN subdivision (n = round(span / local clean period)) between the nearest
/// provably on-grid anchors -- beats flanked by TWO consecutive clean IOIs, since a shifted stretch can
/// contain good-sized gaps on the wrong grid. A lone odd IOI is subdivided only when it is a
/// near-integer hole (a missed beat, ~2.0x); a lone ~1.8x ritardando or ~0.7x push is music. Genuine
/// rubato (0.87-1.35x the median) is untouched.
pub fn repair_beat_slips(beats: Vec<f64>) -> Vec<f64> {
    if beats.len() < 8 {
        return beats;
    }
    let n = beats.len() - 1; // IOI count; IOI i connects beats i and i + 1
    let io: Vec<f64> = beats.windows(2).map(|w| w[1] - w[0]).collect();
    let m = median(&io); // the committed pulse period
    if m <= 0.0 {
        return beats;
    }
    let good = |i: i64| {
        i >= 0 && (i as usize) < n && io[i as usize] >= 0.87 * m && io[i as usize] <= 1.35 * m
    };

    let mut out = Vec::with_capacity(beats.len());
    out.push(beats[0]);
    let mut floor_idx = 0i64; // a region may not extend left past the previous region's right anchor
    let mut i = 0i64;
    while (i as usize) < n {
        if good(i) {
            out.push(beats[i as usize + 1]);
            i += 1;
            continue;
        }
        // The trouble region [l, r] (beat indices): l the nearest beat to the left preceded by two
        // clean IOIs, r the nearest to the right followed by two.
        let mut l = i;
        while l > floor_idx && !(good(l - 1) && good(l - 2)) {
            l -= 1;
        }
        let mut r = i + 1;
        while (r as usize) < n && !(good(r) && good(r + 1)) {
            r += 1;
        }
        // The context period: the clean IOIs just outside the region (fallback: the global median).
        let mut ctx = Vec::new();
        let mut j = l - 1;
        while j >= 0 && good(j) && ctx.len() < 8 {
            ctx.push(io[j as usize]);
            j -= 1;
        }
        let mut j = r;
        while (j as usize) < n && good(j) && ctx.len() < 16 {
            ctx.push(io[j as usize]);
            j += 1;
        }
        let mc = if ctx.is_empty() { m } else { median(&ctx) };

        let (t0, t1) = (beats[l as usize], beats[r as usize]);
        let n_ioi = r - l;
        let k = lround((t1 - t0) / mc).max(1); // the best whole-beat fit
        let mut rebuild = t1 > t0 + 1e-9 && k <= 4 * n_ioi + 8; // never explode a sparse stretch
        if n_ioi == 1 {
            let ratio = io[l as usize] / mc;
            rebuild = rebuild && ratio > 1.55 && (ratio - round_to_int(ratio) as f64).abs() < 0.12;
        }
        while out.len() > 1 && *out.last().expect("not empty") > t0 + 1e-9 {
            out.pop(); // drop beats already emitted inside (l, i]
        }
        if rebuild {
            out.extend((1..=k).map(|q| t0 + (t1 - t0) * q as f64 / k as f64));
        } else {
            out.extend_from_slice(&beats[l as usize + 1..=r as usize]); // the stretch as it is
        }
        floor_idx = r;
        i = r;
    }
    out
}

/// Beats near `hint_bpm` with spurious extra beats dropped (a gap under 0.6 of the median is a double
/// onset; a beat is never INSERTED here, since a false insert shifts the grid) and slips repaired.
fn clean_beats(
    mono: &[f32],
    sr: f64,
    lo: f64,
    hi: f64,
    on_progress: &mut dyn FnMut(f64),
) -> Option<Vec<f64>> {
    let raw = detect_beats(mono, sr, lo, hi, on_progress);
    if raw.len() < 8 {
        return None;
    }
    let gaps: Vec<f64> = raw.windows(2).map(|w| w[1] - w[0]).collect();
    let med = median(&gaps);
    if med <= 0.0 {
        return None;
    }
    let mut beats = vec![raw[0]];
    for &t in &raw[1..] {
        if t - beats.last().expect("not empty") >= 0.6 * med {
            beats.push(t);
        }
    }
    Some(repair_beat_slips(beats))
}

/// A beat-FOLLOWING tempo map: one JUMP point per detected beat, its tempo from the interval to the
/// next, so the grid tracks a rubato performance and `beat_to_time` reproduces the beat times
/// exactly. Beats are found near `hint_bpm` (the metrical level is otherwise ambiguous). The first
/// point is the first beat, at `clip_start_beat`. Empty when too few clean beats.
pub fn detect_beat_grid(
    mono: &[f32],
    sr: f64,
    hint_bpm: f64,
    clip_start_beat: f64,
    on_progress: &mut dyn FnMut(f64),
) -> Vec<TempoPoint> {
    if mono.is_empty() || sr <= 0.0 || hint_bpm <= 0.0 {
        return Vec::new();
    }
    let Some(beats) = clean_beats(mono, sr, hint_bpm * 0.7, hint_bpm * 1.4, on_progress) else {
        return Vec::new();
    };
    if beats.len() < 4 {
        return Vec::new();
    }
    let ioi: Vec<f64> = beats.windows(2).map(|w| w[1] - w[0]).collect();
    (0..beats.len())
        .map(|k| TempoPoint {
            beat: clip_start_beat + k as f64,
            bpm: 60.0 / ioi[k.min(ioi.len() - 1)],
            ramp: false,
        })
        .collect()
}

/// Bars: downbeats, the meter used, and a per-BAR tempo map (a jump anchor at each downbeat).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct BarGrid {
    pub downbeats: Vec<f64>,
    pub meter: usize,
    pub points: Vec<TempoPoint>,
}

/// Bar and downbeat detection with a per-BAR tempo map: beats near
/// `hint_bpm` -> a per-beat downbeat likelihood from beat-synchronous cues (onset accent, bass-band
/// energy, the spectral change between beats) -> a fixed-meter phase pick: the meter is the single
/// `candidate_meters` entry (the user's), or `detect_meter_numerator` among several; the phase is the
/// offset whose every meter-th beats best match the likelihood (`downbeat_hint` pins it instead).
/// Every bar holds exactly `meter` beats, so the anchors cannot drift (a Viterbi that let bars vary
/// was tried and dropped). Empty when too few beats.
pub fn detect_bars(
    mono: &[f32],
    sr: f64,
    hint_bpm: f64,
    clip_start_beat: f64,
    candidate_meters: &[usize],
    downbeat_hint: Option<f64>,
    on_progress: &mut dyn FnMut(f64),
) -> BarGrid {
    let mut out = BarGrid {
        meter: 4,
        ..Default::default()
    };
    if mono.is_empty() || sr <= 0.0 || hint_bpm <= 0.0 || candidate_meters.is_empty() {
        return out;
    }
    // 1) Beats at the hint level, in a TIGHT +-15% range: over a long multi-tempo song a wide range
    //    lets the 120 BPM prior lock a wrong level (Track4's 87.5 drifted to 112 at +-40%).
    let Some(beats) = clean_beats(mono, sr, hint_bpm * 0.85, hint_bpm * 1.15, on_progress) else {
        return out;
    };
    let nb = beats.len();
    if nb < 6 {
        return out;
    }

    // 2) The per-beat downbeat likelihood from three beat-synchronous cues.
    let mut onset = onset_envelope(mono, sr, &mut |_| {});
    normalise(&mut onset);
    let stft = Stft::new(sr);
    let k_cut = (stft.fft_n / 2).min(lround(2_800.0 / sr * stft.fft_n as f64) as usize); // ~2.8 kHz band
    let mut accent = vec![0.0f64; nb];
    let mut spec = vec![vec![0.0f64; k_cut + 1]; nb];
    stft.for_each(mono, |fi, pos, bins| {
        let tc = (pos as f64 + stft.win_n as f64 / 2.0) / sr; // the frame's centre
        let bi = (beats.partition_point(|&b| b <= tc) as i64 - 1).clamp(0, nb as i64 - 1) as usize;
        if let Some(&o) = onset.get(fi) {
            accent[bi] += o as f64;
        }
        for (s, c) in spec[bi].iter_mut().zip(&bins[..=k_cut]) {
            *s += c.re.hypot(c.im) as f64;
        }
    });
    for s in &mut spec {
        let sum: f64 = s.iter().sum();
        if sum > 0.0 {
            s.iter_mut().for_each(|v| *v /= sum);
        }
    }
    // The spectral change: Jensen-Shannon divergence between successive beat spectra.
    let js = |p: &[f64], q: &[f64]| {
        let eps = 1e-12;
        p.iter()
            .zip(q)
            .map(|(&p, &q)| {
                let (p, q) = (p + eps, q + eps);
                let m = 0.5 * (p + q);
                0.5 * p * (p / m).ln() + 0.5 * q * (q / m).ln()
            })
            .sum::<f64>()
    };
    let mut change = vec![0.0f64; nb];
    for i in 1..nb {
        change[i] = js(&spec[i], &spec[i - 1]);
    }
    // The bass-band energy per beat: the kick and the bass mark the downbeat.
    let lp = low_pass_150(mono, sr);
    let mut bass: Vec<f64> = (0..nb)
        .map(|i| {
            let a = ((beats[i] * sr) as i64).max(0) as usize;
            let b = if i + 1 < nb {
                (beats[i + 1] * sr) as usize
            } else {
                mono.len()
            }
            .min(mono.len());
            lp[a.min(b)..b].iter().map(|&v| v as f64 * v as f64).sum()
        })
        .collect();
    let min_max = |v: &mut Vec<f64>| {
        let (lo, hi) = v
            .iter()
            .fold((1e300f64, -1e300f64), |(lo, hi), &x| (lo.min(x), hi.max(x)));
        let r = hi - lo;
        v.iter_mut()
            .for_each(|x| *x = if r > 0.0 { (*x - lo) / r } else { 0.0 });
    };
    min_max(&mut accent);
    min_max(&mut bass);
    min_max(&mut change);
    let d: Vec<f64> = (0..nb)
        .map(|i| 0.3 * accent[i] + 0.3 * bass[i] + 0.4 * change[i])
        .collect();

    // 3) The meter -- the user's single candidate is the reliable path, since auto 3-against-4 is
    //    genuinely unreliable -- and the downbeat PHASE.
    let mut meter = if candidate_meters.len() == 1 {
        candidate_meters[0]
    } else {
        detect_meter_numerator(mono, sr, hint_bpm) as usize
    };
    if !candidate_meters.contains(&meter) {
        meter = candidate_meters[0];
    }
    let meter = meter.max(2);
    out.meter = meter;
    let offset = match downbeat_hint {
        // Align bars: the beat nearest the hint IS a downbeat (any bar works).
        Some(hint) if hint >= 0.0 => {
            let nearest = (0..nb).fold(0, |best, i| {
                if (beats[i] - hint).abs() < (beats[best] - hint).abs() {
                    i
                } else {
                    best
                }
            });
            nearest % meter
        }
        _ => {
            let mut best = (-1e300f64, 0usize);
            for o in 0..meter {
                let s: f64 = (o..nb).step_by(meter).map(|i| 2.0 * d[i] - 1.0).sum();
                if s > best.0 {
                    best = (s, o);
                }
            }
            best.1
        }
    };

    // 4) Downbeats every `meter` beats from the phase, and a per-bar tempo map: every bar spans
    //    exactly `meter` beats, so an anchor at k * meter reproduces the downbeat times exactly.
    let db: Vec<usize> = (offset..nb).step_by(meter).collect();
    out.downbeats = db.iter().map(|&i| beats[i]).collect();
    if db.len() < 2 {
        return out;
    }
    let mut bar_bpm: Vec<f64> = db
        .windows(2)
        .map(|w| {
            let dt = beats[w[1]] - beats[w[0]];
            if dt > 0.0 {
                60.0 * meter as f64 / dt
            } else {
                hint_bpm
            }
        })
        .collect();
    bar_bpm.push(*bar_bpm.last().expect("two downbeats")); // the last inherits the previous bar's tempo
    out.points = (0..db.len())
        .map(|k| TempoPoint {
            beat: clip_start_beat + (k * meter) as f64,
            bpm: bar_bpm[k],
            ramp: false,
        })
        .collect();
    out
}
