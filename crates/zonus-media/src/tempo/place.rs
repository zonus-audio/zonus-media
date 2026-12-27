//! Phase-correcting a section boundary against the audio, and placing the sections on the bar grid.

use super::onset::{hop_samples, normalise, onset_envelope, pick_onset_peak_near, window_samples};
use super::{Bars, TempoPoint, TempoSegment};

/// One point of a refined boundary, in seconds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TransitionPoint {
    pub time: f64,
    pub bpm: f64,
    pub ramp: bool,
}

/// A phase-corrected tempo change at a section boundary: one or two points, the last always landing
/// at the tempo after.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct TempoTransition {
    pub points: Vec<TransitionPoint>,
}

/// Refine a section boundary with REAL locally detected beats instead of tempo-map arithmetic: the
/// boundary from `detect_tempo_segments` is only accurate to a window or hop step, so this finds the
/// actual nearby onset and lands the change there. If the onset before it shows a plausible one-beat
/// dip -- its own measured tempo meaningfully off `bpm_before`, moved towards `bpm_after` -- it is
/// kept as a short ramp point (how a person hand-authors a brief rit before a tempo change);
/// otherwise this is a plain corrected jump. Falls back to one point at `boundary` (unphased) when
/// the local audio is too short.
pub fn refine_tempo_transition(
    x: &[f32],
    sr: f64,
    boundary: f64,
    bpm_before: f64,
    bpm_after: f64,
) -> TempoTransition {
    let fallback = || TempoTransition {
        points: vec![TransitionPoint {
            time: boundary,
            bpm: bpm_after,
            ramp: false,
        }],
    };
    let wa = (((boundary - 12.0) * sr) as i64).max(0);
    let wb = (((boundary + 12.0) * sr) as i64).min(x.len() as i64);
    if sr <= 0.0 || wb - wa < 4 * window_samples(sr) as i64 {
        return fallback();
    }
    let mut onset = onset_envelope(&x[wa as usize..wb as usize], sr, &mut |_| {});
    if onset.len() < 16 {
        return fallback();
    }
    normalise(&mut onset);
    let frame_rate = sr / hop_samples(sr) as f64;
    let window_start = wa as f64 / sr;

    // The anchor: the real onset nearest the naive boundary, within +-0.4 of an old-tempo beat.
    let beat_before = 60.0 / bpm_before;
    let anchor = pick_onset_peak_near(
        &onset,
        frame_rate,
        window_start,
        boundary,
        0.4 * beat_before,
    );

    // A one-beat dip candidate: the real onset before the anchor, searched widely BEHIND it (up to
    // ~2.2 old beats), since a genuine dip is by definition an unusually long gap. Kept only if it
    // moved meaningfully off the old tempo, in the transition's own DIRECTION (a real dip can
    // overshoot past the new tempo -- braking to 47 BPM before settling at 77 -- while a spurious
    // onset moves the other way), is not already the new tempo, and is a plausible tempo at all.
    let prev = pick_onset_peak_near(
        &onset,
        frame_rate,
        window_start,
        anchor - 1.1 * beat_before,
        1.1 * beat_before,
    );
    let dip_ioi = anchor - prev;
    if dip_ioi > 0.3 * beat_before {
        let cand = 60.0 / dip_ioi;
        let moved_off_old = (cand - bpm_before).abs() > 0.10 * bpm_before;
        let right_direction = if bpm_after < bpm_before {
            cand < bpm_before
        } else {
            cand > bpm_before
        };
        let not_already_new = (cand - bpm_after).abs() > 0.03 * bpm_after;
        let plausible = cand > 20.0 && cand < 300.0;
        if moved_off_old && right_direction && not_already_new && plausible {
            return TempoTransition {
                points: vec![
                    TransitionPoint {
                        time: prev,
                        bpm: cand,
                        ramp: true,
                    }, // the measured dip, ramped into
                    TransitionPoint {
                        time: anchor,
                        bpm: bpm_after,
                        ramp: false,
                    }, // then the section's tempo
                ],
            };
        }
    }
    TempoTransition {
        points: vec![TransitionPoint {
            time: anchor,
            bpm: bpm_after,
            ramp: false,
        }],
    }
}

/// Build the tempo-map points from the sections and their phase-corrected transitions: pure grid
/// placement, no audio. Handles a leading pause (the insertion bar spans the pause, and the music
/// steps in on the next downbeat), the first section's anchor, each later boundary as a bar-snapped
/// JUMP, and a one-beat ritardando dip placed relative to that snapped downbeat (hold the section
/// tempo until the stretched beat begins, ramp down to bottom out AT the downbeat) rather than from
/// its own drift-accumulated time.
///
/// `clip_start_beat` is the clip's start on the project grid; `lead_sec` the leading pause in
/// seconds (0 = none). The first point is the clip's start -- after a pause, the start of the bar the
/// pause fills -- and nothing comes before it. `transitions[i]` refines the boundary INTO
/// `segments[i + 1]`; a missing one is a plain bar-snapped jump.
pub fn build_tempo_map(
    clip_start_beat: f64,
    lead_sec: f64,
    segments: &[TempoSegment],
    transitions: &[TempoTransition],
    meter: &dyn Bars,
) -> Vec<TempoPoint> {
    let mut pts = Vec::new();
    let Some(first) = segments.first() else {
        return pts;
    };
    let t0 = first.bpm;
    let beat_sec = if t0 > 0.0 { 60.0 / t0 } else { 0.0 };
    let has_pause = beat_sec > 0.0 && lead_sec > 0.75 * beat_sec; // a real lead-in, over 3/4 of a beat

    let (mut music_beat, mut music_time) = (clip_start_beat, 0.0);
    if has_pause {
        let insert_bar = meter.bar_for_beat(clip_start_beat);
        let bar_start = meter.bar_start_beat(insert_bar);
        music_beat = meter.bar_start_beat(insert_bar + 1);
        let lead_bpm = if lead_sec > 0.0 {
            (music_beat - bar_start) * 60.0 / lead_sec
        } else {
            t0
        };
        pts.push(TempoPoint {
            beat: bar_start,
            bpm: lead_bpm,
            ramp: true,
        });
        music_time = lead_sec;
    }
    // After a pause: JUMP onto the music; otherwise the plain anchor.
    pts.push(TempoPoint {
        beat: music_beat,
        bpm: t0,
        ramp: !has_pause,
    });
    let (mut prev_time, mut prev_beat, mut prev_bpm) = (music_time, music_beat, t0);

    let snap_to_bar = |beat: f64| {
        let bar = meter.bar_for_beat(beat);
        let (lo, hi) = (meter.bar_start_beat(bar), meter.bar_start_beat(bar + 1));
        if beat - lo <= hi - beat { lo } else { hi }
    };
    for (i, seg) in segments.iter().enumerate().skip(1) {
        let tr = match transitions.get(i - 1) {
            Some(t) if !t.points.is_empty() => t.clone(),
            _ => TempoTransition {
                points: vec![TransitionPoint {
                    time: seg.start_time,
                    bpm: seg.bpm,
                    ramp: false,
                }],
            },
        };
        // A one-beat ritardando dip (a leading ramp point and the section jump). Placed RELATIVE to the
        // bar-snapped landing: over ~160 verse beats the constant-tempo grid drifts ~1 beat, so the
        // dip's own time would land a whole beat early.
        let is_dip = tr.points.len() == 2 && tr.points[0].ramp && !tr.points[1].ramp;
        if is_dip {
            let land = tr.points[1];
            let mut land_beat = snap_to_bar(prev_beat + (land.time - prev_time) * prev_bpm / 60.0);
            if land_beat <= prev_beat + 1.0 {
                land_beat = meter.bar_start_beat(meter.bar_for_beat(prev_beat) + 1);
            }
            let mut hold_beat = prev_beat + (tr.points[0].time - prev_time) * prev_bpm / 60.0; // dip onset
            let dip_beat = land_beat - 0.02; // the ritardando bottoms out right at the downbeat
            if hold_beat > dip_beat - 0.25 {
                hold_beat = dip_beat - 1.0; // at least about a beat of ramp
            }
            if hold_beat > prev_beat + 0.01 {
                pts.push(TempoPoint {
                    beat: hold_beat,
                    bpm: prev_bpm,
                    ramp: false,
                }); // hold until the dip
            }
            pts.push(TempoPoint {
                beat: dip_beat,
                bpm: tr.points[0].bpm,
                ramp: true,
            }); // ramp into the downbeat
            pts.push(TempoPoint {
                beat: land_beat,
                bpm: land.bpm,
                ramp: false,
            }); // the jump, on the bar line
            (prev_time, prev_beat, prev_bpm) = (land.time, land_beat, land.bpm);
            continue;
        }
        let last = tr.points.len() - 1;
        for (k, p) in tr.points.iter().enumerate() {
            let mut beat = prev_beat + (p.time - prev_time) * prev_bpm / 60.0;
            if k == last {
                beat = snap_to_bar(beat);
            }
            if beat <= prev_beat {
                beat = if k == last {
                    meter.bar_start_beat(meter.bar_for_beat(prev_beat) + 1)
                } else {
                    prev_beat + 0.01
                };
            }
            pts.push(TempoPoint {
                beat,
                bpm: p.bpm,
                ramp: p.ramp,
            });
            (prev_time, prev_beat, prev_bpm) = (p.time, beat, p.bpm);
        }
    }
    pts
}
