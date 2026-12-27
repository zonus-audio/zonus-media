//! Tempo, meter, beat and bar detection from audio (ported from Tests_TempoDetection), run headless
//! on synthetic click tracks, and the ground-truth recording the C++ detector was tuned on.

use std::f64::consts::PI;
use std::path::PathBuf;
use zonus_media::tempo::{
    AnalysisInput, Bars, FixedMeter, TempoPoint, TempoSegment, TempoTransition, TransitionPoint,
    analyze_clip_tempo_map, build_tempo_map, detect_bars, detect_beat_grid, detect_leading_pause,
    detect_meter_numerator, detect_tempo, detect_tempo_curve, detect_tempo_segments,
    fold_to_metrical_base, metrical_base, refine_tempo_transition, repair_beat_slips,
};

const SR: f64 = 44_100.0;

/// A short 1 kHz burst (fast attack: a clear onset) at each time.
fn clicks_at(times: &[f64], seconds: f64) -> Vec<f32> {
    let n = (SR * seconds) as usize;
    let mut x = vec![0.0f32; n];
    let len = (0.012 * SR) as usize;
    for &t in times {
        let p = (t * SR) as usize;
        for i in 0..len.min(n.saturating_sub(p)) {
            x[p + i] +=
                (1.0 - i as f32 / len as f32) * (2.0 * PI * 1_000.0 * i as f64 / SR).sin() as f32;
        }
    }
    x
}

fn clicks(bpm: f64, seconds: f64) -> Vec<f32> {
    let spb = 60.0 / bpm;
    let times: Vec<f64> = (0..)
        .map(|k| k as f64 * spb)
        .take_while(|&t| t < seconds - 1.0 / SR)
        .collect();
    clicks_at(&times, seconds)
}

/// A click on every beat over a bass thump on every `per_bar`-th one: the bass-on-the-ONE cue.
fn bar_clicks(per_bar: usize, bpm: f64, seconds: f64) -> Vec<f32> {
    let n = (SR * seconds) as usize;
    let mut x = vec![0.0f32; n];
    let spb = SR * 60.0 / bpm;
    let len = (0.04 * SR) as usize;
    let mut pos = 0.0;
    let mut beat = 0;
    while pos < (n - 1) as f64 {
        let p = pos as usize;
        for i in 0..len.min(n - p) {
            let env = 1.0 - i as f32 / len as f32;
            let mut v = 0.3 * env * (2.0 * PI * 2_000.0 * i as f64 / SR).sin() as f32;
            if beat % per_bar == 0 {
                v += 0.9 * env * (2.0 * PI * 60.0 * i as f64 / SR).sin() as f32;
            }
            x[p + i] += v;
        }
        pos += spb;
        beat += 1;
    }
    x
}

/// Seconds at `beat` of a tempo map made of JUMP points (what the beat grid and bars produce).
fn beat_to_time(points: &[TempoPoint], beat: f64) -> f64 {
    let mut t = 0.0;
    for (i, p) in points.iter().enumerate() {
        let end = points.get(i + 1).map_or(beat, |q| q.beat.min(beat));
        if end > p.beat {
            t += (end - p.beat) * 60.0 / p.bpm;
        }
        if end >= beat {
            break;
        }
    }
    t
}

#[test]
fn a_click_track_reads_its_tempo_without_octave_errors() {
    for bpm in [80.0, 100.0, 120.0, 144.0, 150.0] {
        let est = detect_tempo(&clicks(bpm, 8.0), SR, 60.0, 200.0);
        println!("{bpm} BPM -> {est:.2}");
        assert!((est - bpm).abs() < 5.0);
    }
    assert_eq!(detect_tempo(&[], SR, 60.0, 200.0), 0.0);
}

#[test]
fn a_tempo_between_lag_steps_reads_to_sub_hop_precision() {
    for bpm in [76.7, 133.3] {
        let segs = detect_tempo_segments(&clicks(bpm, 40.0), SR, 60.0, 200.0, &mut |_| {});
        println!("{bpm} -> {:?}", segs.first().map(|s| s.bpm));
        assert!(!segs.is_empty() && (segs[0].bpm - bpm).abs() < 0.2);
    }
    // A LONG steady section whose period is not a whole number of onset hops (117 BPM is 44.17 hops
    // at 44.1 kHz): the section fit, seeded with the median IOI, slipped beat indices and read 117.47.
    let segs = detect_tempo_segments(&clicks(117.0, 300.0), SR, 60.0, 200.0, &mut |_| {});
    let bpms: Vec<f64> = segs.iter().map(|s| s.bpm).collect();
    assert!(
        bpms.len() == 1 && (bpms[0] - 117.0).abs() < 0.05,
        "five minutes at 117 read as one section at 117.00: {bpms:?}"
    );
    let (mut last, mut hi, mut calls, mut ok) = (-1.0f64, 0.0f64, 0, true);
    detect_tempo_segments(&clicks(120.0, 20.0), SR, 60.0, 200.0, &mut |f| {
        calls += 1;
        ok &= (0.0..=1.0).contains(&f) && f >= last;
        last = f;
        hi = hi.max(f);
    });
    assert!(calls > 0 && ok && hi > 0.5, "{calls} calls, peak {hi}");
}

#[test]
fn a_steady_tempo_is_one_point_and_an_accelerando_a_rising_curve() {
    let curve = detect_tempo_curve(&clicks(120.0, 10.0), SR, 60.0, 200.0);
    assert!(
        curve.len() <= 3 && (curve[0].bpm - 120.0).abs() < 6.0,
        "{curve:?}"
    );

    let (t0, t1, dur) = (100.0, 140.0, 24.0);
    let mut times = Vec::new();
    let mut t = 0.0;
    while t < dur {
        times.push(t);
        t += 60.0 / (t0 + (t1 - t0) * t / dur);
    }
    let curve = detect_tempo_curve(&clicks_at(&times, dur), SR, 60.0, 200.0);
    println!(
        "accelerando: {} points, {:.1} -> {:.1}",
        curve.len(),
        curve[0].bpm,
        curve.last().unwrap().bpm
    );
    assert!(curve.len() >= 2 && curve[0].bpm < curve.last().unwrap().bpm);
    assert!(
        (curve[0].bpm - 100.0).abs() < 15.0 && (curve.last().unwrap().bpm - 140.0).abs() < 18.0
    );
}

#[test]
fn a_transition_is_phase_corrected_and_a_real_dip_is_kept() {
    let mut times = Vec::new();
    let mut t = 0.0;
    while t < 15.0 {
        times.push(t);
        t += 0.6;
    }
    let switch = t;
    while t < 25.0 {
        times.push(t);
        t += 60.0 / 130.0;
    }
    let tr = refine_tempo_transition(&clicks_at(&times, 25.0), SR, switch, 100.0, 130.0);
    assert!(tr.points.len() == 1 && !tr.points[0].ramp, "{tr:?}");
    assert!((tr.points[0].time - switch).abs() < 0.05);

    let mut times = Vec::new();
    let mut t = 0.0;
    while t < 15.0 {
        times.push(t);
        t += 0.6;
    }
    times.push(t);
    t += 60.0 / 50.0; // one beat braking to 50 BPM, past the 70 it settles at
    let after = t;
    while t < 25.0 {
        times.push(t);
        t += 60.0 / 70.0;
    }
    let tr = refine_tempo_transition(&clicks_at(&times, 25.0), SR, after, 100.0, 70.0);
    println!("dip: {tr:?}");
    assert!(tr.points.len() == 2 && tr.points[0].ramp && !tr.points[1].ramp);
    assert!((tr.points[0].bpm - 50.0).abs() < 5.0);
}

#[test]
fn the_tempo_map_is_placed_on_the_bar_grid() {
    // The measured Track4-spev-32 layout: verse 87.51, chorus 76.67, back to verse 87.50, a one-beat
    // ritardando dip (47.4) into the chorus, a ~1.33 s leading pause, the clip at the project start.
    let meter = FixedMeter::four_four();
    let segs = [
        TempoSegment {
            start_time: 0.0,
            bpm: 87.51,
        },
        TempoSegment {
            start_time: 111.2,
            bpm: 76.67,
        },
        TempoSegment {
            start_time: 212.1,
            bpm: 87.50,
        },
    ];
    let trs = [
        TempoTransition {
            points: vec![
                TransitionPoint {
                    time: 110.079,
                    bpm: 47.4,
                    ramp: true,
                },
                TransitionPoint {
                    time: 111.344,
                    bpm: 76.67,
                    ramp: false,
                },
            ],
        },
        TempoTransition {
            points: vec![TransitionPoint {
                time: 212.177,
                bpm: 87.50,
                ramp: false,
            }],
        },
    ];
    let pts = build_tempo_map(0.0, 1.33, &segs, &trs, &meter);
    assert!(
        pts[0].beat.abs() < 1e-9 && pts[0].ramp && (pts[0].bpm - 180.45).abs() < 1.0,
        "lead-in bar: {:?}",
        pts[0]
    );
    assert!((pts[1].beat - 4.0).abs() < 1e-9 && !pts[1].ramp && (pts[1].bpm - 87.51).abs() < 0.05);
    let dip = pts
        .iter()
        .rposition(|p| p.ramp && (p.bpm - 47.4).abs() < 1.0)
        .expect("the dip");
    assert!(dip > 1);
    assert!(
        pts[dip].beat > 163.0 && pts[dip].beat < 164.0,
        "the dip on bar 41 beat 4: {}",
        pts[dip].beat
    );
    assert_eq!(meter.bar_for_beat(pts[dip].beat), 40);
    assert!(
        !pts[dip - 1].ramp && (pts[dip - 1].bpm - 87.51).abs() < 0.05 && pts[dip - 1].beat > 4.0
    );
    assert!(
        (pts[dip + 1].beat - 164.0).abs() < 1e-6
            && !pts[dip + 1].ramp
            && (pts[dip + 1].bpm - 76.67).abs() < 0.05
    );
    let last = pts.last().unwrap();
    assert!((last.beat - 292.0).abs() < 1e-6 && !last.ramp && (last.bpm - 87.50).abs() < 0.05);
}

#[test]
fn a_leading_pause_is_measured() {
    let n = (SR * 4.0) as usize;
    let x: Vec<f32> = (0..n)
        .map(|i| {
            if i < (SR * 1.2) as usize {
                0.0
            } else {
                0.5 * (2.0 * PI * 1_000.0 * i as f64 / SR).sin() as f32
            }
        })
        .collect();
    assert!((detect_leading_pause(&x, SR, 0.05) - 1.2).abs() < 0.05);
    let y: Vec<f32> = (0..(SR * 2.0) as usize)
        .map(|i| 0.5 * (2.0 * PI * 1_000.0 * i as f64 / SR).sin() as f32)
        .collect();
    assert!(detect_leading_pause(&y, SR, 0.05) < 0.05);
}

#[test]
fn a_whole_clip_analyses_into_a_tempo_map() {
    let x = clicks(120.0, 20.0);
    let res = analyze_clip_tempo_map(
        &AnalysisInput::Mono {
            samples: &x,
            rate: SR,
        },
        0.0,
        &mut |_| {},
    );
    println!("sections {:?}, meter {}", res.sections, res.meter_numerator);
    assert!(!res.points.is_empty() && (res.sections[0] - 120.0).abs() < 1.0);
    assert!((res.points[0].bpm - 120.0).abs() < 1.0);
    assert_eq!(
        res.meter_numerator, 4,
        "an unaccented click is not a false triple"
    );
}

#[test]
fn the_meter_follows_the_bass_on_the_one() {
    assert_eq!(
        detect_meter_numerator(&bar_clicks(3, 120.0, 30.0), SR, 120.0),
        3
    );
    assert_eq!(
        detect_meter_numerator(&bar_clicks(4, 120.0, 30.0), SR, 120.0),
        4
    );
}

#[test]
fn the_beat_grid_follows_gentle_rubato_without_drift() {
    let mut ct = Vec::new();
    let mut t = 0.0;
    for k in 0..80 {
        ct.push(t);
        t += 60.0 / (110.0 + 6.0 * (2.0 * PI * k as f64 / 24.0).sin());
    }
    let n = (SR * (t + 0.15)) as usize;
    let mut x = vec![0.0f32; n];
    let len = (0.01 * SR) as usize;
    for &c in &ct {
        let p = (c * SR) as usize;
        for i in 0..len.min(n - p) {
            x[p + i] +=
                (1.0 - i as f32 / len as f32) * (2.0 * PI * 1_500.0 * i as f64 / SR).sin() as f32;
        }
    }
    let pts = detect_beat_grid(&x, SR, 110.0, 0.0, &mut |_| {});
    let mut tp: Vec<f64> = pts.iter().filter(|p| !p.ramp).map(|p| p.bpm).collect();
    tp.sort_by(f64::total_cmp);
    println!(
        "{} points, median {:.1}, spread {:.1}",
        pts.len(),
        tp[tp.len() / 2],
        tp.last().unwrap() - tp[0]
    );
    assert!(
        pts.len() >= 60
            && (tp[tp.len() / 2] - 110.0).abs() < 6.0
            && tp.last().unwrap() - tp[0] > 4.0
    );
    let span = beat_to_time(&pts, (pts.len() - 1) as f64);
    assert!((span - (ct.last().unwrap() - ct[0])).abs() < 0.8, "{span}");
}

#[test]
fn bars_are_found_every_meter_beats_without_drift() {
    for m in [3usize, 4] {
        let x = bar_clicks(m, 120.0, 40.0);
        let bg = detect_bars(&x, SR, 120.0, 0.0, &[3, 4], None, &mut |_| {});
        assert_eq!(bg.meter, m);
        assert!(bg.downbeats.len() >= 5);
        let sp = (bg.downbeats.last().unwrap() - bg.downbeats[0]) / (bg.downbeats.len() - 1) as f64;
        assert!((sp - m as f64 * 0.5).abs() < 0.12, "{sp}");
        assert!((bg.points.last().unwrap().bpm - 120.0).abs() < 8.0);
        let grid_end = beat_to_time(&bg.points, ((bg.downbeats.len() - 1) * bg.meter) as f64);
        let audio_end = bg.downbeats.last().unwrap() - bg.downbeats[0];
        assert!(
            (grid_end - audio_end).abs() < 0.15,
            "{grid_end} vs {audio_end}"
        );
    }
    // Align bars: a hint OVERRIDES the auto phase.
    let x = bar_clicks(4, 120.0, 40.0);
    let bg = detect_bars(&x, SR, 120.0, 0.0, &[4], Some(1.0), &mut |_| {});
    let nearest = bg
        .downbeats
        .iter()
        .map(|d| (d - 1.0).abs())
        .fold(f64::MAX, f64::min);
    assert!(nearest < 0.12, "{nearest}");
}

#[test]
fn beat_slips_are_repaired_and_music_is_left_alone() {
    let p = 0.5;
    let grid = |from: f64, to: f64| {
        let mut b = Vec::new();
        let mut t = from;
        while t < to + 1e-9 {
            b.push(t);
            t += p;
        }
        b
    };
    assert_eq!(
        repair_beat_slips(grid(0.0, 20.0)).len(),
        41,
        "a clean grid is untouched"
    );
    let worst = |r: &[f64]| {
        r.windows(2)
            .map(|w| ((w[1] - w[0]) - p).abs())
            .fold(0.0, f64::max)
    };

    let mut b = grid(0.0, 10.0);
    b.extend([10.4, 10.8, 11.2, 11.6]);
    b.extend(grid(12.0, 20.0));
    let r = repair_beat_slips(b);
    assert!(
        r.len() == 41 && worst(&r) < 0.06,
        "a 4:3 run rebuilt: {}",
        worst(&r)
    );

    let mut b = grid(0.0, 10.0);
    b.extend([10.4, 10.8, 11.3, 11.7, 12.1]);
    b.extend(grid(12.5, 20.0));
    assert!(
        worst(&repair_beat_slips(b)) < 0.06,
        "a lucky good gap does not split the rebuild"
    );

    let mut b = grid(0.0, 20.0);
    b.retain(|&t| (t - 10.0).abs() > 1e-9);
    let r = repair_beat_slips(b);
    assert!(
        r.len() == 41 && r.iter().any(|&t| (t - 10.0).abs() < 0.03),
        "a missed beat is re-inserted"
    );

    let mut b = grid(0.0, 10.0);
    b.extend(grid(10.9, 20.0));
    let n = b.len();
    let r = repair_beat_slips(b);
    assert!(
        r.len() == n && r.windows(2).any(|w| w[1] - w[0] > 0.8),
        "a lone ritardando survives"
    );
}

#[test]
fn metrical_flips_fold_onto_one_base_without_demoting_real_tempos() {
    assert!((fold_to_metrical_base(150.0, 75.0, 0.06) - 75.0).abs() < 1e-6);
    assert!((fold_to_metrical_base(112.5, 75.0, 0.06) - 75.0).abs() < 1e-6);
    assert!((fold_to_metrical_base(75.0, 75.0, 0.06) - 75.0).abs() < 1e-6);
    assert!((fold_to_metrical_base(87.5, 76.6, 0.06) - 87.5).abs() < 1e-6);
    // A window reading 2:3 or half of the base is the same beat felt slower (globalBpm's 3:2 demotion
    // a level too far in a sparse passage): True Faith's phantom 78-82 BPM sections.
    assert!((fold_to_metrical_base(78.0, 117.0, 0.06) - 117.0).abs() < 1e-6);
    assert!((fold_to_metrical_base(58.5, 117.0, 0.06) - 117.0).abs() < 1e-6);
    assert!((fold_to_metrical_base(76.67, 87.5, 0.06) - 76.67).abs() < 1e-6);
    let base = metrical_base(&[75.0, 112.5, 150.0, 74.0, 113.0, 149.0, 76.0], &[], 0.06);
    assert!((base - 75.0).abs() < 4.0, "{base}");
    let vb = metrical_base(&[87.5, 87.5, 87.5, 87.5, 114.8], &[], 0.06);
    assert!((vb - 87.5).abs() < 4.0, "the 58.3 phantom is refused: {vb}");
}

/// The recording the C++ detector was tuned on: a solo vocal, 44.1 kHz, 271 s. The user's hand-set
/// ground truth: verse and end 87.50 BPM, chorus 76.70, and a one-beat ritardando dip to ~47.5 at bar
/// 41:4 -> 42:1. C++ reads 87.51 / 76.67 / 87.50. The file is the user's and is not in the repository:
/// `ZONUS_TEMPO_TRACK4` names it.
#[test]
fn the_track4_ground_truth() {
    let path = std::env::var_os("ZONUS_TEMPO_TRACK4")
        .map(PathBuf::from)
        .unwrap_or_default();
    if !path.is_file() {
        println!("SKIPPED: no Track4-spev-32 (set ZONUS_TEMPO_TRACK4)");
        return;
    }
    let t0 = std::time::Instant::now();
    let res = analyze_clip_tempo_map(&AnalysisInput::File(&path), 0.0, &mut |_| {});
    println!(
        "Track4: sections {:?} in {:.1} s",
        res.sections,
        t0.elapsed().as_secs_f64()
    );
    let dip = res.points.iter().find(|p| p.ramp && p.bpm < 60.0);
    println!("dip {dip:?}; points {:?}", res.points);
    assert_eq!(res.sections.len(), 3, "verse, chorus, verse");
    for (got, want) in res.sections.iter().zip([87.50, 76.70, 87.50]) {
        assert!((got - want).abs() < 0.1, "{got} against {want}");
    }
    let dip = dip.expect("the one-beat dip");
    assert!((dip.bpm - 47.5).abs() < 2.0, "{}", dip.bpm);
    assert_eq!(
        FixedMeter::four_four().bar_for_beat(dip.beat),
        40,
        "bar 41 (0-indexed 40), beat 4"
    );
}
