//! The stretch engine (ported from Tests_TimeStretch), held to the one thing that makes it worth
//! having: time and pitch move INDEPENDENTLY. Both are measured off the buffer -- length by
//! counting samples, pitch by counting zero crossings -- never by asking the library what it was
//! told.

use std::collections::BTreeMap;
use zonus_media::source::RamAudioSource;
use zonus_media::stretch::{Engine, Mode, TimeStretch};

const SR: f64 = 48_000.0;

fn tone(hz: f64, seconds: f64, channels: usize) -> Vec<Vec<f32>> {
    let n = (seconds * SR).round() as usize;
    vec![
        (0..n)
            .map(|i| (0.5 * (std::f64::consts::TAU * hz * i as f64 / SR).sin()) as f32)
            .collect();
        channels
    ]
}

/// Dominant frequency by rising zero crossings over the steady middle (the edges hold the fades).
fn dominant_hz(b: &[Vec<f32>]) -> f64 {
    let d = &b[0];
    let n = d.len();
    if n < 2048 {
        return 0.0;
    }
    let (mut crossings, mut first, mut last) = (0, None, 0);
    for i in n / 4 + 1..n - n / 4 {
        if d[i - 1] <= 0.0 && d[i] > 0.0 {
            first.get_or_insert(i);
            last = i;
            crossings += 1;
        }
    }
    match first {
        Some(f) if crossings >= 2 && last > f => (crossings - 1) as f64 * SR / (last - f) as f64,
        _ => 0.0,
    }
}

fn peak(b: &[Vec<f32>]) -> f32 {
    b.first()
        .map_or(0.0, |c| c.iter().fold(0.0f32, |m, &v| m.max(v.abs())))
}

fn offline(ratio: f64, pitch: f64, dry: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let mut ts = TimeStretch::default();
    ts.prepare(SR, dry.len(), Mode::Offline, Engine::Finer);
    ts.set_time_ratio(ratio);
    ts.set_pitch_scale(pitch);
    ts.process_offline(&RamAudioSource::new(dry.to_vec()), None)
}

#[test]
fn it_exists_and_says_what_it_is() {
    assert!(
        TimeStretch::engine_description().contains("Rubber Band 4.0.0"),
        "{}",
        TimeStretch::engine_description()
    );
    let mut ts = TimeStretch::default();
    assert!(!ts.is_prepared());
    assert!(
        ts.process_offline(&RamAudioSource::new(tone(440.0, 0.5, 2)), None)
            .is_empty()
    );
    ts.prepare(SR, 2, Mode::Offline, Engine::Finer);
    assert!(ts.is_prepared() && ts.channels() == 2);
    assert_eq!(
        ts.latency_samples(),
        0,
        "offline: padding and delay live inside its one pass"
    );
}

#[test]
fn length_moves_and_pitch_does_not() {
    let dry = tone(440.0, 2.0, 2);
    assert!((dominant_hz(&dry) - 440.0).abs() < 2.0);
    for ratio in [1.5, 0.5, 2.0] {
        let wet = offline(ratio, 1.0, &dry);
        let got = wet[0].len() as f64 / dry[0].len() as f64;
        println!(
            "x{ratio}: length x{got:.4}, {:.1} Hz, peak {:.3}",
            dominant_hz(&wet),
            peak(&wet)
        );
        assert!((got - ratio).abs() < 0.02 * ratio);
        assert!((dominant_hz(&wet) - 440.0).abs() < 5.0);
        assert!(peak(&wet) > 0.3, "audio, not a correctly sized silence");
    }
}

#[test]
fn pitch_moves_and_length_does_not_and_the_two_are_independent() {
    let dry = tone(220.0, 2.0, 2);
    for (scale, expected) in [(2.0, 440.0), (0.5, 110.0)] {
        let wet = offline(1.0, scale, &dry);
        let got = wet[0].len() as f64 / dry[0].len() as f64;
        println!(
            "pitch x{scale}: {:.1} Hz (expected {expected}), length x{got:.4}",
            dominant_hz(&wet)
        );
        assert!((dominant_hz(&wet) - expected).abs() < expected * 0.02);
        assert!((got - 1.0).abs() < 0.02);
    }
    let wet = offline(1.5, 2.0, &dry);
    let got = wet[0].len() as f64 / dry[0].len() as f64;
    assert!(
        (got - 1.5).abs() < 0.03 && (dominant_hz(&wet) - 440.0).abs() < 10.0,
        "x{got}, {}",
        dominant_hz(&wet)
    );
}

#[test]
fn map_sample_agrees_with_the_render() {
    let mut ts = TimeStretch::default();
    ts.prepare(SR, 1, Mode::Offline, Engine::Finer);
    ts.set_time_ratio(1.5);
    assert_eq!((ts.map_sample(0), ts.map_sample(1_000)), (0, 1_500));
    let dry = tone(440.0, 1.0, 1);
    let wet = ts.process_offline(&RamAudioSource::new(dry.clone()), None);
    let predicted = ts.map_sample(dry[0].len() as i64);
    assert!((wet[0].len() as f64 - predicted as f64).abs() < 0.02 * predicted as f64);
}

#[test]
fn a_key_frame_map_distributes_the_time_inside_the_render() {
    // Half the source squeezed into a quarter of the output, the rest into three quarters: a tone
    // that changes at the source's middle must change at the output's quarter.
    let n = SR as usize * 2;
    let mut src = vec![vec![0.0f32; n]];
    for (i, v) in src[0].iter_mut().enumerate() {
        let hz = if i < n / 2 { 440.0 } else { 880.0 };
        *v = (0.5 * (std::f64::consts::TAU * hz * i as f64 / SR).sin()) as f32;
    }
    let mut ts = TimeStretch::default();
    ts.prepare(SR, 1, Mode::Offline, Engine::Finer);
    ts.set_time_ratio(1.0);
    ts.set_key_frame_map(&BTreeMap::from([(0, 0), (n as i64 / 2, n as i64 / 4)]));
    let wet = ts.process_offline(&RamAudioSource::new(src), None);
    let seg = |a: usize, b: usize| dominant_hz(&[wet[0][a..b].to_vec()]);
    let (early, late) = (seg(0, n / 4), seg(n / 2, n));
    println!("before the key frame {early:.1} Hz, after it {late:.1} Hz");
    assert!((early - 440.0).abs() < 10.0 && (late - 880.0).abs() < 15.0);
    let mut rt = TimeStretch::default();
    rt.prepare(SR, 1, Mode::RealTime, Engine::Faster);
    rt.set_key_frame_map(&BTreeMap::from([(0, 0)])); // refused quietly in real time
}

#[test]
fn an_abandoned_render_comes_back_empty() {
    let mut ts = TimeStretch::default();
    ts.prepare(SR, 2, Mode::Offline, Engine::Finer);
    let calls = std::cell::Cell::new(0);
    let abort = || {
        calls.set(calls.get() + 1);
        calls.get() > 3
    };
    assert!(
        ts.process_offline(&RamAudioSource::new(tone(440.0, 1.0, 2)), Some(&abort))
            .is_empty()
    );
    assert_eq!(calls.get(), 4, "asked once per chunk, and stopped at once");
}

#[test]
fn real_time_reports_its_latency_and_gives_the_audio_back() {
    let mut ts = TimeStretch::default();
    ts.prepare(SR, 2, Mode::RealTime, Engine::default_for(Mode::RealTime));
    assert_eq!(ts.mode(), Mode::RealTime);
    assert!(
        ts.latency_samples() > 0,
        "a real latency: {}",
        ts.latency_samples()
    );
    println!(
        "real-time latency {} samples, start pad {}",
        ts.latency_samples(),
        ts.start_pad_samples()
    );

    let dry = tone(440.0, 2.0, 2);
    let n = dry[0].len();
    let block = 512;
    let mut out = vec![vec![0.0f32; n + block * 8]; 2];
    let mut written = 0;
    let mut pos = 0;
    while pos < n {
        let len = block.min(n - pos);
        ts.push(
            &[&dry[0][pos..pos + len], &dry[1][pos..pos + len]],
            pos + len >= n,
        );
        pos += len;
        while ts.available() > 0 && written < out[0].len() {
            let (l, r) = out.split_at_mut(1);
            let got = ts.pull(&mut [&mut l[0][written..], &mut r[0][written..]]);
            if got == 0 {
                break;
            }
            written += got;
        }
    }
    println!("{written} frames out of {n} in");
    assert!(written > 0 && (written as f64 - n as f64).abs() < 0.05 * n as f64);
    let from = ts.latency_samples() + block;
    let settled: Vec<Vec<f32>> = out.iter().map(|c| c[from..written].to_vec()).collect();
    assert!(peak(&settled) > 0.3 && (dominant_hz(&settled) - 440.0).abs() < 5.0);
}

#[test]
fn reset_throws_away_what_is_in_flight_and_prepare_reconfigures() {
    let mut ts = TimeStretch::default();
    ts.prepare(SR, 2, Mode::RealTime, Engine::Faster);
    let dry = tone(440.0, 0.5, 2);
    ts.push(&[&dry[0], &dry[1]], false);
    assert!(ts.available() > 0);
    ts.reset();
    assert_eq!(
        ts.available(),
        0,
        "nothing from before the jump plays after it"
    );
    assert!(ts.is_prepared());
    ts.prepare(44_100.0, 1, Mode::Offline, Engine::Finer);
    assert!(ts.channels() == 1 && ts.mode() == Mode::Offline);
}

#[test]
fn r2_is_materially_cheaper_than_r3_in_real_time() {
    let src = tone(440.0, 8.0, 2);
    let cost = |engine: Engine| {
        let mut ts = TimeStretch::default();
        ts.prepare(SR, 2, Mode::RealTime, engine);
        ts.set_time_ratio(1.25);
        let mut out = vec![vec![0.0f32; 2048]; 2];
        let t0 = std::time::Instant::now();
        for pos in (0..src[0].len() - 512).step_by(512) {
            ts.push(&[&src[0][pos..pos + 512], &src[1][pos..pos + 512]], false);
            while ts.available() > 0 {
                let (l, r) = out.split_at_mut(1);
                if ts.pull(&mut [&mut l[0][..], &mut r[0][..]]) == 0 {
                    break;
                }
            }
        }
        t0.elapsed().as_secs_f64()
    };
    cost(Engine::Faster);
    cost(Engine::Finer);
    let (r2, r3) = (cost(Engine::Faster), cost(Engine::Finer));
    println!(
        "R2 {:.1} ms, R3 {:.1} ms for 8 s of stereo (x{:.2})",
        r2 * 1e3,
        r3 * 1e3,
        r3 / r2
    );
    assert!(r3 / r2 > 1.5);
    assert_eq!(Engine::default_for(Mode::RealTime), Engine::Faster);
    assert_eq!(Engine::default_for(Mode::Offline), Engine::Finer);
}

#[test]
fn what_cannot_be_stretched_is_refused() {
    let mut ts = TimeStretch::default();
    ts.prepare(SR, 2, Mode::Offline, Engine::Finer);
    assert!(
        ts.process_offline(&RamAudioSource::new(vec![Vec::new(), Vec::new()]), None)
            .is_empty()
    );
    assert!(
        ts.process_offline(&RamAudioSource::new(tone(440.0, 0.2, 1)), None)
            .is_empty(),
        "channel mismatch"
    );
    ts.set_time_ratio(0.0);
    assert!(ts.time_ratio() > 0.0, "a zero ratio is clamped");
    assert_eq!(TimeStretch::default().pull(&mut [&mut [0.0; 4]]), 0);
}
