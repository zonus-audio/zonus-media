//! Band levels and spectrograms.

use std::f64::consts::TAU;
use zonus_media::peaks::{BandPeaks, NUM_BANDS, NUM_BINS, SpectrogramPeaks};

fn sine(hz: f64, sr: f64, n: usize, channels: usize, amp: f64) -> Vec<Vec<f32>> {
    vec![
        (0..n)
            .map(|i| (amp * (TAU * hz * i as f64 / sr).sin()) as f32)
            .collect();
        channels
    ]
}

fn db(amp: f32) -> f64 {
    if amp > 0.0 {
        20.0 * (amp as f64).log10()
    } else {
        -999.0
    }
}

fn arg_max(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .fold(0, |best, (i, &x)| if x > v[best] { i } else { best })
}

/// A noise source with a fixed seed (an LCG; the tests only need it repeatable).
fn noise(channels: usize, n: usize, seed: u32, scale: f32, tone: f64) -> Vec<Vec<f32>> {
    let mut s = seed;
    (0..channels)
        .map(|ch| {
            (0..n)
                .map(|i| {
                    s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let r = (s >> 8) as f32 / 16_777_216.0 - 0.5;
                    (0.3 * (i as f64 * tone * (ch + 1) as f64).sin()) as f32 + scale * r
                })
                .collect()
        })
        .collect()
}

#[test]
fn a_sine_peaks_in_its_octave_band_and_far_bands_are_down() {
    for (hz, band) in [(62.5, 1usize), (1_000.0, 5), (8_000.0, 8)] {
        let sr = 48_000.0;
        let mut bp = BandPeaks::default();
        bp.build(&sine(hz, sr, sr as usize, 1, 0.5), sr);
        let lv = bp.query(0, (sr / 4.0) as i64, sr as i64);
        let worst_far = (0..NUM_BANDS)
            .filter(|k| k.abs_diff(band) >= 3)
            .map(|k| db(lv[band]) - db(lv[k]))
            .fold(f64::MAX, f64::min);
        println!(
            "{hz} Hz: band {} (expected {band}), three octaves off {worst_far:.1} dB down",
            arg_max(&lv)
        );
        assert_eq!(arg_max(&lv), band);
        assert!(worst_far >= 20.0);
    }
}

#[test]
fn the_rate_is_an_input_and_the_same_tone_reads_the_same() {
    let levels: Vec<(usize, f64)> = [44_100.0, 96_000.0]
        .iter()
        .map(|&sr| {
            let mut bp = BandPeaks::default();
            bp.build(&sine(1_000.0, sr, sr as usize, 1, 0.5), sr);
            let lv = bp.query(0, (sr / 4.0) as i64, sr as i64);
            (arg_max(&lv), db(lv[5]))
        })
        .collect();
    println!(
        "1 kHz: {:.2} dB at 44.1k, {:.2} dB at 96k",
        levels[0].1, levels[1].1
    );
    assert!(levels.iter().all(|l| l.0 == 5));
    assert!((levels[0].1 - levels[1].1).abs() < 0.5);
}

#[test]
fn band_levels_chunked_are_the_bytes_of_one_block() {
    let buf = noise(2, 20_000, 42, 0.2, 0.01);
    let mut whole = BandPeaks::default();
    whole.build(&buf, 48_000.0);
    let mut chunked = BandPeaks::default();
    chunked.begin_build(2, 20_000, 48_000.0);
    for pos in (0..20_000).step_by(777) {
        let n = 777.min(20_000 - pos);
        chunked.push_block(&[&buf[0][pos..pos + n], &buf[1][pos..pos + n]]);
    }
    chunked.end_build();
    assert_eq!(whole.to_bytes(7), chunked.to_bytes(7));
}

#[test]
fn a_coarse_band_level_is_the_energy_mean_of_its_children() {
    let mut bp = BandPeaks::default();
    bp.build(&sine(60.0, 48_000.0, 200_000, 1, 0.5), 48_000.0); // 391 buckets: two coarse levels
    let energy: f64 = (0..8)
        .map(|b| BandPeaks::mean_square_from_level(bp.level_at(1, 0, b)))
        .sum();
    let expected = BandPeaks::level_from_mean_square(energy / 8.0);
    assert!(bp.num_coarse_levels() >= 1);
    assert_eq!(bp.coarse_level_at(1, 1, 0, 0), expected);
}

#[test]
fn silence_is_silence_and_a_band_summary_adopts_like_the_outline() {
    let mut bp = BandPeaks::default();
    bp.build(&vec![vec![0.0; 5_000]; 2], 48_000.0);
    assert!(bp.query(1, 0, 5_000).iter().all(|&v| v <= 0.0) && bp.level_at(9, 1, 3) == 0);

    let mut bp = BandPeaks::default();
    bp.build(&sine(707.0, 44_100.0, 44_100, 1, 0.5), 44_100.0);
    assert!(bp.adopt_for_source(1, 48_000));
    assert!(
        (bp.source_scale() - 44_100.0 / 48_000.0).abs() < 0.02,
        "{}",
        bp.source_scale()
    );
    assert!(!bp.adopt_for_source(1, 400_000) && !bp.adopt_for_source(2, 48_000));
}

#[test]
fn band_files_round_trip_and_refuse_other_audio() {
    let mut bp = BandPeaks::default();
    bp.build(&noise(2, 9_000, 3, 0.2, 0.02), 48_000.0);
    let bytes = bp.to_bytes(0xfeed);
    let back = BandPeaks::from_bytes(&bytes, 0xfeed, 2).unwrap();
    assert_eq!(back.to_bytes(0xfeed), bytes);
    assert_eq!(back.sample_rate(), 48_000.0);
    assert!(
        BandPeaks::from_bytes(&bytes, 0xfeee, 2).is_none(),
        "another fingerprint"
    );
    assert!(
        BandPeaks::from_bytes(&bytes, 0xfeed, 1).is_none(),
        "another width"
    );
    assert!(
        BandPeaks::from_bytes(&bytes, 0, 2).is_none(),
        "zero is no fingerprint"
    );
    let mut v1 = bytes.clone();
    v1[4] = 1;
    assert!(
        BandPeaks::from_bytes(&v1, 0xfeed, 2).is_none(),
        "a version-1 file is refused"
    );
    assert!(
        BandPeaks::from_bytes(&bytes[..bytes.len() - 1], 0xfeed, 2).is_none(),
        "truncated"
    );
}

fn bin_of(hz: f64) -> usize {
    let r = (hz / SpectrogramPeaks::LOW_HZ).ln()
        / (SpectrogramPeaks::HIGH_HZ / SpectrogramPeaks::LOW_HZ).ln();
    ((r * NUM_BINS as f64).floor() as i64).clamp(0, NUM_BINS as i64 - 1) as usize
}

fn spec_db(level01: f32) -> f64 {
    SpectrogramPeaks::FLOOR_DB + level01 as f64 * -SpectrogramPeaks::FLOOR_DB
}

#[test]
fn a_tone_lands_in_its_bin_at_its_level() {
    let sr = 48_000.0;
    let mut sp = SpectrogramPeaks::default();
    sp.build(&sine(1_000.0, sr, sr as usize, 1, 0.5), sr);
    let lv = sp.query(0, (sr / 4.0) as i64, (sr * 0.75) as i64, 1.0);
    let pk = arg_max(&lv);
    println!(
        "1 kHz at 0.5: bin {pk} (expected {}), {:.2} dB",
        bin_of(1_000.0),
        spec_db(lv[pk])
    );
    assert_eq!(pk, bin_of(1_000.0));
    assert!((spec_db(lv[pk]) - -6.02).abs() < 1.5);
    assert!(spec_db(lv[pk]) - spec_db(lv[bin_of(100.0)]) > 40.0);
    assert!(spec_db(lv[pk]) - spec_db(lv[bin_of(10_000.0)]) > 40.0);

    let bins: Vec<usize> = [44_100.0, 96_000.0]
        .iter()
        .map(|&sr| {
            let mut sp = SpectrogramPeaks::default();
            sp.build(&sine(3_000.0, sr, sr as usize, 1, 0.5), sr);
            arg_max(&sp.query(0, (sr / 4.0) as i64, (sr * 0.75) as i64, 1.0))
        })
        .collect();
    assert_eq!(bins, [bin_of(3_000.0); 2]);

    let mut sp = SpectrogramPeaks::default();
    sp.build(&sine(440.0, sr, sr as usize * 20, 1, 0.5), sr);
    assert_eq!(
        arg_max(&sp.query(0, 0, sr as i64 * 20, 1.0)),
        bin_of(440.0),
        "a 20 s column"
    );
}

#[test]
fn a_spectrogram_chunked_is_the_bytes_of_one_block_and_round_trips() {
    let buf = noise(2, 30_000, 9, 0.1, 0.07);
    let mut whole = SpectrogramPeaks::default();
    whole.build(&buf, 48_000.0);
    let mut chunked = SpectrogramPeaks::default();
    chunked.begin_build(2, 30_000, 48_000.0);
    for pos in (0..30_000).step_by(333) {
        let n = 333.min(30_000 - pos);
        chunked.push_block(&[&buf[0][pos..pos + n], &buf[1][pos..pos + n]]);
    }
    chunked.end_build();
    assert_eq!(whole.frames(), 30_000 / 1_024 + 1);
    assert_eq!(whole.to_bytes(1), chunked.to_bytes(1));

    let bytes = whole.to_bytes(0xabcdef);
    let back = SpectrogramPeaks::from_bytes(&bytes, 0xabcdef, 2).unwrap();
    assert_eq!(back.to_bytes(0xabcdef), bytes);
    assert!(SpectrogramPeaks::from_bytes(&bytes, 0xabcdf0, 2).is_none());
    assert!(SpectrogramPeaks::from_bytes(&bytes, 0xabcdef, 1).is_none());
    assert_eq!(back.scale_for_source(30_000), 1.0);
    assert!((back.scale_for_source(32_653) - 30_000.0 / 32_653.0).abs() < 1e-12);
    assert_eq!(back.scale_for_source(300_000), 0.0);
}

#[test]
fn the_analysis_is_cheap_enough_to_run_in_the_background() {
    // Sanity bounds from C++ (not budgets): band levels under 60 s and a spectrogram under 300 s
    // per hour of stereo at 48 kHz. Measured on 20 s, release builds only.
    let n = 48_000 * 20;
    let buf = noise(2, n, 7, 1.0, 0.0);
    let t0 = std::time::Instant::now();
    let mut bp = BandPeaks::default();
    bp.build(&buf, 48_000.0);
    let bands_per_hour = t0.elapsed().as_secs_f64() * 180.0;
    let t0 = std::time::Instant::now();
    let mut sp = SpectrogramPeaks::default();
    sp.build(&buf, 48_000.0);
    let spec_per_hour = t0.elapsed().as_secs_f64() * 180.0;
    println!(
        "per hour of stereo: band levels {bands_per_hour:.1} s, spectrogram {spec_per_hour:.1} s"
    );
    if !cfg!(debug_assertions) {
        assert!(bands_per_hour < 60.0 && spec_per_hour < 300.0);
    }
}
