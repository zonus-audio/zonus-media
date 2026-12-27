//! The resampler quality check of the P2 media brief: rubato against libsamplerate, the library the
//! C++ app uses, on sine sweeps, impulses and a slowly varying ratio around 1.0.
//!
//! libsamplerate runs once, outside this test (`resampler_reference/gen.c`); its outputs are read
//! from `ZONUS_LIBSAMPLERATE_DUMPS`. Both sides are measured the same way, against the ideal
//! output, and the difference between them is printed too. Without the dumps the comparison is
//! skipped.
//!
//! What C++ uses libsamplerate for, and the rubato setting proposed for each:
//!
//! | use | libsamplerate | rubato |
//! |---|---|---|
//! | the multi-clock bridge (variable ratio, real time) | SINC_FASTEST | `Async<f64>` sinc 128 |
//! | import, stream windows | SINC_MEDIUM | `Async<f64>` sinc 256 |
//! | tempo analysis, exports from a stream | SINC_BEST | `Async<f64>` sinc 256, or 512 |
//!
//! f64 because rubato's f32 arithmetic stops near 105-115 dB, under libsamplerate's 114-135 dB;
//! in f64 rubato reaches the f32 output's own floor (~151 dB). The FFT resampler is not proposed:
//! converting down it lets through aliases at -43 dB just above the output's Nyquist frequency.
//!
//! The figures are taken at the delay that fits best: rubato leaves a fraction of a sample of
//! delay after `process_all`, which the crate's wrapper compensates (it is not a quality matter).

mod quality;

use quality::*;
use rubato::audioadapter_buffers::direct::InterleavedSlice;
use rubato::{
    Adjustable, Async, Fft, FixedAsync, FixedSync, Resampler, SincInterpolationParameters,
    WindowFunction,
};
use std::time::Instant;

/// A converter under test: what it does to a whole mono clip, from one rate to another.
struct Whole {
    name: &'static str,
    run: fn(&[f32], usize, usize) -> Vec<f32>,
}

/// The two precisions rubato computes in.
trait Real: rubato::Sample {
    fn from_sample(v: f32) -> Self;
    fn to_f32(self) -> f32;
}

impl Real for f32 {
    fn from_sample(v: f32) -> Self {
        v
    }
    fn to_f32(self) -> f32 {
        self
    }
}

impl Real for f64 {
    fn from_sample(v: f32) -> Self {
        v as f64
    }
    fn to_f32(self) -> f32 {
        self as f32
    }
}

fn process_all<T: Real>(r: &mut dyn Resampler<T>, input: &[f32]) -> Vec<f32> {
    let input: Vec<T> = input.iter().map(|&v| T::from_sample(v)).collect();
    let adapter = InterleavedSlice::new(&input, 1, input.len()).unwrap();
    let out = r
        .process_all(&adapter, input.len(), None)
        .unwrap()
        .take_data();
    out.into_iter().map(T::to_f32).collect()
}

fn params(len: usize, cutoff: Option<f32>) -> SincInterpolationParameters {
    let p = SincInterpolationParameters::new(len, WindowFunction::BlackmanHarris2)
        .oversampling_factor(256);
    match cutoff {
        Some(c) => p.f_cutoff(c),
        None => p,
    }
}

fn sinc<T: Real>(
    input: &[f32],
    from: usize,
    to: usize,
    len: usize,
    cutoff: Option<f32>,
) -> Vec<f32> {
    let ratio = to as f64 / from as f64;
    let mut r =
        Async::<T>::new_sinc(ratio, 1.0, &params(len, cutoff), 1024, 1, FixedAsync::Input).unwrap();
    process_all(&mut r, input)
}

fn fft(input: &[f32], from: usize, to: usize) -> Vec<f32> {
    let mut r = Fft::<f64>::new(from, to, 1024, 1, FixedSync::Both).unwrap();
    process_all(&mut r, input)
}

const BRIDGE: Whole = Whole {
    name: "rubato sinc 128",
    run: |i, f, t| sinc::<f64>(i, f, t, 128, None),
};
/// The crate's own offline converter: rubato sinc 256 in f64, with the delay removed.
const IMPORT: Whole = Whole {
    name: "Converter (sinc 256)",
    run: |i, f, t| {
        let (f, t) = (f as f64, t as f64);
        zonus_media::resample::Converter::new(f, t)
            .process(i, zonus_media::resample::converted_len(i.len(), f, t))
    },
};
const WHOLE: [Whole; 5] = [
    BRIDGE,
    IMPORT,
    Whole {
        name: "rubato sinc 512 .94",
        run: |i, f, t| sinc::<f64>(i, f, t, 512, Some(0.94)),
    },
    Whole {
        name: "rubato sinc 128 f32",
        run: |i, f, t| sinc::<f32>(i, f, t, 128, None),
    },
    Whole {
        name: "rubato fft",
        run: fft,
    },
];

const MODES: [&str; 3] = ["fastest", "medium", "best"];

fn sweep_line(name: &str, f: &SweepFigures, ms: Option<f64>) {
    let bands: Vec<String> = f.bands.iter().map(|b| format!("{:6.1}", b.2)).collect();
    let stop = f
        .stopband_db
        .map_or("     -".into(), |s| format!("{s:6.1}"));
    let cost = ms.map_or(String::new(), |m| format!("  {m:6.2} ms"));
    println!(
        "  {name:<21} {}   stop {stop}  delay {:+.6}{cost}",
        bands.join(" "),
        f.delay
    );
}

/// `ours` is at least as good as `theirs` in every band and in the stopband, give or take `slack`
/// dB (the f32 output's floor makes figures near 150 dB noisy).
fn assert_sweep_not_worse(case: &str, ours: &SweepFigures, theirs: &SweepFigures, what: &str) {
    for (o, t) in ours.bands.iter().zip(&theirs.bands) {
        assert!(
            o.2 >= t.2 - 0.5,
            "{case} {what}: {}-{} Hz SNR {:.1} dB < {:.1} dB",
            o.0,
            o.1,
            o.2,
            t.2
        );
    }
    if let (Some(o), Some(t)) = (ours.stopband_db, theirs.stopband_db) {
        assert!(o <= t, "{case} {what}: stopband {o:.1} dB above {t:.1} dB");
    }
}

#[test]
fn rubato_against_libsamplerate() {
    let Some(dir) = dumps_dir() else {
        println!("SKIPPED: no libsamplerate dumps (set ZONUS_LIBSAMPLERATE_DUMPS, see gen.c)");
        return;
    };

    for (case, rate_in, rate_out, f1) in [
        ("sweep_up", 44_100, 48_000, 22_000.0),
        ("sweep_down", 48_000, 44_100, 23_900.0),
    ] {
        let sweep = Sweep {
            rate_in: rate_in as f64,
            frames_in: rate_in,
            f0: 20.0,
            f1,
        };
        let input = load(&dir, case);
        assert_eq!(
            input,
            sweep.input(),
            "{case}: gen.c and this test define the same sweep"
        );
        println!(
            "\n{case} {rate_in} -> {rate_out}: SNR (dB) in sweep bands {SWEEP_BANDS:?} Hz; stopband dBr"
        );
        let mut theirs = Vec::new();
        for mode in MODES {
            let f = sweep_figures(
                &sweep,
                &load(&dir, &format!("{case}.{mode}")),
                rate_out as f64,
            );
            sweep_line(&format!("libsamplerate {mode}"), &f, None);
            theirs.push(f);
        }
        let medium = load(&dir, &format!("{case}.medium"));
        for w in &WHOLE {
            let start = Instant::now();
            let y = (w.run)(&input, rate_in, rate_out);
            let ms = start.elapsed().as_secs_f64() * 1e3;
            let f = sweep_figures(&sweep, &y, rate_out as f64);
            sweep_line(w.name, &f, Some(ms));
            let (peak, rms) = difference_db(&y, &medium);
            // Raw: rubato's output still carries its fractional delay here, which dominates this.
            println!(
                "  {:<21} minus libsamplerate medium, raw: peak {peak:.1} dBFS, rms {rms:.1} dBFS",
                ""
            );
            if w.name == BRIDGE.name {
                assert_sweep_not_worse(case, &f, &theirs[0], "bridge vs fastest");
            }
            if w.name == IMPORT.name {
                assert_sweep_not_worse(case, &f, &theirs[1], "import vs medium");
            }
        }
    }

    for (case, rate_in, rate_out) in [
        ("impulse_up", 44_100usize, 48_000usize),
        ("impulse_down", 48_000, 44_100),
    ] {
        let input = load(&dir, case);
        let flat_to = 0.9 * (rate_in.min(rate_out) as f64 / 2.0);
        let stop_from = (rate_out > rate_in).then_some(rate_in as f64 / 2.0 * 1.02);
        println!(
            "\n{case} {rate_in} -> {rate_out}: largest deviation to {flat_to:.0} Hz, gain at 20 kHz, images (dB)"
        );
        let figures = |y: &[f32]| impulse_figures(y, rate_out as f64, flat_to, stop_from);
        let line = |name: &str, f: &ImpulseFigures| {
            let stop = f.stop_db.map_or("     -".into(), |s| format!("{s:6.1}"));
            println!(
                "  {name:<21} {:8.4}  {:8.3}  images {stop}",
                f.ripple_db, f.at_20k_db
            );
        };
        let theirs: Vec<ImpulseFigures> = MODES
            .iter()
            .map(|m| figures(&load(&dir, &format!("{case}.{m}"))))
            .collect();
        for (m, f) in MODES.iter().zip(&theirs) {
            line(&format!("libsamplerate {m}"), f);
        }
        for w in &WHOLE {
            let f = figures(&(w.run)(&input, rate_in, rate_out));
            line(w.name, &f);
            for (ours_is, against) in [(BRIDGE.name, 0usize), (IMPORT.name, 1)] {
                if w.name == ours_is {
                    let t = &theirs[against];
                    assert!(
                        f.ripple_db <= t.ripple_db,
                        "{case} {}: deviation {} > {}",
                        w.name,
                        f.ripple_db,
                        t.ripple_db
                    );
                    assert!(
                        f.at_20k_db >= t.at_20k_db,
                        "{case} {}: 20 kHz {} < {}",
                        w.name,
                        f.at_20k_db,
                        t.at_20k_db
                    );
                    if let (Some(o), Some(t)) = (f.stop_db, t.stop_db) {
                        assert!(o <= t, "{case} {}: images {o} > {t}", w.name);
                    }
                }
            }
        }
    }

    for (case, tone) in [("drift_1k", 1_000.0), ("drift_12k", 12_000.0)] {
        let input = load(&dir, case);
        println!(
            "\n{case}: 48 kHz, ratio 1 +- 1e-4 over 2 s, set per 512-frame block; SINAD (dB) worst / median"
        );
        let fastest = drift_sinad(&load(&dir, &format!("{case}.fastest")), 48_000.0, tone);
        let medium = drift_sinad(&load(&dir, &format!("{case}.medium")), 48_000.0, tone);
        println!(
            "  libsamplerate fastest {:7.1} / {:7.1}",
            fastest.0, fastest.1
        );
        println!(
            "  libsamplerate medium  {:7.1} / {:7.1}",
            medium.0, medium.1
        );
        for len in [64usize, 128, 256] {
            let start = Instant::now();
            let y = drift(&input, len);
            let ms = start.elapsed().as_secs_f64() * 1e3;
            let (worst, median) = drift_sinad(&y, 48_000.0, tone);
            println!("  rubato sinc {len:<9} {worst:7.1} / {median:7.1}   {ms:6.2} ms for 3 s");
            if len == 128 {
                assert!(
                    worst >= fastest.0,
                    "{case}: bridge worst SINAD {worst:.1} < fastest {:.1}",
                    fastest.0
                );
            }
        }
    }
}

/// The bridge's use: 512-frame blocks in, the ratio set (ramped) before each, as C++'s
/// `Resampler::process` is driven.
fn drift(input: &[f32], len: usize) -> Vec<f32> {
    let mut r =
        Async::<f64>::new_sinc(1.0, 1.01, &params(len, None), 512, 1, FixedAsync::Input).unwrap();
    let input: Vec<f64> = input.iter().map(|&v| v as f64).collect();
    let mut out = Vec::with_capacity(input.len() + 1024);
    let mut buf = vec![0.0f64; r.output_frames_max()];
    for (block, chunk) in input.chunks(512).enumerate() {
        r.set_resample_ratio(drift_ratio(block), true).unwrap();
        let adapter_in = InterleavedSlice::new(chunk, 1, chunk.len()).unwrap();
        let cap = buf.len();
        let mut adapter_out = InterleavedSlice::new_mut(&mut buf, 1, cap).unwrap();
        let indexing = rubato::Indexing::new().partial_len(chunk.len());
        let (_, written) = r
            .process_into_buffer(&adapter_in, &mut adapter_out, Some(&indexing))
            .unwrap();
        out.extend(buf[..written].iter().map(|&v| v as f32));
    }
    out
}
