//! The resampler API: offline conversion (import, stream windows, tempo analysis) and the
//! real-time converter of the multi-clock bridge.

mod quality;

use std::f64::consts::PI;
use zonus_media::resample::{Converter, Resampler, converted_len};

fn sine(freq: f64, rate: f64, frames: usize, amp: f64) -> Vec<f32> {
    (0..frames)
        .map(|i| (amp * (2.0 * PI * freq * i as f64 / rate).sin()) as f32)
        .collect()
}

/// Where a converted sine sits against the ideal one, in input samples (positive: late), and the
/// error left after that shift, in dB relative to the tone. A least-squares fit of a sine of the
/// known frequency, away from the ends.
fn alignment(y: &[f32], freq: f64, rate_out: f64, rate_in: f64) -> (f64, f64) {
    let w = 2.0 * PI * freq / rate_out;
    let range = 2_000..y.len() - 2_000;
    let (mut ss, mut cc, mut sc, mut ys, mut yc) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for m in range.clone() {
        let (s, c) = (w * m as f64).sin_cos();
        let v = y[m] as f64;
        ss += s * s;
        cc += c * c;
        sc += s * c;
        ys += v * s;
        yc += v * c;
    }
    let det = ss * cc - sc * sc;
    let a = (ys * cc - yc * sc) / det; // y ~ a sin + b cos = A sin(w m + phi)
    let b = (yc * ss - ys * sc) / det;
    let phi = b.atan2(a);
    let amp = (a * a + b * b).sqrt();
    let delay_out = -phi / w;
    let (mut err, mut sig) = (0.0, 0.0);
    for m in range {
        let ideal = amp * (w * m as f64 + phi).sin();
        err += (y[m] as f64 - ideal).powi(2);
        sig += ideal * ideal;
    }
    (delay_out * rate_in / rate_out, 10.0 * (err / sig).log10())
}

#[test]
fn converted_lengths_are_cplusplus_lengths() {
    // ClipImporter: ceil (srcLen / (fromRate / toRate)).
    assert_eq!(converted_len(44_100, 44_100.0, 48_000.0), 48_000);
    assert_eq!(converted_len(48_000, 48_000.0, 44_100.0), 44_100);
    assert_eq!(converted_len(1, 48_000.0, 44_100.0), 1);
    assert_eq!(converted_len(1_000, 44_100.0, 48_000.0), 1_089); // 1088.43...
    assert_eq!(converted_len(0, 44_100.0, 48_000.0), 0);
}

#[test]
fn equal_rates_are_a_copy() {
    let x = sine(1_000.0, 48_000.0, 1_000, 0.5);
    let mut c = Converter::new(48_000.0, 48_000.0);
    assert_eq!(c.process(&x, x.len()), x);
}

#[test]
fn a_conversion_is_aligned_to_the_input_and_clean() {
    // Output sample m is the input at time m / ratio: no delay, no fraction of one, so an imported
    // clip lands where the file says. What is left is rubato's 1/256 of an input sample early (its
    // sinc table is offset by one oversampling step), about 89 ns at 44.1 kHz.
    for (from, to) in [
        (44_100.0, 48_000.0),
        (48_000.0, 44_100.0),
        (22_050.0, 48_000.0),
        (48_000.0, 96_000.0),
        (96_000.0, 44_100.0),
        (8_000.0, 48_000.0),
    ] {
        let mut c = Converter::new(from, to);
        for freq in [1_000.0, 3_000.0] {
            let x = sine(freq, from, from as usize, 0.5);
            let y = c.process(&x, converted_len(x.len(), from, to));
            assert_eq!(y.len(), converted_len(x.len(), from, to));
            let (delay, err) = alignment(&y, freq, to, from);
            println!(
                "{from} -> {to} Hz, {freq} Hz tone: delay {delay:+.6} input samples, error {err:.1} dB"
            );
            assert!(
                delay.abs() <= 1.0 / 256.0 + 1e-5,
                "{from} -> {to}: delay {delay}"
            );
            assert!(
                err < -60.0,
                "{from} -> {to} at {freq} Hz: error {err:.1} dB"
            );
        }
    }
}

#[test]
fn a_converted_span_is_the_same_as_the_whole_conversion() {
    // What a stream window does: convert a stretch of the input with a margin either side, starting
    // on the lattice, and keep the middle. It must be the same audio as converting the file whole.
    let (from, to) = (44_100.0, 48_000.0);
    let x = sine(5_000.0, from, 44_100, 0.5);
    let mut c = Converter::new(from, to);
    let whole = c.process(&x, converted_len(x.len(), from, to));
    let lattice_in = c.lattice_in(); // 147
    let lattice_out = c.lattice_out(); // 160
    assert_eq!((lattice_in, lattice_out), (147, 160));
    let margin = c.margin_in();
    assert!(
        margin.is_multiple_of(lattice_in) && margin >= 128,
        "margin {margin}"
    );
    let units = 100; // output starts at unit 100 of the lattice: input 14 700, output 16 000
    let in_start = units * lattice_in - margin;
    let out_skip = margin / lattice_in * lattice_out;
    let n = 4_096;
    let span = &x[in_start..in_start + margin + n * 147 / 160 + 2 * margin];
    let part = c.process(span, out_skip + n);
    let (mut worst, start) = (0.0f64, units * lattice_out);
    for i in 0..n {
        worst = worst.max((part[out_skip + i] as f64 - whole[start + i] as f64).abs());
    }
    let db = 20.0 * worst.max(1e-300).log10();
    println!("span against whole: worst difference {db:.1} dBFS");
    assert!(db < -140.0, "{db:.1} dBFS");
}

#[test]
fn the_bridge_keeps_a_dc_level_and_follows_its_ratio() {
    // The C++ checks of Resampler (Tests_Buffers): DC survives at ratio 1, ratio 0.5 halves.
    let mut r = Resampler::new(1, 1_024, 1.0);
    let input = vec![0.5f32; 512];
    let mut out = vec![-1.0f32; 2_048];
    let mut produced = 0;
    for _ in 0..4 {
        let (p, used) = r.process(1.0, &[&input], &mut [&mut out[produced..]]);
        assert_eq!(used, 512);
        produced += p;
    }
    assert!(produced > 1_900, "produced {produced} of 2048 in");
    assert!(
        (out[produced - 1] - 0.5).abs() < 1e-4,
        "DC {}",
        out[produced - 1]
    );

    let mut r = Resampler::new(1, 1_024, 0.5);
    let mut total = 0;
    for _ in 0..8 {
        let (p, _) = r.process(0.5, &[&input], &mut [&mut out[..]]);
        total += p;
    }
    let want = 8 * 512 / 2;
    println!("ratio 0.5: {total} frames out of {} in", 8 * 512);
    assert!(total.abs_diff(want) < 100, "{total}");
}

#[test]
fn the_bridge_output_does_not_depend_on_how_the_input_is_cut() {
    let input = sine(997.0, 48_000.0, 48_000, 0.5);
    let run = |cuts: &[usize]| {
        let mut r = Resampler::new(1, 1_024, 48_000.0 / 44_100.0);
        let mut out = Vec::new();
        let mut buf = vec![0.0f32; 4_096];
        let (mut pos, mut i) = (0, 0);
        while pos < input.len() {
            let n = cuts[i % cuts.len()].min(input.len() - pos);
            let (p, used) = r.process(
                48_000.0 / 44_100.0,
                &[&input[pos..pos + n]],
                &mut [&mut buf[..]],
            );
            assert_eq!(used, n);
            out.extend_from_slice(&buf[..p]);
            pos += n;
            i += 1;
        }
        out
    };
    let a = run(&[512]);
    let b = run(&[1, 700, 33, 512, 1_024, 5]);
    let n = a.len().min(b.len());
    assert!(n > 50_000);
    assert_eq!(a[..n], b[..n]);
}

#[test]
fn the_bridge_follows_a_drifting_ratio_cleanly() {
    let input = sine(1_000.0, 48_000.0, 144_000, 0.5);
    let mut r = Resampler::new(1, 1_024, 1.0);
    let mut out = Vec::new();
    let mut buf = vec![0.0f32; 2_048];
    for (block, chunk) in input.chunks(512).enumerate() {
        let (p, _) = r.process(quality::drift_ratio(block), &[chunk], &mut [&mut buf[..]]);
        out.extend_from_slice(&buf[..p]);
    }
    let (worst, median) = quality::drift_sinad(&out, 48_000.0, 1_000.0);
    println!(
        "bridge drift SINAD worst {worst:.1} dB, median {median:.1} dB (libsamplerate fastest: 120.2 / 133.0)"
    );
    assert!(worst > 120.2, "{worst:.1}");
    println!("bridge latency: {:.1} output frames", r.latency_frames());
    assert!(r.latency_frames() < 200.0);
}

#[test]
fn the_bridge_handles_several_channels_and_missing_output_room() {
    let a = sine(500.0, 48_000.0, 4_096, 0.5);
    let b = sine(700.0, 48_000.0, 4_096, 0.25);
    let mut r = Resampler::new(2, 4_096, 1.0);
    let mut l = vec![0.0f32; 100];
    let mut rr = vec![0.0f32; 100];
    // Room for 100 frames: the rest waits inside and comes out on the next calls.
    let (p, used) = r.process(1.0, &[&a, &b], &mut [&mut l, &mut rr]);
    assert_eq!((p, used), (100, 4_096));
    let mut total = p;
    for _ in 0..100 {
        let (p, used) = r.process(1.0, &[&[], &[]], &mut [&mut l, &mut rr]);
        assert_eq!(used, 0);
        total += p;
    }
    println!("two channels: {total} of 4096 frames out");
    assert!(total > 3_900 && total <= 4_096, "{total}");
    assert_eq!(r.channels(), 2);
}
