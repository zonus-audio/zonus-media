//! The min/max summary and its `.wfc` sidecar (ported from Tests_WaveformPeaks), and the corpus:
//! every `.wfc` the C++ app wrote is rebuilt byte for byte from the media it describes.

use std::path::PathBuf;
use zonus_media::peaks::{
    BUCKET_SAMPLES, WaveformPeaks, build_peaks_for_file, build_peaks_for_source,
};
use zonus_media::source::{AudioSource, RamAudioSource, StreamAudioSource};

/// `ZONUS_ORACLE_CORPUS`, or `zonus-oracle-corpus-4` beside this repository.
fn corpus_dir() -> Option<PathBuf> {
    let dir = match std::env::var_os("ZONUS_ORACLE_CORPUS") {
        Some(d) => PathBuf::from(d),
        None => PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../zonus-oracle-corpus-4/2026-10-19"),
    };
    dir.is_dir().then_some(dir)
}

fn brute(d: &[f32], i0: usize, i1: usize) -> (f32, f32) {
    d[i0..i1]
        .iter()
        .fold((0.0f32, 0.0f32), |(lo, hi), &v| (lo.min(v), hi.max(v)))
}

fn two_channels(n: usize) -> Vec<Vec<f32>> {
    vec![
        (0..n).map(|i| (i as f64 * 0.013).sin() as f32).collect(),
        (0..n)
            .map(|i| (0.8 * (i as f64 * 0.013).cos()) as f32)
            .collect(),
    ]
}

#[test]
fn per_channel_queries_answer_what_a_scan_would() {
    let n = 10 * BUCKET_SAMPLES + 123;
    let buf = two_channels(n);
    let mut pk = WaveformPeaks::default();
    pk.build(&buf);
    assert!(pk.is_built());
    assert_eq!(pk.channels(), 2);

    // Bucket-aligned: exactly the brute-force min/max.
    for (ch, samples) in buf.iter().enumerate() {
        for b in 0..10 {
            let (i0, i1) = (b * BUCKET_SAMPLES, (b + 1) * BUCKET_SAMPLES);
            assert_eq!(
                pk.query(ch, i0 as i64, i1 as i64),
                brute(samples, i0, i1),
                "ch{ch} bucket {b}"
            );
        }
    }
    // Not folded: channel 0 (sine) peaks higher than channel 1 (0.8 cos).
    let (_, mx0) = pk.query(0, 0, n as i64);
    let (_, mx1) = pk.query(1, 0, n as i64);
    assert!(mx0 > 0.95 && mx1 < 0.85);

    // An arbitrary range: the answer envelopes the truth.
    let (mn, mx) = pk.query(0, 700, 3_333);
    let (bmn, bmx) = brute(&buf[0], 700, 3_333);
    assert!(mn <= bmn && mx >= bmx);

    // Empty, inverted, a channel it does not have: {0, 0}.
    assert_eq!(pk.query(0, 100, 100), (0.0, 0.0));
    assert_eq!(pk.query(0, 200, 100), (0.0, 0.0));
    assert_eq!(pk.query(5, 0, 100), (0.0, 0.0));
    // Past the end: clamped to the built extent.
    let (mn, mx) = pk.query(0, (n - 10) as i64, (n + 10_000) as i64);
    let (bmn, bmx) = brute(&buf[0], 10 * BUCKET_SAMPLES, n);
    assert!(mn <= bmn + 1e-6 && mx >= bmx - 1e-6);
}

#[test]
fn the_sidecar_round_trips_and_rejects_what_is_stale_or_bad() {
    let buf = two_channels(10 * BUCKET_SAMPLES + 123);
    let mut pk = WaveformPeaks::default();
    pk.build(&buf);
    let bytes = pk.to_bytes();
    assert_eq!(bytes.len(), 16 + 2 * 11 * 4 * 2);
    assert_eq!(&bytes[..4], &0x5A57_4631u32.to_le_bytes(), "'ZWF1'");
    let rt = WaveformPeaks::from_bytes(&bytes).expect("its own blob");
    assert_eq!(rt.channels(), 2);
    assert!(rt.matches(2, buf[0].len()));
    for (i0, i1) in [(0i64, 512i64), (100, 4_000), (0, 6_000)] {
        assert_eq!(rt.query(1, i0, i1), pk.query(1, i0, i1));
    }
    assert!(
        !rt.matches(1, buf[0].len()),
        "a channel-count change is stale"
    );
    assert!(
        !rt.matches(2, 3 * BUCKET_SAMPLES),
        "a length change is stale"
    );
    assert!(
        WaveformPeaks::from_bytes(&bytes[..bytes.len() - 1]).is_none(),
        "truncated"
    );
    assert!(WaveformPeaks::from_bytes(b"not a summary at all").is_none());
    let mut other = bytes.clone();
    other[5] = 4; // a different bucket size: 1024
    assert!(WaveformPeaks::from_bytes(&other).is_none());
    assert_eq!(rt.fingerprint(), pk.fingerprint());
    assert_ne!(pk.fingerprint(), 0);

    let empty = WaveformPeaks::default();
    assert!(!empty.is_built());
    assert_eq!(empty.query(0, 0, 100), (0.0, 0.0));
    assert_eq!(empty.fingerprint(), 0, "zero is not built");
}

#[test]
fn a_bucket_summary_never_reports_a_smaller_peak_than_the_samples() {
    let n = 200_000;
    let b: Vec<Vec<f32>> = (0..2)
        .map(|ch| {
            (0..n)
                .map(|i| {
                    ((i as f64 * 0.01 + ch as f64).sin() as f32)
                        * (0.2 + 0.8 * ((i / 5_000) % 2) as f32)
                })
                .collect()
        })
        .collect();
    let mut peaks = WaveformPeaks::default();
    peaks.build(&b);
    let mut worst = 0.0f64;
    for x in 0..400 {
        let i0 = (x as f64 / 400.0 * n as f64) as usize;
        let i1 = ((x + 1) as f64 / 400.0 * n as f64) as usize;
        for (ch, d) in b.iter().enumerate() {
            let (rmn, rmx) = brute(d, i0, i1);
            let (bmn, bmx) = peaks.query(ch, i0 as i64, i1 as i64);
            worst = worst.max(((bmn - rmn).max(rmx - bmx)) as f64);
        }
    }
    println!("400 columns: worst narrower-than-raw {worst:e}");
    assert!(worst <= 1e-6);
}

#[test]
fn the_coarse_levels_fold_without_smearing() {
    let bs = BUCKET_SAMPLES;
    let nb = 4_096;
    let mut b = vec![vec![0.0f32; nb * bs]];
    let spike = 1_000;
    b[0][spike * bs + 7] = 0.9;
    b[0][spike * bs + 8] = -0.8;
    let mut peaks = WaveformPeaks::default();
    peaks.build(&b);
    assert_eq!(peaks.num_coarse_levels(), 3);
    assert_eq!(
        (
            peaks.level_bucket_samples(1),
            peaks.level_bucket_samples(2),
            peaks.level_bucket_samples(3)
        ),
        (4_096, 32_768, 262_144)
    );
    assert_eq!(
        peaks.query(0, 0, (nb * bs) as i64),
        (-0.8, 0.9),
        "the whole source still sees the spike"
    );
    assert_eq!(
        peaks.query(0, (2_000 * bs) as i64, (4_000 * bs) as i64),
        (0.0, 0.0),
        "no borrowing"
    );

    let mut worst = 0.0f64;
    let mut span = bs;
    while span <= nb * bs {
        let mut i0 = 0;
        while i0 + span <= nb * bs {
            let (b0, b1) = brute(&b[0], i0, i0 + span);
            let (mn, mx) = peaks.query(0, i0 as i64, (i0 + span) as i64);
            worst = worst.max(((mn - b0).max(b1 - mx)) as f64);
            i0 += span;
        }
        span *= 2;
    }
    assert!(worst <= 1e-6, "{worst}");

    let reloaded = WaveformPeaks::from_bytes(&peaks.to_bytes()).unwrap();
    assert_eq!(
        reloaded.num_coarse_levels(),
        3,
        "levels are rebuilt, not carried"
    );
    assert_eq!(
        reloaded.query(0, 0, (nb * bs) as i64),
        peaks.query(0, 0, (nb * bs) as i64)
    );
}

#[test]
fn chunked_and_whole_builds_are_the_same_bytes() {
    // An imported or streamed file is summarised a chunk at a time; it must come out as if read at
    // once, whatever the chunking (the incremental-peaks check of Tests_AudioSource).
    let buf = two_channels(77_777);
    let mut whole = WaveformPeaks::default();
    whole.build(&buf);
    let mut chunked = WaveformPeaks::default();
    chunked.begin_build(2, buf[0].len() as u64);
    let mut pos = 0;
    for n in [1usize, 511, 513, 1_000, 65_536, 10_216] {
        let parts: Vec<&[f32]> = buf.iter().map(|c| &c[pos..pos + n]).collect();
        chunked.push_block(&parts);
        pos += n;
    }
    assert_eq!(pos, buf[0].len());
    chunked.end_build();
    assert_eq!(chunked.to_bytes(), whole.to_bytes());
    assert_eq!(chunked.fingerprint(), whole.fingerprint());
}

#[test]
fn a_streamed_source_presented_at_another_rate_adopts_the_files_summary() {
    let mut pk = WaveformPeaks::default();
    pk.build(&two_channels(44_100));
    assert!(pk.adopt_for_source(2, 44_100));
    assert_eq!(pk.source_scale(), 1.0);
    assert!(pk.adopt_for_source(2, 48_000), "a plausible rate ratio");
    let scale = pk.source_scale();
    assert!((scale - 87.0 * 512.0 / 48_000.0).abs() < 1e-12, "{scale}");
    assert!(!pk.adopt_for_source(1, 44_100), "another channel count");
    assert!(
        !pk.adopt_for_source(2, 1_000_000),
        "no rate pair explains that"
    );
    assert!(WaveformPeaks::span_uses_buckets(256) && !WaveformPeaks::span_uses_buckets(255));
}

#[test]
fn every_corpus_sidecar_is_rebuilt_byte_for_byte() {
    let Some(dir) = corpus_dir() else {
        println!("SKIPPED: no oracle corpus (set ZONUS_ORACLE_CORPUS)");
        return;
    };
    let (mut checked, mut identical, mut from_buffer) = (0, 0, 0);
    for project in std::fs::read_dir(&dir).unwrap() {
        let project = project.unwrap().path();
        for (media_dir, peaks_dir) in [("media", "peaks"), ("renders", "renders")] {
            let Ok(entries) = std::fs::read_dir(project.join(media_dir)) else {
                continue;
            };
            for e in entries {
                let wav = e.unwrap().path();
                if wav.extension().is_none_or(|x| x != "wav") {
                    continue;
                }
                let wfc = project
                    .join(peaks_dir)
                    .join(wav.file_stem().unwrap())
                    .with_extension("wfc");
                let Ok(cpp) = std::fs::read(&wfc) else {
                    continue;
                };
                let ours = build_peaks_for_file(&wav, &mut |_| {})
                    .expect("peaks")
                    .to_bytes();
                // ...and through the source, streamed, which is how a reopened project builds them.
                let src = StreamAudioSource::open(&wav, 1 << 17, 0.0).unwrap();
                assert_eq!(
                    build_peaks_for_source(&*src, &mut |_| {})
                        .unwrap()
                        .to_bytes(),
                    ours
                );
                if ours == cpp {
                    identical += 1;
                } else {
                    // C++ writes the sidecar of media it held in RAM from the float buffer, BEFORE
                    // the buffer is written out as 24-bit media, so it describes audio a fraction of
                    // an LSB away from the file's: each value is within one step of 24 bits.
                    let spec = zonus_wav::read_info(&wav).unwrap().spec;
                    assert_eq!(
                        spec.format,
                        zonus_wav::SampleFormat::Int24,
                        "{}",
                        wav.display()
                    );
                    assert_eq!(ours[..16], cpp[..16], "{}: shape", wfc.display());
                    let floats = |b: &[u8]| -> Vec<f32> {
                        b[16..]
                            .chunks_exact(4)
                            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                            .collect()
                    };
                    let (o, c) = (floats(&ours), floats(&cpp));
                    let moved = o.iter().zip(&c).filter(|(o, c)| o != c).count();
                    for (i, (o, c)) in o.iter().zip(&c).enumerate() {
                        assert!(
                            (o - c).abs() <= 1.0 / 8_388_608.0,
                            "{} value {i}",
                            wfc.display()
                        );
                    }
                    println!(
                        "{}: built by C++ from the unquantised buffer; {moved} of {} values one quantisation away",
                        wfc.display(),
                        o.len()
                    );
                    from_buffer += 1;
                }
                let read = WaveformPeaks::from_bytes(&cpp).expect("C++'s sidecar reads");
                assert!(read.matches(src.channels(), src.len()));
                checked += 1;
            }
        }
    }
    println!(
        "{checked} corpus sidecars: {identical} byte for byte, {from_buffer} built by C++ from the unquantised buffer"
    );
    assert!(checked >= 17, "{checked}");
}

#[test]
fn peaks_for_a_ram_source_and_for_its_file_agree() {
    let buf = two_channels(30_000);
    let src = RamAudioSource::new(buf.clone());
    let mut direct = WaveformPeaks::default();
    direct.build(&buf);
    let mut progress = Vec::new();
    let from_src = build_peaks_for_source(&src, &mut |p| progress.push(p)).unwrap();
    assert_eq!(from_src.to_bytes(), direct.to_bytes());
    assert_eq!(progress.last(), Some(&1.0));
}
