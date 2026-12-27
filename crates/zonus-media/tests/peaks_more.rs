//! Folder summaries, the recording trail, the detail read, the spectral store and the analysis job
//! (ported from Tests_FolderPeaks, Tests_StreamAudioSource's detail-read checks and
//! Tests_SpectralWaveforms' store and job checks).

use std::path::PathBuf;
use std::sync::{Arc, mpsc};
use std::time::Duration;
use zonus_media::peaks::{
    BUCKET_SAMPLES, BandPeaks, FolderClip, FolderPeaks, RecordPeaks, SpectrogramPeaks,
    WaveDetailRead, WaveformPeaks,
};
use zonus_media::source::{AudioSourcePtr, StreamAudioSource, make_ram_source};
use zonus_media::spectral::{Done, Kind, Request, SpectralAnalysisJob, store};

const BS: i64 = BUCKET_SAMPLES as i64;

fn temp_dir(test: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(test);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A source whose loudness is a known STAIRCASE: bucket b peaks at (b + 1) / 8.
fn staircase(buckets: usize) -> AudioSourcePtr {
    let mut buf = vec![0.0f32; buckets * BUCKET_SAMPLES];
    for b in 0..buckets {
        let a = (b + 1) as f32 / 8.0;
        for i in 0..BUCKET_SAMPLES {
            buf[b * BUCKET_SAMPLES + i] = if i % 2 == 1 { a } else { -a };
        }
    }
    make_ram_source(vec![buf])
}

fn clip(source: &AudioSourcePtr, start: i64) -> FolderClip<'_> {
    FolderClip {
        source,
        start,
        length: source.len() as i64,
        source_offset: 0,
        fade_in: 0,
        fade_out: 0,
        fade_in_curve: 0,
        fade_out_curve: 0,
        gain: 1.0,
        stretch_ratio: 1.0,
        reversed: false,
        looped: false,
        muted: false,
        realtime_stretched: false,
    }
}

/// A linear fade, as the engine's curve 0 is.
fn linear(_curve: i32, u: f64) -> f32 {
    u as f32
}

fn near(a: f32, b: f32) -> bool {
    (a - b).abs() <= 0.002
}

#[test]
fn one_clip_reproduces_its_source_bucket_for_bucket() {
    let src = staircase(8);
    let mut fp = FolderPeaks::default();
    fp.build(&[clip(&src, 0)], &|_| None, &linear);
    assert!(fp.is_built());
    assert_eq!(fp.first_sample(), 0);
    for b in 0..8 {
        let want = (b + 1) as f32 / 8.0;
        let (mn, mx) = fp.query(b * BS, (b + 1) * BS);
        assert!(near(mx, want) && near(mn, -want), "bucket {b}: {mn}..{mx}");
    }
}

#[test]
fn a_looped_clip_repeats_in_the_picture() {
    let src = staircase(8);
    let looped = FolderClip {
        looped: true,
        length: 20 * BS,
        ..clip(&src, 0)
    };
    let mut fp = FolderPeaks::default();
    fp.build(&[looped], &|_| None, &linear);
    for b in 0..20 {
        let want = ((b % 8) + 1) as f32 / 8.0;
        let (mn, mx) = fp.query(b * BS, (b + 1) * BS);
        assert!(
            near(mx, want) && near(mn, -want),
            "loop bucket {b}: {mn}..{mx}"
        );
    }
}

#[test]
fn merging_from_the_peaks_matches_merging_from_the_samples() {
    let src = staircase(8);
    let mut peaks = WaveformPeaks::default();
    peaks.build(src.ram().unwrap());
    let peaks = Arc::new(peaks);
    let (mut raw, mut bucketed) = (FolderPeaks::default(), FolderPeaks::default());
    raw.build(&[clip(&src, 3 * BS)], &|_| None, &linear);
    bucketed.build(&[clip(&src, 3 * BS)], &|_| Some(peaks.clone()), &linear);
    assert_eq!(raw.buckets(), bucketed.buckets());
    for b in 0..raw.buckets() as i64 {
        let s0 = raw.first_sample() + b * BS;
        assert_eq!(raw.query(s0, s0 + BS), bucketed.query(s0, s0 + BS));
    }
}

#[test]
fn overlaps_take_the_louder_and_gain_and_fades_are_baked_in() {
    let (quiet, loud) = (staircase(2), staircase(8));
    let mut fp = FolderPeaks::default();
    fp.build(
        &[
            clip(&quiet, 0),
            FolderClip {
                gain: 0.5,
                ..clip(&loud, 0)
            },
        ],
        &|_| None,
        &linear,
    );
    assert!(
        near(fp.query(0, BS).1, 0.125),
        "where both play, the louder"
    );
    assert!(
        near(fp.query(7 * BS, 8 * BS).1, 0.5),
        "past the short clip, the long one at its gain"
    );
    assert_eq!(fp.buckets(), 8);

    let src = staircase(8);
    let mut fp = FolderPeaks::default();
    fp.build(
        &[FolderClip {
            gain: 0.5,
            fade_in: 4 * BS,
            ..clip(&src, 0)
        }],
        &|_| None,
        &linear,
    );
    assert!(
        near(fp.query(0, BS).1, 0.0),
        "the first bucket sits at the start of the fade-in"
    );
    assert!(
        near(fp.query(7 * BS, 8 * BS).1, 0.5),
        "past the fade only the gain remains"
    );

    let src = staircase(4);
    let mut fp = FolderPeaks::default();
    fp.build(&[clip(&src, 10 * BS)], &|_| None, &linear);
    assert_eq!(fp.query(0, BS), (0.0, 0.0), "before the group, nothing");
    assert_eq!(
        fp.query(100 * BS, 101 * BS),
        (0.0, 0.0),
        "after it, likewise"
    );
}

#[test]
fn the_signature_moves_with_every_change_that_moves_the_picture() {
    let src = staircase(8);
    let base = FolderPeaks::signature_of(&[clip(&src, 0)]);
    assert_eq!(FolderPeaks::signature_of(&[clip(&src, 0)]), base);
    let changes: [(&str, FolderClip); 7] = [
        (
            "moving",
            FolderClip {
                start: 1,
                ..clip(&src, 0)
            },
        ),
        (
            "gain",
            FolderClip {
                gain: 0.5,
                ..clip(&src, 0)
            },
        ),
        (
            "mute",
            FolderClip {
                muted: true,
                ..clip(&src, 0)
            },
        ),
        (
            "trim",
            FolderClip {
                source_offset: BS,
                ..clip(&src, 0)
            },
        ),
        (
            "fade",
            FolderClip {
                fade_in: BS,
                ..clip(&src, 0)
            },
        ),
        (
            "reverse",
            FolderClip {
                reversed: true,
                ..clip(&src, 0)
            },
        ),
        (
            "loop",
            FolderClip {
                looped: true,
                ..clip(&src, 0)
            },
        ),
    ];
    for (what, c) in changes {
        assert_ne!(FolderPeaks::signature_of(&[c]), base, "{what}");
    }
    assert_ne!(
        FolderPeaks::signature_of(&[clip(&src, 0), clip(&src, 20 * BS)]),
        base
    );
    assert!(FolderPeaks::is_linear(&clip(&src, 0)));
    assert!(!FolderPeaks::is_linear(&FolderClip {
        realtime_stretched: true,
        ..clip(&src, 0)
    }));
}

#[test]
fn the_recording_trail_appends_and_halves_when_full() {
    let rp = RecordPeaks::default();
    rp.reset();
    let block: Vec<f32> = (0..2048 * 3)
        .map(|i| if i % 2048 == 7 { 0.75 } else { -0.25 })
        .collect();
    rp.push(&[&block[..1000]]);
    assert_eq!(rp.len(), 0, "a pair is appended only when it is full");
    rp.push(&[&block[1000..]]);
    assert_eq!((rp.len(), rp.samples_per_peak()), (3, 2048));
    assert_eq!(rp.get(1), (-0.25, 0.75));
    // Fill to capacity and one more: the trail halves and the span doubles.
    let one = vec![0.5f32; 2048];
    while rp.len() < 65_536 {
        rp.push(&[&one]);
    }
    rp.push(&[&one]);
    assert_eq!((rp.len(), rp.samples_per_peak()), (32_769, 4096));
    assert_eq!(rp.get(1), (-0.25, 0.75), "pairs 2 and 3 merged into 1");
}

#[test]
fn the_detail_read_answers_at_file_positions_and_refuses_what_it_lacks() {
    let dir = temp_dir("detail_read");
    let path = dir.join("ramp.wav");
    let x: Vec<f32> = (0..20_000).map(|i| (i % 1000) as f32 / 1000.0).collect();
    let spec = zonus_wav::WavSpec {
        channels: 2,
        sample_rate: 48_000,
        format: zonus_wav::SampleFormat::Int24,
    };
    zonus_wav::write_file(&path, spec, None, &[&x, &x]).unwrap();
    let src = StreamAudioSource::open(&path, 16_384, 0.0).unwrap();
    let mut d = WaveDetailRead::default();
    let (mut mn, mut mx) = (0.0f32, 0.0f32);
    assert!(!d.min_max(0, 0, 10, &mut mn, &mut mx), "nothing read yet");
    assert!(d.read(&*src, 2, 4_000, 6_000) && d.count() == 2_000);
    assert!(
        d.min_max(0, 4_500, 4_501, &mut mn, &mut mx) && (mx - 0.5).abs() < 1e-4,
        "{mx}"
    );
    assert!(d.min_max(1, 4_000, 6_000, &mut mn, &mut mx));
    assert!(
        !d.min_max(0, 3_999, 6_000, &mut mn, &mut mx),
        "one before: refused, not clamped"
    );
    assert!(
        !d.min_max(0, 4_000, 6_001, &mut mn, &mut mx),
        "one past: refused"
    );
    assert!(
        !d.min_max(0, 4_000, 4_000, &mut mn, &mut mx)
            && !d.min_max(5, 4_000, 6_000, &mut mn, &mut mx)
    );
    let (mut amn, mut amx) = (-0.9f32, 0.9f32);
    assert!(
        d.min_max(0, 4_500, 4_600, &mut amn, &mut amx) && amn <= -0.9 && amx >= 0.9,
        "folds INTO"
    );
    assert!(!d.read(&*src, 2, 0, WaveDetailRead::MAX_FRAMES as i64 + 1) && d.count() == 0);
    assert!(
        !d.min_max(0, 4_500, 4_501, &mut mn, &mut mx),
        "a refusal clears the read"
    );
    d.read(&*src, 2, 4_000, 6_000);
    d.reset();
    assert!(!d.min_max(0, 4_500, 4_501, &mut mn, &mut mx));
}

fn tone(hz: f64, n: usize, channels: usize) -> Vec<Vec<f32>> {
    vec![
        (0..n)
            .map(|i| (0.5 * (std::f64::consts::TAU * hz * i as f64 / 48_000.0).sin()) as f32)
            .collect();
        channels
    ]
}

#[test]
fn the_store_names_files_by_content_and_refuses_other_audio() {
    let dir = temp_dir("spectral_store");
    let a = tone(440.0, 48_000, 2);
    let (mut pa, mut pb, mut pc) = (
        WaveformPeaks::default(),
        WaveformPeaks::default(),
        WaveformPeaks::default(),
    );
    pa.build(&a);
    pb.build(&tone(441.0, 48_000, 2));
    pc.build(&a);
    let fp = pa.fingerprint();
    assert!(fp != 0 && fp == pc.fingerprint() && fp != pb.fingerprint());
    assert_eq!(store::name_for(0xab), "00000000000000ab");

    let mut bp = BandPeaks::default();
    bp.build(&a, 48_000.0);
    assert!(store::save(&dir, fp, &bp));
    assert!(store::file_for::<BandPeaks>(&dir, fp).exists());
    let back: BandPeaks = store::load(&dir, fp, 2).unwrap();
    assert_eq!(back.to_bytes(fp), bp.to_bytes(fp));
    assert!(
        store::load::<BandPeaks>(&dir, fp ^ 1, 2).is_none()
            && store::load::<BandPeaks>(&dir, fp, 1).is_none()
    );
    assert!(
        store::load::<SpectrogramPeaks>(&dir, fp, 2).is_none(),
        "the other kind is another file"
    );

    let other = temp_dir("spectral_store_copy");
    assert_eq!(store::copy_all(&dir, &other), 1);
    assert_eq!(store::copy_all(&dir, &other), 0, "already there");
    assert!(store::is_analysis_file(
        &store::file_for::<SpectrogramPeaks>(&dir, 1)
    ));
}

#[test]
fn the_job_computes_once_writes_and_the_next_one_only_loads() {
    let dir = temp_dir("spectral_job");
    let media = make_ram_source(tone(2_000.0, 96_000, 2));
    let fp = 0x5eed;
    for (kind, ext) in [(Kind::Bands, "wfb"), (Kind::Spectrogram, "wfs")] {
        let (tx, rx) = mpsc::channel();
        let job = SpectralAnalysisJob::new(|| true, move |d| tx.send(d).unwrap());
        job.set_store_dir(Some(dir.clone()));
        job.request(Request {
            key: fp,
            source: media.clone(),
            ram_rate: 48_000.0,
            priority: 0,
            kind,
        });
        let got = rx.recv_timeout(Duration::from_secs(20)).expect("delivered");
        match (&got, kind) {
            (Done::Bands(k, b), Kind::Bands) => assert!(*k == fp && b.sample_rate() == 48_000.0),
            (Done::Spectrogram(k, s), Kind::Spectrogram) => assert!(*k == fp && s.is_built()),
            _ => panic!("the wrong kind came back"),
        }
        assert_eq!(job.computed_count(), 1);
        assert!(dir.join(format!("{}.{ext}", store::name_for(fp))).exists());
        drop(job);

        // A job that may never compute still delivers: it loads the file.
        let (tx, rx) = mpsc::channel();
        let job = SpectralAnalysisJob::new(|| false, move |d| tx.send(d).unwrap());
        job.set_store_dir(Some(dir.clone()));
        job.request(Request {
            key: fp,
            source: media.clone(),
            ram_rate: 48_000.0,
            priority: 0,
            kind,
        });
        rx.recv_timeout(Duration::from_secs(20)).expect("loaded");
        assert_eq!(job.computed_count(), 0);
    }
}

#[test]
fn the_job_pauses_while_computing_is_not_allowed_and_writes_nothing_half_done() {
    let dir = temp_dir("spectral_job_pause");
    let allowed = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let (tx, rx) = mpsc::channel();
    let gate = allowed.clone();
    let job = SpectralAnalysisJob::new(
        move || gate.load(std::sync::atomic::Ordering::Relaxed),
        move |d| tx.send(d).unwrap(),
    );
    job.set_store_dir(Some(dir.clone()));
    job.request(Request {
        key: 77,
        source: make_ram_source(tone(500.0, 200_000, 1)),
        ram_rate: 48_000.0,
        priority: 0,
        kind: Kind::Bands,
    });
    assert!(
        rx.recv_timeout(Duration::from_millis(300)).is_err(),
        "nothing while the transport runs"
    );
    assert!(job.is_paused() && job.pending_count() == 1);
    assert!(!store::file_for::<BandPeaks>(&dir, 77).exists());
    allowed.store(true, std::sync::atomic::Ordering::Relaxed);
    rx.recv_timeout(Duration::from_secs(20))
        .expect("delivered once allowed");
    assert!(store::file_for::<BandPeaks>(&dir, 77).exists() && !job.is_paused());
}
