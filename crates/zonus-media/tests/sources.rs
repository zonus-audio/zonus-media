//! Audio sources: in RAM, and streamed from a file (ported from Tests_AudioSource,
//! Tests_StreamAudioSource and the stream half of Tests_WindowResample).

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use zonus_media::resample::{Converter, converted_len};
use zonus_media::source::{
    AudioSource, RamAudioSource, ReadAhead, StreamAudioSource, StreamOpenError,
};
use zonus_wav::{SampleFormat, WavSpec, write_file};

fn temp_dir(test: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(test);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A known value per sample, so a wrong window is a wrong NUMBER rather than merely quiet.
fn value_at(ch: usize, i: usize) -> f32 {
    ((i % 1000) as f64 / 1000.0) as f32 * if ch == 0 { 1.0 } else { -1.0 }
}

const TOTAL: usize = 200_000; // ~4 s at 48 kHz, several windows long
const WINDOW: usize = 16_384;

fn ramp_wav(dir: &std::path::Path) -> PathBuf {
    let path = dir.join("ramp.wav");
    let chans: Vec<Vec<f32>> = (0..2)
        .map(|c| (0..TOTAL).map(|i| value_at(c, i)).collect())
        .collect();
    let spec = WavSpec {
        channels: 2,
        sample_rate: 48_000,
        format: SampleFormat::Int24,
    };
    write_file(&path, spec, None, &[&chans[0], &chans[1]]).unwrap();
    path
}

fn sine_wav(dir: &std::path::Path, rate: u32, frames: usize, hz: f64) -> (PathBuf, Vec<f32>) {
    let path = dir.join(format!("sine{rate}.wav"));
    let x: Vec<f32> = (0..frames)
        .map(|i| (0.5 * (2.0 * std::f64::consts::PI * hz * i as f64 / rate as f64).sin()) as f32)
        .collect();
    let spec = WavSpec {
        channels: 1,
        sample_rate: rate,
        format: SampleFormat::Float32,
    };
    write_file(&path, spec, None, &[&x]).unwrap();
    (path, x)
}

/// A source with no RAM behind it: sample n of channel c is a known ramp, and reads are counted.
struct Synthetic {
    chans: usize,
    len: usize,
    reads: AtomicUsize,
}

impl Synthetic {
    fn value(c: usize, i: i64) -> f32 {
        (i % 100) as f32 / 100.0 + c as f32
    }
}

impl AudioSource for Synthetic {
    fn channels(&self) -> usize {
        self.chans
    }
    fn len(&self) -> usize {
        self.len
    }
    fn sample(&self, channel: usize, index: i64) -> f32 {
        if channel >= self.chans || index < 0 || index as usize >= self.len {
            return 0.0;
        }
        self.reads.fetch_add(1, Ordering::Relaxed);
        Self::value(channel, index)
    }
    fn magnitude(&self, channel: usize, start: i64, n: usize) -> f32 {
        (start..start + n as i64)
            .map(|i| self.sample(channel, i).abs())
            .fold(0.0, f32::max)
    }
}

#[test]
fn a_ram_source_answers_like_a_buffer_and_silence_outside_it() {
    let chans: Vec<Vec<f32>> = (0..2)
        .map(|c| (0..512).map(|i| Synthetic::value(c, i)).collect())
        .collect();
    let ram = RamAudioSource::new(chans.clone());
    assert_eq!((ram.channels(), ram.len()), (2, 512));
    assert_eq!(
        ram.ram().map(|r| r.len()),
        Some(2),
        "it hands out its buffer"
    );
    assert_eq!(ram.sample(1, 7), Synthetic::value(1, 7));
    assert_eq!(
        (ram.sample(0, 999_999), ram.sample(9, 0), ram.sample(0, -1)),
        (0.0, 0.0, 0.0)
    );
    assert_eq!(ram.magnitude(0, 0, 512), 0.99);
    assert_eq!(
        ram.magnitude(0, 500, 100),
        Synthetic::value(0, 511),
        "clamped to the end"
    );
    assert_eq!(ram.magnitude(5, 0, 10), 0.0);

    // An offline read past the end and wider than the source: silence and cleared channels.
    let mut a = vec![9.0f32; 20];
    let mut b = vec![9.0f32; 20];
    let mut c = vec![9.0f32; 20];
    ram.read_offline(500, &mut [&mut a, &mut b, &mut c]);
    assert_eq!(&a[..12], &chans[0][500..]);
    assert!(a[12..].iter().chain(&c).all(|&s| s == 0.0));
    // From before the start: what lies before sample 0 is silence, and the rest is in place.
    ram.read_offline(-5, &mut [&mut a]);
    assert_eq!(&a[..5], &[0.0; 5]);
    assert_eq!(&a[5..], &chans[0][..15]);
}

#[test]
fn a_source_without_ram_is_read_by_asking_it() {
    let synth = Synthetic {
        chans: 2,
        len: 512,
        reads: AtomicUsize::new(0),
    };
    assert!(synth.ram().is_none());
    let mut l = vec![0.0f32; 100];
    let mut r = vec![0.0f32; 100];
    synth.read_offline(10, &mut [&mut l, &mut r]);
    assert_eq!(l[0], Synthetic::value(0, 10));
    assert_eq!(r[89], Synthetic::value(1, 99));
    assert!(
        synth.reads.load(Ordering::Relaxed) >= 200,
        "the default reads through sample()"
    );
    let mut block = vec![0.0f32; 4];
    synth.read(508, &mut [&mut block]);
    assert_eq!(
        block,
        [
            Synthetic::value(0, 508),
            Synthetic::value(0, 509),
            Synthetic::value(0, 510),
            Synthetic::value(0, 511)
        ]
    );
}

#[test]
fn a_streamed_source_answers_from_its_windows_and_misses_with_silence() {
    let dir = temp_dir("sources_stream");
    let wav = ramp_wav(&dir);
    let stream = StreamAudioSource::open(&wav, WINDOW, 0.0).unwrap();
    assert_eq!((stream.channels(), stream.len()), (2, TOTAL));
    assert!(
        stream.ram().is_none(),
        "no contiguous buffer: every ram() caller takes its other path"
    );
    assert_eq!(stream.file(), Some(wav.as_path()));

    // The first window is filled at open, so playback from the top is covered before any reader.
    assert!((stream.sample(0, 10) - value_at(0, 10)).abs() < 1e-4);
    assert!((stream.sample(1, 500) - value_at(1, 500)).abs() < 1e-4);

    // Far outside every window: silence, not stale audio, and counted.
    stream.reset_miss_count();
    assert_eq!(stream.sample(0, 150_123), 0.0);
    assert!(stream.miss_count() > 0);

    // The reader turns the miss into audio.
    for _ in 0..8 {
        if stream.sample(0, 150_123) != 0.0 {
            break;
        }
        stream.service();
    }
    assert!((stream.sample(0, 150_123) - value_at(0, 150_123)).abs() < 1e-4);

    // Four windows: a split clip reads two places at once, and both stay ready.
    let (a, b) = (20, 150_123);
    for _ in 0..8 {
        stream.sample(0, a);
        stream.sample(0, b);
        stream.service();
    }
    assert!((stream.sample(0, a) - value_at(0, a as usize)).abs() < 1e-4);
    assert!((stream.sample(0, b) - value_at(0, b as usize)).abs() < 1e-4);

    // A block read answers the same as sample by sample.
    let mut l = vec![0.0f32; 64];
    stream.read(b - 10, &mut [&mut l]);
    assert!((l[10] - value_at(0, b as usize)).abs() < 1e-4);

    // Offline, the magnitude reads the file rather than the windows.
    let mag = stream.magnitude(0, 100_000, 1_000);
    assert!(mag > 0.9 && mag <= 1.0, "{mag}");
}

#[test]
fn reading_ahead_fills_the_next_window_before_the_playhead_gets_there() {
    let dir = temp_dir("sources_read_ahead");
    let wav = ramp_wav(&dir);
    let stream = StreamAudioSource::open(&wav, WINDOW, 0.0).unwrap();
    // Past the middle of window 0, the next one is asked for; one service fills it.
    stream.sample(0, (WINDOW / 2 + 1) as i64);
    stream.service();
    stream.reset_miss_count();
    assert!((stream.sample(0, WINDOW as i64 + 5) - value_at(0, WINDOW + 5)).abs() < 1e-4);
    assert_eq!(stream.miss_count(), 0);
}

#[test]
fn a_prefetch_fills_the_windows_a_locate_will_read_before_it_plays() {
    let dir = temp_dir("sources_prefetch");
    let wav = ramp_wav(&dir);
    let stream = StreamAudioSource::open(&wav, WINDOW, 0.0).unwrap();
    // A jump far from the open's window, read as the audio thread reads: no misses, and the right
    // numbers, to the end of the window that holds it.
    let at = 150_000i64;
    stream.prefetch(at);
    stream.reset_miss_count();
    let to_end = WINDOW - (at as usize % WINDOW);
    let mut l = vec![0.0f32; to_end];
    let mut r = vec![0.0f32; to_end];
    stream.read(at, &mut [&mut l, &mut r]);
    assert_eq!(stream.miss_count(), 0, "every frame was there");
    for (k, v) in l.iter().enumerate().step_by(97) {
        assert!(
            (v - value_at(0, at as usize + k)).abs() < 1e-4,
            "frame {k}: {v}"
        );
    }
    assert!((r[to_end - 1] - value_at(1, at as usize + to_end - 1)).abs() < 1e-4);
    // Out of range asks for nothing and harms nothing.
    stream.prefetch(-1);
    stream.prefetch(TOTAL as i64 + 10);
}

#[test]
fn a_request_ahead_of_a_jump_is_filled_beside_the_reading_and_keeps_its_window() {
    // A loop's wrap (the user, 2026-10-25): playing near its end, the engine asks for its start.
    let dir = temp_dir("sources_request");
    let wav = ramp_wav(&dir);
    let stream = StreamAudioSource::open(&wav, WINDOW, 0.0).unwrap();
    // Play on past the middle of window 4: the next window is asked for, as always.
    let near_end = (4 * WINDOW + WINDOW / 2 + 1) as i64;
    stream.prefetch(near_end);
    stream.sample(0, near_end);
    // The start of window 1, gone from memory once four others were read.
    let head = (WINDOW + 10) as i64;
    for w in 2..=4 {
        stream.prefetch((w * WINDOW) as i64);
    }
    stream.request(head);
    stream.service();
    stream.reset_miss_count();
    assert!(
        (stream.sample(0, head) - value_at(0, head as usize)).abs() < 1e-4
            && (stream.sample(0, (5 * WINDOW + 3) as i64) - value_at(0, 5 * WINDOW + 3)).abs()
                < 1e-4,
        "one service filled both: the head asked for and the next window"
    );
    assert_eq!(stream.miss_count(), 0, "no frame missed");
    // A request for a window held marks it used: fills that follow take others.
    for w in [6, 7, 8] {
        stream.request(head);
        stream.prefetch((w * WINDOW) as i64);
    }
    stream.reset_miss_count();
    stream.sample(0, head);
    assert_eq!(
        stream.miss_count(),
        0,
        "the head's window is still held after three fills"
    );
    // Out of range asks for nothing; a request is not a miss.
    stream.request(-1);
    stream.request(TOTAL as i64 + 10);
    assert_eq!(stream.miss_count(), 0);
}

#[test]
fn a_read_ahead_thread_fills_what_is_asked_for() {
    let dir = temp_dir("sources_thread");
    let wav = ramp_wav(&dir);
    let stream = StreamAudioSource::open(&wav, WINDOW, 0.0).unwrap();
    let reader = ReadAhead::start();
    reader.attach(&stream);
    let want = 170_001;
    let started = std::time::Instant::now();
    while stream.sample(0, want) == 0.0 {
        assert!(
            started.elapsed().as_secs() < 2,
            "the reader never filled the window"
        );
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    println!(
        "filled by the reader thread after {:.1} ms",
        started.elapsed().as_secs_f64() * 1e3
    );
    assert!((stream.sample(0, want) - value_at(0, want as usize)).abs() < 1e-4);
    drop(stream); // a source going away is simply forgotten by the thread
    drop(reader);
}

#[test]
fn concurrent_fills_never_show_a_wrong_sample() {
    // The audio thread reads while the reader refills windows under it. Every answer must be the
    // file's sample or silence, never a mix: that showed in C++ as a full-scale error once.
    let dir = temp_dir("sources_concurrent");
    let wav = ramp_wav(&dir);
    let stream = StreamAudioSource::open(&wav, 2_048, 0.0).unwrap();
    let reader = ReadAhead::start();
    reader.attach(&stream);
    let mut seed = 12_345u64;
    let (mut hits, mut wrong) = (0usize, 0usize);
    let started = std::time::Instant::now();
    while started.elapsed().as_millis() < 300 {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let i = ((seed >> 33) as usize) % TOTAL;
        let v = stream.sample(1, i as i64);
        if v != 0.0 {
            hits += 1;
            if (v - value_at(1, i)).abs() > 1e-4 {
                wrong += 1;
            }
        }
    }
    println!("{hits} hits while the reader refilled, {wrong} wrong");
    assert!(hits > 100);
    assert_eq!(wrong, 0);
}

#[test]
fn a_streamed_source_presents_another_rate_and_keeps_the_pitch() {
    let dir = temp_dir("sources_retarget");
    let frames = 2 * 44_100;
    let (wav, _) = sine_wav(&dir, 44_100, frames, 440.0);
    let tone = StreamAudioSource::open(&wav, WINDOW, 44_100.0).unwrap();
    // Through read_offline: getSample answers only from resident windows, and silence for the rest
    // would read as a lower frequency that looks exactly like a conversion fault.
    let heard = |src: &StreamAudioSource, from: i64, n: usize, rate: f64| {
        let mut block = vec![0.0f32; n];
        src.read_offline(from, &mut [&mut block]);
        let crossings = block
            .windows(2)
            .filter(|w| (w[0] < 0.0) != (w[1] < 0.0))
            .count();
        crossings as f64 * 0.5 * rate / n as f64
    };
    assert_eq!(tone.len(), frames);
    assert!(tone.set_target_rate(48_000.0));
    assert!(
        (tone.target_rate() - 48_000.0).abs() < 1.0 && (tone.file_rate() - 44_100.0).abs() < 1.0
    );
    assert!(tone.len().abs_diff(96_000) <= 2, "{}", tone.len());
    let hz = heard(&tone, 4_800, 38_400, 48_000.0);
    println!(
        "the tone reads {hz:.1} Hz at 48 kHz (unconverted it would read {:.1})",
        440.0 * 48_000.0 / 44_100.0
    );
    assert!((hz - 440.0).abs() < 3.0);

    assert!(tone.set_target_rate(44_100.0));
    assert_eq!(tone.len(), frames);
    assert!((heard(&tone, 4_410, 35_280, 44_100.0) - 440.0).abs() < 3.0);

    // A rate with no usable common grid is refused, and refusing changes nothing.
    assert!(!tone.set_target_rate(48_001.0));
    assert_eq!(tone.len(), frames);
    assert!((tone.target_rate() - 44_100.0).abs() < 1.0);
}

#[test]
fn a_streamed_source_at_another_rate_is_the_audio_the_ram_path_makes() {
    let dir = temp_dir("sources_stream_rate");
    let (file_rate, engine_rate) = (44_100.0, 48_000.0);
    let file_len = 3 * 44_100;
    let (wav, x) = sine_wav(&dir, 44_100, file_len, 440.0);
    let streamed = StreamAudioSource::open(&wav, 16_000, engine_rate).unwrap();
    let expected = (file_len as f64 * engine_rate / file_rate).round() as usize;
    assert!(streamed.len().abs_diff(expected) <= 1, "{}", streamed.len());

    // The reference: the whole file converted at once, which is what the importer keeps in RAM.
    let reference = Converter::new(file_rate, engine_rate)
        .process(&x, converted_len(x.len(), file_rate, engine_rate));
    let n = reference.len().min(streamed.len());
    let worst = |v: &dyn Fn(usize) -> f32| {
        (64..n - 64)
            .map(|i| (v(i) - reference[i]).abs())
            .fold(0.0f32, f32::max)
    };

    let mut off = vec![0.0f32; n];
    streamed.read_offline(0, &mut [&mut off]);
    let w_offline = worst(&|i| off[i]);
    // Through the windows, boundaries and all, with blocking fills as an export does.
    let w_windows = {
        streamed.set_blocking_reads(true);
        let w = worst(&|i| streamed.sample(0, i as i64));
        streamed.set_blocking_reads(false);
        w
    };
    let db = |v: f32| 20.0 * (v.max(1e-30) as f64).log10();
    println!(
        "offline read vs whole conversion: {:.1} dBFS; through the windows: {:.1} dBFS",
        db(w_offline),
        db(w_windows)
    );
    assert!(db(w_offline) < -140.0 && db(w_windows) < -140.0);

    assert!(matches!(
        StreamAudioSource::open(&wav, 16_000, 48_001.0),
        Err(StreamOpenError::NoCommonGrid { .. })
    ));
}

#[test]
fn an_offline_read_of_a_screenful_is_cheap() {
    // A zoomed-in waveform reads the file directly. The widest span a painter would read has to
    // fit in the 8 ms a paint has (asserted in release builds; debug builds print).
    let dir = temp_dir("sources_offline_cost");
    let wav = ramp_wav(&dir);
    let src = StreamAudioSource::open(&wav, WINDOW, 0.0).unwrap();
    let mut l = vec![0.0f32; TOTAL];
    let mut r = vec![0.0f32; TOTAL];
    src.read_offline(0, &mut [&mut l, &mut r]);
    let t0 = std::time::Instant::now();
    src.read_offline(0, &mut [&mut l, &mut r]);
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    println!("{TOTAL} stereo frames read offline in {ms:.3} ms");
    if !cfg!(debug_assertions) {
        assert!(ms < 8.0, "{ms:.3} ms");
    }
}

#[test]
fn what_cannot_stream_says_why() {
    let dir = temp_dir("sources_refusals");
    assert!(matches!(
        StreamAudioSource::open(dir.join("missing.wav"), WINDOW, 0.0),
        Err(StreamOpenError::Wav(_))
    ));
    let empty = dir.join("empty.wav");
    let spec = WavSpec {
        channels: 1,
        sample_rate: 48_000,
        format: SampleFormat::Int16,
    };
    write_file(&empty, spec, None, &[&[]]).unwrap();
    assert!(matches!(
        StreamAudioSource::open(&empty, WINDOW, 0.0),
        Err(StreamOpenError::Empty)
    ));
    let _: Arc<dyn AudioSource> = StreamAudioSource::open(ramp_wav(&dir), WINDOW, 0.0).unwrap();
}

/// Blocking reads belong to a SOURCE, not to the process: an offline render's own source fills a
/// missed window then and there, while a source the live engine plays keeps answering a miss with
/// silence and a request to the read-ahead -- whatever an offline render does meanwhile, on any
/// thread. (A process-wide switch let a freeze turn the live sources' misses into disk reads on
/// the audio thread, and let one test's render end another's.)
#[test]
fn blocking_reads_are_a_sources_own() {
    let dir = temp_dir("blocking_reads_are_a_sources_own");
    let path = ramp_wav(&dir);
    let live = StreamAudioSource::open(&path, WINDOW, 0.0).unwrap();
    let offline = StreamAudioSource::open(&path, WINDOW, 0.0).unwrap();
    offline.set_blocking_reads(true);
    assert!(offline.blocking_reads() && !live.blocking_reads());

    // The offline source reads the whole file from another thread while the live one is asked
    // for a frame far from anything resident.
    let far = (TOTAL - 1000) as i64;
    let walker = {
        let offline = Arc::clone(&offline);
        std::thread::spawn(move || {
            (0..TOTAL as i64)
                .step_by(97)
                .all(|i| (offline.sample(0, i) - value_at(0, i as usize)).abs() < 1e-4)
        })
    };
    let mut live_answers = Vec::new();
    while !walker.is_finished() {
        live_answers.push(live.sample(0, far));
    }
    assert!(
        walker.join().unwrap(),
        "the offline source read every window it missed"
    );
    assert!(
        live_answers.iter().all(|v| *v == 0.0),
        "the live source never filled on its own thread: a miss is silence"
    );
    assert!(
        live.miss_count() > 0,
        "and was counted, for the read-ahead to fill"
    );
    assert_eq!(
        offline.miss_count(),
        0,
        "the offline one filled instead of missing"
    );
}
