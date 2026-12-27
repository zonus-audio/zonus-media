//! Import: decoding every accepted format, resampling to the project's rate, and putting the
//! audio into the project's media folder so the clip can stream it (ported from ClipImporter's
//! behaviour and the import half of Tests_StreamedMedia).

use std::path::{Path, PathBuf};
use zonus_media::import::{
    AUDIO_EXTENSIONS, ImportError, StreamTarget, decode_file, import_file, imported_media_name,
    probe_file, resample_buffer, wildcard_for,
};
use zonus_media::resample::{Converter, converted_len};
use zonus_media::source::ReadAhead;

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

fn temp_dir(test: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(test);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// tone.wav, as zonus-wav reads it: the reference every decode is compared with.
fn reference() -> Vec<Vec<f32>> {
    zonus_wav::read_file(fixture("tone.wav")).unwrap().channels
}

fn rms(x: &[f32]) -> f64 {
    (x.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / x.len() as f64).sqrt()
}

#[test]
fn the_accepted_extensions_are_the_cplusplus_list() {
    assert_eq!(AUDIO_EXTENSIONS, "wav;wave;aif;aiff;flac;ogg;mp3;m4a");
    assert_eq!(wildcard_for("wav;aif"), "*.wav;*.aif");
}

#[test]
fn a_media_name_keeps_the_stem_readable_and_unique() {
    let a = imported_media_name(Path::new("/x/My: Bass?.wav"), "import");
    let b = imported_media_name(Path::new("/y/My: Bass?.wav"), "import");
    println!("{a}");
    assert_ne!(a, b, "two files of one name stay two");
    let (prefix, rest) = a.split_once('_').unwrap();
    let (tag, stem) = rest.split_once('_').unwrap();
    assert_eq!(prefix, "import");
    assert!(
        tag.len() == 12
            && tag
                .chars()
                .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()),
        "{tag}"
    );
    assert_eq!(stem, "My_ Bass_.wav", "characters a file system refuses");
    let long = imported_media_name(Path::new(&format!("{}.flac", "é".repeat(60))), "rec");
    assert!(long.starts_with("rec_"));
    assert_eq!(
        long.rsplit_once('_').unwrap().1,
        format!("{}.wav", "é".repeat(40)),
        "40 characters, not bytes"
    );
    assert!(imported_media_name(Path::new("a.wav"), "").starts_with("import_"));
}

#[test]
fn lossless_formats_decode_to_the_samples_of_the_wav() {
    let want = reference();
    for name in ["tone.wav", "tone.aiff", "tone.flac", "tone-alac.m4a"] {
        let got = decode_file(&fixture(name)).unwrap();
        assert_eq!(got.sample_rate, 44_100, "{name}");
        assert_eq!(got.channels.len(), 2, "{name}");
        assert_eq!(got.channels[0].len(), want[0].len(), "{name}: length");
        let worst = got
            .channels
            .iter()
            .zip(&want)
            .flat_map(|(g, w)| g.iter().zip(w).map(|(a, b)| (a - b).abs()))
            .fold(0.0f32, f32::max);
        println!("{name}: worst difference from the WAV {worst:e}");
        assert_eq!(worst, 0.0, "{name}");
    }
}

#[test]
fn aac_decodes_to_the_same_tone() {
    // Lossy, and the encoder adds its own delay: compare level and pitch, not samples.
    let want = reference();
    let got = decode_file(&fixture("tone-aac.m4a")).unwrap();
    assert_eq!((got.sample_rate, got.channels.len()), (44_100, 2));
    let body = |x: &[f32]| x[4_096..x.len().min(20_000)].to_vec();
    for (c, (g, w)) in got.channels.iter().zip(&want).enumerate() {
        let (lg, lw) = (rms(&body(g)), rms(&body(w)));
        let crossings = body(g)
            .windows(2)
            .filter(|p| (p[0] < 0.0) != (p[1] < 0.0))
            .count();
        let hz = crossings as f64 * 0.5 * 44_100.0 / body(g).len() as f64;
        println!("aac ch{c}: rms {lg:.4} (wav {lw:.4}), {hz:.1} Hz");
        assert!((20.0 * (lg / lw).log10()).abs() < 0.5);
        assert!((hz - if c == 0 { 440.0 } else { 1_000.0 }).abs() < 5.0);
    }
}

#[test]
fn what_is_not_audio_says_so() {
    let dir = temp_dir("import_not_audio");
    let junk = dir.join("notes.wav");
    std::fs::write(&junk, b"this is text, not a WAV").unwrap();
    assert!(matches!(
        decode_file(&junk),
        Err(ImportError::Unreadable(_))
    ));
    let empty = dir.join("empty.wav");
    let spec = zonus_wav::WavSpec {
        channels: 1,
        sample_rate: 48_000,
        format: zonus_wav::SampleFormat::Int16,
    };
    zonus_wav::write_file(&empty, spec, None, &[&[]]).unwrap();
    assert!(matches!(
        import_file(&empty, 48_000.0, None, &mut |_| {}),
        Err(ImportError::Empty(_))
    ));
    assert!(import_file(dir.join("missing.flac"), 48_000.0, None, &mut |_| {}).is_err());
}

#[test]
fn a_ram_import_is_resampled_to_the_project_rate() {
    let x = reference();
    let mut progress = Vec::new();
    let imp = import_file(fixture("tone.flac"), 48_000.0, None, &mut |p| {
        progress.push(p)
    })
    .unwrap();
    assert_eq!(imp.name, "tone");
    assert_eq!(
        imp.source_rate, 44_100.0,
        "the ORIGINAL rate, kept as metadata"
    );
    assert!(imp.file.media.is_none(), "in RAM: no media file");
    let ram = imp.source.ram().expect("a RAM source");
    let n = converted_len(x[0].len(), 44_100.0, 48_000.0);
    assert_eq!(ram[0].len(), n);
    let want = Converter::new(44_100.0, 48_000.0).process(&x[1], n);
    assert_eq!(ram[1], want, "the same conversion every path uses");
    assert!(
        progress.windows(2).all(|p| p[0] <= p[1]) && progress.last() == Some(&1.0),
        "{progress:?}"
    );

    // At the file's own rate, a copy of the samples.
    let same = import_file(fixture("tone.aiff"), 44_100.0, None, &mut |_| {}).unwrap();
    assert_eq!(same.source.ram().unwrap(), x.as_slice());
}

#[test]
fn resample_buffer_converts_every_channel_and_copies_at_ratio_one() {
    let x = reference();
    let out = resample_buffer(&x, 44_100.0, 48_000.0, &mut |_| {}).unwrap();
    assert_eq!(out.len(), 2);
    assert_eq!(out[0].len(), converted_len(x[0].len(), 44_100.0, 48_000.0));
    assert_eq!(
        resample_buffer(&x, 44_100.0, 44_100.0, &mut |_| {}).unwrap(),
        x
    );
    assert!(
        resample_buffer(&x, 0.0, 48_000.0, &mut |_| {}).is_none(),
        "nonsense rates"
    );
    assert_eq!(
        resample_buffer(&[Vec::new()], 44_100.0, 48_000.0, &mut |_| {}).unwrap(),
        [Vec::<f32>::new()]
    );
}

#[test]
fn a_usable_wav_is_copied_into_the_project_and_streamed() {
    let dir = temp_dir("import_streamed_copy");
    let reader = ReadAhead::start();
    let target = StreamTarget {
        peaks_dir: Some(dir.join("peaks")),
        ..StreamTarget::new(dir.join("media"), &reader)
    };
    let imp = import_file(fixture("tone.wav"), 44_100.0, Some(&target), &mut |_| {}).unwrap();
    let media = imp.file.media.clone().expect("a media file");
    assert_eq!(media.parent(), Some(dir.join("media").as_path()));
    assert!(
        media
            .file_name()
            .unwrap()
            .to_str()
            .unwrap()
            .starts_with("import_")
    );
    assert!(media.to_str().unwrap().ends_with("_tone.wav"));
    assert!(!imp.file.converted, "kept as it was");
    assert_eq!(imp.file.source_channels, 2);
    assert_eq!(
        std::fs::read(&media).unwrap(),
        std::fs::read(fixture("tone.wav")).unwrap(),
        "byte for byte"
    );
    assert!(imp.source.ram().is_none(), "it streams");
    assert_eq!(imp.source.file(), Some(media.as_path()));
    assert_eq!(imp.source.len(), 22_050);
    let mut l = vec![0.0f32; 100];
    imp.source.read_offline(1_000, &mut [&mut l]);
    assert_eq!(&l[..], &reference()[0][1_000..1_100]);

    // The sidecar is written next to nothing but the bundle's peaks/, named after the media.
    let peaks = imp.peaks.as_ref().expect("peaks built along the way");
    assert!(peaks.matches(2, 22_050));
    let wfc = dir
        .join("peaks")
        .join(media.file_stem().unwrap())
        .with_extension("wfc");
    assert_eq!(std::fs::read(&wfc).unwrap(), peaks.to_bytes());
}

#[test]
fn an_unusable_file_is_converted_into_the_project_and_streamed() {
    let dir = temp_dir("import_streamed_convert");
    let reader = ReadAhead::start();
    let target = StreamTarget {
        name_prefix: "rec".into(),
        ..StreamTarget::new(dir.join("media"), &reader)
    };
    // Compressed: converted to a 24-bit WAV at the file's rate.
    let flac = import_file(fixture("tone.flac"), 44_100.0, Some(&target), &mut |_| {}).unwrap();
    let media = flac.file.media.clone().unwrap();
    assert!(flac.file.converted);
    assert!(
        media
            .file_name()
            .unwrap()
            .to_str()
            .unwrap()
            .starts_with("rec_")
    );
    let info = zonus_wav::read_info(&media).unwrap();
    assert_eq!(
        (info.spec.format, info.spec.sample_rate, info.frames),
        (zonus_wav::SampleFormat::Int24, 44_100, 22_050)
    );
    assert!(flac.source.ram().is_none());
}

/// The largest difference between two signals, in dBFS (-inf when they are identical).
fn worst_db(a: &[f32], b: &[f32]) -> f64 {
    let worst = a
        .iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs() as f64)
        .fold(0.0, f64::max);
    20.0 * worst.log10()
}

#[test]
fn a_wav_at_another_rate_is_kept_at_its_own_and_converted_as_it_plays() {
    let dir = temp_dir("import_streamed_other_rate");
    let reader = ReadAhead::start();
    let target = StreamTarget::new(dir.join("media"), &reader);
    let wav = import_file(fixture("tone.wav"), 48_000.0, Some(&target), &mut |_| {}).unwrap();
    let media = wav.file.media.clone().unwrap();
    assert!(!wav.file.converted, "kept as it was");
    assert_eq!(wav.source_rate, 44_100.0);
    assert_eq!(
        std::fs::read(&media).unwrap(),
        std::fs::read(fixture("tone.wav")).unwrap(),
        "byte for byte, at 44.1 kHz"
    );
    assert!(wav.source.ram().is_none(), "it streams");

    // Presented at the engine's rate: the length and the audio of converting the file whole.
    let n = converted_len(22_050, 44_100.0, 48_000.0);
    assert_eq!(wav.source.len(), n);
    let r = reference();
    let (mut l, mut rr) = (vec![0.0f32; n], vec![0.0f32; n]);
    wav.source.read_offline(0, &mut [&mut l, &mut rr]);
    for (c, (got, input)) in [&l, &rr].into_iter().zip(&r).enumerate() {
        let want = Converter::new(44_100.0, 48_000.0).process(input, n);
        let db = worst_db(got, &want);
        println!("channel {c} at 48 kHz against the whole-file conversion: worst {db:.1} dBFS");
        assert!(db < -120.0, "channel {c}: worst {db:.1} dBFS");
    }
}

#[test]
fn a_project_switched_back_to_the_files_rate_plays_the_original() {
    // Imported into 48 kHz, played at 44.1 kHz: the original, not 44.1 -> 48 -> 44.1.
    let dir = temp_dir("import_streamed_round_trip");
    let reader = ReadAhead::start();
    let target = StreamTarget::new(dir.join("media"), &reader);
    let wav = import_file(fixture("tone.wav"), 48_000.0, Some(&target), &mut |_| {}).unwrap();
    let media = wav.file.media.unwrap();
    let back = zonus_media::source::StreamAudioSource::open(&media, 1 << 17, 44_100.0).unwrap();
    let source: &dyn zonus_media::source::AudioSource = back.as_ref();
    assert_eq!(source.len(), 22_050);
    let r = reference();
    let (mut l, mut rr) = (vec![0.0f32; 22_050], vec![0.0f32; 22_050]);
    source.read_offline(0, &mut [&mut l, &mut rr]);
    for (c, (got, want)) in [&l, &rr].into_iter().zip(&r).enumerate() {
        let db = worst_db(got, want);
        println!("channel {c} back at 44.1 kHz against the original: worst {db} dBFS");
        assert_eq!(got, want, "channel {c}: worst {db} dBFS");
    }
}

#[test]
fn a_compressed_file_at_another_rate_is_decoded_at_its_own() {
    let dir = temp_dir("import_streamed_flac_other_rate");
    let reader = ReadAhead::start();
    let target = StreamTarget::new(dir.join("media"), &reader);
    let flac = import_file(fixture("tone.flac"), 48_000.0, Some(&target), &mut |_| {}).unwrap();
    assert!(flac.file.converted, "decoded to a WAV");
    assert_eq!(flac.source_rate, 44_100.0);
    let info = zonus_wav::read_info(flac.file.media.as_ref().unwrap()).unwrap();
    assert_eq!(
        (info.spec.format, info.spec.sample_rate, info.frames),
        (zonus_wav::SampleFormat::Int24, 44_100, 22_050),
        "at the file's rate, not the engine's"
    );
    assert!(flac.source.ram().is_none(), "it streams");
    assert_eq!(flac.source.len(), converted_len(22_050, 44_100.0, 48_000.0));
}

#[test]
fn a_rate_no_stream_can_present_is_converted_at_import() {
    // 44 100 against 48 001 share no grid a window could be converted on.
    let dir = temp_dir("import_streamed_coprime");
    let odd = dir.join("odd.wav");
    let spec = zonus_wav::WavSpec {
        channels: 1,
        sample_rate: 44_100,
        format: zonus_wav::SampleFormat::Float32,
    };
    let tone = &reference()[0];
    zonus_wav::write_file(&odd, spec, None, &[tone.as_slice()]).unwrap();
    let reader = ReadAhead::start();
    let target = StreamTarget::new(dir.join("media"), &reader);
    let imp = import_file(&odd, 48_001.0, Some(&target), &mut |_| {}).unwrap();
    assert!(imp.file.converted);
    assert_eq!(imp.source_rate, 44_100.0);
    let info = zonus_wav::read_info(imp.file.media.as_ref().unwrap()).unwrap();
    assert_eq!(info.spec.sample_rate, 48_001, "converted to the engine's");
    assert!(imp.source.ram().is_none(), "and streamed as it is");
    assert_eq!(imp.source.len(), converted_len(22_050, 44_100.0, 48_001.0));
}

#[test]
fn a_probe_reads_rate_channels_and_length_from_the_header_alone() {
    let frames = reference()[0].len() as u64;
    for name in ["tone.wav", "tone.aiff", "tone.flac", "tone-alac.m4a"] {
        let p = probe_file(&fixture(name)).unwrap();
        assert_eq!(
            (p.sample_rate, p.channels, p.frames),
            (44_100, 2, Some(frames)),
            "{name}: as long as it decodes"
        );
    }
    assert!(probe_file(&fixture("Make.sh")).is_err(), "not audio");
}

/// A mono 24-bit AIFF of `samples`; `padded` with the byte after an odd length, `markers` with a
/// chunk behind the sound.
fn aiff(samples: &[i32], padded: bool, markers: bool) -> Vec<u8> {
    let mut body = b"AIFFCOMM".to_vec();
    body.extend(18u32.to_be_bytes());
    body.extend(1u16.to_be_bytes());
    body.extend((samples.len() as u32).to_be_bytes());
    body.extend(24u16.to_be_bytes());
    // 44100 as an 80-bit float.
    body.extend([0x40, 0x0e, 0xac, 0x44, 0, 0, 0, 0, 0, 0]);
    body.extend(b"SSND");
    body.extend((8 + 3 * samples.len() as u32).to_be_bytes());
    body.extend([0; 8]);
    for s in samples {
        body.extend(&s.to_be_bytes()[1..]);
    }
    if padded && samples.len() % 2 == 1 {
        body.push(0);
    }
    if markers {
        body.extend(b"MARK");
        body.extend(2u32.to_be_bytes());
        body.extend(0u16.to_be_bytes());
    }
    let mut file = b"FORM".to_vec();
    file.extend((body.len() as u32).to_be_bytes());
    file.extend(body);
    file
}

/// Logic Pro leaves the padding byte out after sound of an odd length, so symphonia refused about
/// two in five of a real project's recordings.
#[test]
fn an_aiff_reads_whole_without_the_padding_byte_logic_leaves_out() {
    let dir = temp_dir("aiff-unpadded");
    for n in [4001usize, 4000] {
        let samples: Vec<i32> = (0..n as i32)
            .map(|i| (i * 7919) % 8_000_000 - 4_000_000)
            .collect();
        let want: Vec<f32> = samples.iter().map(|s| *s as f32 / 8_388_608.0).collect();
        for (padded, markers) in [(true, true), (false, true), (true, false), (false, false)] {
            let path = dir.join(format!("{n}-{padded}-{markers}.aif"));
            std::fs::write(&path, aiff(&samples, padded, markers)).unwrap();
            let what = path.display();
            let probed = probe_file(&path).unwrap_or_else(|e| panic!("{what}: {e:?}"));
            assert_eq!((probed.sample_rate, probed.channels), (44100, 1), "{what}");
            assert_eq!(probed.frames, Some(n as u64), "{what}");
            let read = decode_file(&path).unwrap_or_else(|e| panic!("{what}: {e:?}"));
            assert!(read.channels == [want.clone()], "{what}: other samples");
        }
    }
    // Cut short or nonsense: refused or read short, never a panic.
    let whole = aiff(&[1, 2, 3], false, true);
    for cut in 0..whole.len() {
        let path = dir.join("cut.aif");
        std::fs::write(&path, &whole[..cut]).unwrap();
        let _ = (probe_file(&path), decode_file(&path));
    }
}
