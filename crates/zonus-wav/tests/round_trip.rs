//! Write, read back, compare: every sample format, several channel counts, `bext`, the streaming
//! writer and the edges of a read.

mod common;

use common::{as_slices, quantized, signal, temp_dir};
use zonus_wav::{
    Bext, MappedWav, SampleFormat, WavReader, WavSpec, WavWriter, read_file, read_info, write_file,
};

const FORMATS: [SampleFormat; 5] = [
    SampleFormat::Uint8,
    SampleFormat::Int16,
    SampleFormat::Int24,
    SampleFormat::Int32,
    SampleFormat::Float32,
];

#[test]
fn every_format_and_channel_count_reads_back_the_nearest_value() {
    let dir = temp_dir("round_trip_formats");
    for format in FORMATS {
        for channels in [1usize, 2, 3, 6, 8, 10] {
            let frames = 4_801; // odd, so 8-bit mono and 24-bit mono need the pad byte
            let audio = signal(channels, frames);
            let spec = WavSpec {
                channels: channels as u16,
                sample_rate: 48_000,
                format,
            };
            let path = dir.join(format!("{format:?}-{channels}.wav"));
            write_file(&path, spec, None, &as_slices(&audio)).unwrap();

            let read = read_file(&path).unwrap();
            assert_eq!(read.info.spec, spec, "{format:?} x{channels}");
            assert_eq!(read.info.frames, frames as u64, "{format:?} x{channels}");
            let mut worst = 0usize;
            for (c, (got, sent)) in read.channels.iter().zip(&audio).enumerate() {
                for (i, (&g, &s)) in got.iter().zip(sent).enumerate() {
                    let want = quantized(s, format.bits(), format.is_float());
                    if g.to_bits() != want.to_bits() {
                        worst += 1;
                        if worst < 4 {
                            println!(
                                "{format:?} x{channels} ch{c}[{i}]: sent {s}, got {g}, want {want}"
                            );
                        }
                    }
                }
            }
            assert_eq!(
                worst, 0,
                "{format:?} x{channels}: {worst} samples are not the nearest value"
            );

            let file_len = std::fs::metadata(&path).unwrap().len();
            let data = frames as u64 * channels as u64 * format.bytes() as u64;
            assert_eq!(
                file_len,
                104 + data + (data & 1),
                "{format:?} x{channels}: file length"
            );
        }
    }
}

#[test]
fn float_keeps_every_bit_including_over_full_scale() {
    let dir = temp_dir("round_trip_float_bits");
    let samples = [
        0.0f32,
        -0.0,
        1.0,
        4.5,
        -17.25,
        f32::MIN_POSITIVE,
        1e-40,
        f32::MAX,
    ];
    let path = dir.join("f.wav");
    let spec = WavSpec {
        channels: 1,
        sample_rate: 44_100,
        format: SampleFormat::Float32,
    };
    write_file(&path, spec, None, &[&samples]).unwrap();
    let read = read_file(&path).unwrap();
    let bits: Vec<u32> = read.channels[0].iter().map(|s| s.to_bits()).collect();
    let want: Vec<u32> = samples.iter().map(|s| s.to_bits()).collect();
    assert_eq!(bits, want);
}

#[test]
fn bext_is_preserved() {
    let dir = temp_dir("round_trip_bext");
    let mut bext = Bext {
        description: "A take, recorded at the desk".into(),
        originator: "Zonus".into(),
        originator_reference: "ZONUS-0001".into(),
        origination_date: "2026-10-19".into(),
        origination_time: "12:34:56".into(),
        time_reference: 0x1_2345_6789,
        version: 2,
        coding_history: "A=PCM,F=48000,W=24,M=stereo,T=Zonus\r\n".into(),
        ..Bext::default()
    };
    bext.umid[0] = 0x06;
    bext.umid[63] = 0xAB;
    bext.reserved[0] = 0x12; // BWF v2 keeps the loudness values here
    bext.reserved[189] = 0x34;

    let spec = WavSpec {
        channels: 2,
        sample_rate: 48_000,
        format: SampleFormat::Int24,
    };
    let audio = signal(2, 1000);
    let path = dir.join("bext.wav");
    write_file(&path, spec, Some(&bext), &as_slices(&audio)).unwrap();

    let info = read_info(&path).unwrap();
    assert_eq!(info.bext.as_ref(), Some(&bext));
    assert_eq!(info.frames, 1000);

    // And through a rewrite: read it, write it again with what was read, read that.
    let first = read_file(&path).unwrap();
    let again = dir.join("again.wav");
    write_file(
        &again,
        spec,
        first.info.bext.as_ref(),
        &as_slices(&first.channels),
    )
    .unwrap();
    assert_eq!(read_info(&again).unwrap().bext, Some(bext));
    let (a, b) = (
        std::fs::read(&path).unwrap(),
        std::fs::read(&again).unwrap(),
    );
    assert_eq!(
        a[..104 + 8 + 640],
        b[..104 + 8 + 640],
        "the header and the bext chunk"
    );
}

#[test]
fn audio_read_and_written_again_does_not_change() {
    let dir = temp_dir("round_trip_again");
    for format in FORMATS {
        let spec = WavSpec {
            channels: 1,
            sample_rate: 48_000,
            format,
        };
        let (a, b) = (dir.join("a.wav"), dir.join("b.wav"));
        write_file(&a, spec, None, &[&signal(1, 20_000)[0]]).unwrap();
        write_file(&b, spec, None, &as_slices(&read_file(&a).unwrap().channels)).unwrap();
        assert_eq!(
            std::fs::read(&a).unwrap(),
            std::fs::read(&b).unwrap(),
            "{format:?}"
        );
    }
}

#[test]
fn a_file_without_bext_reads_none() {
    let dir = temp_dir("round_trip_no_bext");
    let path = dir.join("plain.wav");
    let spec = WavSpec {
        channels: 1,
        sample_rate: 48_000,
        format: SampleFormat::Int16,
    };
    write_file(&path, spec, None, &[&[0.25f32; 10]]).unwrap();
    assert_eq!(read_info(&path).unwrap().bext, None);
}

#[test]
fn the_streaming_writer_in_uneven_blocks_writes_the_same_bytes() {
    let dir = temp_dir("round_trip_streaming");
    let spec = WavSpec {
        channels: 3,
        sample_rate: 96_000,
        format: SampleFormat::Int24,
    };
    let audio = signal(3, 10_007);
    let whole = dir.join("whole.wav");
    write_file(&whole, spec, None, &as_slices(&audio)).unwrap();

    let streamed = dir.join("streamed.wav");
    let mut writer = WavWriter::create(&streamed, spec, None).unwrap();
    let mut pos = 0;
    for block in [1usize, 511, 512, 3000, 7, 5976] {
        let parts: Vec<&[f32]> = audio.iter().map(|c| &c[pos..pos + block]).collect();
        writer.write_planar(&parts).unwrap();
        pos += block;
        writer.flush().unwrap(); // a header that is valid after every block, as a recorder needs
        assert_eq!(read_info(&streamed).unwrap().frames, pos as u64);
    }
    assert_eq!(pos, 10_007);
    assert_eq!(writer.frames_written(), 10_007);
    writer.finalize().unwrap();
    assert_eq!(
        std::fs::read(&whole).unwrap(),
        std::fs::read(&streamed).unwrap()
    );
}

#[test]
fn interleaved_and_planar_writes_agree() {
    let dir = temp_dir("round_trip_interleaved");
    let spec = WavSpec {
        channels: 2,
        sample_rate: 48_000,
        format: SampleFormat::Int16,
    };
    let audio = signal(2, 300);
    let planar = dir.join("planar.wav");
    write_file(&planar, spec, None, &as_slices(&audio)).unwrap();

    let interleaved: Vec<f32> = (0..300).flat_map(|i| [audio[0][i], audio[1][i]]).collect();
    let path = dir.join("interleaved.wav");
    let mut writer = WavWriter::create(&path, spec, None).unwrap();
    writer.write_interleaved(&interleaved).unwrap();
    writer.finalize().unwrap();
    assert_eq!(
        std::fs::read(&planar).unwrap(),
        std::fs::read(&path).unwrap()
    );
}

#[test]
fn a_writer_dropped_without_finalize_still_leaves_a_valid_header() {
    let dir = temp_dir("round_trip_drop");
    let path = dir.join("dropped.wav");
    let spec = WavSpec {
        channels: 1,
        sample_rate: 48_000,
        format: SampleFormat::Float32,
    };
    {
        let mut writer = WavWriter::create(&path, spec, None).unwrap();
        writer.write_planar(&[&[0.5f32; 123]]).unwrap();
    }
    let read = read_file(&path).unwrap();
    assert_eq!(read.info.frames, 123);
    assert!(read.channels[0].iter().all(|&s| s == 0.5));
}

#[test]
fn mismatched_channel_counts_are_refused() {
    let dir = temp_dir("round_trip_channels");
    let spec = WavSpec {
        channels: 2,
        sample_rate: 48_000,
        format: SampleFormat::Int16,
    };
    let mut writer = WavWriter::create(dir.join("x.wav"), spec, None).unwrap();
    assert!(writer.write_planar(&[&[0.0f32; 4]]).is_err());
    assert!(writer.write_planar(&[&[0.0f32; 4], &[0.0f32; 3]]).is_err());
    assert!(writer.write_interleaved(&[0.0f32; 3]).is_err());
    let bad = WavSpec {
        channels: 0,
        ..spec
    };
    assert!(WavWriter::create(dir.join("y.wav"), bad, None).is_err());
}

#[test]
fn reads_past_the_end_are_silence_and_extra_channels_are_cleared() {
    let dir = temp_dir("round_trip_edges");
    let spec = WavSpec {
        channels: 2,
        sample_rate: 48_000,
        format: SampleFormat::Int24,
    };
    let audio = signal(2, 100);
    let path = dir.join("edges.wav");
    write_file(&path, spec, None, &as_slices(&audio)).unwrap();
    let whole = read_file(&path).unwrap();
    let mapped = MappedWav::open(&path).unwrap();
    let mut reader = WavReader::open(&path).unwrap();

    // 90..110 overlaps the end; three destination channels for a two-channel file.
    let mut a = vec![9.0f32; 20];
    let mut b = vec![9.0f32; 20];
    let mut c = vec![9.0f32; 20];
    mapped.read_planar(90, &mut [&mut a, &mut b, &mut c]);
    assert_eq!(&a[..10], &whole.channels[0][90..]);
    assert_eq!(&b[..10], &whole.channels[1][90..]);
    assert!(a[10..].iter().chain(&b[10..]).all(|&s| s == 0.0));
    assert!(
        c.iter().all(|&s| s == 0.0),
        "a channel the file does not have is cleared"
    );

    let mut a2 = vec![9.0f32; 20];
    let mut b2 = vec![9.0f32; 20];
    let mut c2 = vec![9.0f32; 20];
    reader
        .read_planar(90, &mut [&mut a2, &mut b2, &mut c2])
        .unwrap();
    assert_eq!((a, b, c), (a2, b2, c2));

    let mut far = vec![9.0f32; 8];
    mapped.read_planar(1 << 40, &mut [&mut far]);
    assert!(far.iter().all(|&s| s == 0.0));
    assert_eq!(mapped.sample(1, 5), whole.channels[1][5]);
    assert_eq!(mapped.sample(1, 100), 0.0);
    assert_eq!(mapped.sample(2, 5), 0.0);
}

#[test]
fn mapped_and_streamed_reads_agree_everywhere() {
    let dir = temp_dir("round_trip_mapped");
    for format in FORMATS {
        let spec = WavSpec {
            channels: 3,
            sample_rate: 44_100,
            format,
        };
        let audio = signal(3, 5_000);
        let path = dir.join(format!("{format:?}.wav"));
        write_file(&path, spec, None, &as_slices(&audio)).unwrap();
        let whole = read_file(&path).unwrap();
        let mapped = MappedWav::open(&path).unwrap();
        assert_eq!(mapped.info().frames, 5_000);
        let mut reader = WavReader::open(&path).unwrap();
        for (start, len) in [
            (0u64, 5_000usize),
            (1, 1),
            (777, 1234),
            (4_999, 1),
            (4_000, 2_000),
        ] {
            let mut m: Vec<Vec<f32>> = vec![vec![0.0; len]; 3];
            let mut r: Vec<Vec<f32>> = vec![vec![0.0; len]; 3];
            mapped.read_planar(
                start,
                &mut m.iter_mut().map(Vec::as_mut_slice).collect::<Vec<_>>(),
            );
            reader
                .read_planar(
                    start,
                    &mut r.iter_mut().map(Vec::as_mut_slice).collect::<Vec<_>>(),
                )
                .unwrap();
            assert_eq!(m, r, "{format:?} {start}+{len}");
            let end = (start as usize + len).min(5_000);
            for (got, all) in m.iter().zip(&whole.channels) {
                assert_eq!(&got[..end - start as usize], &all[start as usize..end]);
            }
        }
    }
}

#[test]
fn the_mapped_reader_is_shareable_across_threads() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<MappedWav>();
}

#[test]
fn an_empty_file_has_no_frames() {
    let dir = temp_dir("round_trip_empty");
    let path = dir.join("empty.wav");
    let spec = WavSpec {
        channels: 2,
        sample_rate: 48_000,
        format: SampleFormat::Int24,
    };
    write_file(&path, spec, None, &[&[], &[]]).unwrap();
    assert_eq!(std::fs::metadata(&path).unwrap().len(), 104);
    let info = read_info(&path).unwrap();
    assert_eq!((info.frames, info.spec), (0, spec));
    let mapped = MappedWav::open(&path).unwrap();
    let mut out = vec![1.0f32; 4];
    mapped.read_planar(0, &mut [&mut out]);
    assert_eq!(out, [0.0; 4]);
}
