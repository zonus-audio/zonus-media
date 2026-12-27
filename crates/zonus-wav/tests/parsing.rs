//! Files the writer would not produce but other software does: chunks in other orders, odd sizes,
//! extensible formats, short or lying headers. Each is built by hand, byte by byte.

mod common;

use common::temp_dir;
use std::path::PathBuf;
use zonus_wav::{MappedWav, SampleFormat, WavError, read_file, read_info};

fn chunk(id: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut c = id.to_vec();
    c.extend((body.len() as u32).to_le_bytes());
    c.extend(body);
    if body.len() % 2 == 1 {
        c.push(0); // RIFF pads every odd chunk to an even length
    }
    c
}

fn fmt(tag: u16, channels: u16, rate: u32, bits: u16) -> Vec<u8> {
    let bpf = channels * bits / 8;
    let mut f = Vec::new();
    f.extend(tag.to_le_bytes());
    f.extend(channels.to_le_bytes());
    f.extend(rate.to_le_bytes());
    f.extend((rate * bpf as u32).to_le_bytes());
    f.extend(bpf.to_le_bytes());
    f.extend(bits.to_le_bytes());
    f
}

fn extensible(sub: u16, channels: u16, bits: u16, mask: u32) -> Vec<u8> {
    let mut f = fmt(0xfffe, channels, 48_000, bits);
    f.extend(22u16.to_le_bytes());
    f.extend(bits.to_le_bytes());
    f.extend(mask.to_le_bytes());
    f.extend(sub.to_le_bytes());
    f.extend([0, 0, 0, 0, 0x10, 0, 0x80, 0, 0, 0xaa, 0, 0x38, 0x9b, 0x71]);
    f
}

fn riff(chunks: &[Vec<u8>]) -> Vec<u8> {
    let body: Vec<u8> = chunks.concat();
    let mut f = b"RIFF".to_vec();
    f.extend((4 + body.len() as u32).to_le_bytes());
    f.extend(b"WAVE");
    f.extend(body);
    f
}

fn i16s(v: &[i16]) -> Vec<u8> {
    v.iter().flat_map(|s| s.to_le_bytes()).collect()
}

fn save(test: &str, bytes: &[u8]) -> PathBuf {
    let path = temp_dir(test).join("f.wav");
    std::fs::write(&path, bytes).unwrap();
    path
}

#[test]
fn unknown_and_odd_chunks_are_skipped_wherever_they_are() {
    let bytes = riff(&[
        chunk(b"LIST", b"INFOodd"), // 7 bytes: a pad byte follows
        chunk(b"junk", &[]),        // empty: skipped
        chunk(b"fmt ", &fmt(1, 1, 48_000, 16)),
        chunk(b"fact", &[1, 2, 3]),
        chunk(b"data", &i16s(&[16_384, -16_384, 1])),
        chunk(b"id3 ", b"after the data"),
    ]);
    let read = read_file(save("parsing_unknown", &bytes)).unwrap();
    assert_eq!(read.info.frames, 3);
    assert_eq!(read.channels[0], [0.5, -0.5, 1.0 / 32_768.0]);
}

#[test]
fn a_bext_after_the_data_is_still_found() {
    let mut body = vec![0u8; 602];
    body[..5].copy_from_slice(b"Later");
    body[338..346].copy_from_slice(&48_000u64.to_le_bytes());
    let bytes = riff(&[
        chunk(b"fmt ", &fmt(1, 1, 48_000, 16)),
        chunk(b"data", &i16s(&[1, 2])),
        chunk(b"bext", &body),
    ]);
    let info = read_info(save("parsing_bext_after", &bytes)).unwrap();
    let bext = info.bext.unwrap();
    assert_eq!(
        (bext.description.as_str(), bext.time_reference),
        ("Later", 48_000)
    );
}

#[test]
fn a_short_bext_reads_its_missing_fields_as_empty() {
    let mut body = b"Short".to_vec();
    body.resize(300, 0); // ends inside originatorRef
    body[256..260].copy_from_slice(b"Orig");
    let bytes = riff(&[
        chunk(b"fmt ", &fmt(1, 1, 48_000, 16)),
        chunk(b"bext", &body),
        chunk(b"data", &[]),
    ]);
    let bext = read_info(save("parsing_short_bext", &bytes))
        .unwrap()
        .bext
        .unwrap();
    assert_eq!(
        (bext.description.as_str(), bext.originator.as_str()),
        ("Short", "Orig")
    );
    assert_eq!((bext.time_reference, bext.coding_history.as_str()), (0, ""));
}

#[test]
fn extensible_pcm_and_float_read() {
    let pcm = riff(&[
        chunk(b"fmt ", &extensible(1, 2, 16, 0x3)),
        chunk(b"data", &i16s(&[8_192, -8_192])),
    ]);
    let read = read_file(save("parsing_ext_pcm", &pcm)).unwrap();
    assert_eq!(read.info.spec.format, SampleFormat::Int16);
    assert_eq!(read.info.channel_mask, Some(0x3));
    assert_eq!(read.channels, [vec![0.25], vec![-0.25]]);

    let samples: Vec<u8> = [0.75f32, -2.0]
        .iter()
        .flat_map(|s| s.to_le_bytes())
        .collect();
    let float = riff(&[
        chunk(b"fmt ", &extensible(3, 1, 32, 0x4)),
        chunk(b"data", &samples),
    ]);
    let read = read_file(save("parsing_ext_float", &float)).unwrap();
    assert_eq!(read.info.spec.format, SampleFormat::Float32);
    assert_eq!(read.channels, [vec![0.75, -2.0]]);
}

#[test]
fn a_data_chunk_longer_than_the_file_reads_its_missing_tail_as_silence() {
    // A recording cut short leaves a header that promises more than the disk holds. The
    // length is the header's, and the part that is not there is silence.
    let mut cut_data = b"data".to_vec();
    cut_data.extend(20u32.to_le_bytes()); // 10 frames promised
    cut_data.extend(i16s(&[100, 200, 300])); // 3 there
    let bytes = riff(&[chunk(b"fmt ", &fmt(1, 1, 48_000, 16)), cut_data]);
    let path = save("parsing_truncated", &bytes);
    let read = read_file(&path).unwrap();
    assert_eq!(read.info.frames, 10);
    assert_eq!(
        &read.channels[0][..3],
        &[100.0 / 32_768.0, 200.0 / 32_768.0, 300.0 / 32_768.0]
    );
    assert!(read.channels[0][3..].iter().all(|&s| s == 0.0));
    let mapped = MappedWav::open(&path).unwrap();
    let mut out = [9.0f32; 10];
    mapped.read_planar(0, &mut [&mut out]);
    assert_eq!(out[..], read.channels[0][..]);
}

#[test]
fn a_small_rf64_file_reads() {
    let data = i16s(&[1_000, -1_000, 2_000, -2_000]);
    let fmt = chunk(b"fmt ", &fmt(1, 2, 44_100, 16));
    let riff_size = 4 + 36 + fmt.len() as u64 + 8 + data.len() as u64;
    let mut ds64 = Vec::new();
    ds64.extend(riff_size.to_le_bytes());
    ds64.extend((data.len() as u64).to_le_bytes());
    ds64.extend(0u64.to_le_bytes());
    ds64.extend(0u32.to_le_bytes());
    let mut bytes = b"RF64".to_vec();
    bytes.extend(u32::MAX.to_le_bytes());
    bytes.extend(b"WAVE");
    bytes.extend(chunk(b"ds64", &ds64));
    bytes.extend(fmt);
    bytes.extend(b"data");
    bytes.extend(u32::MAX.to_le_bytes());
    bytes.extend(&data);
    let read = read_file(save("parsing_rf64", &bytes)).unwrap();
    assert!(read.info.rf64);
    assert_eq!(read.info.frames, 2);
    assert_eq!(read.channels[1], [-1_000.0 / 32_768.0, -2_000.0 / 32_768.0]);
}

#[test]
fn what_is_not_a_readable_wav_says_so() {
    let not_riff = save(
        "parsing_not_riff",
        b"fLaC\0\0\0\x22 and the rest of a FLAC file",
    );
    assert!(matches!(read_info(not_riff), Err(WavError::NotWav)));

    let no_fmt = save("parsing_no_fmt", &riff(&[chunk(b"data", &[0, 0])]));
    assert!(matches!(read_info(no_fmt), Err(WavError::Malformed(_))));

    let adpcm = save(
        "parsing_adpcm",
        &riff(&[
            chunk(b"fmt ", &fmt(2, 1, 48_000, 4)),
            chunk(b"data", &[0; 4]),
        ]),
    );
    assert!(matches!(read_info(adpcm), Err(WavError::Unsupported(_))));

    let double = save(
        "parsing_double",
        &riff(&[
            chunk(b"fmt ", &fmt(3, 1, 48_000, 64)),
            chunk(b"data", &[0; 8]),
        ]),
    );
    assert!(matches!(read_info(double), Err(WavError::Unsupported(_))));

    let twenty = save(
        "parsing_20bit",
        &riff(&[
            chunk(b"fmt ", &fmt(1, 1, 48_000, 20)),
            chunk(b"data", &[0; 6]),
        ]),
    );
    assert!(matches!(read_info(twenty), Err(WavError::Unsupported(_))));

    let short_ext = {
        let mut f = fmt(0xfffe, 1, 48_000, 16);
        f.extend([0u8; 4]); // an extensible chunk too short to name its sub-format
        save(
            "parsing_short_ext",
            &riff(&[chunk(b"fmt ", &f), chunk(b"data", &[0; 2])]),
        )
    };
    assert!(matches!(
        read_info(short_ext),
        Err(WavError::Unsupported(_))
    ));

    let truncated = save("parsing_truncated_header", b"RIFF\x10\0\0\0WAVEfm");
    assert!(read_info(truncated).is_err());

    let missing = temp_dir("parsing_missing").join("nothing-here.wav");
    assert!(matches!(read_info(missing), Err(WavError::Io(_))));
}

#[test]
fn a_file_without_a_data_chunk_has_no_frames() {
    let path = save(
        "parsing_no_data",
        &riff(&[chunk(b"fmt ", &fmt(1, 2, 48_000, 24))]),
    );
    let read = read_file(path).unwrap();
    assert_eq!(read.info.frames, 0);
    assert_eq!(read.channels, [Vec::<f32>::new(), Vec::new()]);
}
