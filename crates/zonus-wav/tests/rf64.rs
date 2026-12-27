//! RF64: a file whose RIFF size no longer fits in 32 bits. Written sparse, so the test costs a few
//! kilobytes of disk and not four gigabytes.

mod common;

use common::{as_slices, quantized, signal, temp_dir};
use std::io::Read;
use zonus_wav::{MappedWav, SampleFormat, WavReader, WavSpec, WavWriter, read_info};

const FOUR_GIB: u64 = 1 << 32;

fn header(path: &std::path::Path) -> Vec<u8> {
    let mut h = vec![0u8; 104];
    std::fs::File::open(path)
        .unwrap()
        .read_exact(&mut h)
        .unwrap();
    h
}

fn u32_at(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(b[i..i + 4].try_into().unwrap())
}

fn u64_at(b: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(b[i..i + 8].try_into().unwrap())
}

#[test]
fn a_file_just_over_4_gib_becomes_rf64_and_reads_back() {
    let dir = temp_dir("rf64_over_4_gib");
    let path = dir.join("big.wav");
    let spec = WavSpec {
        channels: 2,
        sample_rate: 48_000,
        format: SampleFormat::Int24,
    };
    let bpf = spec.bytes_per_frame() as u64;
    let head = signal(2, 1_000);
    let tail = signal(2, 777);
    let silent = FOUR_GIB / bpf + 10 - 1_000; // a few frames past 4 GiB of data in total

    let mut writer = WavWriter::create(&path, spec, None).unwrap();
    writer.write_planar(&as_slices(&head)).unwrap();
    writer.write_silence(silent).unwrap();
    writer.write_planar(&as_slices(&tail)).unwrap();
    writer.finalize().unwrap();

    let frames = 1_000 + silent + 777;
    let data = frames * bpf;
    assert!(data > FOUR_GIB, "{data} bytes of data");
    let file_len = std::fs::metadata(&path).unwrap().len();
    assert_eq!(file_len, 104 + data + (data & 1));

    // The RF64 header: the same 104 bytes, the JUNK chunk turned into a ds64.
    let h = header(&path);
    assert_eq!(&h[0..4], b"RF64");
    assert_eq!(u32_at(&h, 4), u32::MAX);
    assert_eq!(&h[8..16], b"WAVEds64");
    assert_eq!(u32_at(&h, 16), 28);
    assert_eq!(u64_at(&h, 20), file_len - 8, "ds64 RIFF size");
    assert_eq!(u64_at(&h, 28), data, "ds64 data size");
    assert_eq!(&h[36..48], &[0u8; 12]);
    assert_eq!(&h[48..56], b"fmt \x28\0\0\0");
    assert_eq!(
        u32_at(&h, 56) & 0xffff,
        0xfffe,
        "the header has one size, so RF64 always has the long format chunk"
    );
    assert_eq!(&h[96..100], b"data");
    assert_eq!(u32_at(&h, 100), u32::MAX);

    let info = read_info(&path).unwrap();
    assert!(info.rf64);
    assert_eq!((info.frames, info.spec), (frames, spec));
    println!("RF64: {frames} frames, {data} bytes of data, file {file_len} bytes");

    let mapped = MappedWav::open(&path).unwrap();
    let mut reader = WavReader::open(&path).unwrap();
    let read = |at: u64, n: usize, out: &mut Vec<Vec<f32>>| {
        *out = vec![vec![7.0; n]; 2];
        let mut slices: Vec<&mut [f32]> = out.iter_mut().map(Vec::as_mut_slice).collect();
        mapped.read_planar(at, &mut slices);
    };
    let mut got = Vec::new();
    read(0, 1_000, &mut got);
    let mut streamed = vec![vec![7.0f32; 1_000]; 2];
    reader
        .read_planar(
            0,
            &mut streamed
                .iter_mut()
                .map(Vec::as_mut_slice)
                .collect::<Vec<_>>(),
        )
        .unwrap();
    assert_eq!(got, streamed);
    let quantised: Vec<Vec<f32>> = head
        .iter()
        .map(|c| c.iter().map(|&s| quantized(s, 24, false)).collect())
        .collect();
    assert_eq!(got, quantised);

    read(frames - 777, 777, &mut got);
    let mut tail_back = vec![vec![7.0f32; 777]; 2];
    reader
        .read_planar(
            frames - 777,
            &mut tail_back
                .iter_mut()
                .map(Vec::as_mut_slice)
                .collect::<Vec<_>>(),
        )
        .unwrap();
    assert_eq!(got, tail_back);
    let quantised: Vec<Vec<f32>> = tail
        .iter()
        .map(|c| c.iter().map(|&s| quantized(s, 24, false)).collect())
        .collect();
    assert_eq!(got, quantised);
    // Across the 4 GiB boundary of the data: the silence in between.
    let boundary = FOUR_GIB / bpf;
    read(boundary - 5, 10, &mut got);
    assert!(got.iter().flatten().all(|&s| s == 0.0));

    drop((mapped, reader));
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn a_riff_size_that_would_overflow_is_rf64_even_below_4_gib_of_data() {
    // The RIFF size is the field that overflows first: it counts the header too.
    let dir = temp_dir("rf64_riff_overflow");
    let path = dir.join("edge.wav");
    let spec = WavSpec {
        channels: 1,
        sample_rate: 48_000,
        format: SampleFormat::Int16,
    };
    let frames = (FOUR_GIB - 40) / 2; // data < 4 GiB, but data + 96 > u32::MAX
    let mut writer = WavWriter::create(&path, spec, None).unwrap();
    writer.write_silence(frames).unwrap();
    writer.finalize().unwrap();
    let h = header(&path);
    assert_eq!(&h[0..4], b"RF64");
    assert_eq!(u64_at(&h, 28), frames * 2);
    assert_eq!(read_info(&path).unwrap().frames, frames);
    std::fs::remove_file(&path).unwrap();

    // One frame fewer than the largest RIFF: still RIFF.
    let frames = (u32::MAX as u64 - 96) / 2;
    let path = dir.join("riff.wav");
    let mut writer = WavWriter::create(&path, spec, None).unwrap();
    writer.write_silence(frames).unwrap();
    writer.finalize().unwrap();
    let h = header(&path);
    assert_eq!(&h[0..4], b"RIFF");
    assert_eq!(u32_at(&h, 4) as u64, 96 + frames * 2);
    assert_eq!(read_info(&path).unwrap().frames, frames);
    std::fs::remove_file(&path).unwrap();
}
