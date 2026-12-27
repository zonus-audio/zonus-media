//! Every WAV of the oracle corpus (media and render caches) reads back sample for sample, and writing
//! it again changes no sample.

mod common;

use common::{as_slices, corpus_dir};
use std::path::PathBuf;
use zonus_wav::{MappedWav, SampleFormat, read_file, write_file};

fn corpus_wavs() -> Option<Vec<PathBuf>> {
    let dir = corpus_dir()?;
    let mut wavs = Vec::new();
    for project in std::fs::read_dir(&dir).unwrap() {
        let project = project.unwrap().path();
        for sub in ["media", "renders"] {
            let Ok(entries) = std::fs::read_dir(project.join(sub)) else {
                continue;
            };
            for e in entries {
                let p = e.unwrap().path();
                if p.extension().is_some_and(|x| x == "wav") {
                    wavs.push(p);
                }
            }
        }
    }
    wavs.sort();
    Some(wavs)
}

/// The sample values straight from the bytes: widened to 32 bits and scaled by 2^-31. Independent of the crate's own decoder.
fn reference_decode(
    bytes: &[u8],
    offset: usize,
    channels: usize,
    format: SampleFormat,
    frames: usize,
) -> Vec<Vec<f32>> {
    let size = format.bytes();
    let mut out = vec![Vec::with_capacity(frames); channels];
    for f in 0..frames {
        for (c, ch) in out.iter_mut().enumerate() {
            let at = offset + (f * channels + c) * size;
            let b = &bytes[at..at + size];
            let v = match format {
                SampleFormat::Uint8 => {
                    (((b[0] as i32) - 128) << 24) as f32 * (1.0 / 2_147_483_648.0)
                }
                SampleFormat::Int16 => {
                    ((i16::from_le_bytes([b[0], b[1]]) as i32) << 16) as f32
                        * (1.0 / 2_147_483_648.0)
                }
                SampleFormat::Int24 => {
                    i32::from_le_bytes([0, b[0], b[1], b[2]]) as f32 * (1.0 / 2_147_483_648.0)
                }
                SampleFormat::Int32 => {
                    i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32 * (1.0 / 2_147_483_648.0)
                }
                SampleFormat::Float32 => f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            };
            ch.push(v);
        }
    }
    out
}

#[test]
fn every_corpus_wav_reads_back_sample_identical() {
    let Some(wavs) = corpus_wavs() else {
        println!("SKIPPED: no oracle corpus (set ZONUS_ORACLE_CORPUS)");
        return;
    };
    assert!(
        wavs.len() >= 17,
        "found only {} WAVs in the corpus",
        wavs.len()
    );
    let mut total_frames = 0u64;
    for path in &wavs {
        let bytes = std::fs::read(path).unwrap();
        let read = read_file(path).unwrap();
        let info = &read.info;
        let spec = info.spec;
        let want = reference_decode(
            &bytes,
            info.data_offset as usize,
            spec.channels as usize,
            spec.format,
            info.frames as usize,
        );
        assert_eq!(read.channels, want, "{}", path.display());

        let mapped = MappedWav::open(path).unwrap();
        let mut m: Vec<Vec<f32>> = vec![vec![0.0; info.frames as usize]; spec.channels as usize];
        mapped.read_planar(
            0,
            &mut m.iter_mut().map(Vec::as_mut_slice).collect::<Vec<_>>(),
        );
        assert_eq!(m, want, "mapped: {}", path.display());

        println!(
            "{}: {:?} x{} @ {} Hz, {} frames, mask {:?}",
            path.strip_prefix(path.parent().unwrap().parent().unwrap().parent().unwrap())
                .unwrap()
                .display(),
            spec.format,
            spec.channels,
            spec.sample_rate,
            info.frames,
            info.channel_mask
        );
        total_frames += info.frames;
    }
    println!(
        "{} files, {total_frames} frames, all sample-identical",
        wavs.len()
    );
}

#[test]
fn every_corpus_wav_written_again_has_the_same_samples() {
    let Some(wavs) = corpus_wavs() else {
        println!("SKIPPED: no oracle corpus (set ZONUS_ORACLE_CORPUS)");
        return;
    };
    let dir = common::temp_dir("corpus_rewrite");
    for (n, path) in wavs.iter().enumerate() {
        let original = std::fs::read(path).unwrap();
        let read = read_file(path).unwrap();
        let out = dir.join(format!("{n}.wav"));
        write_file(
            &out,
            read.info.spec,
            read.info.bext.as_ref(),
            &as_slices(&read.channels),
        )
        .unwrap();
        let rewritten = std::fs::read(&out).unwrap();
        let samples = read.info.data_offset as usize;
        assert!(
            rewritten[samples..] == original[samples..],
            "{}",
            path.display()
        );
        assert_eq!(read_file(&out).unwrap().info.spec, read.info.spec);
    }
}
