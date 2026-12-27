//! Decoding the lossy formats nothing here can encode, on the user's own files (kept outside the
//! repository; each test is skipped when its variable names no file):
//!
//! - **Ogg Vorbis**: `ZONUS_TEST_OGG` names any such file.
//!   The reference is the stream itself, read here without symphonia: the identification header's
//!   channels and rate, and the last page's granule position, which is the stream's length.
//! - **MP3**: `ZONUS_TEMPO_TRACK4` names Track4-spev-32.mp3 (also the tempo ground truth). The
//!   reference is what the C++ app reads on macOS (CoreAudio): 11 989 063 frames (its
//!   `ZONUS_ANALYZE_FILE` hook; `afinfo` says the same), and the first left sample above 0.05 at
//!   frame 58 995 of `afconvert -f WAVE -d LEF32`. The file carries its gapless data as Apple's
//!   `iTunSMPB`, not a LAME tag.

use std::path::{Path, PathBuf};
use zonus_media::import::decode_file;

fn file(var: &str) -> Option<PathBuf> {
    let path = PathBuf::from(std::env::var_os(var)?);
    path.is_file().then_some(path)
}

/// (channels, rate, length in frames) from the Ogg pages, read independently of the decoder.
fn ogg_vorbis_reference(path: &Path) -> (usize, u32, u64) {
    let d = std::fs::read(path).unwrap();
    assert_eq!(&d[..4], b"OggS");
    let segments = d[26] as usize;
    let ident = &d[27 + segments..];
    assert_eq!(&ident[..7], b"\x01vorbis", "a Vorbis stream");
    let channels = ident[11] as usize;
    let rate = u32::from_le_bytes(ident[12..16].try_into().unwrap());
    let last = d.windows(4).rposition(|w| w == b"OggS").unwrap();
    let granule = u64::from_le_bytes(d[last + 6..last + 14].try_into().unwrap());
    (channels, rate, granule)
}

fn peak(channels: &[Vec<f32>]) -> f32 {
    channels.iter().flatten().fold(0.0, |p, &v| p.max(v.abs()))
}

#[test]
fn ogg_vorbis_decodes_to_the_length_its_pages_give() {
    let Some(path) = file("ZONUS_TEST_OGG") else {
        println!("SKIPPED: no Ogg Vorbis file (set ZONUS_TEST_OGG)");
        return;
    };
    let (channels, rate, frames) = ogg_vorbis_reference(&path);
    let got = decode_file(&path).unwrap();
    println!(
        "{}: {channels} ch, {rate} Hz, {frames} frames by its pages; decoded {} ch, {} Hz, {} frames, peak {:.3}",
        path.display(),
        got.channels.len(),
        got.sample_rate,
        got.channels[0].len(),
        peak(&got.channels)
    );
    assert_eq!((got.channels.len(), got.sample_rate), (channels, rate));
    assert!(got.channels.iter().all(|c| c.len() as u64 == frames));
    let p = peak(&got.channels);
    assert!(p > 0.01 && p <= 1.5, "audio, not silence or noise: {p}");
}

#[test]
fn mp3_decodes_without_the_encoder_delay_and_padding() {
    let Some(path) = file("ZONUS_TEMPO_TRACK4") else {
        println!("SKIPPED: no Track4-spev-32 (set ZONUS_TEMPO_TRACK4)");
        return;
    };
    let got = decode_file(&path).unwrap();
    let first = got.channels[0].iter().position(|v| v.abs() > 0.05);
    println!(
        "{}: {} ch, {} Hz, {} frames, first left sample above 0.05 at {first:?}",
        path.display(),
        got.channels.len(),
        got.sample_rate,
        got.channels[0].len()
    );
    assert_eq!((got.channels.len(), got.sample_rate), (2, 44_100));
    assert!(
        got.channels.iter().all(|c| c.len() == 11_989_063),
        "the length C++ and CoreAudio read"
    );
    let first = first.unwrap() as i64;
    assert!(
        (first - 58_995).abs() <= 1,
        "in time with CoreAudio's decode: {first}"
    );
}
