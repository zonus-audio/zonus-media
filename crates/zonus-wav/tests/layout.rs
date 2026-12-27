//! The layout of the files, byte for byte: the header with its reserved place, the extensible format
//! chunk, `bext` and the padding.

mod common;

use common::temp_dir;
use zonus_wav::{Bext, SampleFormat, WavSpec, read_info, write_file};

fn le32(v: u32) -> [u8; 4] {
    v.to_le_bytes()
}

/// The 104-byte header of a plain (non-extensible) RIFF file:
/// RIFF, WAVE, a 52-byte JUNK chunk that reserves room for an RF64 `ds64`, `fmt ` (16), `data`.
fn plain_header(format_tag: u16, channels: u16, rate: u32, bits: u16, data: u32) -> Vec<u8> {
    let bpf = channels as u32 * bits as u32 / 8;
    let mut h = Vec::new();
    h.extend(b"RIFF");
    h.extend(le32(96 + data + (data & 1)));
    h.extend(b"WAVEJUNK");
    h.extend(le32(52));
    h.extend([0u8; 52]);
    h.extend(b"fmt ");
    h.extend(le32(16));
    h.extend(format_tag.to_le_bytes());
    h.extend(channels.to_le_bytes());
    h.extend(le32(rate));
    h.extend(le32(bpf * rate));
    h.extend((bpf as u16).to_le_bytes());
    h.extend(bits.to_le_bytes());
    h.extend(b"data");
    h.extend(le32(data));
    h
}

const PCM_GUID_TAIL: [u8; 14] = [0, 0, 0, 0, 0x10, 0, 0x80, 0, 0, 0xaa, 0, 0x38, 0x9b, 0x71];

fn extensible_header(
    float: bool,
    channels: u16,
    rate: u32,
    bits: u16,
    mask: u32,
    data: u32,
) -> Vec<u8> {
    let bpf = channels as u32 * bits as u32 / 8;
    let mut h = Vec::new();
    h.extend(b"RIFF");
    h.extend(le32(96 + data + (data & 1)));
    h.extend(b"WAVEJUNK");
    h.extend(le32(28));
    h.extend([0u8; 28]);
    h.extend(b"fmt ");
    h.extend(le32(40));
    h.extend(0xfffeu16.to_le_bytes());
    h.extend(channels.to_le_bytes());
    h.extend(le32(rate));
    h.extend(le32(bpf * rate));
    h.extend((bpf as u16).to_le_bytes());
    h.extend(bits.to_le_bytes());
    h.extend(22u16.to_le_bytes());
    h.extend(bits.to_le_bytes());
    h.extend(le32(mask));
    h.extend(if float { 3u16 } else { 1u16 }.to_le_bytes());
    h.extend(PCM_GUID_TAIL);
    h.extend(b"data");
    h.extend(le32(data));
    h
}

fn written(spec: WavSpec, frames: usize, bext: Option<&Bext>) -> Vec<u8> {
    let dir = temp_dir(&format!(
        "layout_{:?}_{}_{frames}",
        spec.format, spec.channels
    ));
    let path = dir.join("x.wav");
    let audio = vec![vec![0.0f32; frames]; spec.channels as usize];
    let slices: Vec<&[f32]> = audio.iter().map(Vec::as_slice).collect();
    write_file(&path, spec, bext, &slices).unwrap();
    std::fs::read(path).unwrap()
}

#[test]
fn stereo_24_bit_media_has_the_plain_header() {
    // ram_5860f86fbb51.wav in the corpus's audio-plain project: 48 kHz stereo, 48 000 frames.
    let spec = WavSpec {
        channels: 2,
        sample_rate: 48_000,
        format: SampleFormat::Int24,
    };
    let bytes = written(spec, 48_000, None);
    assert_eq!(bytes[..104], plain_header(1, 2, 48_000, 24, 0x46500)[..]);
}

#[test]
fn stereo_float_render_has_the_plain_header() {
    // The render cache in stretch-warp: 32-bit float, format tag 3.
    let spec = WavSpec {
        channels: 2,
        sample_rate: 48_000,
        format: SampleFormat::Float32,
    };
    let bytes = written(spec, 120_000, None);
    assert_eq!(bytes[..104], plain_header(3, 2, 48_000, 32, 960_000)[..]);
}

#[test]
fn three_to_six_channels_are_extensible() {
    // Left, right, centre, LFE, then the surrounds: at the back for four channels, at the sides for
    // five and six. Seven and eight have none (see `mask.rs`), nor have one and two.
    for (channels, mask) in [(3u16, 0x7u32), (4, 0x33), (5, 0x607), (6, 0x60f)] {
        let spec = WavSpec {
            channels,
            sample_rate: 48_000,
            format: SampleFormat::Int24,
        };
        let bytes = written(spec, 10, None);
        let data = 10 * 3 * channels as u32;
        assert_eq!(
            bytes[..104],
            extensible_header(false, channels, 48_000, 24, mask, data)[..],
            "x{channels}"
        );
        assert_eq!(read_info_of(&bytes).channel_mask, Some(mask), "x{channels}");
    }
    let spec = WavSpec {
        channels: 6,
        sample_rate: 44_100,
        format: SampleFormat::Float32,
    };
    assert_eq!(
        written(spec, 1, None)[..104],
        extensible_header(true, 6, 44_100, 32, 0x60f, 24)[..]
    );

    let spec = WavSpec {
        channels: 10,
        sample_rate: 48_000,
        format: SampleFormat::Int16,
    };
    assert_eq!(
        written(spec, 3, None)[..104],
        plain_header(1, 10, 48_000, 16, 60)[..]
    );
}

fn read_info_of(bytes: &[u8]) -> zonus_wav::WavInfo {
    // Tests run in parallel: one directory per call.
    static CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = temp_dir(&format!("layout_info_of_{n}"));
    let path = dir.join("y.wav");
    std::fs::write(&path, bytes).unwrap();
    read_info(&path).unwrap()
}

#[test]
fn an_odd_data_chunk_is_padded_and_the_pad_counts_in_the_riff_size() {
    let spec = WavSpec {
        channels: 1,
        sample_rate: 48_000,
        format: SampleFormat::Int24,
    };
    let bytes = written(spec, 3, None); // 9 bytes of data, one pad byte
    assert_eq!(bytes.len(), 104 + 10);
    assert_eq!(bytes[..104], plain_header(1, 1, 48_000, 24, 9)[..]);
}

#[test]
fn eight_bit_is_offset_binary() {
    let dir = temp_dir("layout_u8");
    let path = dir.join("u8.wav");
    let spec = WavSpec {
        channels: 1,
        sample_rate: 8_000,
        format: SampleFormat::Uint8,
    };
    write_file(&path, spec, None, &[&[0.0f32, 1.0, -1.0, 0.5, -0.5]]).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(&bytes[104..109], &[128, 255, 0, 192, 64]);
}

#[test]
fn bext_chunk_is_between_the_format_and_the_data() {
    // FreezeStore writes only the time reference, the capture's position on the timeline.
    let bext = Bext {
        time_reference: 0x0102_0304_0506_0708,
        ..Bext::default()
    };
    let spec = WavSpec {
        channels: 2,
        sample_rate: 48_000,
        format: SampleFormat::Float32,
    };
    let bytes = written(spec, 4, Some(&bext));
    let data = 4 * 8u32;
    // The RIFF size counts the bext chunk; the chunk sits between `fmt ` and `data`.
    assert_eq!(bytes[4..8], le32(96 + 8 + 604 + data));
    assert_eq!(&bytes[96..100], b"bext");
    assert_eq!(bytes[100..104], le32(604)); // 602 and the history's NUL, to a multiple of 4
    let body = &bytes[104..104 + 604];
    assert!(body[..338].iter().all(|&b| b == 0), "empty texts");
    assert_eq!(body[338..346], 0x0102_0304_0506_0708u64.to_le_bytes());
    assert!(
        body[346..].iter().all(|&b| b == 0),
        "version, UMID, reserved, history"
    );
    assert_eq!(&bytes[708..712], b"data");
    assert_eq!(bytes.len() as u32, 104 + 8 + 604 + data);

    // The texts at their offsets, NUL-terminated within their fields; the history after 602.
    let bext = Bext {
        description: "d".repeat(300), // longer than its 256 bytes: cut
        originator: "orig".into(),
        coding_history: "hist".into(),
        ..Bext::default()
    };
    let bytes = written(spec, 1, Some(&bext));
    assert_eq!(bytes[100..104], le32(608)); // 602 + 4 + NUL, to a multiple of 4
    let body = &bytes[104..104 + 608];
    assert_eq!(&body[..256], "d".repeat(256).as_bytes());
    assert_eq!(&body[256..261], b"orig\0");
    assert_eq!(&body[602..607], b"hist\0");
    let read = read_info_of(&bytes).bext.unwrap();
    assert_eq!(read.description, "d".repeat(256));
    assert_eq!(read.originator, "orig");
    assert_eq!(read.coding_history, "hist");
}

#[test]
fn an_empty_bext_is_not_written() {
    // A freeze captured at sample 0 has no bext chunk at all: a reader takes the absence as zero.
    let spec = WavSpec {
        channels: 1,
        sample_rate: 48_000,
        format: SampleFormat::Float32,
    };
    let bytes = written(spec, 4, Some(&Bext::default()));
    assert_eq!(bytes[..104], plain_header(3, 1, 48_000, 32, 16)[..]);
}
