//! Everything in a WAVE file but its samples: the chunk structure, read and written.
//!
//! The format is described by public documents, which the comments below refer to:
//!
//! - Microsoft/IBM, *Multimedia Programming Interface and Data Specifications 1.0* (RIFF, `fmt `,
//!   `data`), and Microsoft's `WAVEFORMATEX` and `WAVEFORMATEXTENSIBLE` reference;
//! - EBU Tech 3285, the Broadcast Wave Format (`bext`);
//! - EBU Tech 3306, RF64 (`ds64`, and the `JUNK` chunk that keeps its place).
//!
//! All numbers are little-endian. A chunk is a four-byte ID, a 32-bit body size and the body,
//! followed by a pad byte, which the size leaves out, when the body is odd.

use crate::mask::channel_mask;
use crate::{Bext, SampleFormat, WavError, WavSpec};
use std::io::{Read, Seek, SeekFrom};

/// What a file's header says.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WavInfo {
    pub spec: WavSpec,
    /// Frames the data chunk declares, even if the file is cut short.
    pub frames: u64,
    /// The file is RF64: its sizes are 64-bit, in a `ds64` chunk.
    pub rf64: bool,
    /// The speaker positions, if the format chunk is extensible.
    pub channel_mask: Option<u32>,
    pub bext: Option<Bext>,
    /// Where the samples start, from the start of the file.
    pub data_offset: u64,
    /// Bytes of samples the data chunk declares, without padding.
    pub data_len: u64,
}

/// Bytes before the samples when there is no `bext` chunk.
pub(crate) const HEADER_LEN: u64 = 104;

/// A chunk's ID and size.
const CHUNK_HEAD: u64 = 8;
/// `RIFF`, its size, `WAVE`.
const FILE_HEAD: u64 = 12;
/// `ds64` without its optional table of further chunk sizes (EBU Tech 3306).
const DS64_LEN: usize = 28;
/// The integer and float format chunk: a `PCMWAVEFORMAT`.
const FMT_LEN: usize = 16;
/// A whole `WAVEFORMATEXTENSIBLE`.
const FMT_EXTENSIBLE_LEN: usize = 40;
/// The bytes of `WAVEFORMATEXTENSIBLE` that follow its `cbSize` field, which is what that holds.
const EXTENSION_LEN: u16 = 22;
/// What a 32-bit size says when the real one is in `ds64`.
const SIZE_IN_DS64: u32 = u32::MAX;
/// The most of a `bext` body that is read, whatever size it claims.
const MAX_BEXT: u64 = 1 << 20;

const TAG_PCM: u16 = 1;
const TAG_FLOAT: u16 = 3;
const TAG_EXTENSIBLE: u16 = 0xfffe;

/// `KSDATAFORMAT_SUBTYPE_PCM`, 00000001-0000-0010-8000-00AA00389B71. A GUID is stored as a u32, two
/// u16 and eight single bytes.
const GUID_PCM: [u8; 16] = [
    0x01, 0, 0, 0, 0, 0, 0x10, 0, 0x80, 0, 0, 0xaa, 0, 0x38, 0x9b, 0x71,
];
/// `KSDATAFORMAT_SUBTYPE_IEEE_FLOAT`, 00000003-0000-0010-8000-00AA00389B71.
const GUID_FLOAT: [u8; 16] = [
    0x03, 0, 0, 0, 0, 0, 0x10, 0, 0x80, 0, 0, 0xaa, 0, 0x38, 0x9b, 0x71,
];
/// Ambisonic B-format in integer PCM, 00000001-0721-11D3-8644-C8C1CA000000.
const GUID_AMBISONIC_PCM: [u8; 16] = [
    0x01, 0, 0, 0, 0x21, 0x07, 0xd3, 0x11, 0x86, 0x44, 0xc8, 0xc1, 0xca, 0, 0, 0,
];

/// The space a body of `len` bytes takes, with its pad byte.
fn padded(len: u64) -> u64 {
    len.saturating_add(len & 1)
}

fn u16_at(bytes: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([bytes[at], bytes[at + 1]])
}

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from(u16_at(bytes, at)) | u32::from(u16_at(bytes, at + 2)) << 16
}

fn u64_at(bytes: &[u8], at: usize) -> u64 {
    u64::from(u32_at(bytes, at)) | u64::from(u32_at(bytes, at + 4)) << 32
}

// ---- Reading ----

/// The bytes at `at`: `len` of them, or what the input still has. The buffer grows with what is
/// really there, so a size that lies costs nothing.
fn bytes_at<R: Read + Seek>(r: &mut R, at: u64, len: u64) -> Result<Vec<u8>, WavError> {
    let mut bytes = Vec::new();
    r.seek(SeekFrom::Start(at))?;
    r.by_ref().take(len).read_to_end(&mut bytes)?;
    Ok(bytes)
}

/// A chunk found in the input: its head, and where its body is.
struct Chunk {
    id: [u8; 4],
    size: u32,
    body: u64,
}

impl Chunk {
    /// The chunk whose head is at `at`, or `None` if the input ends before the head does.
    fn at<R: Read + Seek>(r: &mut R, at: u64) -> Result<Option<Chunk>, WavError> {
        let head = bytes_at(r, at, CHUNK_HEAD)?;
        if head.len() < CHUNK_HEAD as usize {
            return Ok(None);
        }
        Ok(Some(Chunk {
            id: [head[0], head[1], head[2], head[3]],
            size: u32_at(&head, 4),
            body: at + CHUNK_HEAD,
        }))
    }

    /// The body, as far as it is there and up to `limit` bytes.
    fn read<R: Read + Seek>(&self, r: &mut R, limit: u64) -> Result<Vec<u8>, WavError> {
        bytes_at(r, self.body, u64::from(self.size).min(limit))
    }
}

/// The 64-bit sizes of an RF64 file.
struct Ds64 {
    riff: u64,
    data: u64,
}

impl Ds64 {
    /// EBU Tech 3306 puts `ds64` first, so that a reader has the sizes before it needs them.
    fn read<R: Read + Seek>(r: &mut R) -> Result<Ds64, WavError> {
        const MISSING: WavError = WavError::Malformed("RF64 without a ds64 chunk");
        let chunk = Chunk::at(r, FILE_HEAD)?.ok_or(MISSING)?;
        if &chunk.id != b"ds64" {
            return Err(MISSING);
        }
        let body = chunk.read(r, DS64_LEN as u64)?;
        if body.len() < DS64_LEN {
            return Err(WavError::Malformed("ds64 chunk too short"));
        }
        Ok(Ds64 {
            riff: u64_at(&body, 0),
            data: u64_at(&body, 8),
        })
    }
}

/// The fields of a format chunk in an encoding this crate knows.
struct Format {
    channels: u16,
    sample_rate: u32,
    bits: u16,
    float: bool,
    /// Of an extensible chunk only.
    mask: Option<u32>,
}

impl Format {
    fn parse(body: &[u8]) -> Result<Format, WavError> {
        if body.len() < FMT_LEN {
            return Err(WavError::Malformed("format chunk too short"));
        }
        let (float, mask) = match u16_at(body, 0) {
            TAG_PCM => (false, None),
            TAG_FLOAT => (true, None),
            TAG_EXTENSIBLE => {
                let guid = body.get(24..FMT_EXTENSIBLE_LEN).ok_or_else(|| {
                    WavError::Unsupported("extensible format without a sub-format".into())
                })?;
                let float = guid == GUID_FLOAT;
                if !float && guid != GUID_PCM && guid != GUID_AMBISONIC_PCM {
                    let start = u32_at(guid, 0);
                    return Err(WavError::Unsupported(format!("sub-format {start:08X}-...")));
                }
                (float, Some(u32_at(body, 20)))
            }
            tag => return Err(WavError::Unsupported(format!("format tag {tag:#06x}"))),
        };
        Ok(Format {
            channels: u16_at(body, 2),
            sample_rate: u32_at(body, 4),
            bits: u16_at(body, 14),
            float,
            mask,
        })
    }

    /// The spec, if the values make sense and samples of this depth can be decoded.
    fn spec(&self) -> Result<WavSpec, WavError> {
        if self.channels == 0 {
            return Err(WavError::Malformed("no channels"));
        }
        if self.sample_rate == 0 {
            return Err(WavError::Malformed("no sample rate"));
        }
        let format = SampleFormat::from_bits(self.bits, self.float).ok_or_else(|| {
            let kind = if self.float { "float" } else { "integer" };
            WavError::Unsupported(format!("{}-bit {kind}", self.bits))
        })?;
        Ok(WavSpec {
            channels: self.channels,
            sample_rate: self.sample_rate,
            format,
        })
    }
}

/// Read the header of the WAVE file `r` holds, from its first byte on.
pub(crate) fn parse<R: Read + Seek>(r: &mut R) -> Result<WavInfo, WavError> {
    let input_len = r.seek(SeekFrom::End(0))?;
    let head = bytes_at(r, 0, FILE_HEAD)?;
    if head.len() < FILE_HEAD as usize || &head[8..12] != b"WAVE" {
        return Err(WavError::NotWav);
    }
    let ds64 = match &head[..4] {
        b"RIFF" => None,
        b"RF64" => Some(Ds64::read(r)?),
        _ => return Err(WavError::NotWav),
    };
    // The RIFF size counts what follows the size field itself.
    let riff_size = ds64
        .as_ref()
        .map_or(u64::from(u32_at(&head, 4)), |d| d.riff);
    // Never past the input: no seek then goes anywhere a file system would refuse.
    let end = riff_size.saturating_add(CHUNK_HEAD).min(input_len);

    // Where a chunk repeats, the last one counts.
    let mut format = None;
    let mut bext = None;
    let (mut data_offset, mut data_len) = (0, 0);
    let mut at = FILE_HEAD;
    while at < end {
        let Some(chunk) = Chunk::at(r, at)? else {
            break;
        };
        let mut size = u64::from(chunk.size);
        match &chunk.id {
            b"fmt " => format = Some(Format::parse(&chunk.read(r, FMT_EXTENSIBLE_LEN as u64)?)?),
            b"bext" => bext = Some(Bext::parse(&chunk.read(r, MAX_BEXT)?)),
            b"data" => {
                data_offset = chunk.body;
                data_len = ds64.as_ref().map_or(size, |d| d.data);
                // A writer that never filled its `ds64` in leaves 0 there; the chunk's own size is
                // then the only way to what follows.
                if data_len != 0 {
                    size = data_len;
                }
            }
            _ => {}
        }
        at = chunk.body.saturating_add(padded(size));
    }

    let format = format.ok_or(WavError::Malformed("no format chunk"))?;
    let spec = format.spec()?;
    Ok(WavInfo {
        spec,
        frames: data_len / spec.bytes_per_frame() as u64,
        rf64: ds64.is_some(),
        channel_mask: format.mask,
        bext,
        data_offset,
        data_len,
    })
}

// ---- Writing ----

fn put_chunk_head(out: &mut Vec<u8>, id: &[u8; 4], size: u32) {
    out.extend_from_slice(id);
    out.extend_from_slice(&size.to_le_bytes());
}

fn put_format(out: &mut Vec<u8>, spec: &WavSpec, extensible: bool) {
    let bits = spec.format.bits();
    let frame = spec.bytes_per_frame();
    let (tag, guid) = if spec.format.is_float() {
        (TAG_FLOAT, GUID_FLOAT)
    } else {
        (TAG_PCM, GUID_PCM)
    };
    let (tag, len) = if extensible {
        (TAG_EXTENSIBLE, FMT_EXTENSIBLE_LEN)
    } else {
        (tag, FMT_LEN)
    };
    put_chunk_head(out, b"fmt ", len as u32);
    out.extend_from_slice(&tag.to_le_bytes());
    out.extend_from_slice(&spec.channels.to_le_bytes());
    out.extend_from_slice(&spec.sample_rate.to_le_bytes());
    // Bytes per second and per frame: wide or fast enough a file outgrows both fields, and they wrap.
    out.extend_from_slice(&spec.sample_rate.wrapping_mul(frame as u32).to_le_bytes());
    out.extend_from_slice(&(frame as u16).to_le_bytes());
    out.extend_from_slice(&bits.to_le_bytes());
    if extensible {
        out.extend_from_slice(&EXTENSION_LEN.to_le_bytes());
        out.extend_from_slice(&bits.to_le_bytes()); // every bit of the container is valid
        out.extend_from_slice(&channel_mask(spec.channels).to_le_bytes());
        out.extend_from_slice(&guid);
    }
}

/// All the bytes before the samples of a file with `data_len` bytes of them. `bext` is a finished
/// chunk body of even length.
///
/// The length depends on `bext` alone. A recording can therefore start as RIFF and be finished as
/// RF64 by writing its header again: as EBU Tech 3306 suggests, a `JUNK` chunk keeps the place of
/// the `ds64`. The short format chunk leaves its unused 24 bytes to the `JUNK`.
pub(crate) fn build(spec: &WavSpec, data_len: u64, bext: Option<&[u8]>) -> Vec<u8> {
    let bext_len = bext.map_or(0, |b| CHUNK_HEAD + b.len() as u64);
    let header_len = HEADER_LEN + bext_len;
    // What follows the size field: the header without its first eight bytes, and the samples.
    let riff_size = padded((header_len - CHUNK_HEAD).saturating_add(padded(data_len)));
    let riff_size_32 = u32::try_from(riff_size).ok();
    let extensible = riff_size_32.is_none() || channel_mask(spec.channels) != 0;

    let mut out = Vec::with_capacity(header_len as usize);
    let data_size = if let Some(size) = riff_size_32 {
        put_chunk_head(&mut out, b"RIFF", size);
        out.extend_from_slice(b"WAVE");
        let spare = if extensible {
            0
        } else {
            FMT_EXTENSIBLE_LEN - FMT_LEN
        };
        let junk = DS64_LEN + spare;
        put_chunk_head(&mut out, b"JUNK", junk as u32);
        out.resize(out.len() + junk, 0);
        data_len as u32 // smaller than the RIFF size, which fits
    } else {
        put_chunk_head(&mut out, b"RF64", SIZE_IN_DS64);
        out.extend_from_slice(b"WAVE");
        put_chunk_head(&mut out, b"ds64", DS64_LEN as u32);
        out.extend_from_slice(&riff_size.to_le_bytes());
        out.extend_from_slice(&data_len.to_le_bytes());
        out.extend_from_slice(&[0; 12]); // no sample count, and no table of other chunks' sizes
        SIZE_IN_DS64
    };
    put_format(&mut out, spec, extensible);
    if let Some(body) = bext {
        put_chunk_head(&mut out, b"bext", body.len() as u32);
        out.extend_from_slice(body);
    }
    put_chunk_head(&mut out, b"data", data_size);
    debug_assert_eq!(out.len() as u64, header_len);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    const SPEC: WavSpec = WavSpec {
        channels: 2,
        sample_rate: 48_000,
        format: SampleFormat::Int24,
    };

    fn parsed(bytes: &[u8]) -> Result<WavInfo, WavError> {
        parse(&mut Cursor::new(bytes))
    }

    #[test]
    fn the_header_keeps_its_length_from_riff_to_rf64() {
        let bext = [0u8; 604];
        for (bext, len) in [(None, HEADER_LEN), (Some(&bext[..]), HEADER_LEN + 612)] {
            for data_len in [0, 1, 6_000, u64::from(u32::MAX), 1 << 40, u64::MAX] {
                assert_eq!(build(&SPEC, data_len, bext).len() as u64, len);
            }
        }
    }

    #[test]
    fn sizes_near_the_end_of_64_bits_do_not_overflow() {
        for size in [u64::MAX, u64::MAX - 1, u64::MAX - 104, i64::MAX as u64] {
            let info = parsed(&build(&SPEC, size, None)).unwrap();
            assert_eq!((info.data_len, info.frames), (size, size / 6));
        }
    }

    #[test]
    fn an_rf64_without_its_data_size_is_still_walked() {
        let mut bytes = build(&SPEC, 1 << 33, None);
        bytes[28..36].fill(0);
        bytes[100..104].copy_from_slice(&6u32.to_le_bytes());
        bytes.extend([0; 6]);
        put_chunk_head(&mut bytes, b"bext", 4);
        bytes.extend(b"Text");
        let info = parsed(&bytes).unwrap();
        assert_eq!((info.data_len, info.data_offset), (0, HEADER_LEN));
        assert_eq!(info.bext.unwrap().description, "Text");
    }

    #[test]
    fn the_last_format_chunk_counts() {
        let mut bytes = build(&SPEC, 0, None);
        bytes[82] = 0; // the channel count
        assert!(matches!(parsed(&bytes), Err(WavError::Malformed(_))));
        put_format(&mut bytes, &SPEC, false);
        let size = bytes.len() as u32 - 8;
        bytes[4..8].copy_from_slice(&size.to_le_bytes());
        assert_eq!(parsed(&bytes).unwrap().spec, SPEC);
    }

    #[test]
    fn an_rf64_needs_its_ds64_first() {
        let whole = build(&SPEC, 1 << 33, None);
        let mut other = whole.clone();
        other[12..16].copy_from_slice(b"JUNK");
        let mut short = whole.clone();
        short[16] = 27;
        for bytes in [&other[..], &short[..], &whole[..40], &whole[..14]] {
            assert!(matches!(parsed(bytes), Err(WavError::Malformed(_))));
        }
    }

    #[test]
    fn ambisonic_pcm_is_integer_pcm() {
        let spec = WavSpec {
            channels: 4,
            ..SPEC
        };
        let mut bytes = build(&spec, 0, None);
        bytes[80..96].copy_from_slice(&GUID_AMBISONIC_PCM);
        assert_eq!(parsed(&bytes).unwrap().spec, spec);
        bytes[95] = 1;
        assert!(matches!(parsed(&bytes), Err(WavError::Unsupported(_))));
    }
}
