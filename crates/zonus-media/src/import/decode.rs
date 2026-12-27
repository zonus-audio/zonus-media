//! Reading a whole audio file: WAV through `zonus-wav`, everything else through symphonia.

use super::ImportError;
use std::fs::File;
use std::path::Path;
use symphonia::core::codecs::CodecParameters;
use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::codecs::audio::well_known::CODEC_ID_MP3;
use symphonia::core::errors::Error as SymError;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::{MediaSourceStream, MediaSourceStreamOptions};
use symphonia::core::meta::MetadataOptions;
use zonus_wav::WavError;

/// A decoded file: planar samples at the file's own rate.
#[derive(Debug, Clone, PartialEq)]
pub struct Decoded {
    pub sample_rate: u32,
    pub channels: Vec<Vec<f32>>,
}

/// Decode `path` whole. A WAV (by its content, not its name) is read by `zonus-wav`;
/// anything else goes to symphonia.
pub fn decode_file(path: &Path) -> Result<Decoded, ImportError> {
    match zonus_wav::read_file(path) {
        Ok(wav) => {
            return Ok(Decoded {
                sample_rate: wav.info.spec.sample_rate,
                channels: wav.channels,
            });
        }
        Err(WavError::Io(e)) => return Err(ImportError::Io(e)),
        // Not a WAV, or one in an encoding zonus-wav does not read: symphonia may.
        Err(_) => {}
    }
    decode_with_symphonia(path)
}

/// What a file's header says, read without decoding it: its rate, its channels and its length in
/// frames where the container states one (C++ `AudioFormatReader::lengthInSamples`). An MP3 with
/// neither a Xing nor a LAME header states none.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Probed {
    pub sample_rate: u32,
    pub channels: usize,
    pub frames: Option<u64>,
}

/// Probe `path`: a WAV by `zonus-wav`'s header read, anything else by symphonia's format reader --
/// the container's header, no packet decoded. What an outline drawn before the import knows of the
/// file it will be.
pub fn probe_file(path: &Path) -> Result<Probed, ImportError> {
    match zonus_wav::read_info(path) {
        Ok(info) => {
            return Ok(Probed {
                sample_rate: info.spec.sample_rate,
                channels: usize::from(info.spec.channels),
                frames: Some(info.frames),
            });
        }
        Err(WavError::Io(e)) => return Err(ImportError::Io(e)),
        Err(_) => {}
    }
    let file = File::open(path).map_err(ImportError::Io)?;
    let file = super::aiff::source(file).map_err(ImportError::Io)?;
    let mss = MediaSourceStream::new(file, MediaSourceStreamOptions::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }
    let format = symphonia::default::get_probe()
        .probe(
            &hint,
            mss,
            FormatOptions::default(),
            MetadataOptions::default(),
        )
        .map_err(|e| unreadable(path, e))?;
    let track = format
        .default_track(TrackType::Audio)
        .ok_or_else(|| unreadable(path, "no audio track"))?;
    let Some(CodecParameters::Audio(params)) = &track.codec_params else {
        return Err(unreadable(path, "no audio codec parameters"));
    };
    Ok(Probed {
        sample_rate: params.sample_rate.unwrap_or(0),
        channels: params.channels.as_ref().map_or(0, |c| c.count()),
        frames: track.num_frames,
    })
}

fn unreadable(path: &Path, why: impl std::fmt::Display) -> ImportError {
    let name = path
        .file_name()
        .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
    ImportError::Unreadable(format!("{name}: {why}"))
}

fn decode_with_symphonia(path: &Path) -> Result<Decoded, ImportError> {
    let file = File::open(path).map_err(ImportError::Io)?;
    let file = super::aiff::source(file).map_err(ImportError::Io)?;
    let mss = MediaSourceStream::new(file, MediaSourceStreamOptions::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }
    let mut format = symphonia::default::get_probe()
        .probe(
            &hint,
            mss,
            FormatOptions::default(),
            MetadataOptions::default(),
        )
        .map_err(|e| unreadable(path, e))?;
    let track = format
        .default_track(TrackType::Audio)
        .ok_or_else(|| unreadable(path, "no audio track"))?;
    let track_id = track.id;
    // symphonia trims an MP3's encoder delay and padding itself when a LAME tag gives them. iTunes'
    // own Xing extension reads as a delay and padding of zero, so zero means none was given.
    let lame_gapless = track.delay.unwrap_or(0) > 0 || track.padding.unwrap_or(0) > 0;
    let Some(CodecParameters::Audio(params)) = track.codec_params.clone() else {
        return Err(unreadable(path, "no audio codec parameters"));
    };
    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(&params, &AudioDecoderOptions::default())
        .map_err(|e| unreadable(path, e))?;

    let mut rate = params.sample_rate.unwrap_or(0);
    let mut channels: Vec<Vec<f32>> = Vec::new();
    let mut block: Vec<Vec<f32>> = Vec::new();
    loop {
        let packet = match format.next_packet() {
            Ok(Some(p)) => p,
            Ok(None) => break,
            // A stream that ends without saying so ends here too.
            Err(SymError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(unreadable(path, e)),
        };
        if packet.track_id != track_id {
            continue;
        }
        let audio = match decoder.decode(&packet) {
            Ok(a) => a,
            // A damaged packet costs its own frames, not the file: the decoder carries on.
            Err(SymError::DecodeError(_)) => continue,
            Err(e) => return Err(unreadable(path, e)),
        };
        if rate == 0 {
            rate = audio.spec().rate();
        }
        audio.copy_to_vecs_planar(&mut block);
        if channels.is_empty() {
            channels = vec![Vec::new(); block.len()];
        }
        for (c, b) in channels.iter_mut().zip(&block) {
            c.extend_from_slice(b);
        }
    }
    if rate == 0 {
        return Err(unreadable(path, "no sample rate"));
    }
    if params.codec == CODEC_ID_MP3
        && !lame_gapless
        && let Some(gap) = itunes_gapless(path)
    {
        gap.trim(&mut channels);
    }
    Ok(Decoded {
        sample_rate: rate,
        channels,
    })
}

/// The MP3 decoder's own delay, which an `iTunSMPB` priming count leaves out (LAME's tag and
/// CoreAudio count it the same way).
const MP3_DECODER_DELAY: u64 = 529;

/// Apple's gapless data for an MP3 (iTunes and Logic write it, in an ID3v2 comment named
/// `iTunSMPB`, instead of a LAME tag): the encoder's priming frames and the stream's real length.
/// CoreAudio -- so the C++ app on macOS -- reads it; symphonia does not, which left Track4's
/// decode 1057 frames late and 3257 long.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ItunesGapless {
    priming: u64,
    length: u64,
}

impl ItunesGapless {
    fn trim(self, channels: &mut [Vec<f32>]) {
        let start = (self.priming + MP3_DECODER_DELAY) as usize;
        for c in channels.iter_mut() {
            if start + self.length as usize > c.len() {
                return; // the tag does not fit the stream: keep it as decoded
            }
        }
        for c in channels.iter_mut() {
            c.drain(..start);
            c.truncate(self.length as usize);
        }
    }
}

/// `iTunSMPB` from the ID3v2 tag at the start of `path`, if there is one. Its value is
/// whitespace-separated hex: a zero, the priming, the padding, the length, and more zeros.
fn itunes_gapless(path: &Path) -> Option<ItunesGapless> {
    use std::io::Read;
    let mut head = [0u8; 10];
    let mut f = File::open(path).ok()?;
    f.read_exact(&mut head).ok()?;
    if &head[..3] != b"ID3" {
        return None;
    }
    let size = head[6..10]
        .iter()
        .fold(0usize, |n, &b| (n << 7) | (b & 0x7f) as usize); // syncsafe
    let mut tag = vec![0u8; size];
    f.read_exact(&mut tag).ok()?;
    parse_itunes_gapless(&tag)
}

fn parse_itunes_gapless(tag: &[u8]) -> Option<ItunesGapless> {
    const KEY: &[u8] = b"iTunSMPB";
    let at = tag.windows(KEY.len()).position(|w| w == KEY)? + KEY.len();
    let value = &tag[at..tag.len().min(at + 160)];
    let text: String = value
        .iter()
        .map(|&b| {
            if b.is_ascii_hexdigit() {
                b as char
            } else {
                ' '
            }
        })
        .collect();
    let fields: Vec<u64> = text
        .split_whitespace()
        .map_while(|f| u64::from_str_radix(f, 16).ok())
        .collect();
    match fields[..] {
        [_, priming, _, length, ..] if length > 0 => Some(ItunesGapless { priming, length }),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn itunes_gapless_is_read_from_its_comment() {
        // Track4-spev-32.mp3's ID3v2.2 COM frame, as Logic wrote it.
        let tag = b"COM\x00\x00\x82\x00engiTunSMPB\x00 00000000 00000210 00000AA9 0000000000B6F047 00000000 006AD309 00000000";
        assert_eq!(
            parse_itunes_gapless(tag),
            Some(ItunesGapless {
                priming: 528,
                length: 11_989_063
            })
        );
        assert_eq!(
            parse_itunes_gapless(b"COM\x00\x00\x10\x00engno gapless here"),
            None
        );
    }

    #[test]
    fn itunes_gapless_trims_the_delay_and_the_padding() {
        let mut ch = [(0..20).map(|i| i as f32).collect::<Vec<_>>()];
        ItunesGapless {
            priming: 0,
            length: 4,
        }
        .trim(&mut ch);
        assert_eq!(ch[0].len(), 20, "a tag longer than the stream is ignored");
        let mut ch = vec![(0..600).map(|i| i as f32).collect::<Vec<_>>()];
        ItunesGapless {
            priming: 1,
            length: 3,
        }
        .trim(&mut ch);
        assert_eq!(ch[0], vec![530.0, 531.0, 532.0]);
    }
}
