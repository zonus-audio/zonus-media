//! Turning an audio file into a source a clip can play (C++'s `ClipImporter`).
//!
//! **Two ways to end up with a source.** Without a [`StreamTarget`] the file is read whole into RAM
//! and resampled to the engine's rate -- what import always did, and still what a test, a relink or
//! a project with no folder gets. With one, the audio is materialised into the project's media
//! folder and the source STREAMS it, so importing a folder of takes costs a copy and a peak scan
//! instead of their combined size in resident memory.
//!
//! **The media folder keeps a file at its own rate.** A 44.1 kHz file imported into a 48 kHz
//! project is kept at 44.1 kHz, and the stream converts it as it plays -- what REAPER does too. A
//! copy converted to the engine's rate at import would be what every later rate change converts
//! FROM: switch that project to 44.1 kHz and it plays 44.1 -> 48 -> 44.1 instead of the original,
//! each pass narrowing the band. Only a rate no stream can present (no common grid with the
//! engine's, `MAX_LATTICE_IN`) is converted at import, since nothing could play it otherwise.
//!
//! What the C++ importer returned is a clip; a clip is the engine's, so this returns the source and
//! what the engine needs to make one ([`Imported`]).

mod aiff;
mod decode;

pub use decode::{Decoded, Probed, decode_file, probe_file};

use crate::peaks::{WaveformPeaks, build_peaks_for_file};
use crate::resample::{Converter, converted_len};
use crate::source::{
    AudioSourcePtr, ReadAhead, StreamAudioSource, make_ram_source, rates_have_common_grid,
};
use std::path::{Path, PathBuf};
use zonus_wav::{SampleFormat, WavSpec};

/// The audio file extensions an import reads: the one list a file chooser, a drop and the browser
/// all ask.
pub const AUDIO_EXTENSIONS: &str = "wav;wave;aif;aiff;flac;ogg;mp3;m4a";

/// A file-chooser wildcard for `extensions` ("wav;aif" -> "*.wav;*.aif").
pub fn wildcard_for(extensions: &str) -> String {
    extensions
        .split(';')
        .filter(|e| !e.is_empty())
        .map(|e| format!("*.{e}"))
        .collect::<Vec<_>>()
        .join(";")
}

/// Why an import failed.
#[derive(Debug)]
pub enum ImportError {
    Io(std::io::Error),
    /// Not audio, or audio in a form nothing here decodes. The text names the file.
    Unreadable(String),
    /// Audio with no samples or no channels. The text names the file.
    Empty(String),
    /// A sample rate of zero, or none at all.
    BadRate,
}

impl std::fmt::Display for ImportError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ImportError::Io(e) => write!(f, "{e}"),
            ImportError::Unreadable(what) => {
                write!(f, "Unsupported or unreadable audio file: {what}")
            }
            ImportError::Empty(name) => write!(f, "Audio file contains no samples: {name}"),
            ImportError::BadRate => {
                f.write_str("Cannot convert the file to the project's sample rate")
            }
        }
    }
}

impl std::error::Error for ImportError {}

/// Where an import may put its audio so the source can stream it rather than hold it.
///
/// **The media goes into the project, always.** A clip that streamed the user's own file in place
/// would make the project depend on a path outside it -- moving or deleting that file would silence
/// the clip, and a saved bundle would not be self-contained. So a usable file is COPIED (byte for
/// byte: no decode, no resample, nothing quantised) and an unusable one -- compressed, or at a rate
/// no stream can present -- is converted to a WAV there. A WAV at another rate the stream CAN
/// present is usable: it is copied, and converted as it plays.
pub struct StreamTarget<'a> {
    /// The project's `media/`. Created if missing.
    pub media_dir: PathBuf,
    /// The thread that fills read-ahead windows.
    pub read_ahead: &'a ReadAhead,
    /// The project's `peaks/`, for the `.wfc` a streamed clip needs in order to DRAW: it cannot
    /// build its own peaks, since scanning it yields unfilled windows. `None` skips the sidecar,
    /// and the clip relies on `Imported::peaks` for this session only.
    pub peaks_dir: Option<PathBuf>,
    /// Frames per window, four windows per source.
    pub window_frames: usize,
    /// What the file is CALLED in `media_dir`: `<prefix>_<uuid>_<stem>.wav`. A recording passes
    /// "rec", because a take arriving under `import_` says the one thing about itself that is not
    /// true.
    pub name_prefix: String,
}

impl<'a> StreamTarget<'a> {
    pub fn new(media_dir: PathBuf, read_ahead: &'a ReadAhead) -> Self {
        StreamTarget {
            media_dir,
            read_ahead,
            peaks_dir: None,
            window_frames: 1 << 17,
            name_prefix: "import".into(),
        }
    }
}

/// Where an import put its audio, for whoever keeps track of the project's media:
/// the file in the media folder, and whether it is the original kept as it
/// was or a conversion of it. `media` is `None` for an import that went to RAM.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ImportedFile {
    pub media: Option<PathBuf>,
    pub converted: bool,
    pub source_channels: usize,
}

/// What an import produced.
pub struct Imported {
    /// The clip's name: the file's stem.
    pub name: String,
    pub source: AudioSourcePtr,
    /// The file's ORIGINAL rate, kept as metadata: the audio is at the engine's.
    pub source_rate: f64,
    pub file: ImportedFile,
    /// The waveform summary built along the way. A streamed source has no buffer for the view to
    /// scan, so without this it would draw blank until the project is opened again.
    pub peaks: Option<WaveformPeaks>,
}

/// Formats a source can be STREAMED from without conversion: WAV only.
///
/// Uncompressed only, and that is the whole rule: a window is filled by seeking to a sample and
/// reading forward, which in a WAV is arithmetic, while in an MP3 or an Ogg it means decoding from
/// the nearest earlier frame -- milliseconds instead of microseconds, and in MP3 not even sample
/// accurate. C++ also kept AIFF, BWF and W64 as they were; here the memory-mapped reader reads WAV
/// (BWF is WAV), so the others are converted once at import like compressed media.
fn is_streamable(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("wav") || e.eq_ignore_ascii_case("bwf"))
        && zonus_wav::read_info(path).is_ok()
}

/// A media name for an imported file: `<prefix>_<12 hex>_<stem>.wav`. It carries the original's
/// name so the media folder can be read by a person, and a random tag so that importing two files
/// called `bass.wav` from two folders does not make them one -- and so nothing can collide with the
/// names a save generates. The stem is cut to 40 characters, and a character
/// that Windows does not take in a file name becomes `_`.
pub fn imported_media_name(src: &Path, prefix: &str) -> String {
    let stem = src
        .file_stem()
        .map_or_else(String::new, |s| s.to_string_lossy().into_owned());
    let legal: String = stem
        .chars()
        .take(40)
        .map(|c| {
            if c.is_control() || r#"<>:"/\|?*"#.contains(c) {
                '_'
            } else {
                c
            }
        })
        .collect();
    let tag = if prefix.is_empty() { "import" } else { prefix };
    format!("{tag}_{}_{legal}.wav", random_hex12())
}

/// Twelve lowercase hex digits. Not a uuid crate: this is a name tag, and the standard library's
/// randomly keyed hasher is randomness enough for it.
fn random_hex12() -> String {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let mut h = RandomState::new().build_hasher();
    h.write_u64(COUNTER.fetch_add(1, Ordering::Relaxed));
    if let Ok(t) = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
        h.write_u128(t.as_nanos());
    }
    format!("{:012x}", h.finish() & 0xffff_ffff_ffff)
}

/// Resample planar audio offline from one rate to another: the one-shot conversion an import does,
/// shared with a project's own rate change, which has to convert RAM it already holds (a recorded
/// take has no file to go back to). `None` only for nonsense rates; a ratio of 1 copies.
/// `on_progress` gets 0..1 by channel.
pub fn resample_buffer(
    input: &[Vec<f32>],
    from_rate: f64,
    to_rate: f64,
    on_progress: &mut dyn FnMut(f64),
) -> Option<Vec<Vec<f32>>> {
    if from_rate <= 0.0 || to_rate <= 0.0 {
        return None;
    }
    let len = input.iter().map(Vec::len).max().unwrap_or(0);
    if len == 0 || (from_rate - to_rate).abs() < 1e-9 {
        on_progress(1.0);
        return Some(input.to_vec());
    }
    let out_len = converted_len(len, from_rate, to_rate);
    let mut conv = Converter::new(from_rate, to_rate);
    let mut out = Vec::with_capacity(input.len());
    for (i, ch) in input.iter().enumerate() {
        out.push(conv.process(ch, out_len));
        on_progress((i + 1) as f64 / input.len() as f64);
    }
    Some(out)
}

fn file_name(path: &Path) -> String {
    path.file_name()
        .map_or_else(String::new, |n| n.to_string_lossy().into_owned())
}

/// Read `path` whole, at `target_rate` (0 or the file's own: as it is), reporting 0..1. Also returns
/// the file's own rate.
fn read_whole(
    path: &Path,
    target_rate: f64,
    on_progress: &mut dyn FnMut(f64),
) -> Result<(Vec<Vec<f32>>, f64), ImportError> {
    // Every channel the file has: the rest is the other half of a polyphonic recording, and
    // dropping it here would lose it for good.
    let decoded = decode_file(path)?;
    let rate = decoded.sample_rate as f64;
    if decoded.channels.is_empty() || decoded.channels[0].is_empty() {
        return Err(ImportError::Empty(file_name(path)));
    }
    on_progress(0.5);
    if target_rate <= 0.0 || (rate - target_rate).abs() < 1.0 {
        on_progress(1.0);
        return Ok((decoded.channels, rate));
    }
    let out = resample_buffer(&decoded.channels, rate, target_rate, &mut |f| {
        on_progress(0.5 + 0.5 * f)
    })
    .ok_or(ImportError::BadRate)?;
    Ok((out, rate))
}

/// Import `path` at `target_rate`. With a `stream` target the source streams from the project's
/// media folder; if that cannot be done for this file the RAM path runs instead, so a caller never
/// has to handle "streaming was not possible" as a failure. `on_progress` gets 0..1.
pub fn import_file(
    path: impl AsRef<Path>,
    target_rate: f64,
    stream: Option<&StreamTarget<'_>>,
    on_progress: &mut dyn FnMut(f64),
) -> Result<Imported, ImportError> {
    let path = path.as_ref();
    let name = path
        .file_stem()
        .map_or_else(String::new, |s| s.to_string_lossy().into_owned());
    if let Some(target) = stream
        && let Some(imported) = import_streamed(path, &name, target_rate, target, on_progress)
    {
        return Ok(imported);
    }
    let (audio, source_rate) = read_whole(path, target_rate, on_progress)?;
    let mut peaks = WaveformPeaks::default();
    peaks.build(&audio);
    Ok(Imported {
        name,
        source: make_ram_source(audio),
        source_rate,
        file: ImportedFile::default(),
        peaks: peaks.is_built().then_some(peaks),
    })
}

/// The streaming half. `None` when this file cannot be streamed, and the caller then takes the RAM
/// path -- so every reason to give up here is a fallback, never an error.
fn import_streamed(
    path: &Path,
    name: &str,
    target_rate: f64,
    target: &StreamTarget<'_>,
    on_progress: &mut dyn FnMut(f64),
) -> Option<Imported> {
    std::fs::create_dir_all(&target.media_dir).ok()?;
    let dest = target
        .media_dir
        .join(imported_media_name(path, &target.name_prefix));

    let (copied, source_rate, channels) = if is_streamable(path) {
        let info = zonus_wav::read_info(path).ok()?;
        let rate = info.spec.sample_rate as f64;
        if info.frames == 0 {
            return None; // empty: let the RAM path produce the error message
        }
        if rates_have_common_grid(rate, target_rate) {
            std::fs::copy(path, &dest).ok()?;
            on_progress(0.5);
            (true, rate, info.spec.channels as usize)
        } else {
            convert_into(path, &dest, target_rate, on_progress)?
        }
    } else {
        convert_into(path, &dest, target_rate, on_progress)?
    };

    // The sidecar first, from the file just put there: it is what lets the NEXT open draw this
    // clip. `Imported::peaks` covers only this session, and a project that had to be reopened to
    // get its waveforms back would be worse than one that never streamed.
    let peaks = build_peaks_for_file(&dest, &mut |f| on_progress(0.5 + 0.5 * f));
    if let (Some(p), Some(dir)) = (&peaks, &target.peaks_dir)
        && std::fs::create_dir_all(dir).is_ok()
    {
        let wfc = dir
            .join(dest.file_stem().expect("a media name"))
            .with_extension("wfc");
        let _ = std::fs::write(wfc, p.to_bytes());
    }

    // At the engine's rate, whatever rate the file in the bundle has: the stream converts a file
    // kept at its own as it fills each window, and presents one converted at import as it is.
    let source = match StreamAudioSource::open(&dest, target.window_frames, target_rate.max(0.0)) {
        Ok(s) => s,
        Err(_) => {
            let _ = std::fs::remove_file(&dest); // nothing will ever reference it
            return None;
        }
    };
    target.read_ahead.attach(&source);
    on_progress(1.0);
    Some(Imported {
        name: name.to_string(),
        source,
        source_rate,
        file: ImportedFile {
            media: Some(dest),
            converted: !copied,
            source_channels: channels,
        },
        peaks,
    })
}

/// Decode `path` and write it to `dest` as project media (24-bit, `writeMediaWav`): at the file's
/// own rate when a stream can present that at `target_rate`, else converted to `target_rate`.
/// Returns (false, the file's rate, its channels).
fn convert_into(
    path: &Path,
    dest: &Path,
    target_rate: f64,
    on_progress: &mut dyn FnMut(f64),
) -> Option<(bool, f64, usize)> {
    let (mut audio, rate) = read_whole(path, 0.0, &mut |f| on_progress(0.25 * f)).ok()?;
    let written_rate = if rates_have_common_grid(rate, target_rate) {
        on_progress(0.5);
        rate
    } else {
        audio = resample_buffer(&audio, rate, target_rate, &mut |f| {
            on_progress(0.25 + 0.25 * f)
        })?;
        target_rate
    };
    let spec = WavSpec {
        channels: audio.len() as u16,
        sample_rate: written_rate as u32,
        format: SampleFormat::Int24,
    };
    let slices: Vec<&[f32]> = audio.iter().map(Vec::as_slice).collect();
    zonus_wav::write_file(dest, spec, None, &slices).ok()?;
    Some((false, rate, audio.len()))
}
