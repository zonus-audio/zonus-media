//! Where a project keeps its spectral analysis.

use super::Analysis;
use std::path::{Path, PathBuf};

pub const BANDS_EXTENSION: &str = "wfb";
pub const SPECTROGRAM_EXTENSION: &str = "wfs";

// A folder -- the bundle's `peaks/`, or a scratch folder before the first save -- holding one file
// per media and kind, NAMED BY THE MEDIA'S FINGERPRINT (`WaveformPeaks::fingerprint`).
//
// By content and not by the media's file name: media held in memory is written as `clip_N` in clip
// order on every save, so a name can move to different audio between two saves; a fingerprint
// cannot. Two clips on the same audio share a file; a file whose media is gone stays until somebody
// deletes it on purpose -- nothing here deletes anything.

/// The file stem for a fingerprint: sixteen hex digits.
pub fn name_for(fingerprint: u64) -> String {
    format!("{fingerprint:016x}")
}

/// The file one kind of analysis lives in: `.wfb` for band levels, `.wfs` for a spectrogram.
pub fn file_for<A: Analysis>(dir: &Path, fingerprint: u64) -> PathBuf {
    dir.join(format!("{}.{}", name_for(fingerprint), A::EXTENSION))
}

/// One of ours, by extension: what an archive leaves out and a clean-up lists.
pub fn is_analysis_file(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e == BANDS_EXTENSION || e == SPECTROGRAM_EXTENSION)
}

/// One kind of analysis for this media from `dir`, or `None` when there is no file or it describes
/// other audio (the analysis's own reader decides; a mismatch is ignored, never deleted).
pub fn load<A: Analysis>(dir: &Path, fingerprint: u64, channels: usize) -> Option<A> {
    if fingerprint == 0 {
        return None;
    }
    let bytes = std::fs::read(file_for::<A>(dir, fingerprint)).ok()?;
    A::from_bytes(&bytes, fingerprint, channels)
}

/// Write it through a temporary file, so a reader never meets half a file -- and over a stale file
/// of the same name, which can only be one whose header did not match.
pub fn save<A: Analysis>(dir: &Path, fingerprint: u64, analysis: &A) -> bool {
    if fingerprint == 0 || !analysis.is_built() || std::fs::create_dir_all(dir).is_err() {
        return false;
    }
    let dest = file_for::<A>(dir, fingerprint);
    let temp = dest.with_extension(format!("{}.tmp", A::EXTENSION));
    if std::fs::write(&temp, analysis.to_bytes(fingerprint)).is_err() {
        let _ = std::fs::remove_file(&temp);
        return false;
    }
    std::fs::rename(&temp, &dest).is_ok()
}

/// Bring every analysis file in `from` that `to` lacks -- a first save out of scratch, a Save As to
/// another bundle. By content, so a file already there is the same file and is left alone. Returns
/// how many were copied.
pub fn copy_all(from: &Path, to: &Path) -> usize {
    if !from.is_dir() || from == to || std::fs::create_dir_all(to).is_err() {
        return 0;
    }
    let Ok(entries) = std::fs::read_dir(from) else {
        return 0;
    };
    entries
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.is_file() && is_analysis_file(p))
        .filter(|p| {
            let dest = to.join(p.file_name().expect("a file"));
            !dest.exists() && std::fs::copy(p, &dest).is_ok()
        })
        .count()
}
