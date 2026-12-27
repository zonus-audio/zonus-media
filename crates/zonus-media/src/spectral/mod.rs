//! Spectral analysis kept on disk, and the background job that makes it.

mod job;
pub mod store;

pub use job::{Done, Kind, Request, SpectralAnalysisJob};

use crate::peaks::{BandPeaks, SpectrogramPeaks};

/// What the store and the job need of a kind of analysis: its file, and the one build path
/// (`begin_build`, `push_block` per chunk, `end_build`) that whole and chunked builds share.
pub trait Analysis: Sized + Send + Sync + 'static {
    const EXTENSION: &'static str;
    fn begin_build(&mut self, channels: usize, total: u64, sample_rate: f64);
    fn push_block(&mut self, block: &[&[f32]]);
    fn end_build(&mut self);
    fn is_built(&self) -> bool;
    fn to_bytes(&self, fingerprint: u64) -> Vec<u8>;
    fn from_bytes(bytes: &[u8], fingerprint: u64, channels: usize) -> Option<Self>;
}

impl Analysis for BandPeaks {
    const EXTENSION: &'static str = store::BANDS_EXTENSION;
    fn begin_build(&mut self, c: usize, t: u64, r: f64) {
        BandPeaks::begin_build(self, c, t, r)
    }
    fn push_block(&mut self, b: &[&[f32]]) {
        BandPeaks::push_block(self, b)
    }
    fn end_build(&mut self) {
        BandPeaks::end_build(self)
    }
    fn is_built(&self) -> bool {
        BandPeaks::is_built(self)
    }
    fn to_bytes(&self, fp: u64) -> Vec<u8> {
        BandPeaks::to_bytes(self, fp)
    }
    fn from_bytes(b: &[u8], fp: u64, c: usize) -> Option<Self> {
        BandPeaks::from_bytes(b, fp, c)
    }
}

impl Analysis for SpectrogramPeaks {
    const EXTENSION: &'static str = store::SPECTROGRAM_EXTENSION;
    fn begin_build(&mut self, c: usize, t: u64, r: f64) {
        SpectrogramPeaks::begin_build(self, c, t, r)
    }
    fn push_block(&mut self, b: &[&[f32]]) {
        SpectrogramPeaks::push_block(self, b)
    }
    fn end_build(&mut self) {
        SpectrogramPeaks::end_build(self)
    }
    fn is_built(&self) -> bool {
        SpectrogramPeaks::is_built(self)
    }
    fn to_bytes(&self, fp: u64) -> Vec<u8> {
        SpectrogramPeaks::to_bytes(self, fp)
    }
    fn from_bytes(b: &[u8], fp: u64, c: usize) -> Option<Self> {
        SpectrogramPeaks::from_bytes(b, fp, c)
    }
}
