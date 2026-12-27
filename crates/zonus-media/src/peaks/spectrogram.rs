//! A source's spectrogram and its `.wfs` file.

use super::grid::{
    self, BUCKET_SAMPLES, LEVEL_RATIO, MAX_COARSE_LEVELS, MIN_BUCKETS_PER_QUERY, higher,
};
use realfft::{RealFftPlanner, RealToComplex};
use std::sync::Arc;

pub const FFT_SIZE: usize = 2048;
/// Two buckets of the peak grid.
pub const HOP: usize = 2 * BUCKET_SAMPLES;
pub const NUM_BINS: usize = 96;

/// **A source's spectrogram**: per channel, a frame every `HOP` samples, `NUM_BINS` log-spaced
/// frequency bins from `LOW_HZ` to `HIGH_HZ`, each one byte on a dB scale.
///
/// - **Hann 2048, hop 1024** -- a frame every two buckets of the peak grid at any rate, so the
///   columns a waveform is drawn in map onto frames the same way they map onto buckets.
/// - **Max, not mean, inside a bin**: a tone that falls between two FFT bins still reads at its
///   level instead of being averaged into its neighbours.
/// - **0 dB is a full-scale sine** (magnitudes normalised by the Hann window's coherent gain).
/// - **Coarse levels by energy**, like `BandPeaks`.
/// - **Built in chunks or whole by one path**, the input history carried across chunks.
#[derive(Clone, Default)]
pub struct SpectrogramPeaks {
    channels: usize,
    frames: usize,
    analysed_samples: u64, // the length analysed: what maps a source onto the frames
    frames_done: usize,
    filled: usize,
    rate: f64,
    history: Vec<Vec<f32>>, // per channel, the window in hand, across chunks
    window: Vec<f32>,
    bin_range: Vec<(usize, usize)>,
    fft: Option<Arc<dyn RealToComplex<f32>>>,
    data: Vec<u8>, // [channel][frame][bin]
    coarse: Vec<Level>,
}

impl std::fmt::Debug for SpectrogramPeaks {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SpectrogramPeaks")
            .field("channels", &self.channels)
            .field("frames", &self.frames)
            .field("rate", &self.rate)
            .finish_non_exhaustive()
    }
}

#[derive(Debug, Clone)]
struct Level {
    frames: usize,
    data: Vec<u8>,
}

/// 'ZWS1'.
const FILE_MAGIC: i32 = 0x5A57_5331;
const FILE_VERSION: i32 = 1;

impl SpectrogramPeaks {
    pub const LOW_HZ: f64 = 30.0;
    pub const HIGH_HZ: f64 = 16_000.0;
    pub const FLOOR_DB: f64 = -96.0;

    pub fn level_from_magnitude(magnitude: f64) -> u8 {
        if magnitude <= 0.0 {
            return 0;
        }
        let db = 20.0 * magnitude.log10();
        ((db - Self::FLOOR_DB) / -Self::FLOOR_DB * 255.0)
            .round()
            .clamp(0.0, 255.0) as u8
    }

    /// Magnitude squared.
    pub fn energy_from_level(level: u8) -> f64 {
        if level == 0 {
            return 0.0;
        }
        let db = Self::FLOOR_DB + level as f64 / 255.0 * -Self::FLOOR_DB;
        10.0f64.powf(db / 10.0)
    }

    /// The frequency at the centre of bin `b` (log-spaced).
    pub fn bin_centre_hz(b: usize) -> f64 {
        Self::LOW_HZ * (Self::HIGH_HZ / Self::LOW_HZ).powf((b as f64 + 0.5) / NUM_BINS as f64)
    }

    pub fn begin_build(&mut self, channels: usize, total: u64, sample_rate: f64) {
        self.channels = channels;
        self.rate = if sample_rate > 0.0 {
            sample_rate
        } else {
            48_000.0
        };
        self.frames = if channels > 0 && total > 0 {
            (total / HOP as u64) as usize + 1
        } else {
            0
        };
        self.analysed_samples = if self.frames > 0 { total } else { 0 };
        self.frames_done = 0;
        self.data = vec![0; channels * self.frames * NUM_BINS];
        self.coarse.clear();

        // Frame k is centred on sample k*hop: half a window of silence before the start.
        self.history = vec![vec![0.0; FFT_SIZE]; channels];
        self.filled = FFT_SIZE / 2;

        // A Hann window.
        self.window = (0..FFT_SIZE)
            .map(|i| 0.5f32 - 0.5f32 * (std::f32::consts::TAU * i as f32 / FFT_SIZE as f32).cos())
            .collect();

        // Which FFT bins feed each log bin -- at least one, so the bottom bins (narrower than an FFT
        // bin at the low end) repeat their neighbour rather than read nothing.
        let bin_hz = self.rate / FFT_SIZE as f64;
        let ratio = Self::HIGH_HZ / Self::LOW_HZ;
        self.bin_range = (0..NUM_BINS)
            .map(|b| {
                let f0 = Self::LOW_HZ * ratio.powf(b as f64 / NUM_BINS as f64);
                let f1 = Self::LOW_HZ * ratio.powf((b + 1) as f64 / NUM_BINS as f64);
                let k0 = ((f0 / bin_hz).floor() as i64).clamp(1, (FFT_SIZE / 2) as i64);
                let k1 = ((f1 / bin_hz).ceil() as i64).clamp(k0 + 1, (FFT_SIZE / 2 + 1) as i64);
                (k0 as usize, k1 as usize)
            })
            .collect();
    }

    pub fn push_block(&mut self, block: &[&[f32]]) {
        let frames = block.iter().map(|c| c.len()).min().unwrap_or(0);
        if self.frames == 0 || frames == 0 {
            return;
        }
        let mut i = 0;
        while i < frames && self.frames_done < self.frames {
            let n = (FFT_SIZE - self.filled).min(frames - i);
            for (ch, h) in self.history.iter_mut().enumerate() {
                let dst = &mut h[self.filled..self.filled + n];
                match block.get(ch) {
                    Some(src) => dst.copy_from_slice(&src[i..i + n]),
                    None => dst.fill(0.0),
                }
            }
            self.filled += n;
            i += n;
            if self.filled == FFT_SIZE {
                self.take_frame();
            }
        }
    }

    pub fn end_build(&mut self) {
        // The frames whose windows run past the end: padded with silence, as the start was.
        while self.frames_done < self.frames {
            for h in &mut self.history {
                h[self.filled..].fill(0.0);
            }
            self.filled = FFT_SIZE;
            self.take_frame();
        }
        self.history.clear();
        self.build_coarse_levels();
    }

    pub fn build(&mut self, src: &[Vec<f32>], sample_rate: f64) {
        let n = src.iter().map(Vec::len).max().unwrap_or(0);
        self.begin_build(src.len(), n as u64, sample_rate);
        self.push_block(&src.iter().map(Vec::as_slice).collect::<Vec<_>>());
        self.end_build();
    }

    pub fn is_built(&self) -> bool {
        self.frames > 0 && self.channels > 0 && self.frames_done == self.frames
    }

    /// The scale that maps a source of `samples` onto this analysis: exactly 1 when it was analysed
    /// at that length, the ratio when a streamed source presents the file at another rate, 0 when no
    /// rate pair explains the difference.
    pub fn scale_for_source(&self, samples: usize) -> f64 {
        if self.analysed_samples == 0 || samples == 0 {
            return 0.0;
        }
        if self.analysed_samples == samples as u64 {
            return 1.0;
        }
        let scale = self.analysed_samples as f64 / samples as f64;
        if !(0.2..=5.0).contains(&scale) {
            0.0
        } else {
            scale
        }
    }

    pub fn channels(&self) -> usize {
        self.channels
    }

    pub fn frames(&self) -> usize {
        self.frames
    }

    pub fn sample_rate(&self) -> f64 {
        self.rate
    }

    pub fn level_at(&self, ch: usize, frame: usize, bin: usize) -> u8 {
        if self.is_built() && ch < self.channels && frame < self.frames && bin < NUM_BINS {
            self.data[(ch * self.frames + frame) * NUM_BINS + bin]
        } else {
            0
        }
    }

    /// Each bin's level, 0..1 of the byte scale, over ONE channel's source samples [i0, i1) mapped
    /// through `scale` -- the energy mean of the frames that cover it, at the coarsest level that
    /// still has `MIN_BUCKETS_PER_QUERY` frames in the span.
    pub fn query(&self, ch: usize, i0: i64, i1: i64, scale: f64) -> [f32; NUM_BINS] {
        let mut out = [0.0f32; NUM_BINS];
        if !self.is_built() || ch >= self.channels || i1 <= i0 {
            return out;
        }
        let (i0, i1) = grid::to_summary(scale, i0, i1);
        let (mut level, mut spf) = (0usize, HOP as i64);
        let span = i1 - i0;
        for k in 1..=self.coarse.len() {
            let next = spf * LEVEL_RATIO as i64;
            if next * MIN_BUCKETS_PER_QUERY as i64 > span {
                break;
            }
            spf = next;
            level = k;
        }
        let (nf, base) = if level == 0 {
            (self.frames, &self.data)
        } else {
            (self.coarse[level - 1].frames, &self.coarse[level - 1].data)
        };
        let last = nf as i64 - 1;
        let f0 = ((i0 + spf / 2) / spf).clamp(0, last);
        let f1 = ((i1 - 1 + spf / 2) / spf).clamp(f0, last);
        let count = (f1 - f0 + 1) as f64;
        let mut energy = [0.0f64; NUM_BINS];
        for f in f0 as usize..=f1 as usize {
            let row = &base[(ch * nf + f) * NUM_BINS..(ch * nf + f + 1) * NUM_BINS];
            for (e, &l) in energy.iter_mut().zip(row) {
                *e += Self::energy_from_level(l);
            }
        }
        for (o, e) in out.iter_mut().zip(&energy) {
            *o = Self::level_from_magnitude((e / count).sqrt()) as f32 / 255.0;
        }
        out
    }

    // --- the `.wfs` file (the design's §4.1, §5) -------------------------------------------------

    pub fn to_bytes(&self, fingerprint: u64) -> Vec<u8> {
        let mut out = Vec::with_capacity(72 + self.data.len());
        out.extend_from_slice(&FILE_MAGIC.to_le_bytes());
        out.extend_from_slice(&FILE_VERSION.to_le_bytes());
        out.extend_from_slice(&fingerprint.to_le_bytes());
        out.extend_from_slice(&self.rate.to_le_bytes());
        out.extend_from_slice(&(FFT_SIZE as i32).to_le_bytes());
        out.extend_from_slice(&(HOP as i32).to_le_bytes());
        out.extend_from_slice(&(NUM_BINS as i32).to_le_bytes());
        out.extend_from_slice(&Self::LOW_HZ.to_le_bytes());
        out.extend_from_slice(&Self::HIGH_HZ.to_le_bytes());
        out.extend_from_slice(&(self.channels as i32).to_le_bytes());
        out.extend_from_slice(&(self.frames as i32).to_le_bytes());
        out.extend_from_slice(&(self.analysed_samples as i64).to_le_bytes());
        out.extend_from_slice(&self.data);
        out
    }

    /// Load it if, and only if, it describes this media with THIS analysis: the fingerprint, the
    /// channel count, and every parameter of the transform.
    pub fn from_bytes(
        bytes: &[u8],
        expected_fingerprint: u64,
        expected_channels: usize,
    ) -> Option<SpectrogramPeaks> {
        let mut r = super::Reader(bytes);
        if r.i32()? != FILE_MAGIC || r.i32()? != FILE_VERSION {
            return None;
        }
        if r.u64()? != expected_fingerprint || expected_fingerprint == 0 {
            return None;
        }
        let sr = r.f64()?;
        let (fs, hp, nb) = (r.i32()?, r.i32()?, r.i32()?);
        let (lo, hi) = (r.f64()?, r.f64()?);
        let (nc, nf) = (r.i32()?, r.i32()?);
        let total = r.u64()? as i64;
        if fs != FFT_SIZE as i32
            || hp != HOP as i32
            || nb != NUM_BINS as i32
            || lo != Self::LOW_HZ
            || hi != Self::HIGH_HZ
        {
            return None; // another transform: recomputed rather than misread
        }
        if nc as usize != expected_channels
            || nc <= 0
            || nf <= 0
            || sr <= 0.0
            || nf as i64 != total / HOP as i64 + 1
        {
            return None;
        }
        let (nc, nf) = (nc as usize, nf as usize);
        let data = r.bytes(nc * nf * NUM_BINS)?.to_vec();
        let mut p = SpectrogramPeaks {
            channels: nc,
            frames: nf,
            frames_done: nf,
            rate: sr,
            analysed_samples: total as u64,
            data,
            ..Default::default()
        };
        p.build_coarse_levels();
        Some(p)
    }

    fn take_frame(&mut self) {
        let fft = self
            .fft
            .get_or_insert_with(|| RealFftPlanner::<f32>::new().plan_fft_forward(FFT_SIZE))
            .clone();
        // A full-scale sine through a Hann window peaks at N/4 in the magnitude spectrum.
        let norm = 4.0 / FFT_SIZE as f64;
        let mut input = fft.make_input_vec();
        let mut spectrum = fft.make_output_vec();
        let mut magnitudes = vec![0.0f32; FFT_SIZE / 2 + 1];
        for ch in 0..self.channels {
            for ((x, &h), &w) in input.iter_mut().zip(&self.history[ch]).zip(&self.window) {
                *x = h * w;
            }
            fft.process(&mut input, &mut spectrum)
                .expect("sized buffers");
            for (m, c) in magnitudes.iter_mut().zip(&spectrum) {
                *m = c.re.hypot(c.im);
            }
            let row = (ch * self.frames + self.frames_done) * NUM_BINS;
            for (b, &(k0, k1)) in self.bin_range.iter().enumerate() {
                let m = magnitudes[k0..k1].iter().fold(0.0f32, |m, &v| higher(m, v));
                self.data[row + b] = Self::level_from_magnitude(m as f64 * norm);
            }
        }
        self.frames_done += 1;
        // Slide by one hop: the next frame shares half its window with this one.
        for h in &mut self.history {
            h.copy_within(HOP.., 0);
        }
        self.filled = FFT_SIZE - HOP;
    }

    fn build_coarse_levels(&mut self) {
        self.coarse.clear();
        let mut prev_frames = self.frames;
        for _ in 0..MAX_COARSE_LEVELS {
            let nf = prev_frames.div_ceil(LEVEL_RATIO);
            if nf < 2 {
                break;
            }
            let prev = self.coarse.last().map_or(&self.data, |l| &l.data);
            let mut data = vec![0u8; self.channels * nf * NUM_BINS];
            for ch in 0..self.channels {
                for f in 0..nf {
                    let (s0, s1) = (
                        f * LEVEL_RATIO,
                        prev_frames.min(f * LEVEL_RATIO + LEVEL_RATIO),
                    );
                    for b in 0..NUM_BINS {
                        let e: f64 = (s0..s1)
                            .map(|s| {
                                Self::energy_from_level(prev[(ch * prev_frames + s) * NUM_BINS + b])
                            })
                            .sum();
                        data[(ch * nf + f) * NUM_BINS + b] =
                            Self::level_from_magnitude((e / (s1 - s0) as f64).sqrt());
                    }
                }
            }
            prev_frames = nf;
            self.coarse.push(Level { frames: nf, data });
        }
    }
}
