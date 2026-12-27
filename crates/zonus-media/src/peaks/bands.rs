//! Octave band levels per bucket of the peak grid, and their `.wfb` file.

use super::grid::{self, BUCKET_SAMPLES, LEVEL_RATIO, MAX_COARSE_LEVELS};
use std::f64::consts::TAU;

pub const NUM_BANDS: usize = 10;

/// **Where a source's energy sits**, per bucket of the peak grid: ten OCTAVE band levels, 31 Hz to
/// 16 kHz, per channel, so a waveform column can be coloured by what is sounding rather than only
/// drawn by how loud it is.
///
/// - **Octaves, not three fixed bands**, so the colour can be spread over the range a track cares
///   about by choosing which bands count when painting, from one analysis. Three fixed bands put
///   nearly all real music in the low one and a clean guitar came out one colour.
/// - A sibling of `WaveformPeaks` on the same grid: the same buckets, the same derived coarse
///   levels, the same rule for which level a query reads and the same source scale.
/// - **Levels, not a colour**: each band's RMS over the bucket, one byte on a dB scale; the colour
///   is decided when painting.
/// - **RMS, because energy folds exactly**: a coarse bucket's mean square is the mean of its
///   children's, so the coarse levels are derived rather than stored.
/// - **Built in chunks or whole by ONE path**: the filters carry their state across chunks, so a
///   file analysed 64k frames at a time comes out byte for byte as if read at once.
#[derive(Debug, Clone, Default)]
pub struct BandPeaks {
    channels: usize,
    buckets: usize,
    total_frames: u64,
    pushed: u64,
    rate: f64,
    source_scale: f64,
    filters: Vec<[Biquad; NUM_BANDS]>, // per channel, carried across push_block calls
    sums: Vec<f64>, // squared filter output per [band][channel][bucket] while building
    levels: Vec<u8>, // the result, [band][channel][bucket]
    coarse: Vec<Level>,
}

#[derive(Debug, Clone)]
struct Level {
    buckets: usize,
    levels: Vec<u8>, // [band][channel][bucket]
}

/// One octave band: a second-order band-pass (RBJ, 0 dB at the centre), in double because a 31 Hz
/// pole at 96 kHz sits close enough to 1 that float coefficients drift. A band whose centre is past
/// what the rate can hold reads silence rather than aliasing into a wrong one.
#[derive(Debug, Clone, Copy, Default)]
struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl Biquad {
    fn band_pass(hz: f64, sr: f64) -> Biquad {
        if hz >= sr * 0.45 {
            return Biquad::default();
        }
        let w0 = TAU * hz / sr;
        let alpha = w0.sin() / (2.0 * BandPeaks::BAND_Q);
        let a0 = 1.0 + alpha;
        Biquad {
            b0: alpha / a0,
            b1: 0.0,
            b2: -alpha / a0,
            a1: -2.0 * w0.cos() / a0,
            a2: (1.0 - alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        // Transposed direct form II.
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }
}

/// 'ZWB1'.
const FILE_MAGIC: i32 = 0x5A57_4231;
/// Version 2 is the octave bands; a version-1 file (three bands) is refused and recomputed.
const FILE_VERSION: i32 = 2;

impl BandPeaks {
    /// Band i is centred on LOWEST_CENTRE * 2^i: 31 Hz .. 16 kHz.
    pub const LOWEST_CENTRE: f64 = 31.25;
    /// A second-order band-pass one octave wide.
    pub const BAND_Q: f64 = 1.414;
    /// The byte scale: 0 is FLOOR_DB or below, 255 is 0 dBFS.
    pub const FLOOR_DB: f64 = -96.0;

    pub fn band_centre_hz(i: usize) -> f64 {
        Self::LOWEST_CENTRE * 2.0f64.powf(i as f64)
    }

    /// One band level as a byte, from a mean square.
    pub fn level_from_mean_square(mean_square: f64) -> u8 {
        if mean_square <= 0.0 {
            return 0;
        }
        let db = 10.0 * mean_square.log10();
        ((db - Self::FLOOR_DB) / -Self::FLOOR_DB * 255.0)
            .round()
            .clamp(0.0, 255.0) as u8
    }

    /// ...and back. Byte 0 means "at or below the floor", which is silence for every use here.
    pub fn mean_square_from_level(level: u8) -> f64 {
        if level == 0 {
            return 0.0;
        }
        let db = Self::FLOOR_DB + level as f64 / 255.0 * -Self::FLOOR_DB;
        10.0f64.powf(db / 10.0)
    }

    fn slot(&self, band: usize, ch: usize, bucket: usize) -> usize {
        (band * self.channels + ch) * self.buckets + bucket
    }

    /// Start a build of `total` frames across `channels` at `sample_rate`, the rate the filters are
    /// tuned for and the one recorded with the result.
    pub fn begin_build(&mut self, channels: usize, total: u64, sample_rate: f64) {
        self.channels = channels;
        self.buckets = grid::buckets_for(channels, total);
        self.total_frames = if self.buckets > 0 { total } else { 0 };
        self.rate = if sample_rate > 0.0 {
            sample_rate
        } else {
            48_000.0
        };
        self.pushed = 0;
        self.sums = vec![0.0; NUM_BANDS * channels * self.buckets];
        self.levels.clear();
        self.coarse.clear();
        let bank: [Biquad; NUM_BANDS] =
            std::array::from_fn(|i| Biquad::band_pass(Self::band_centre_hz(i), self.rate));
        self.filters = vec![bank; channels];
    }

    /// Fold the next frames in (one slice per channel, all the same length). Chunks need not align
    /// to buckets.
    pub fn push_block(&mut self, block: &[&[f32]]) {
        let frames = block.iter().map(|c| c.len()).min().unwrap_or(0);
        if self.buckets == 0 || frames == 0 {
            return;
        }
        for (ch, d) in block.iter().take(self.channels).enumerate() {
            let mut pos = self.pushed as usize;
            let mut i = 0;
            while i < frames {
                // One bucket's run at a time, summed locally: the same walk WaveformPeaks makes.
                let b = pos / BUCKET_SAMPLES;
                if b >= self.buckets {
                    break;
                }
                let n = (BUCKET_SAMPLES - pos % BUCKET_SAMPLES).min(frames - i);
                let mut acc = [0.0f64; NUM_BANDS];
                let bank = &mut self.filters[ch];
                for &x in &d[i..i + n] {
                    for (a, f) in acc.iter_mut().zip(bank.iter_mut()) {
                        let e = f.process(x as f64);
                        *a += e * e;
                    }
                }
                for (band, a) in acc.iter().enumerate() {
                    let s = self.slot(band, ch, b);
                    self.sums[s] += a;
                }
                i += n;
                pos += n;
            }
        }
        self.pushed += frames as u64;
    }

    /// Finish: the sums become levels, and the coarse levels are derived from them.
    pub fn end_build(&mut self) {
        self.levels = vec![0; self.sums.len()];
        for b in 0..self.buckets {
            // The last bucket is short; its mean is over the samples it has.
            let first = (b * BUCKET_SAMPLES) as i64;
            let n = (self.total_frames as i64 - first).clamp(1, BUCKET_SAMPLES as i64) as f64;
            for band in 0..NUM_BANDS {
                for ch in 0..self.channels {
                    let s = self.slot(band, ch, b);
                    self.levels[s] = Self::level_from_mean_square(self.sums[s] / n);
                }
            }
        }
        self.sums = Vec::new();
        self.filters.clear();
        self.build_coarse_levels();
    }

    /// The whole buffer at once: the chunked path with one chunk, so the two are one.
    pub fn build(&mut self, src: &[Vec<f32>], sample_rate: f64) {
        let n = src.iter().map(Vec::len).max().unwrap_or(0);
        self.begin_build(src.len(), n as u64, sample_rate);
        self.push_block(&src.iter().map(Vec::as_slice).collect::<Vec<_>>());
        self.end_build();
    }

    pub fn is_built(&self) -> bool {
        self.buckets > 0 && self.channels > 0 && !self.levels.is_empty()
    }

    pub fn channels(&self) -> usize {
        self.channels
    }

    pub fn buckets(&self) -> usize {
        self.buckets
    }

    pub fn sample_rate(&self) -> f64 {
        self.rate
    }

    pub fn num_coarse_levels(&self) -> usize {
        self.coarse.len()
    }

    /// One base bucket's level byte: what a file stores and a test compares.
    pub fn level_at(&self, band: usize, ch: usize, bucket: usize) -> u8 {
        if self.is_built() && band < NUM_BANDS && ch < self.channels && bucket < self.buckets {
            self.levels[self.slot(band, ch, bucket)]
        } else {
            0
        }
    }

    /// ...and the same at a coarse level (1..=num_coarse_levels).
    pub fn coarse_level_at(&self, level: usize, band: usize, ch: usize, bucket: usize) -> u8 {
        if level < 1 || level > self.coarse.len() || ch >= self.channels || band >= NUM_BANDS {
            return 0;
        }
        let lv = &self.coarse[level - 1];
        if bucket < lv.buckets {
            lv.levels[(band * self.channels + ch) * lv.buckets + bucket]
        } else {
            0
        }
    }

    /// Each band's RMS amplitude (linear, 0..1) over ONE channel's source samples [i0, i1), read at
    /// the level `grid` picks for that span -- the level the outline's min/max are read at, so the
    /// colour and the shape describe the same audio. Empty, out of range or not built: all zero.
    pub fn query(&self, ch: usize, i0: i64, i1: i64) -> [f32; NUM_BANDS] {
        self.query_scaled(ch, i0, i1, self.source_scale())
    }

    /// The same, mapping the source range through `scale` rather than the stored one -- for a
    /// caller that shares one summary between sources presented at different rates.
    pub fn query_scaled(&self, ch: usize, i0: i64, i1: i64, scale: f64) -> [f32; NUM_BANDS] {
        let mut out = [0.0f32; NUM_BANDS];
        if !self.is_built() || ch >= self.channels || i1 <= i0 {
            return out;
        }
        let (i0, i1) = grid::to_summary(scale, i0, i1);
        let level = grid::level_for_span(i1 - i0, self.coarse.len());
        let spb = grid::samples_per_bucket_at(level) as i64;
        let (nb, base) = if level == 0 {
            (self.buckets, &self.levels)
        } else {
            (
                self.coarse[level - 1].buckets,
                &self.coarse[level - 1].levels,
            )
        };
        let last = nb as i64 - 1;
        let b0 = (i0 / spb).clamp(0, last) as usize;
        let b1 = ((i1 - 1) / spb).clamp(0, last) as usize;
        let count = (b1 - b0 + 1) as f64;
        for (band, o) in out.iter_mut().enumerate() {
            let row = &base[(band * self.channels + ch) * nb..];
            let energy: f64 = (b0..=b1)
                .map(|b| Self::mean_square_from_level(row[b]))
                .sum();
            *o = (energy / count).sqrt() as f32;
        }
        out
    }

    // --- the `.wfb` file ---------------------------------------
    //
    // Named by the fingerprint of the media's min/max summary and carrying it too, with the shape
    // and the bands: a file outlives the media it describes, so it is only ever applied to the audio
    // it was computed from. Little-endian: magic, version, fingerprint, sample rate, the band count,
    // the lowest centre and Q, channels, buckets, then the base levels [band][channel][bucket].

    pub fn to_bytes(&self, fingerprint: u64) -> Vec<u8> {
        let mut out = Vec::with_capacity(52 + self.levels.len());
        out.extend_from_slice(&FILE_MAGIC.to_le_bytes());
        out.extend_from_slice(&FILE_VERSION.to_le_bytes());
        out.extend_from_slice(&fingerprint.to_le_bytes());
        out.extend_from_slice(&self.rate.to_le_bytes());
        out.extend_from_slice(&(NUM_BANDS as i32).to_le_bytes());
        out.extend_from_slice(&Self::LOWEST_CENTRE.to_le_bytes());
        out.extend_from_slice(&Self::BAND_Q.to_le_bytes());
        out.extend_from_slice(&(self.channels as i32).to_le_bytes());
        out.extend_from_slice(&(self.buckets as i32).to_le_bytes());
        out.extend_from_slice(&self.levels);
        out
    }

    /// Load what `to_bytes` wrote -- if, and only if, it describes this media: the same
    /// fingerprint, the same channel count, the bands this build uses.
    ///
    /// The bucket count is the file's own and is NOT compared with the media's min/max summary: the
    /// analysis reads the media FILE at its own rate, while a `.wfc` may describe the source at the
    /// rate it is presented at. The fingerprint already says it is this audio, and
    /// `adopt_for_source` maps the two domains.
    pub fn from_bytes(
        bytes: &[u8],
        expected_fingerprint: u64,
        expected_channels: usize,
    ) -> Option<BandPeaks> {
        let mut r = super::Reader(bytes);
        if r.i32()? != FILE_MAGIC || r.i32()? != FILE_VERSION {
            return None;
        }
        if r.u64()? != expected_fingerprint || expected_fingerprint == 0 {
            return None;
        }
        let (sr, bands, centre, q, nc, nb) =
            (r.f64()?, r.i32()?, r.f64()?, r.f64()?, r.i32()?, r.i32()?);
        if bands != NUM_BANDS as i32 || centre != Self::LOWEST_CENTRE || q != Self::BAND_Q {
            return None; // other bands: a different picture, recomputed rather than misread
        }
        if nc as usize != expected_channels || nc <= 0 || nb <= 0 || sr <= 0.0 {
            return None;
        }
        let (nc, nb) = (nc as usize, nb as usize);
        let levels = r.bytes(NUM_BANDS * nc * nb)?.to_vec();
        let mut p = BandPeaks {
            channels: nc,
            buckets: nb,
            rate: sr,
            total_frames: (nb * BUCKET_SAMPLES) as u64,
            levels,
            ..Default::default()
        };
        p.build_coarse_levels();
        Some(p)
    }

    // --- a streamed source at another rate (the rule `WaveformPeaks` follows) ---------------------

    pub fn set_source_scale(&mut self, s: f64) {
        self.source_scale = if s > 0.0 { s } else { 1.0 };
    }

    pub fn source_scale(&self) -> f64 {
        if self.source_scale > 0.0 {
            self.source_scale
        } else {
            1.0
        }
    }

    /// Accept this summary for a source of `samples` frames, setting the scale that makes the two
    /// agree; false for a channel-count change or a length no rate pair explains.
    pub fn adopt_for_source(&mut self, channels: usize, samples: usize) -> bool {
        if !self.is_built() || channels != self.channels {
            return false;
        }
        let scale = grid::scale_for(self.buckets, samples);
        if scale <= 0.0 {
            return false;
        }
        self.set_source_scale(scale);
        true
    }

    /// Coarse levels by ENERGY: each is the mean square of the children it covers, back to a byte.
    fn build_coarse_levels(&mut self) {
        self.coarse.clear();
        let mut prev_buckets = self.buckets;
        for _ in 0..MAX_COARSE_LEVELS {
            let nb = prev_buckets.div_ceil(LEVEL_RATIO);
            if nb < 2 {
                break; // a level that no longer summarises anything is only memory
            }
            let prev = self.coarse.last().map_or(&self.levels, |l| &l.levels);
            let mut levels = vec![0u8; NUM_BANDS * self.channels * nb];
            for row in 0..NUM_BANDS * self.channels {
                let src = &prev[row * prev_buckets..(row + 1) * prev_buckets];
                for b in 0..nb {
                    let s0 = b * LEVEL_RATIO;
                    let s1 = prev_buckets.min(s0 + LEVEL_RATIO);
                    let energy: f64 = src[s0..s1]
                        .iter()
                        .map(|&l| Self::mean_square_from_level(l))
                        .sum();
                    levels[row * nb + b] = Self::level_from_mean_square(energy / (s1 - s0) as f64);
                }
            }
            prev_buckets = nb;
            self.coarse.push(Level {
                buckets: nb,
                levels,
            });
        }
    }
}
