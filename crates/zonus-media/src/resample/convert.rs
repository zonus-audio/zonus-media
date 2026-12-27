//! Offline conversion of whole buffers and of spans of them.

use super::{gcd, sinc_parameters, whole_hz};
use rubato::audioadapter_buffers::direct::InterleavedSlice;
use rubato::{Async, FixedAsync, Resampler as _};

/// The sinc length for offline work: flat to 19 kHz at 44.1 and 48 kHz, -153 dB of aliasing.
const SINC_LEN: usize = 256;
const CHUNK: usize = 1024;

/// How many frames `len` frames at `from_rate` become at `to_rate`: `ceil (len * to / from)`, as
/// the C++ importer sizes its output.
pub fn converted_len(len: usize, from_rate: f64, to_rate: f64) -> usize {
    (len as f64 / (from_rate / to_rate)).ceil() as usize
}

/// Converts one channel at a time from one fixed rate to another.
///
/// **Output sample m is the input at time m / ratio**, exactly as libsamplerate's `src_simple`
/// places it: no delay and no fraction of one. Rubato's own delay compensation trims whole output
/// samples and leaves a fraction (measured: 0.2 to 0.8 of a sample), which would put every imported
/// clip a little late. Its output j sits at input time (j + 1) / ratio - N / 2 (N the sinc length),
/// so priming the input with `z` zeros and dropping the first `k` outputs, with
/// (k + 1) / ratio = N / 2 + z, lands output m exactly on input time m / ratio. With the ratio
/// P / Q in lowest terms that is k + 1 = P s and z = Q s - N / 2 for the smallest s that keeps z
/// from going negative. Left over is rubato's 1 / 256 of an input sample (see `OVERSAMPLING`).
///
/// Because the placement is exact, a span converted on its own -- starting on the lattice, with a
/// margin either side -- is the same audio as the same span of the whole conversion. That is what
/// lets a streamed source convert window by window.
pub struct Converter {
    p: u64,
    q: u64,
    inner: Option<Async<f64>>,
    zeros: usize,
    skip: usize,
    input: Vec<f64>,
    output: Vec<f64>,
}

impl Converter {
    pub fn new(from_rate: f64, to_rate: f64) -> Self {
        let (from, to) = (whole_hz(from_rate), whole_hz(to_rate));
        let g = gcd(from, to);
        let (p, q) = (to / g, from / g);
        if p == q {
            return Converter {
                p,
                q,
                inner: None,
                zeros: 0,
                skip: 0,
                input: Vec::new(),
                output: Vec::new(),
            };
        }
        let half = (SINC_LEN / 2) as u64;
        let s = half.div_ceil(q).max(1);
        let inner = Async::<f64>::new_sinc(
            p as f64 / q as f64,
            1.0,
            &sinc_parameters(SINC_LEN),
            CHUNK,
            1,
            FixedAsync::Input,
        )
        .expect("a valid ratio and chunk size");
        let output = vec![0.0; inner.output_frames_max()];
        Converter {
            p,
            q,
            zeros: (q * s - half) as usize,
            skip: (p * s - 1) as usize,
            inner: Some(inner),
            input: vec![0.0; CHUNK],
            output,
        }
    }

    /// Input samples per lattice unit: where input and output sample grids coincide. 147 for
    /// 44.1 kHz into 48 kHz.
    pub fn lattice_in(&self) -> usize {
        self.q as usize
    }

    /// Output samples per lattice unit: 160 for 44.1 kHz into 48 kHz.
    pub fn lattice_out(&self) -> usize {
        self.p as usize
    }

    /// The input a span needs either side of what it keeps, a whole number of lattice units: the
    /// filter reaches half its length into each neighbour.
    pub fn margin_in(&self) -> usize {
        if self.inner.is_none() {
            return 0;
        }
        (SINC_LEN / 2).div_ceil(self.q as usize) * self.q as usize
    }

    /// Convert `input` into `out_len` frames (see [`converted_len`]); past the end of the input is
    /// silence. Allocates the result: this is offline work.
    pub fn process(&mut self, input: &[f32], out_len: usize) -> Vec<f32> {
        let Some(inner) = self.inner.as_mut() else {
            // A ratio of 1 is a copy, not a pass through a converter, as in C++.
            let mut out = input[..input.len().min(out_len)].to_vec();
            out.resize(out_len, 0.0);
            return out;
        };
        inner.reset();
        let mut out = Vec::with_capacity(out_len);
        let mut to_skip = self.skip;
        let mut at = 0usize; // position in the primed input: `zeros` zeros, then `input`
        while out.len() < out_len {
            let need = inner.input_frames_next();
            for (i, v) in self.input[..need].iter_mut().enumerate() {
                let pos = at + i;
                *v = if pos >= self.zeros && pos - self.zeros < input.len() {
                    input[pos - self.zeros] as f64
                } else {
                    0.0
                };
            }
            at += need;
            let src = InterleavedSlice::new(&self.input[..need], 1, need).expect("one channel");
            let cap = self.output.len();
            let mut dst = InterleavedSlice::new_mut(&mut self.output, 1, cap).expect("one channel");
            let (_, written) = inner
                .process_into_buffer(&src, &mut dst, None)
                .expect("sized buffers");
            let produced = &self.output[..written];
            let dropped = to_skip.min(written);
            to_skip -= dropped;
            let keep = (written - dropped).min(out_len - out.len());
            out.extend(produced[dropped..dropped + keep].iter().map(|&v| v as f32));
        }
        out
    }
}
