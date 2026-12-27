//! The real-time converter of the multi-clock bridge.

use super::sinc_parameters;
use rubato::audioadapter_buffers::direct::SequentialSliceOfVecs;
use rubato::{Adjustable, Async, FixedAsync, Resampler as _};

/// The sinc length in real time: better than libsamplerate's SINC_FASTEST on every measure of the
/// quality check, at 1.8 times its cost (0.3% of a core per channel at 48 kHz).
const SINC_LEN: usize = 128;
/// Frames per rubato call. Small, because what waits for a whole chunk is latency.
const CHUNK: usize = 64;
/// How far the ratio may move from the nominal one. The drift controller moves it by parts per
/// million; this leaves room for a clock that is badly off without ever needing a new converter.
const MAX_RELATIVE: f64 = 1.1;

/// Converts one device stream, all its channels, at a ratio that may change on every call.
///
/// `process` takes whatever input there is and returns whatever output is ready, as C++'s
/// libsamplerate-backed `Resampler` did. Rubato wants input in fixed chunks, so input waits here
/// until a chunk is full and output waits until the caller has room for it; neither is lost.
/// Nothing in `process` allocates or locks.
pub struct Resampler {
    inner: Async<f64>,
    channels: usize,
    ratio: f64,
    nominal: f64,
    pending: Vec<Vec<f64>>,
    pending_len: usize,
    scratch: Vec<Vec<f64>>,
    ready: Vec<Vec<f64>>,
    ready_len: usize,
}

impl Resampler {
    /// For `channels` channels, up to `max_block` input frames per call, around `nominal_ratio`
    /// (output rate over input rate). Allocates: call it before the audio starts.
    pub fn new(channels: usize, max_block: usize, nominal_ratio: f64) -> Self {
        let channels = channels.max(1);
        let inner = Async::<f64>::new_sinc(
            nominal_ratio,
            MAX_RELATIVE,
            &sinc_parameters(SINC_LEN),
            CHUNK,
            channels,
            FixedAsync::Input,
        )
        .expect("a valid ratio and chunk size");
        let out_max = inner.output_frames_max();
        let pending_cap = max_block.max(1) + CHUNK;
        let ready_cap =
            ((pending_cap as f64) * nominal_ratio * MAX_RELATIVE).ceil() as usize + 2 * out_max;
        Resampler {
            channels,
            ratio: nominal_ratio,
            nominal: nominal_ratio,
            pending: vec![vec![0.0; pending_cap]; channels],
            pending_len: 0,
            scratch: vec![vec![0.0; out_max]; channels],
            ready: vec![vec![0.0; ready_cap]; channels],
            ready_len: 0,
            inner,
        }
    }

    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Forget all audio in flight.
    pub fn reset(&mut self) {
        self.inner.reset();
        self.ratio = self.nominal;
        self.pending_len = 0;
        self.ready_len = 0;
    }

    /// How late the output runs behind the input, in output frames, at the nominal ratio: the
    /// filter's half length plus a chunk that may be waiting to fill.
    pub fn latency_frames(&self) -> f64 {
        self.inner.output_delay() as f64 + CHUNK as f64 * self.nominal
    }

    /// Take `input` (one slice per channel, all the same length; missing channels are silence) at
    /// `ratio` = output rate / input rate, and write what is ready into `output` (one slice per
    /// channel, all the same length; channels beyond this converter's are cleared). Returns
    /// (frames written, input frames taken). Input is taken whole unless more than `max_block`
    /// frames are already waiting.
    pub fn process(
        &mut self,
        ratio: f64,
        input: &[&[f32]],
        output: &mut [&mut [f32]],
    ) -> (usize, usize) {
        let frames_in = input.iter().map(|c| c.len()).min().unwrap_or(0);
        let room = self.pending[0].len() - self.pending_len;
        let used = frames_in.min(room);
        for (c, pending) in self.pending.iter_mut().enumerate() {
            let dst = &mut pending[self.pending_len..self.pending_len + used];
            match input.get(c) {
                Some(src) => dst
                    .iter_mut()
                    .zip(&src[..used])
                    .for_each(|(d, &s)| *d = s as f64),
                None => dst.fill(0.0),
            }
        }
        self.pending_len += used;

        let lo = self.nominal / MAX_RELATIVE;
        let hi = self.nominal * MAX_RELATIVE;
        let target = if ratio.is_finite() {
            ratio.clamp(lo, hi)
        } else {
            self.ratio
        };
        // A new ratio is ramped to across every chunk this call converts, as libsamplerate ramps
        // across a call's output. Stepping it once per call put a corner into the frequency every
        // block, measured at 102 dB SINAD against 146 dB ramped.
        let (from, chunks) = (self.ratio, (self.pending_len / CHUNK).max(1));
        let mut done = 0;

        let out_max = self.scratch[0].len();
        while self.pending_len >= CHUNK && self.ready[0].len() - self.ready_len >= out_max {
            done += 1;
            let step = from + (target - from) * (done.min(chunks) as f64 / chunks as f64);
            if step != self.ratio {
                let _ = self.inner.set_resample_ratio(step, true);
                self.ratio = step;
            }
            let src =
                SequentialSliceOfVecs::new(&self.pending, self.channels, CHUNK).expect("sized");
            let mut dst = SequentialSliceOfVecs::new_mut(&mut self.scratch, self.channels, out_max)
                .expect("sized");
            let Ok((taken, written)) = self.inner.process_into_buffer(&src, &mut dst, None) else {
                break;
            };
            for c in 0..self.channels {
                self.ready[c][self.ready_len..self.ready_len + written]
                    .copy_from_slice(&self.scratch[c][..written]);
                self.pending[c].copy_within(taken..self.pending_len, 0);
            }
            self.ready_len += written;
            self.pending_len -= taken;
        }

        let room_out = output.iter().map(|c| c.len()).min().unwrap_or(0);
        let n = self.ready_len.min(room_out);
        for (c, out) in output.iter_mut().enumerate() {
            match self.ready.get(c) {
                Some(ready) => out[..n]
                    .iter_mut()
                    .zip(&ready[..n])
                    .for_each(|(o, &r)| *o = r as f32),
                None => out[..n].fill(0.0),
            }
        }
        for ready in self.ready.iter_mut() {
            ready.copy_within(n..self.ready_len, 0);
        }
        self.ready_len -= n;
        (n, used)
    }
}
