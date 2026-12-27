//! The onset envelope, the STFT it is built on, and the autocorrelation tempo and DP beat tracker
//! that read it.

use super::lround;
use realfft::{RealFftPlanner, RealToComplex};
use std::sync::Arc;

// All frame-rate-relative tuning (DP tightness, segment window and hop lengths, the 3:2-demotion and
// dip-detection thresholds, ...) was measured and verified at this reference rate. The envelope's
// window and hop are TIME-matched to it (not fixed in samples), so the same audio produces the same
// reading at any sample rate: 44.1 against 48 kHz content once read a measured ~87.5 BPM section as
// 87.53 against 87.60, purely from a ~23.2 ms window becoming ~21.3 ms. At the reference rate the
// window and hop are 1024 and 512 exactly.
const REF_SR: f64 = 44_100.0;
const REF_N: usize = 1024; // ~23.2 ms window at the reference rate
const REF_HOP: usize = REF_N / 2; // ~11.6 ms hop (50% overlap)

pub(super) fn window_samples(sr: f64) -> usize {
    lround(REF_N as f64 * sr / REF_SR).max(2) as usize
}

pub(super) fn hop_samples(sr: f64) -> usize {
    lround(REF_HOP as f64 * sr / REF_SR).max(1) as usize
}

/// A symmetric Hann window scaled to a mean of 1, so that a level does not depend on its size.
fn hann_of_mean_one(size: usize) -> Vec<f32> {
    let mut w: Vec<f32> = (0..size)
        .map(|i| {
            let cos2 = ((2 * i) as f32 * std::f32::consts::PI / (size - 1) as f32).cos();
            (0.5 - 0.5 * cos2 as f64) as f32
        })
        .collect();
    let sum: f32 = w.iter().sum();
    let factor = size as f32 / sum;
    for v in &mut w {
        *v *= factor;
    }
    w
}

/// The Hann-windowed STFT of `x`: the real window is `window_samples(sr)`, zero-padded up to the next
/// power of two (at least 1024), so the FFT stays fast at any rate; at the reference rate the window
/// is already 1024 and nothing is padded. Calls `frame` with each frame's start and its bins' complex
/// values (0..=N/2).
pub(super) struct Stft {
    pub win_n: usize,
    pub hop: usize,
    pub fft_n: usize,
    window: Vec<f32>,
    fft: Arc<dyn RealToComplex<f32>>,
}

impl Stft {
    pub fn new(sr: f64) -> Self {
        let (win_n, hop) = (window_samples(sr), hop_samples(sr));
        let mut order = 10;
        while (1usize << order) < win_n {
            order += 1;
        }
        let fft_n = 1usize << order;
        Stft {
            win_n,
            hop,
            fft_n,
            window: hann_of_mean_one(win_n),
            fft: RealFftPlanner::<f32>::new().plan_fft_forward(fft_n),
        }
    }

    pub fn for_each(
        &self,
        x: &[f32],
        mut frame: impl FnMut(usize, usize, &[realfft::num_complex::Complex<f32>]),
    ) {
        let mut input = self.fft.make_input_vec();
        let mut spectrum = self.fft.make_output_vec();
        let mut index = 0;
        let mut pos = 0;
        while pos + self.win_n <= x.len() {
            input.fill(0.0); // zero-pad past the real window
            for ((d, &s), &w) in input
                .iter_mut()
                .zip(&x[pos..pos + self.win_n])
                .zip(&self.window)
            {
                *d = s * w;
            }
            self.fft
                .process(&mut input, &mut spectrum)
                .expect("sized buffers");
            frame(index, pos, &spectrum);
            pos += self.hop;
            index += 1;
        }
    }
}

/// Spectral-flux onset envelope: one value per STFT frame, the sum of positive differences of
/// log-magnitudes, lightly smoothed.
pub(super) fn onset_envelope(x: &[f32], sr: f64, on_progress: &mut dyn FnMut(f64)) -> Vec<f32> {
    let stft = Stft::new(sr);
    let n = x.len() as i64;
    let total_hops = ((n - stft.win_n as i64) / stft.hop as i64 + 1).max(1);
    let report_every = (total_hops / 100).max(1); // ~1% steps: keep the callback cheap
    let mut prev = vec![0.0f32; stft.fft_n / 2 + 1];
    let mut onset = Vec::with_capacity(x.len() / stft.hop + 1);
    stft.for_each(x, |i, _, bins| {
        let mut flux = 0.0f32;
        for (p, c) in prev.iter_mut().zip(bins) {
            let mag = c.re.hypot(c.im).ln_1p();
            let d = mag - *p;
            if d > 0.0 {
                flux += d;
            }
            *p = mag;
        }
        onset.push(flux);
        if i as i64 % report_every == 0 {
            on_progress(i as f64 / total_hops as f64);
        }
    });
    // Light triangular smoothing (about one frame either side): widens onset peaks so the integer-lag
    // autocorrelation is not fooled by sub-frame beat periods (a quantisation artifact that favours
    // octave errors).
    let len = onset.len();
    (0..len)
        .map(|i| {
            0.25 * onset[i.saturating_sub(1)] + 0.5 * onset[i] + 0.25 * onset[(i + 1).min(len - 1)]
        })
        .collect()
}

/// Normalise the envelope: subtract a moving-average floor (adaptive threshold), half-wave rectify,
/// scale to unit standard deviation -- so onset reward is comparable to the DP transition penalty.
pub(super) fn normalise(o: &mut [f32]) {
    let n = o.len();
    if n == 0 {
        return;
    }
    let win = (n / 64).max(1);
    let mut sub = vec![0.0f32; n];
    let mut run = 0.0f64;
    for i in 0..n {
        run += o[i] as f64;
        if i >= win {
            run -= o[i - win] as f64;
        }
        let avg = (run / (i + 1).min(win) as f64) as f32;
        sub[i] = (o[i] - avg).max(0.0);
    }
    let mean = sub.iter().map(|&v| v as f64).sum::<f64>() / n as f64;
    let var: f64 = sub.iter().map(|&v| (v as f64 - mean).powi(2)).sum();
    let sd = (var / n as f64).sqrt() as f32 + 1e-9;
    for (d, s) in o.iter_mut().zip(&sub) {
        *d = s / sd;
    }
}

/// Global tempo (BPM) from a perceptually weighted autocorrelation of the envelope.
pub(super) fn global_bpm(o: &[f32], frame_rate: f64, min_bpm: f64, max_bpm: f64) -> f64 {
    let len = o.len() as i64;
    let lag_min = ((60.0 * frame_rate / max_bpm).floor() as i64).max(1);
    let lag_max = (len - 2).min((60.0 * frame_rate / min_bpm).ceil() as i64);
    if lag_max <= lag_min {
        return 0.0;
    }
    let acf = |l: i64| -> f64 {
        let l = l as usize;
        if l >= o.len() {
            return 0.0;
        }
        o[..o.len() - l]
            .iter()
            .zip(&o[l..])
            .map(|(&a, &b)| a as f64 * b as f64)
            .sum()
    };
    // Harmonic-sum (comb) strength: the autocorrelation at the candidate period PLUS its multiples.
    // The true beat period collects all its metrical harmonics, so it scores higher than its half
    // tempo (which misses the strongest, shortest lag) or double tempo (whose own short lag has no
    // onset support): this is what disambiguates octaves. A log-Gaussian weight (~120 BPM) breaks
    // any remaining ties.
    let raw_comb = |l: i64| acf(l) + 0.5 * acf(2 * l) + 0.34 * acf(3 * l);
    let score_at = |l: i64| {
        let bpm = 60.0 * frame_rate / l as f64;
        raw_comb(l) * (-0.5 * ((bpm / 120.0).log2() / 0.9).powf(2.0)).exp()
    };
    let (mut best_score, mut best_lag) = (-1.0, lag_min);
    for l in lag_min..=lag_max {
        let s = score_at(l);
        if s > best_score {
            (best_score, best_lag) = (s, l);
        }
    }
    if best_score <= 0.0 {
        return 0.0;
    }
    // Demote a 3:2 metrical-up reading. The ~120 BPM weight tends to over-pick the faster level for
    // slow sections -- reading a true ~77 BPM pulse as 115 = 1.5 x 77, the dotted relation the comb
    // alone cannot resolve. If a 1.5x SLOWER beat is in range with comparable raw support, step to it.
    for _ in 0..2 {
        let slow = lround(1.5 * best_lag as f64);
        if slow <= lag_max && raw_comb(slow) >= 0.80 * raw_comb(best_lag) {
            best_lag = slow;
        } else {
            break;
        }
    }
    // Sub-frame refinement: the lag grid is the STFT hop, which quantises the tempo to ~1-1.5 BPM
    // near 90 BPM. A parabola through the RAW comb (not the weighted score: the weight is not flat
    // near the peak and would drag it towards 120 BPM -- measured, an ~87.5 section read 87.59).
    let mut lag = best_lag as f64;
    if best_lag > lag_min && best_lag < lag_max {
        let (sm, s0, sp) = (
            raw_comb(best_lag - 1),
            raw_comb(best_lag),
            raw_comb(best_lag + 1),
        );
        let denom = sm - 2.0 * s0 + sp;
        if denom < 0.0 {
            let delta = 0.5 * (sm - sp) / denom;
            if delta.abs() < 1.0 {
                lag = best_lag as f64 + delta;
            }
        }
    }
    60.0 * frame_rate / lag
}

/// Dynamic-programming beat tracking: the beat frames maximising onset reward plus period
/// consistency.
pub(super) fn track_beats(o: &[f32], tau: f64, tightness: f64) -> Vec<usize> {
    let n = o.len() as i64;
    let mut c = vec![0.0f64; o.len()];
    let mut back = vec![-1i64; o.len()];
    for t in 0..n {
        let lo = ((t as f64 - 2.0 * tau).floor() as i64).max(0);
        let hi = (t - 1).min((t as f64 - 0.5 * tau).ceil() as i64);
        let (mut best, mut best_prev) = (0.0f64, -1i64);
        for tp in lo..=hi {
            let r = ((t - tp) as f64 / tau).ln();
            let s = c[tp as usize] - tightness * r * r;
            if best_prev < 0 || s > best {
                (best, best_prev) = (s, tp);
            }
        }
        c[t as usize] = o[t as usize] as f64 + if best_prev >= 0 { best } else { 0.0 };
        back[t as usize] = best_prev;
    }
    // Start the back-trace from the strongest beat in the final ~tau window.
    let (mut last, mut best_end) = (-1i64, -1.0f64);
    for t in (n - tau.ceil() as i64).max(0)..n {
        if c[t as usize] > best_end {
            (best_end, last) = (c[t as usize], t);
        }
    }
    if last < 0 {
        for t in 0..n {
            if c[t as usize] > best_end {
                (best_end, last) = (c[t as usize], t);
            }
        }
    }
    let mut beats = Vec::new();
    let mut t = last;
    while t >= 0 {
        beats.push(t as usize);
        t = back[t as usize];
    }
    beats.reverse();
    beats
}

/// Local onset-peak picking -- NOT the DP tracker, whose tightness penalty is designed to smooth over
/// exactly the isolated one-beat deviation `refine_tempo_transition` needs to SEE. This reports the
/// loudest local onset near an expected position, whatever its neighbours' period.
pub(super) fn pick_onset_peak_near(
    onset: &[f32],
    frame_rate: f64,
    window_start: f64,
    expected: f64,
    half_width: f64,
) -> f64 {
    let n = onset.len() as i64;
    let centre = lround((expected - window_start) * frame_rate);
    let half = lround(half_width * frame_rate).max(1);
    let (lo, hi) = ((centre - half).max(0), (n - 1).min(centre + half));
    let mut best = centre.clamp(0, n - 1);
    let mut best_v = -1.0f32;
    for f in lo..=hi {
        if onset[f as usize] > best_v {
            (best_v, best) = (onset[f as usize], f);
        }
    }
    window_start + best as f64 / frame_rate
}
