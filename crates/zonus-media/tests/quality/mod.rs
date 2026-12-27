//! Measurements for the resampler quality check: test signals and how far an output is from the
//! ideal one. Everything in f64, against signals defined analytically, so a figure says how good a
//! converter is rather than how much two converters agree.
#![allow(dead_code)]

use std::f64::consts::PI;
use std::path::PathBuf;

/// The libsamplerate dumps `resampler_reference/gen.c` wrote, when `ZONUS_LIBSAMPLERATE_DUMPS`
/// names their folder.
pub fn dumps_dir() -> Option<PathBuf> {
    let dir = PathBuf::from(std::env::var_os("ZONUS_LIBSAMPLERATE_DUMPS")?);
    dir.is_dir().then_some(dir)
}

pub fn load(dir: &std::path::Path, name: &str) -> Vec<f32> {
    let bytes = std::fs::read(dir.join(format!("{name}.f32")))
        .unwrap_or_else(|e| panic!("{name}.f32: {e}"));
    bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

/// The exponential sweep of gen.c: phase 2 pi f0 T / k (e^(k t / T) - 1), amplitude 0.5.
pub struct Sweep {
    pub rate_in: f64,
    pub frames_in: usize,
    pub f0: f64,
    pub f1: f64,
}

impl Sweep {
    fn duration(&self) -> f64 {
        self.frames_in as f64 / self.rate_in
    }

    fn k(&self) -> f64 {
        (self.f1 / self.f0).ln()
    }

    pub fn value(&self, t: f64) -> f64 {
        let (tt, k) = (self.duration(), self.k());
        0.5 * (2.0 * PI * self.f0 * tt / k * ((k * t / tt).exp() - 1.0)).sin()
    }

    pub fn frequency(&self, t: f64) -> f64 {
        self.f0 * (self.k() * t / self.duration()).exp()
    }

    pub fn input(&self) -> Vec<f32> {
        (0..self.frames_in)
            .map(|i| self.value(i as f64 / self.rate_in) as f32)
            .collect()
    }
}

/// Signal-to-error ratios, in dB, of `y` (at `rate_out`) against the ideal band-limited sweep, in
/// bands of the sweep's instantaneous frequency; and, when converting down, the level of whatever
/// comes out while the sweep is above the output's Nyquist frequency, where the ideal is silence.
///
/// `delay` is the output's lag behind the ideal, in output samples: what is left after the
/// converter's own delay compensation. The figures are taken at the delay that fits best, so they
/// say how clean the conversion is; the delay itself is a separate fact.
pub struct SweepFigures {
    pub bands: Vec<(f64, f64, f64)>, // (from Hz, to Hz, SNR dB)
    pub stopband_db: Option<f64>,
    pub delay: f64,
}

pub const SWEEP_BANDS: [(f64, f64); 5] = [
    (20.0, 1_000.0),
    (1_000.0, 10_000.0),
    (10_000.0, 16_000.0),
    (16_000.0, 19_000.0),
    (19_000.0, 20_000.0),
];

pub fn sweep_figures(sweep: &Sweep, y: &[f32], rate_out: f64) -> SweepFigures {
    // Coarse then fine: the delay that minimises the error up to 16 kHz.
    let error_to_16k = |d: f64| -> f64 {
        sweep_at(sweep, y, rate_out, d).bands[..3]
            .iter()
            .map(|b| b.3)
            .sum()
    };
    let mut best = (0.0, f64::MAX);
    for k in -400..=400 {
        let d = k as f64 * 0.01;
        let e = error_to_16k(d);
        if e < best.1 {
            best = (d, e);
        }
    }
    // The error is quadratic in the delay near its minimum: refine on the parabola through three
    // points, with a shrinking spacing, so the fit does not stop at a grid step (a step of 1e-4
    // samples alone would cap the figures near 90 dB).
    let mut h = 0.01;
    for _ in 0..12 {
        let (em, e0, ep) = (error_to_16k(best.0 - h), best.1, error_to_16k(best.0 + h));
        let curvature = em - 2.0 * e0 + ep;
        if curvature > 0.0 {
            let d = best.0 + 0.5 * h * (em - ep) / curvature;
            let e = error_to_16k(d);
            if e < best.1 {
                best = (d, e);
            }
        }
        h *= 0.2;
    }
    let mut f = sweep_at(sweep, y, rate_out, best.0);
    f.figures.delay = best.0;
    f.figures
}

struct SweepSums {
    figures: SweepFigures,
    bands: Vec<(f64, f64, f64, f64)>,
}

impl std::ops::Deref for SweepSums {
    type Target = SweepFigures;
    fn deref(&self) -> &SweepFigures {
        &self.figures
    }
}

fn sweep_at(sweep: &Sweep, y: &[f32], rate_out: f64, delay: f64) -> SweepSums {
    let nyquist_out = rate_out / 2.0;
    let mut bands: Vec<(f64, f64, f64, f64)> =
        SWEEP_BANDS.iter().map(|&(a, b)| (a, b, 0.0, 0.0)).collect();
    let (mut stop_energy, mut stop_n) = (0.0f64, 0usize);
    let edge = 256; // the very ends hold the filters' start and stop, not the signal
    let frames_out = (sweep.frames_in as f64 * rate_out / sweep.rate_in) as usize;
    for (m, &v) in y
        .iter()
        .enumerate()
        .take(frames_out.saturating_sub(edge))
        .skip(edge)
    {
        let t = (m as f64 - delay) / rate_out;
        let f = sweep.frequency(t);
        if f > nyquist_out * 1.02 {
            stop_energy += (v as f64).powi(2);
            stop_n += 1;
            continue;
        }
        let ideal = sweep.value(t);
        for b in bands.iter_mut() {
            if f >= b.0 && f < b.1 {
                b.2 += ideal * ideal;
                b.3 += (v as f64 - ideal).powi(2);
            }
        }
    }
    SweepSums {
        figures: SweepFigures {
            bands: bands
                .iter()
                .map(|b| (b.0, b.1, db(b.2 / b.3.max(1e-300))))
                .collect(),
            stopband_db: (stop_n > 0).then(|| db(stop_energy / stop_n as f64 / 0.125)),
            delay,
        },
        bands,
    }
}

pub fn db(power_ratio: f64) -> f64 {
    10.0 * power_ratio.log10()
}

/// The magnitude response of an impulse's conversion, from its spectrum: the largest deviation
/// from flat up to `flat_to` Hz, the gain at 20 kHz, and the largest level from `stop_from` Hz up
/// to the output's Nyquist frequency (images, when converting up). All relative to 1 kHz.
pub struct ImpulseFigures {
    pub ripple_db: f64,
    pub at_20k_db: f64,
    pub stop_db: Option<f64>,
}

pub fn impulse_figures(
    y: &[f32],
    rate_out: f64,
    flat_to: f64,
    stop_from: Option<f64>,
) -> ImpulseFigures {
    let n = 1 << 16;
    let mut buf = vec![0.0f64; n];
    for (b, &v) in buf.iter_mut().zip(y) {
        *b = v as f64;
    }
    let mut planner = realfft::RealFftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(n);
    let mut spectrum = fft.make_output_vec();
    fft.process(&mut buf, &mut spectrum).unwrap();
    let mag = |hz: f64| spectrum[(hz / rate_out * n as f64).round() as usize].norm();
    let reference = mag(1_000.0);
    let level = |i: usize| 20.0 * (spectrum[i].norm() / reference).log10();
    let bin = |hz: f64| (hz / rate_out * n as f64) as usize;
    let ripple_db = (bin(20.0)..bin(flat_to))
        .map(|i| level(i).abs())
        .fold(0.0, f64::max);
    let stop_db = stop_from.map(|s| (bin(s)..n / 2).map(level).fold(f64::MIN, f64::max));
    ImpulseFigures {
        ripple_db,
        at_20k_db: level(bin(20_000.0)),
        stop_db,
    }
}

/// SINAD of a tone whose frequency drifts slowly, window by window: each window is fitted with a
/// tone whose phase is a cubic in time (a cos(phase) + b sin(phase)), and what the fit leaves is
/// noise and distortion. Short windows and the cubic keep the model's own error far below what is
/// measured. Returns (worst, median) in dB.
pub fn drift_sinad(y: &[f32], rate: f64, tone: f64) -> (f64, f64) {
    let window = 1024;
    let skip = (0.25 * rate) as usize;
    let mut figures = Vec::new();
    let mut at = skip;
    while at + window + skip <= y.len() {
        let seg: Vec<f64> = y[at..at + window].iter().map(|&v| v as f64).collect();
        figures.push(chirp_sinad(&seg, 2.0 * PI * tone / rate));
        at += window;
    }
    figures.sort_by(f64::total_cmp);
    (figures[0], figures[figures.len() / 2])
}

/// Gauss-Newton on (a, b, w, c, d) for phase w t + c t^2 + d t^3, started from the nominal
/// frequency refined on a grid.
fn chirp_sinad(seg: &[f64], w_nominal: f64) -> f64 {
    let n = seg.len();
    let half = n as f64 / 2.0;
    let t: Vec<f64> = (0..n).map(|i| (i as f64 - half) / half).collect(); // -1..1, for conditioning
    let w_nominal = w_nominal * half;
    let phase = |p: &[f64; 5], t: f64| p[2] * t + p[3] * t * t + p[4] * t * t * t;
    let residual = |p: &[f64; 5]| -> f64 {
        seg.iter()
            .zip(&t)
            .map(|(&y, &t)| {
                let (s, c) = phase(p, t).sin_cos();
                (y - p[0] * c - p[1] * s).powi(2)
            })
            .sum()
    };
    let fit_ab = |p: &mut [f64; 5]| {
        let (mut cc, mut ss, mut cs, mut yc, mut ys) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for (&y, &t) in seg.iter().zip(&t) {
            let (s, c) = phase(p, t).sin_cos();
            cc += c * c;
            ss += s * s;
            cs += c * s;
            yc += y * c;
            ys += y * s;
        }
        let det = cc * ss - cs * cs;
        p[0] = (yc * ss - ys * cs) / det;
        p[1] = (ys * cc - yc * cs) / det;
    };
    let mut p = [0.0, 0.0, w_nominal, 0.0, 0.0];
    let mut best = f64::MAX;
    for k in -40..=40 {
        let mut q = [0.0, 0.0, w_nominal * (1.0 + k as f64 * 5e-6), 0.0, 0.0];
        fit_ab(&mut q);
        let r = residual(&q);
        if r < best {
            best = r;
            p = q;
        }
    }
    for _ in 0..16 {
        let mut jtj = [[0.0f64; 5]; 5];
        let mut jtr = [0.0f64; 5];
        for (&y, &t) in seg.iter().zip(&t) {
            let (s, c) = phase(&p, t).sin_cos();
            let d = -p[0] * s + p[1] * c;
            let j = [c, s, t * d, t * t * d, t * t * t * d];
            let r = y - p[0] * c - p[1] * s;
            for i in 0..5 {
                jtr[i] += j[i] * r;
                for k in 0..5 {
                    jtj[i][k] += j[i] * j[k];
                }
            }
        }
        let Some(step) = solve(jtj, jtr) else { break };
        for i in 0..5 {
            p[i] += step[i];
        }
    }
    fit_ab(&mut p);
    let signal = (p[0] * p[0] + p[1] * p[1]) / 2.0 * n as f64;
    db(signal / residual(&p).max(1e-300))
}

fn solve<const N: usize>(mut m: [[f64; N]; N], mut v: [f64; N]) -> Option<[f64; N]> {
    for col in 0..N {
        let pivot = (col..N).max_by(|&i, &j| m[i][col].abs().total_cmp(&m[j][col].abs()))?;
        if m[pivot][col].abs() < 1e-300 {
            return None;
        }
        m.swap(col, pivot);
        v.swap(col, pivot);
        for row in col + 1..N {
            let f = m[row][col] / m[col][col];
            let pivot_row = m[col];
            for (x, p) in m[row][col..].iter_mut().zip(&pivot_row[col..]) {
                *x -= f * p;
            }
            v[row] -= f * v[col];
        }
    }
    let mut x = [0.0; N];
    for row in (0..N).rev() {
        let s: f64 = (row + 1..N).map(|k| m[row][k] * x[k]).sum();
        x[row] = (v[row] - s) / m[row][row];
    }
    Some(x)
}

/// The ratio of gen.c's drift case for 512-frame block `block`: 1 + 1e-4 sin(2 pi t / 2 s).
pub fn drift_ratio(block: usize) -> f64 {
    let t = block as f64 * 512.0 / 48_000.0;
    1.0 + 1e-4 * (2.0 * PI * t / 2.0).sin()
}

/// Peak and RMS of `a - b` over their common length, in dBFS.
pub fn difference_db(a: &[f32], b: &[f32]) -> (f64, f64) {
    let n = a.len().min(b.len());
    let (mut peak, mut sum) = (0.0f64, 0.0f64);
    for (x, y) in a[..n].iter().zip(&b[..n]) {
        let d = (*x as f64 - *y as f64).abs();
        peak = peak.max(d);
        sum += d * d;
    }
    (
        20.0 * peak.max(1e-300).log10(),
        10.0 * (sum / n as f64).max(1e-300).log10(),
    )
}
