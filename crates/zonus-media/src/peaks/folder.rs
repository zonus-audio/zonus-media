//! The merged min/max picture of a GROUP of clips: what a collapsed folder's lane shows.

use super::grid::{BUCKET_SAMPLES, higher, lower};
use super::{WaveGeometry, WaveformPeaks};
use crate::source::AudioSourcePtr;
use std::sync::Arc;

/// What the folder summary needs to know about one clip. The clip is the engine's; it fills this
/// in, and says how its fade curves shape a fade (`FolderPeaks::build` takes that as a function).
pub struct FolderClip<'a> {
    pub source: &'a AudioSourcePtr,
    /// Where the clip starts on the timeline, and how long it plays there (its visible length).
    pub start: i64,
    pub length: i64,
    pub source_offset: i64,
    pub fade_in: i64,
    pub fade_out: i64,
    /// The engine's fade curve ids, handed back to the fade function.
    pub fade_in_curve: i32,
    pub fade_out_curve: i32,
    pub gain: f32,
    pub stretch_ratio: f64,
    pub reversed: bool,
    pub looped: bool,
    pub muted: bool,
    pub realtime_stretched: bool,
}

impl FolderClip<'_> {
    fn end(&self) -> i64 {
        self.start + self.length
    }
}

/// The merged min/max picture of a GROUP of clips -- what a collapsed folder's lane shows.
///
/// The arrangement used to compute this from scratch on every paint: for each folder, a walk over
/// every descendant clip across every pixel column, and with nesting the same clips were walked
/// again by each folder above them. It is the same picture every time until the group's content
/// changes, so it is built once and kept.
///
/// **Timeline samples, not pixels.** A column asks for the stretch of timeline it covers, and the
/// pixel-to-time mapping -- tempo map included -- is applied at query time rather than baked in.
/// That makes scrolling and zooming free instead of a rebuild each.
///
/// **Merged from the clips' OWN peaks, not their audio.** Buckets fold into buckets on the same
/// grid, so a rebuild is thousands of operations rather than the millions of a sample scan. The
/// clip's gain and fade envelope are applied while merging, because a summary that ignored them
/// would show an amplitude nothing plays.
///
/// **Not every clip can be merged.** A bucket only maps to a fixed slice of its source if the clip's
/// timeline-to-source mapping is LINEAR; a warped or realtime-stretched clip's is not. `is_linear`
/// names the half of that test a clip can answer for itself -- warp markers live in the project, so
/// the caller adds that half -- and a group holding one is not merged at all.
#[derive(Debug, Clone, Default)]
pub struct FolderPeaks {
    signature: u64,
    first_sample: i64,
    mins: Vec<f32>,
    maxs: Vec<f32>,
}

impl FolderPeaks {
    /// The half of "can this be merged" a clip knows by itself.
    pub fn is_linear(c: &FolderClip<'_>) -> bool {
        !c.realtime_stretched
    }

    /// Everything about the group that shapes the picture, folded into one number: the clips'
    /// identity and order, where each sits, what part of its source it shows, and how it is scaled
    /// and faded. Equal signature means the built picture is still the right one.
    pub fn signature_of(clips: &[FolderClip<'_>]) -> u64 {
        let mut h: u64 = 1_469_598_103_934_665_603;
        let mut fold = |v: u64| h = (h ^ v).wrapping_mul(1_099_511_628_211);
        fold(clips.len() as u64);
        for c in clips {
            fold(Arc::as_ptr(c.source) as *const () as usize as u64);
            fold(c.start as u64);
            fold(c.length as u64);
            fold(c.source_offset as u64);
            fold(c.fade_in as u64);
            fold(c.fade_out as u64);
            fold(c.fade_in_curve as u64);
            fold(c.fade_out_curve as u64);
            fold((c.gain as f64 * 4096.0).round() as i64 as u64);
            fold((c.stretch_ratio * 4096.0).round() as i64 as u64);
            fold(if c.reversed { 3 } else { 1 });
            fold(if c.looped { 5 } else { 2 });
            fold(if c.muted { 7 } else { 4 });
        }
        h
    }

    /// Merge the clips into one picture. `peaks_for` may answer `None` for a clip, and then its
    /// buckets are read from its samples -- the fallback a waveform draw has. `fade_gain(curve, u)`
    /// is the engine's fade shape at `u` in 0..1.
    pub fn build(
        &mut self,
        clips: &[FolderClip<'_>],
        peaks_for: &dyn Fn(&FolderClip<'_>) -> Option<Arc<WaveformPeaks>>,
        fade_gain: &dyn Fn(i32, f64) -> f32,
    ) {
        let bucket = BUCKET_SAMPLES as i64;
        self.signature = Self::signature_of(clips);
        self.mins.clear();
        self.maxs.clear();
        let live = clips.iter().filter(|c| c.end() > c.start);
        let (Some(lo), Some(hi)) = (
            live.clone().map(|c| c.start).min(),
            live.map(FolderClip::end).max(),
        ) else {
            return;
        };
        self.first_sample = lo;
        // The bucket the LAST sample falls in. Counting from the end itself adds an empty bucket
        // whenever the group ends on a boundary, which widens the picture by half a bucket.
        let buckets = ((hi - 1 - lo) / bucket + 1) as usize;
        self.mins = vec![0.0; buckets];
        self.maxs = vec![0.0; buckets];

        for c in clips {
            let peaks = peaks_for(c);
            // From the SOURCE, not the clip's buffer: a clip streamed off disk has none.
            let geom = WaveGeometry::of(c.source);
            let (buf_samples, channels) = (geom.samples as i64, geom.channels);
            if channels == 0 || buf_samples == 0 {
                continue;
            }
            let first = c.source_offset.clamp(0, buf_samples);
            // A LOOPED CLIP IS LONGER THAN THE SOURCE BEHIND IT: its window is its own length and
            // the index wraps. Clamping it ended the picture after the first cycle, so a collapsed
            // folder showed one repeat of a clip that plays several.
            let loop_unit = (buf_samples - first).max(1);
            // Otherwise clamped by what the source HAS, exactly as the per-column walk clamps it:
            // the fade-out is positioned from this length, so an unclamped one would move it.
            let vis_len = if c.looped {
                c.length.max(1)
            } else {
                c.length.clamp(0, buf_samples - first)
            };
            if vis_len <= 0 {
                continue;
            }
            let b0 = (c.start - lo) / bucket;
            let b1 = (c.end() - 1 - lo) / bucket;
            let mut b = b0.max(0);
            while b <= b1 && b < buckets as i64 {
                let t0 = lo + b * bucket;
                let w0 = (t0 - c.start).max(0);
                let w1 = vis_len.min(w0 + bucket);
                b += 1;
                if w1 <= w0 {
                    continue;
                }
                // A bucket that straddles a cycle edge is cut at the edge rather than wrapped: one
                // bucket of the picture, at each repeat, drawn from slightly less audio than it covers.
                let i0 = if c.looped {
                    first + w0 % loop_unit
                } else {
                    (first + w0).clamp(0, buf_samples)
                };
                let i1 = if c.looped {
                    (first + loop_unit).min(i0 + (w1 - w0))
                } else {
                    (first + w1).clamp(i0, buf_samples)
                };
                if i1 <= i0 {
                    continue;
                }
                let (mut mn, mut mx) = (0.0f32, 0.0f32);
                for ch in 0..channels {
                    let (mut cmn, mut cmx) = (0.0f32, 0.0f32);
                    // A streamed source answers from its summary at every zoom: only the windows
                    // around the playhead are in memory to scan.
                    match (&peaks, geom.ram) {
                        (Some(p), _)
                            if geom.is_streamed() || WaveformPeaks::span_uses_buckets(i1 - i0) =>
                        {
                            (cmn, cmx) = p.query(ch, i0, i1);
                        }
                        (_, Some(ram)) => {
                            for &v in &ram[ch][i0 as usize..i1 as usize] {
                                cmn = lower(cmn, v);
                                cmx = higher(cmx, v);
                            }
                        }
                        // Streamed with no summary: nothing is added rather than the stream being
                        // read, which would cost the playhead its read-ahead.
                        _ => {}
                    }
                    mn = lower(mn, cmn);
                    mx = higher(mx, cmx);
                }
                // The fade envelope at the bucket's own position, as the per-column walk applies it.
                let mut env = 1.0f32;
                if c.fade_in > 0 && w0 < c.fade_in {
                    env *= fade_gain(c.fade_in_curve, w0 as f64 / c.fade_in as f64);
                }
                if c.fade_out > 0 && w0 > vis_len - c.fade_out {
                    env *= fade_gain(c.fade_out_curve, (vis_len - w0) as f64 / c.fade_out as f64);
                }
                let scale = env * c.gain;
                let i = (b - 1) as usize;
                self.mins[i] = lower(self.mins[i], (mn * scale).clamp(-1.0, 1.0));
                self.maxs[i] = higher(self.maxs[i], (mx * scale).clamp(-1.0, 1.0));
            }
        }
    }

    /// Merged min/max over a timeline range. A range outside the group answers silence rather
    /// than the nearest bucket.
    pub fn query(&self, s0: i64, s1: i64) -> (f32, f32) {
        let count = self.mins.len() as i64;
        if count == 0 || s1 <= s0 {
            return (0.0, 0.0);
        }
        let bucket = BUCKET_SAMPLES as i64;
        let last = self.first_sample + count * bucket;
        if s1 <= self.first_sample || s0 >= last {
            return (0.0, 0.0);
        }
        let b0 = ((s0 - self.first_sample) / bucket).clamp(0, count - 1) as usize;
        let b1 = ((s1 - 1 - self.first_sample) / bucket).clamp(0, count - 1) as usize;
        (b0..=b1).fold((0.0, 0.0), |(lo, hi), b| {
            (lower(lo, self.mins[b]), higher(hi, self.maxs[b]))
        })
    }

    pub fn is_built(&self) -> bool {
        !self.mins.is_empty()
    }

    pub fn signature(&self) -> u64 {
        self.signature
    }

    pub fn first_sample(&self) -> i64 {
        self.first_sample
    }

    pub fn buckets(&self) -> usize {
        self.mins.len()
    }
}
