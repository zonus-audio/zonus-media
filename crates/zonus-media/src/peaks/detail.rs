//! What a waveform is drawn from, and one paint's worth of raw audio read off the file.

use super::grid::{higher, lower};
use crate::source::{AudioSource, AudioSourcePtr};

/// What a waveform is drawn FROM: the source, its shape, and the samples when they are in memory.
///
/// **Taken from the source, never from the clip's own buffer.** A streamed clip has none, so it
/// hands back an empty one, and a painter that took its length and channel count from there drew
/// nothing: every streamed clip in a C++ project was blank, at every zoom.
pub struct WaveGeometry<'a> {
    pub src: Option<&'a dyn AudioSource>,
    /// `None` when the source is streamed.
    pub ram: Option<&'a [Vec<f32>]>,
    pub samples: usize,
    pub channels: usize,
}

impl<'a> WaveGeometry<'a> {
    pub fn of(src: &'a AudioSourcePtr) -> Self {
        WaveGeometry {
            src: Some(&**src),
            ram: src.ram(),
            samples: src.len(),
            channels: src.channels(),
        }
    }

    pub fn is_valid(&self) -> bool {
        self.src.is_some() && self.channels > 0 && self.samples > 0
    }

    pub fn is_streamed(&self) -> bool {
        self.src.is_some() && self.ram.is_none()
    }

    /// One sample, for audio IN MEMORY. A streamed source answers 0 here on purpose: drawing must
    /// never walk a stream sample by sample. Its `sample` answers only from the windows around the
    /// play position, so a scan would draw silence -- and every miss would send the reader thread
    /// off to fill windows for a picture instead of for the playhead.
    pub fn sample(&self, ch: usize, i: i64) -> f32 {
        let Some(ram) = self.ram else { return 0.0 };
        if i < 0 {
            return 0.0;
        }
        ram.get(ch)
            .and_then(|c| c.get(i as usize))
            .copied()
            .unwrap_or(0.0)
    }
}

/// ONE PAINT'S WORTH OF RAW AUDIO, READ OFF THE FILE.
///
/// A summary answers a column from 512-sample buckets; below about half a bucket per column that is
/// coarser than the pixels and the waveform goes to steps -- any view shorter than roughly twenty
/// seconds. A clip in RAM scans its samples there. A STREAMED one reads them with `read_offline`,
/// which reads the file, and the read gets SMALLER the further in you zoom. Both the clip waveform
/// and the folder summary use this one, so they cannot draw the same audio two ways.
#[derive(Debug, Default)]
pub struct WaveDetailRead {
    scratch: Vec<Vec<f32>>,
    first: i64,
    count: usize,
}

impl WaveDetailRead {
    /// A bound rather than a hope: at the bucket threshold the span is at most a quarter of a
    /// million frames for a wide screen, and anything wider is a zoom where the summary was never
    /// coarse in the first place.
    pub const MAX_FRAMES: usize = 1 << 21;

    /// Read `[lo, hi)` of `src`, if that is a span worth reading. Answers whether it was: a caller
    /// that gets `false` keeps whatever it drew from before.
    pub fn read(&mut self, src: &dyn AudioSource, channels: usize, lo: i64, hi: i64) -> bool {
        self.count = 0;
        if hi <= lo || (hi - lo) as usize > Self::MAX_FRAMES {
            return false;
        }
        self.first = lo;
        self.count = (hi - lo) as usize;
        self.scratch.resize_with(channels.max(1), Vec::new);
        for c in &mut self.scratch {
            c.clear();
            c.resize(self.count, 0.0);
        }
        let mut dest: Vec<&mut [f32]> = self.scratch.iter_mut().map(Vec::as_mut_slice).collect();
        src.read_offline(lo, &mut dest);
        true
    }

    pub fn reset(&mut self) {
        self.count = 0;
    }

    pub fn count(&self) -> usize {
        self.count
    }

    /// Fold min/max of `[i0, i1)` on one channel INTO `mn` and `mx` (so a folder can fold every
    /// channel of a clip into one pair), when this read covers the range. A partly covered range is
    /// refused rather than clamped: half a column's audio drawn as the whole column's is a picture
    /// that is quietly wrong.
    pub fn min_max(&self, ch: usize, i0: i64, i1: i64, mn: &mut f32, mx: &mut f32) -> bool {
        if self.count == 0
            || ch >= self.scratch.len()
            || i0 < self.first
            || i1 > self.first + self.count as i64
            || i1 <= i0
        {
            return false;
        }
        for &v in &self.scratch[ch][(i0 - self.first) as usize..(i1 - self.first) as usize] {
            *mn = lower(*mn, v);
            *mx = higher(*mx, v);
        }
        true
    }
}
