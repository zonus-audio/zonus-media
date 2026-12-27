//! Audio read from a file as it plays, instead of held whole in memory.

use super::windows::{NUM_WINDOWS, Window};
use super::{AudioSource, clip_range};
use crate::resample::Converter;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use zonus_wav::{MappedWav, WavError};

/// Where "standard rates" stop. Each window is converted on its own, so its input has to start
/// where the two sample grids coincide, and the grid unit is the input rate over gcd(in, out).
/// Across every pair of 8k, 11.025k, 16k, 22.05k, 32k, 44.1k, 48k, 64k, 88.2k, 96k, 176.4k and
/// 192k the worst unit is 2560 input samples, and 44.1k against 48k needs 147. Coprime rates
/// degenerate -- 44100 against 48001 would want a full second -- so those are refused and
/// converted once at import instead, which is the honest place for a rate no device produces.
const MAX_LATTICE_IN: u64 = 4096;

/// Why a file cannot be streamed; the caller then reads it into RAM, which is always possible.
#[derive(Debug)]
pub enum StreamOpenError {
    Wav(WavError),
    /// No frames or no channels.
    Empty,
    /// The file's rate and the one asked for share no grid this can convert on (see
    /// `MAX_LATTICE_IN`).
    NoCommonGrid {
        file_rate: u32,
        target_rate: f64,
    },
}

impl From<WavError> for StreamOpenError {
    fn from(e: WavError) -> Self {
        StreamOpenError::Wav(e)
    }
}

/// Whether `file_hz` and `out_hz` share a grid this can convert on. 0 means "the file's own".
/// Also what an import asks before it keeps a file at its own rate: one a stream cannot present is
/// converted there instead.
pub(crate) fn rates_have_common_grid(file_hz: f64, out_hz: f64) -> bool {
    if out_hz <= 0.0 || (file_hz - out_hz).abs() < 1.0 {
        return true;
    }
    let (f, o) = (file_hz.round() as i64, out_hz.round() as i64);
    if f <= 0 || o <= 0 {
        return false;
    }
    let (mut a, mut b) = (f as u64, o as u64);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    f as u64 / a <= MAX_LATTICE_IN
}

/// Everything that depends on the rate presented, replaced whole when it changes.
struct Layout {
    out_rate: f64,
    resampling: bool,
    /// Presented length, in output frames.
    length: usize,
    window_len: usize,
    windows: Vec<Window>,
}

/// What filling a window needs, under the fill lock.
struct Fill {
    converter: Option<Converter>,
    frames: Vec<Vec<f32>>,
}

/// Audio streamed from a WAV file.
///
/// **The audio thread must never wait for a disk.** `sample` is called from inside the render
/// callback, where blocking is a dropout and allocating is worse, so it only ever reads from
/// windows already in memory. A background thread ([`ReadAhead`](super::ReadAhead)) fills those
/// windows; a sample that is not in one **is silence**, and that is a decision rather than an
/// accident:
///
/// - silence is bounded and identical every time, so a late read sounds the same twice and can be
///   measured; holding the last value would ring, and repeating the previous window would play the
///   wrong music quietly enough to be missed in a mix;
/// - it is also what a miss IS: the disk did not keep up, and pretending otherwise hides the one
///   thing the user needs to know before raising the buffer size.
///
/// The file is memory-mapped: filling a window is a decode from the mapping, and the offline reads
/// (export, analysis, the magnitude query) read the mapping directly, with no reader object and no
/// lock between them and the read-ahead. The audio thread never touches the mapping, because a
/// page fault is a disk read.
///
/// **A file at another rate is converted as each window is filled**, so a 44.1 kHz project
/// streams into a 48 kHz engine with no reload and no conversion pass. REAPER answers the same
/// question the same way, except it converts in the audio callback, while a window is converted on
/// the reader thread, off the deadline. Because the [`Converter`] places its output exactly, a
/// window converted on its own (from the lattice, with a margin) is the same audio as converting
/// the file whole.
pub struct StreamAudioSource {
    path: PathBuf,
    wav: MappedWav,
    channels: usize,
    file_rate: f64,
    file_len: usize,
    requested_window: usize,
    layout: RwLock<Layout>,
    fill: Mutex<Fill>,
    /// Offline reads have their own converter and lock: an offline scan must not make the reader
    /// thread wait, or the clip that is playing drops out because something else is reading the
    /// same file.
    offline: Mutex<Option<Converter>>,
    /// BLOCKING READS: a miss fills its window from the file then and there (see
    /// `set_blocking_reads`).
    blocking: AtomicBool,
    wanted: AtomicI64, // a frame the audio thread could not find; -1 = none
    ahead: AtomicI64,  // a frame asked for before it is read (`request`); -1 = none
    clock: AtomicI64,  // monotonic, for last_used
    misses: AtomicUsize,
}

impl StreamAudioSource {
    /// Opens `path` and fills the first window. `target_rate` is the rate this source PRESENTS;
    /// 0 presents the file's own.
    pub fn open(
        path: impl AsRef<Path>,
        window_frames: usize,
        target_rate: f64,
    ) -> Result<Arc<Self>, StreamOpenError> {
        let path = path.as_ref().to_path_buf();
        let wav = MappedWav::open(&path)?;
        let info = wav.info().clone();
        if info.frames == 0 || info.spec.channels == 0 {
            return Err(StreamOpenError::Empty);
        }
        let file_rate = info.spec.sample_rate as f64;
        if !rates_have_common_grid(file_rate, target_rate) {
            return Err(StreamOpenError::NoCommonGrid {
                file_rate: info.spec.sample_rate,
                target_rate,
            });
        }
        let channels = info.spec.channels as usize;
        let file_len = info.frames as usize;
        let (layout, fill) = configure(channels, file_rate, file_len, target_rate, window_frames);
        let source = Arc::new(StreamAudioSource {
            path,
            wav,
            channels,
            file_rate,
            file_len,
            requested_window: window_frames,
            layout: RwLock::new(layout),
            fill: Mutex::new(fill),
            offline: Mutex::new(None),
            blocking: AtomicBool::new(false),
            wanted: AtomicI64::new(-1),
            ahead: AtomicI64::new(-1),
            clock: AtomicI64::new(0),
            misses: AtomicUsize::new(0),
        });
        // So playback from the top is covered before the reader has run.
        source.fill_window(&source.layout.read().expect("layout"), 0);
        Ok(source)
    }

    /// Blocking reads from now on, or not: a miss in `sample` or `read` fills its window from the
    /// file then and there instead of answering silence.
    ///
    /// For a source an OFFLINE render owns (a freeze, a bounce, an export): it walks the timeline
    /// as fast as it can, so no read-ahead keeps up -- without this, a bounce of a streamed project
    /// came back at 4% of its level in C++. It is the SOURCE's, not the process's: a source the
    /// live engine plays must never block on its audio thread, whatever an offline render does
    /// meanwhile, so an offline render opens sources of its own and turns this on for them alone.
    pub fn set_blocking_reads(&self, on: bool) {
        self.blocking.store(on, Ordering::Relaxed);
    }

    pub fn blocking_reads(&self) -> bool {
        self.blocking.load(Ordering::Relaxed)
    }

    /// What this source presents (the engine's rate unless something has gone wrong).
    pub fn target_rate(&self) -> f64 {
        self.layout.read().expect("layout").out_rate
    }

    /// The file's own rate, which never changes.
    pub fn file_rate(&self) -> f64 {
        self.file_rate
    }

    /// Re-present this source at another rate, without reopening the file.
    ///
    /// The device's rate changing under an open project does not make the media wrong -- the file
    /// is what it always was -- it makes the CONVERSION wrong: a source still presenting 44 100 into
    /// a 48 kHz engine plays 8.8% fast and ends early. So the lattice is recomputed, the resident
    /// windows are dropped and the first is refilled.
    ///
    /// False when the new rate has no usable common grid, and then NOTHING has changed. Call only
    /// while the audio callback is stopped, which is where a rate change happens: until it returns,
    /// the source answers silence.
    pub fn set_target_rate(&self, rate: f64) -> bool {
        let current = self.target_rate();
        if rate <= 0.0 || (rate - current).abs() < 1.0 {
            return true;
        }
        if !rates_have_common_grid(self.file_rate, rate) {
            return false;
        }
        {
            // Layout before fill, the order every filler takes them in.
            let mut layout = self.layout.write().expect("layout");
            let mut fill = self.fill.lock().expect("fill");
            let (new_layout, new_fill) = configure(
                self.channels,
                self.file_rate,
                self.file_len,
                rate,
                self.requested_window,
            );
            *layout = new_layout;
            *fill = new_fill;
            self.wanted.store(-1, Ordering::Relaxed);
        }
        *self.offline.lock().expect("offline") = None;
        self.fill_window(&self.layout.read().expect("layout"), 0);
        true
    }

    /// Frames asked for that were not in any window. Non-zero means the buffer is too small, the
    /// disk too slow, or a locate has just happened: "it crackles" needs a number.
    pub fn miss_count(&self) -> usize {
        self.misses.load(Ordering::Relaxed)
    }

    pub fn reset_miss_count(&self) {
        self.misses.store(0, Ordering::Relaxed);
    }

    fn tick(&self) -> i64 {
        self.clock.fetch_add(1, Ordering::Relaxed) + 1
    }

    /// Fill, now, the window that holds output frame `index`: what a locate asks of every streamed
    /// source before the transport plays from there. Without it the first blocks after a jump miss
    /// -- silence while the read-ahead catches up, and, with several sources, a mix of the tracks
    /// whose windows came back and the ones still silent. The next window is the read-ahead's, as
    /// it always is (asked for past the middle of this one). Reads the file: never the audio
    /// thread. A window already held is not read again.
    pub fn prefetch(&self, index: i64) {
        let Ok(layout) = self.layout.read() else {
            return;
        };
        if index < 0 || index >= layout.length as i64 {
            return;
        }
        let len = layout.window_len as i64;
        self.fill_window(&layout, index / len * len);
    }

    /// Ask, without waiting, for the window that holds output frame `index` to be in memory soon:
    /// what a reader that knows where it is about to jump asks before the jump -- the engine,
    /// ahead of a loop's wrap back to its start, whose window a loop longer than the source's
    /// windows has long given up (the user, 2026-10-25: a short pause at each pass's head). A
    /// window already held is marked used, so the next fill does not take it. Counts no miss.
    /// **The audio thread may call it**: an atomic store, and a look at the windows when nothing
    /// holds the layout.
    pub fn request(&self, index: i64) {
        if index < 0 {
            return;
        }
        if let Ok(layout) = self.layout.try_read() {
            if index >= layout.length as i64 {
                return;
            }
            if let Some(w) = window_for(&layout, index) {
                layout.windows[w]
                    .last_used
                    .store(self.tick(), Ordering::Relaxed);
                return;
            }
        }
        self.ahead.store(index, Ordering::Relaxed);
    }

    /// Fill the windows wanted, if any are: the one a read missed or will reach next, then the one
    /// asked for ahead (`request`). What the read-ahead thread calls. Returns how many
    /// milliseconds until it is worth asking again. Never the audio thread.
    pub fn service(&self) -> u64 {
        self.serve(&self.wanted).min(self.serve(&self.ahead))
    }

    /// Fill the window `slot` names, if it names one not held.
    fn serve(&self, slot: &AtomicI64) -> u64 {
        let want = slot.load(Ordering::Relaxed);
        if want < 0 {
            return 20;
        }
        let layout = self.layout.read().expect("layout");
        if window_for(&layout, want).is_some() {
            return 20;
        }
        // Windows are aligned to their own length, so the same region is never held twice under
        // two starts, which would waste one of the four and reload what is already there.
        let aligned = want / layout.window_len as i64 * layout.window_len as i64;
        if aligned >= layout.length as i64 || window_for(&layout, aligned).is_some() {
            slot.store(-1, Ordering::Relaxed);
            return 20;
        }
        if self.fill_window(&layout, aligned).is_none() {
            return 100;
        }
        slot.store(-1, Ordering::Relaxed);
        0
    }

    /// Fill the window from `aligned` into the least recently used slot. Takes the fill lock: the
    /// reader thread, or the reading thread of a source with blocking reads.
    fn fill_window(&self, layout: &Layout, aligned: i64) -> Option<usize> {
        if aligned < 0 || aligned >= layout.length as i64 {
            return None;
        }
        // THE WHOLE THING UNDER THE LOCK, not just the read: choosing a victim and writing it are
        // one operation. Apart, two fillers pick the same window and interleave their writes.
        let mut fill = self.fill.lock().expect("fill");
        if let Some(have) = window_for(layout, aligned) {
            return Some(have); // another thread filled it while this one waited
        }
        // The least recently used window: `last_used` is bumped on every hit, so the oldest is the
        // one furthest from wherever the reading is.
        let victim = (0..NUM_WINDOWS)
            .min_by_key(|&i| layout.windows[i].last_used.load(Ordering::Relaxed))?;
        let n = layout.window_len.min(layout.length - aligned as usize);
        let Fill { converter, frames } = &mut *fill;
        for f in frames.iter_mut() {
            f.clear();
            f.resize(n, 0.0);
        }
        match converter {
            Some(conv) => self.read_converted(conv, aligned as usize, frames),
            None => {
                let mut dest: Vec<&mut [f32]> = frames.iter_mut().map(Vec::as_mut_slice).collect();
                self.wav.read_planar(aligned as u64, &mut dest);
            }
        }
        layout.windows[victim].write(aligned, frames, self.tick());
        Some(victim)
    }

    /// Fill `dest` (planar, each as long as wanted) with output frames from `out_pos`, converting
    /// from the file.
    ///
    /// DOWN TO THE LATTICE. `out_pos` may be anything (an offline read asks for arbitrary spans),
    /// and only a multiple of the output grid unit has a whole-number input position. Converting
    /// from anywhere else puts the result a fraction of a sample out -- which in C++ made an
    /// unaligned margin measure WORSE than none at all.
    fn read_converted(&self, conv: &mut Converter, out_pos: usize, dest: &mut [Vec<f32>]) {
        let out_n = dest.first().map_or(0, Vec::len);
        let (p, q) = (conv.lattice_out(), conv.lattice_in());
        let aligned_out = out_pos / p * p;
        let lead = out_pos - aligned_out;
        let in_base = aligned_out / p * q;
        let margin = conv.margin_in();
        let in_from = in_base.saturating_sub(margin);
        let in_to = (in_base + ((out_n + lead) * q).div_ceil(p) + margin).min(self.file_len);
        if in_to <= in_from {
            return;
        }
        // Exact: in_base and the margin are both whole lattice units, and so is 0.
        let skip = (in_base - in_from) / q * p + lead;
        let mut input = vec![vec![0.0f32; in_to - in_from]; self.channels];
        let mut slices: Vec<&mut [f32]> = input.iter_mut().map(Vec::as_mut_slice).collect();
        self.wav.read_planar(in_from as u64, &mut slices);
        for (d, i) in dest.iter_mut().zip(&input) {
            let out = conv.process(i, skip + out_n);
            d.copy_from_slice(&out[skip..skip + out_n]);
        }
    }

    /// The miss path of `sample` and `read`: with blocking reads fill the window now, otherwise
    /// leave the position for the reader and count the miss.
    fn miss(&self, layout: &Layout, index: i64) -> Option<usize> {
        if self.blocking_reads() {
            return self.fill_window(
                layout,
                index / layout.window_len as i64 * layout.window_len as i64,
            );
        }
        self.wanted.store(index, Ordering::Relaxed);
        self.misses.fetch_add(1, Ordering::Relaxed);
        None
    }

    /// After a hit: once the play position is past the middle of a window, ask for the next one.
    /// Waiting for the miss would guarantee a gap at every window boundary.
    fn hit(&self, layout: &Layout, w: usize, start: i64, index: i64) {
        layout.windows[w]
            .last_used
            .store(self.tick(), Ordering::Relaxed);
        if index - start > layout.window_len as i64 / 2 {
            let next = start + layout.window_len as i64;
            if next < layout.length as i64 && window_for(layout, next).is_none() {
                self.wanted.store(next, Ordering::Relaxed);
            }
        }
    }
}

/// Which window holds `index`, and its start. No locks, no allocation.
fn window_for(layout: &Layout, index: i64) -> Option<usize> {
    layout.windows.iter().position(|w| w.holds(index).is_some())
}

/// The rate-dependent state for presenting `target_rate` (0: the file's own).
fn configure(
    channels: usize,
    file_rate: f64,
    file_len: usize,
    target_rate: f64,
    window: usize,
) -> (Layout, Fill) {
    let out_rate = if target_rate > 0.0 {
        target_rate
    } else {
        file_rate
    };
    let resampling = (file_rate - out_rate).abs() >= 1.0;
    let (length, window_len, converter) = if resampling {
        let conv = Converter::new(file_rate, out_rate);
        let (p, q) = (conv.lattice_out(), conv.lattice_in());
        let length = file_len * p / q;
        // A window has to start where the grids meet, or its input position is not a whole number.
        let mult = ((window as f64 / p as f64).round() as usize).max(1);
        let window_len = (mult * p).clamp(p, p.max(length));
        (length, window_len, Some(conv))
    } else {
        (file_len, window.clamp(1024, 1024.max(file_len)), None)
    };
    let windows = (0..NUM_WINDOWS)
        .map(|_| Window::new(channels, window_len))
        .collect();
    let layout = Layout {
        out_rate,
        resampling,
        length,
        window_len,
        windows,
    };
    let fill = Fill {
        converter,
        frames: vec![Vec::with_capacity(window_len); channels],
    };
    (layout, fill)
}

impl AudioSource for StreamAudioSource {
    fn channels(&self) -> usize {
        self.channels
    }

    fn len(&self) -> usize {
        self.layout.read().map_or(0, |l| l.length)
    }

    fn sample(&self, channel: usize, index: i64) -> f32 {
        if channel >= self.channels || index < 0 {
            return 0.0;
        }
        // A re-target holds the layout; the audio is stopped then, and this answers silence.
        let Ok(layout) = self.layout.try_read() else {
            return 0.0;
        };
        if index >= layout.length as i64 {
            return 0.0;
        }
        for (w, window) in layout.windows.iter().enumerate() {
            if let Some(v) = window.read(channel, index) {
                if let Some(start) = window.holds(index) {
                    self.hit(&layout, w, start, index);
                }
                return v;
            }
        }
        match self.miss(&layout, index) {
            Some(w) => layout.windows[w].read(channel, index).unwrap_or(0.0),
            None => 0.0,
        }
    }

    fn read(&self, start: i64, dest: &mut [&mut [f32]]) {
        for out in dest.iter_mut() {
            out.fill(0.0);
        }
        let Ok(layout) = self.layout.try_read() else {
            return;
        };
        let n = dest.first().map_or(0, |d| d.len());
        let Some((first, at, count)) = clip_range(start, n, layout.length) else {
            return;
        };
        let mut pos = first as i64;
        let end = (first + count) as i64;
        while pos < end {
            let off = at + (pos - first as i64) as usize;
            let want = (end - pos) as usize;
            let mut found = layout.windows.iter().position(|w| w.holds(pos).is_some());
            if found.is_none() {
                found = self.miss(&layout, pos);
            }
            let Some(w) = found else {
                pos += 1; // silence for this frame; the reader has been told
                continue;
            };
            let mut step = 0;
            for (c, out) in dest.iter_mut().enumerate().take(self.channels) {
                step = layout.windows[w]
                    .read_run(c, pos, &mut out[off..off + want])
                    .unwrap_or(0);
                if step == 0 {
                    break;
                }
            }
            if step == 0 {
                pos += 1;
                continue;
            }
            if let Some(s) = layout.windows[w].holds(pos) {
                self.hit(&layout, w, s, pos + step as i64 - 1);
            }
            pos += step as i64;
        }
    }

    fn magnitude(&self, channel: usize, start: i64, n: usize) -> f32 {
        // Offline: read the file (converted, when this source converts) through the offline path,
        // since the windows hold only what is playing. C++ read the file's own samples here even
        // when the source presents another rate, so it measured the wrong span; this measures the
        // span asked for.
        if channel >= self.channels || n == 0 {
            return 0.0;
        }
        let len = self.len();
        if len == 0 {
            return 0.0;
        }
        let from = start.clamp(0, len as i64 - 1);
        let n = n.min(len - from as usize);
        let mut block = vec![vec![0.0f32; n]; channel + 1];
        let mut dest: Vec<&mut [f32]> = block.iter_mut().map(Vec::as_mut_slice).collect();
        self.read_offline(from, &mut dest);
        block[channel].iter().fold(0.0f32, |m, &v| m.max(v.abs()))
    }

    fn read_offline(&self, start: i64, dest: &mut [&mut [f32]]) {
        // The FILE, not the windows: a caller walking the whole source would miss on nearly every
        // read, get silence, and leave `wanted` pointing wherever it had got to.
        for out in dest.iter_mut() {
            out.fill(0.0);
        }
        let n = dest.first().map_or(0, |d| d.len());
        let layout = self.layout.read().expect("layout");
        let Some((first, at, count)) = clip_range(start, n, layout.length) else {
            return;
        };
        if layout.resampling {
            let mut conv = self.offline.lock().expect("offline");
            let conv = conv.get_or_insert_with(|| Converter::new(self.file_rate, layout.out_rate));
            let mut frames = vec![vec![0.0f32; count]; self.channels];
            self.read_converted(conv, first, &mut frames);
            for (d, f) in dest.iter_mut().zip(&frames) {
                d[at..at + count].copy_from_slice(f);
            }
        } else {
            let mut slices: Vec<&mut [f32]> =
                dest.iter_mut().map(|d| &mut d[at..at + count]).collect();
            self.wav.read_planar(first as u64, &mut slices);
        }
    }

    fn file(&self) -> Option<&Path> {
        Some(&self.path)
    }
}
