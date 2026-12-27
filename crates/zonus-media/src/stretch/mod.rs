//! Time-stretch and pitch-shift, wrapping Rubber Band.
//!
//! **Nothing else in Zonus touches Rubber Band.** That is the point of this module: Rubber Band is
//! GPL and keeps the app tied to the GPL for as long as it links it, and the two escape hatches (a
//! commercial licence, or the MIT `signalsmith-stretch`) are only cheap while exactly one module
//! knows the API. The devices never link this crate.

#[allow(unsafe_op_in_unsafe_fn, clippy::all)]
mod ffi;

use crate::source::AudioSource;
use std::collections::BTreeMap;
use std::ptr::NonNull;

/// Rubber Band is fed in chunks rather than in one call so that `retrieve` can keep up: output
/// becomes available while input is still going in, and a single huge process() would make the
/// library hold the whole stretched result in its own buffers instead.
const CHUNK: usize = 1024;

/// The two modes are not interchangeable, and fixed at `prepare` because Rubber Band's is: an
/// option flag on the stretcher, not a setting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Studies the whole input before producing anything, so it can plan where the transients are.
    /// Highest quality, and the only honest choice for committing a stretch to a clip. Needs all
    /// the audio up front, so never on the audio thread.
    Offline,
    /// Block by block with no lookahead and a fixed reported latency; the ratio may change per
    /// block. What a clip following a tempo map needs.
    RealTime,
}

/// Which of Rubber Band's two engines does the work. Its own documentation: R3 "uses much more CPU
/// power than the R2 engine", and R2 "uses substantially less CPU ... there are still many
/// situations in which it is likely to be the more appropriate choice". Formant preservation works
/// in both; only the formant scale, which this does not use, is R3-only.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Engine {
    /// R2: substantially less CPU.
    Faster,
    /// R3: higher quality, much more CPU.
    Finer,
}

impl Engine {
    /// The engine a mode gets when nobody says otherwise, and that is the point: an **offline**
    /// render is paid for once, so it takes the expensive engine; a **real-time** stretch is paid
    /// for every block on the audio thread, so it takes the cheap one.
    pub fn default_for(mode: Mode) -> Engine {
        match mode {
            Mode::RealTime => Engine::Faster,
            Mode::Offline => Engine::Finer,
        }
    }
}

/// A Rubber Band stretcher. **Time and pitch are independent**: `time_ratio` is output length over
/// input length (2.0 makes it twice as long) and `pitch_scale` multiplies frequency (2.0 is an
/// octave up). Setting one does not disturb the other, which is the reason for a phase vocoder
/// rather than resampling: resampling can only move both together.
pub struct TimeStretch {
    state: Option<NonNull<ffi::RubberBandState_>>,
    rate: f64,
    channels: usize,
    mode: Mode,
    engine: Engine,
    time_ratio: f64,
    pitch_scale: f64,
    formants: bool,
    key_frames: BTreeMap<u32, u32>, // warp markers, re-applied per render (reset clears them)
    // Scratch pointer arrays, so neither the offline pass nor a real-time block allocates one.
    in_ptrs: Vec<*const f32>,
    out_ptrs: Vec<*mut f32>,
}

// SAFETY: the stretcher is owned and touched only through `&mut self` (or `&self` for reads Rubber
// Band does not mutate), so moving it to another thread is sound; it is not `Sync`.
unsafe impl Send for TimeStretch {}

impl Default for TimeStretch {
    fn default() -> Self {
        TimeStretch {
            state: None,
            rate: 0.0,
            channels: 0,
            mode: Mode::Offline,
            engine: Engine::Finer,
            time_ratio: 1.0,
            pitch_scale: 1.0,
            formants: false,
            key_frames: BTreeMap::new(),
            in_ptrs: Vec::new(),
            out_ptrs: Vec::new(),
        }
    }
}

impl Drop for TimeStretch {
    fn drop(&mut self) {
        self.release();
    }
}

impl TimeStretch {
    fn options(&self) -> ffi::RubberBandOptions {
        // Which engine is the caller's decision, because the right answer depends on who pays.
        let mut o = match self.engine {
            Engine::Faster => ffi::RubberBandOption_RubberBandOptionEngineFaster,
            Engine::Finer => ffi::RubberBandOption_RubberBandOptionEngineFiner,
        } | match self.mode {
            Mode::RealTime => ffi::RubberBandOption_RubberBandOptionProcessRealTime,
            Mode::Offline => ffi::RubberBandOption_RubberBandOptionProcessOffline,
        };
        if self.formants {
            o |= ffi::RubberBandOption_RubberBandOptionFormantPreserved;
        }
        o as ffi::RubberBandOptions
    }

    fn release(&mut self) {
        if let Some(s) = self.state.take() {
            // SAFETY: a stretcher this object created and has not deleted.
            unsafe { ffi::rubberband_delete(s.as_ptr()) };
        }
    }

    fn raw(&self) -> Option<ffi::RubberBandState> {
        self.state.map(NonNull::as_ptr)
    }

    /// Build the stretcher. Safe to call again to change rate, channels or mode -- it replaces the
    /// engine, so anything part-processed is discarded. Not real-time safe.
    pub fn prepare(&mut self, sample_rate: f64, channels: usize, mode: Mode, engine: Engine) {
        self.release();
        if sample_rate <= 0.0 || channels == 0 {
            return;
        }
        (self.rate, self.channels, self.mode, self.engine) = (sample_rate, channels, mode, engine);
        // SAFETY: plain values in; the result is checked for null.
        let state = unsafe {
            ffi::rubberband_new(
                sample_rate as u32,
                channels as u32,
                self.options(),
                self.time_ratio,
                self.pitch_scale,
            )
        };
        self.state = NonNull::new(state);
        if let Some(s) = self.raw() {
            // SAFETY: a live stretcher.
            unsafe { ffi::rubberband_set_max_process_size(s, CHUNK as u32) };
        }
        self.in_ptrs = vec![std::ptr::null(); channels];
        self.out_ptrs = vec![std::ptr::null_mut(); channels];
    }

    /// Throw away everything mid-flight but keep the configuration -- what a locate needs, so the
    /// samples from before the jump cannot leak out after it.
    pub fn reset(&mut self) {
        if let Some(s) = self.raw() {
            // SAFETY: a live stretcher.
            unsafe { ffi::rubberband_reset(s) };
        }
    }

    pub fn is_prepared(&self) -> bool {
        self.state.is_some()
    }

    pub fn mode(&self) -> Mode {
        self.mode
    }

    pub fn engine(&self) -> Engine {
        self.engine
    }

    pub fn channels(&self) -> usize {
        self.channels
    }

    pub fn time_ratio(&self) -> f64 {
        self.time_ratio
    }

    pub fn pitch_scale(&self) -> f64 {
        self.pitch_scale
    }

    /// Output length over input length: 2.0 plays it twice as slowly. Clamped to 0.02..50.
    pub fn set_time_ratio(&mut self, ratio: f64) {
        self.time_ratio = ratio.clamp(0.02, 50.0);
        if let Some(s) = self.raw() {
            // SAFETY: a live stretcher.
            unsafe { ffi::rubberband_set_time_ratio(s, self.time_ratio) };
        }
    }

    /// Frequency multiplier: 2.0 is an octave up, 0.5 an octave down. Clamped to 0.02..50.
    pub fn set_pitch_scale(&mut self, scale: f64) {
        self.pitch_scale = scale.clamp(0.02, 50.0);
        if let Some(s) = self.raw() {
            // SAFETY: a live stretcher.
            unsafe { ffi::rubberband_set_pitch_scale(s, self.pitch_scale) };
        }
    }

    /// Keep the formants where they are while the pitch moves -- what stops a transposed voice
    /// sounding like a chipmunk. Off by default: on a non-vocal source it is not obviously better.
    pub fn set_formant_preserved(&mut self, preserve: bool) {
        if self.formants == preserve {
            return;
        }
        self.formants = preserve;
        // A live option change, not a rebuild: it exists so a stretcher mid-stream is not thrown away.
        if let Some(s) = self.raw() {
            let o = if preserve {
                ffi::RubberBandOption_RubberBandOptionFormantPreserved
            } else {
                ffi::RubberBandOption_RubberBandOptionFormantShifted
            };
            // SAFETY: a live stretcher.
            unsafe { ffi::rubberband_set_formant_option(s, o as ffi::RubberBandOptions) };
        }
    }

    /// Samples of delay this stretcher adds at the current settings. Zero offline (one pass);
    /// non-zero in real time, and the transport has to compensate or a stretched clip drifts
    /// against an unstretched one.
    pub fn latency_samples(&self) -> usize {
        // SAFETY: a live stretcher.
        self.raw()
            .map_or(0, |s| unsafe { ffi::rubberband_get_start_delay(s) }
                as usize)
    }

    /// Samples of input the stretcher wants **before** the first sample you care about, so that
    /// discarding `latency_samples` of output lands on it. The two are a pair and neither works
    /// alone; leaving this one out still produces plausible audio -- just consistently early.
    pub fn start_pad_samples(&self) -> usize {
        // SAFETY: a live stretcher.
        self.raw()
            .map_or(0, |s| unsafe { ffi::rubberband_get_preferred_start_pad(s) }
                as usize)
    }

    /// Where `process_offline` puts an input sample: `round(input * time_ratio)`, asked rather than
    /// recomputed, so a caller mapping a marker or a fade cannot disagree with the renderer.
    pub fn map_sample(&self, input: i64) -> i64 {
        (input as f64 * self.time_ratio).round() as i64
    }

    /// Pin points in the source to points in the output, so the stretch **varies across the
    /// material** instead of being one ratio -- warp markers. Source sample -> output sample, from
    /// the start of the material, increasing in both. Rubber Band plans the whole varying profile
    /// in its one pass, which is why this beats rendering segment by segment and splicing.
    ///
    /// **Offline only** -- the library cannot do this in real time, and saying so quietly beats
    /// pretending it worked. It does NOT set the overall length: `set_time_ratio` still does.
    pub fn set_key_frame_map(&mut self, map: &BTreeMap<i64, i64>) {
        if !self.is_prepared() || self.mode != Mode::Offline {
            return;
        }
        self.key_frames = map
            .iter()
            .filter(|&(&s, &d)| {
                (0..=u32::MAX as i64).contains(&s) && (0..=u32::MAX as i64).contains(&d)
            })
            .map(|(&s, &d)| (s as u32, d as u32))
            .collect();
    }

    /// Render the whole source in one offline pass, at the current ratio and pitch: planar, empty
    /// when unprepared, when the input is empty, or when its channel count is not what `prepare`
    /// was told.
    ///
    /// `should_abort` is asked once per chunk and stops the render the moment it answers true -- an
    /// EMPTY result comes back, meaning "no answer", not "silence": closing a project should not sit
    /// through five minutes of vocoder for audio nobody will now hear.
    ///
    /// Reads an `AudioSource`, not a buffer, so a clip whose media is streamed renders without first
    /// pulling the file into memory; a source in RAM feeds Rubber Band its own memory with no copy.
    /// Deliberately not incremental: a render that can be half done is a cache that can be half
    /// valid.
    pub fn process_offline(
        &mut self,
        input: &dyn AudioSource,
        should_abort: Option<&dyn Fn() -> bool>,
    ) -> Vec<Vec<f32>> {
        let n = input.len();
        let Some(s) = self.raw() else {
            return Vec::new();
        };
        if n == 0 || input.channels() != self.channels {
            return Vec::new();
        }
        let ram = input.ram();
        let mut scratch = if ram.is_none() {
            vec![vec![0.0f32; CHUNK]; self.channels]
        } else {
            Vec::new()
        };
        let aborted = || should_abort.is_some_and(|f| f());

        // SAFETY (every call below): a live stretcher, pointer arrays of `channels` entries, each to
        // at least the frame count passed.
        unsafe {
            ffi::rubberband_reset(s);
            ffi::rubberband_set_expected_input_duration(s, n as u32);
            // reset() clears the key frame map, and this resets on entry so a second render cannot
            // inherit the first one's state -- so the map is applied here, after the ratios and
            // before the first process(), where Rubber Band requires it.
            if !self.key_frames.is_empty() {
                let (mut from, mut to): (Vec<u32>, Vec<u32>) =
                    self.key_frames.iter().map(|(a, b)| (*a, *b)).unzip();
                ffi::rubberband_set_key_frame_map(
                    s,
                    from.len() as u32,
                    from.as_mut_ptr(),
                    to.as_mut_ptr(),
                );
            }
        }

        // Room for what the ratio implies plus slack: the stretcher is entitled to a few samples
        // either side of the arithmetic, and the result is trimmed to what was written.
        let expected = (n as f64 * self.time_ratio).round() as usize;
        let mut out = vec![vec![0.0f32; expected + CHUNK * 4]; self.channels];
        let mut written = 0usize;

        // Pass one studies the lot, so the stretcher knows where the transients are before it has
        // to decide what to do with them: the entire reason offline sounds better. Pass two feeds
        // the same audio again, producing output.
        for study in [true, false] {
            let mut pos = 0;
            while pos < n {
                if aborted() {
                    return Vec::new();
                }
                let len = CHUNK.min(n - pos);
                match ram {
                    Some(r) => {
                        for (p, c) in self.in_ptrs.iter_mut().zip(r) {
                            *p = c[pos..].as_ptr();
                        }
                    }
                    None => {
                        // OFFLINE read, not `sample`: this walks the whole source, and `sample`
                        // answers only from what is resident.
                        let mut dest: Vec<&mut [f32]> =
                            scratch.iter_mut().map(|c| &mut c[..len]).collect();
                        input.read_offline(pos as i64, &mut dest);
                        for (p, c) in self.in_ptrs.iter_mut().zip(&scratch) {
                            *p = c.as_ptr();
                        }
                    }
                }
                let last = (pos + len >= n) as i32;
                // SAFETY: as above; for a RAM source each channel holds at least pos + len frames.
                unsafe {
                    if study {
                        ffi::rubberband_study(s, self.in_ptrs.as_ptr(), len as u32, last);
                    } else {
                        ffi::rubberband_process(s, self.in_ptrs.as_ptr(), len as u32, last);
                    }
                }
                if !study {
                    self.drain(&mut out, &mut written);
                }
                pos += len;
            }
        }
        self.drain(&mut out, &mut written); // whatever the last process() left behind
        for c in &mut out {
            c.truncate(written);
        }
        out
    }

    fn drain(&mut self, out: &mut [Vec<f32>], written: &mut usize) {
        let Some(s) = self.raw() else { return };
        loop {
            // SAFETY: a live stretcher.
            let got = unsafe { ffi::rubberband_available(s) };
            if got <= 0 {
                break;
            }
            if out[0].len() - *written == 0 {
                // Only if the stretcher overruns the slack: growing beats truncating, since a
                // silently short render is a bug that sounds like a taste decision.
                for c in out.iter_mut() {
                    c.resize(c.len() + CHUNK * 4, 0.0);
                }
                continue;
            }
            let room = out[0].len() - *written;
            for (p, c) in self.out_ptrs.iter_mut().zip(out.iter_mut()) {
                *p = c[*written..].as_mut_ptr();
            }
            // SAFETY: `channels` output pointers, each with at least `room` frames.
            let took = unsafe {
                ffi::rubberband_retrieve(s, self.out_ptrs.as_ptr(), (got as usize).min(room) as u32)
            };
            if took == 0 {
                break;
            }
            *written += took as usize;
        }
    }

    // --- real time ---------------------------------------------------------------------------------

    /// Feed frames (one slice per channel, all the same length). `last` marks the end of the
    /// stream so the tail is flushed. Real-time mode.
    pub fn push(&mut self, input: &[&[f32]], last: bool) {
        let Some(s) = self.raw() else { return };
        if input.len() < self.channels {
            return;
        }
        let n = input.iter().map(|c| c.len()).min().unwrap_or(0);
        let mut pos = 0;
        loop {
            let len = CHUNK.min(n - pos);
            for (p, c) in self.in_ptrs.iter_mut().zip(input) {
                *p = c[pos..].as_ptr();
            }
            // SAFETY: a live stretcher, `channels` pointers each to at least `len` frames.
            unsafe {
                ffi::rubberband_process(
                    s,
                    self.in_ptrs.as_ptr(),
                    len as u32,
                    (last && pos + CHUNK >= n) as i32,
                )
            };
            pos += len;
            if pos >= n {
                break;
            }
        }
    }

    /// Frames ready to pull right now.
    pub fn available(&self) -> usize {
        // Rubber Band answers -1 for "finished, nothing more coming"; the caller wants a count.
        // SAFETY: a live stretcher.
        self.raw().map_or(0, |s| {
            unsafe { ffi::rubberband_available(s) }.max(0) as usize
        })
    }

    /// Pull up to the slices' length into `out`; returns how many were written. Fewer than asked
    /// for is normal and means the stretcher is still filling -- the caller pads with silence
    /// rather than stalling the audio thread.
    pub fn pull(&mut self, out: &mut [&mut [f32]]) -> usize {
        let Some(s) = self.raw() else { return 0 };
        if out.len() < self.channels {
            return 0;
        }
        let room = out.iter().map(|c| c.len()).min().unwrap_or(0);
        let got = self.available().min(room);
        if got == 0 {
            return 0;
        }
        for (p, c) in self.out_ptrs.iter_mut().zip(out.iter_mut()) {
            *p = c.as_mut_ptr();
        }
        // SAFETY: `channels` output pointers, each with at least `got` frames.
        unsafe { ffi::rubberband_retrieve(s, self.out_ptrs.as_ptr(), got as u32) as usize }
    }

    /// How many input frames it wants next. A hint: pushing more or fewer is allowed.
    pub fn samples_required(&self) -> usize {
        // SAFETY: a live stretcher.
        self.raw()
            .map_or(0, |s| unsafe { ffi::rubberband_get_samples_required(s) }
                as usize)
    }

    /// The library and version linked, for the About box and for a bug report that has to name
    /// what produced a file.
    pub fn engine_description() -> String {
        let v = std::str::from_utf8(&ffi::RUBBERBAND_VERSION[..ffi::RUBBERBAND_VERSION.len() - 1])
            .unwrap_or("?");
        format!("Rubber Band {v}")
    }
}
