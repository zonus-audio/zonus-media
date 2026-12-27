//! Samples read as floats: an integer's value over 2^(bits-1).

use crate::SampleFormat;

/// Decode `frames` interleaved frames of `channels` channels from `src` into the planar `dest`,
/// starting at `dest[c][at]`. Destination channels beyond the file's are left alone; the caller
/// clears them.
pub(crate) fn decode(
    format: SampleFormat,
    channels: usize,
    src: &[u8],
    frames: usize,
    dest: &mut [&mut [f32]],
    at: usize,
) {
    let size = format.bytes();
    let stride = channels * size;
    debug_assert!(src.len() >= frames * stride);
    for (c, out) in dest.iter_mut().take(channels).enumerate() {
        let out = &mut out[at..at + frames];
        let frames = src[c * size..].chunks(stride);
        match format {
            SampleFormat::Uint8 => {
                for (o, b) in out.iter_mut().zip(frames) {
                    *o = (b[0] as i32 - 128) as f32 * (1.0 / 128.0);
                }
            }
            SampleFormat::Int16 => {
                for (o, b) in out.iter_mut().zip(frames) {
                    *o = i16::from_le_bytes([b[0], b[1]]) as f32 * (1.0 / 32_768.0);
                }
            }
            SampleFormat::Int24 => {
                for (o, b) in out.iter_mut().zip(frames) {
                    *o = (i32::from_le_bytes([0, b[0], b[1], b[2]]) >> 8) as f32
                        * (1.0 / 8_388_608.0);
                }
            }
            // The only one an `f32` cannot always hold: the conversion rounds, the scale is exact.
            SampleFormat::Int32 => {
                for (o, b) in out.iter_mut().zip(frames) {
                    *o = i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32
                        * (1.0 / 2_147_483_648.0);
                }
            }
            SampleFormat::Float32 => {
                for (o, b) in out.iter_mut().zip(frames) {
                    *o = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                }
            }
        }
    }
}
