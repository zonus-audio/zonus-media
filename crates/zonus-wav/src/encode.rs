use crate::SampleFormat;

/// Appends `sample` to `out` in `format`, little-endian.
///
/// Integer formats take the nearest value and clip to their range; NaN becomes silence.
/// `Float32` keeps the bits as given.
#[inline]
pub(crate) fn encode(format: SampleFormat, sample: f32, out: &mut Vec<u8>) {
    match format {
        SampleFormat::Uint8 => out.push((quantize(sample, 8) + 128) as u8),
        SampleFormat::Int16 => out.extend_from_slice(&(quantize(sample, 16) as i16).to_le_bytes()),
        SampleFormat::Int24 => {
            let [low, mid, high, _] = quantize(sample, 24).to_le_bytes();
            out.extend_from_slice(&[low, mid, high]);
        }
        SampleFormat::Int32 => out.extend_from_slice(&quantize(sample, 32).to_le_bytes()),
        SampleFormat::Float32 => out.extend_from_slice(&sample.to_bits().to_le_bytes()),
    }
}

/// The nearest signed value of `bits` bits, halves away from zero.
#[inline]
fn quantize(sample: f32, bits: u32) -> i32 {
    let half_range = 1_i64 << (bits - 1);
    // In f64 the scaling is exact, and so is adding the half wherever it could change the result.
    let scaled = f64::from(sample) * half_range as f64;
    // Adding a half and truncating avoids `round`, which is a library call on some targets.
    // The cast saturates and turns NaN into 0, so only the narrower formats still need the clamp.
    let nearest = (scaled + 0.5_f64.copysign(scaled)) as i32;
    nearest.clamp((-half_range) as i32, (half_range - 1) as i32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use SampleFormat::*;

    fn bytes(format: SampleFormat, sample: f32) -> Vec<u8> {
        let mut out = Vec::new();
        encode(format, sample, &mut out);
        out
    }

    #[test]
    fn every_8_bit_value_survives() {
        for value in 0..=255_u8 {
            let sample = (f32::from(value) - 128.0) / 128.0;
            assert_eq!(bytes(Uint8, sample), [value]);
        }
    }

    #[test]
    fn every_16_bit_value_survives() {
        for value in i16::MIN..=i16::MAX {
            let sample = f32::from(value) / 32_768.0;
            assert_eq!(bytes(Int16, sample), value.to_le_bytes());
        }
    }

    #[test]
    fn every_24_bit_value_survives() {
        let mut out = Vec::with_capacity(3);
        for value in -8_388_608_i32..=8_388_607 {
            out.clear();
            encode(Int24, value as f32 / 8_388_608.0, &mut out);
            assert_eq!(out, value.to_le_bytes()[..3], "{value}");
        }
    }

    #[test]
    fn exactly_held_32_bit_values_survive() {
        // An f32 holds an integer exactly when its significant bits span at most 24.
        for shift in 0..8 {
            for step in (0..1_i64 << 24).step_by(997).chain([1, (1 << 24) - 1]) {
                for value in [step << shift, -(step << shift)] {
                    let value = i32::try_from(value).unwrap();
                    let sample = value as f32 / 2_147_483_648.0;
                    assert_eq!(bytes(Int32, sample), value.to_le_bytes(), "{value}");
                }
            }
        }
        assert_eq!(bytes(Int32, -1.0), i32::MIN.to_le_bytes());
    }

    #[test]
    fn takes_the_nearest_value() {
        assert_eq!(bytes(Int16, 100.25 / 32_768.0), 100_i16.to_le_bytes());
        assert_eq!(bytes(Int16, 100.75 / 32_768.0), 101_i16.to_le_bytes());
        assert_eq!(bytes(Int16, -100.25 / 32_768.0), (-100_i16).to_le_bytes());
        assert_eq!(bytes(Int16, -100.75 / 32_768.0), (-101_i16).to_le_bytes());
        assert_eq!(bytes(Uint8, 3.75 / 128.0), [132]);
        assert_eq!(bytes(Uint8, -3.75 / 128.0), [124]);
        assert_eq!(bytes(Int24, -5.75 / 8_388_608.0), [0xFA, 0xFF, 0xFF]);
        assert_eq!(bytes(Int32, 5.75 / 2_147_483_648.0), 6_i32.to_le_bytes());
        // The f32 next below one half must not be carried up to 1.
        let below_half = 0.5_f32.next_down();
        assert_eq!(bytes(Int16, below_half / 32_768.0), [0, 0]);
        assert_eq!(bytes(Int32, below_half / 2_147_483_648.0), [0; 4]);
    }

    #[test]
    fn silence_and_nan_are_zero() {
        for sample in [0.0, -0.0, f32::NAN, -f32::NAN, f32::from_bits(1)] {
            assert_eq!(bytes(Uint8, sample), [128]);
            assert_eq!(bytes(Int16, sample), [0; 2]);
            assert_eq!(bytes(Int24, sample), [0; 3]);
            assert_eq!(bytes(Int32, sample), [0; 4]);
        }
    }

    #[test]
    fn clips_to_the_ends() {
        for sample in [1.0, 1.5, f32::MAX, f32::INFINITY] {
            assert_eq!(bytes(Uint8, sample), [0xFF]);
            assert_eq!(bytes(Int16, sample), [0xFF, 0x7F]);
            assert_eq!(bytes(Int24, sample), [0xFF, 0xFF, 0x7F]);
            assert_eq!(bytes(Int32, sample), [0xFF, 0xFF, 0xFF, 0x7F]);
        }
        for sample in [-1.0, -1.5, f32::MIN, f32::NEG_INFINITY] {
            assert_eq!(bytes(Uint8, sample), [0]);
            assert_eq!(bytes(Int16, sample), [0, 0x80]);
            assert_eq!(bytes(Int24, sample), [0, 0, 0x80]);
            assert_eq!(bytes(Int32, sample), [0, 0, 0, 0x80]);
        }
        // Rounds to 32768 before the clip.
        assert_eq!(bytes(Int16, 32_767.75 / 32_768.0), [0xFF, 0x7F]);
    }

    #[test]
    fn float_keeps_its_bits() {
        for bits in [
            0x0000_0000_u32,
            0x8000_0000,
            0x0000_0001,
            0x3F80_0000,
            0x4120_0000,
            0x7F80_0000,
            0xFF80_0000,
            0x7FC1_2345,
            0xFFC0_0001,
        ] {
            assert_eq!(bytes(Float32, f32::from_bits(bits)), bits.to_le_bytes());
        }
    }

    #[test]
    fn appends_after_what_is_there() {
        let mut out = vec![7];
        encode(Int16, 0.5, &mut out);
        encode(Uint8, 0.0, &mut out);
        assert_eq!(out, [7, 0x00, 0x40, 128]);
    }
}
