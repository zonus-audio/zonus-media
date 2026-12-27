//! FNV-1a, 64 bits.

/// FNV-1a, 64 bits: bytes folded into a number, for telling content apart where nobody is trying
/// to make two things collide -- a waveform summary (`WaveformPeaks::fingerprint`, which names the
/// spectral analysis files, so this must never change) and a media source's bytes (media identity).
/// Not a cryptographic digest: a match is still checked wherever checking is possible.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fnv1a64 {
    pub value: u64,
}

impl Default for Fnv1a64 {
    fn default() -> Self {
        Fnv1a64 {
            value: 1_469_598_103_934_665_603,
        }
    }
}

impl Fnv1a64 {
    pub fn add(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.value = (self.value ^ b as u64).wrapping_mul(1_099_511_628_211);
        }
    }
}
