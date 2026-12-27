const FRONT_LEFT: u32 = 0x1;
const FRONT_RIGHT: u32 = 0x2;
const FRONT_CENTER: u32 = 0x4;
const LOW_FREQUENCY: u32 = 0x8;
const BACK_LEFT: u32 = 0x10;
const BACK_RIGHT: u32 = 0x20;
const SIDE_LEFT: u32 = 0x200;
const SIDE_RIGHT: u32 = 0x400;

/// The `dwChannelMask` of `WAVEFORMATEXTENSIBLE` for a file of `channels` channels in the
/// program's own order; 0 assigns no speakers.
pub(crate) fn channel_mask(channels: u16) -> u32 {
    let front = FRONT_LEFT | FRONT_RIGHT;
    match channels {
        3 => front | FRONT_CENTER,
        // Microsoft's quad layout has its second pair at the back, its 5.1 surround layout at
        // the sides. Five channels are the 5.1 surround layout without its LFE.
        4 => front | BACK_LEFT | BACK_RIGHT,
        5 => front | FRONT_CENTER | SIDE_LEFT | SIDE_RIGHT,
        6 => front | FRONT_CENTER | LOW_FREQUENCY | SIDE_LEFT | SIDE_RIGHT,
        // Channels must be stored in the order of the mask bits, lowest first. The back bits are
        // below the side bits, but these files have the sides first, so a mask with both pairs
        // would swap them.
        7 | 8 => 0,
        // One and two channels are written in the plain format; other counts have no known layout.
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Speaker names in the order of Microsoft's table, from bit 0 up.
    const TABLE: [&str; 11] = [
        "FL", "FR", "FC", "LFE", "BL", "BR", "FLC", "FRC", "BC", "SL", "SR",
    ];

    /// The speakers a reader gives to the channels of a file with this mask.
    fn speakers(mask: u32) -> Vec<&'static str> {
        assert_eq!(mask >> TABLE.len(), 0);
        (0..TABLE.len())
            .filter(|bit| mask >> bit & 1 == 1)
            .map(|bit| TABLE[bit])
            .collect()
    }

    #[test]
    fn masks_have_the_documented_values() {
        assert_eq!(channel_mask(3), 0x7);
        assert_eq!(channel_mask(4), 0x33);
        assert_eq!(channel_mask(5), 0x607);
        assert_eq!(channel_mask(6), 0x60F);
    }

    #[test]
    fn masks_name_the_channels_in_file_order() {
        assert_eq!(speakers(channel_mask(3)), ["FL", "FR", "FC"]);
        assert_eq!(speakers(channel_mask(4)), ["FL", "FR", "BL", "BR"]);
        assert_eq!(speakers(channel_mask(5)), ["FL", "FR", "FC", "SL", "SR"]);
        assert_eq!(
            speakers(channel_mask(6)),
            ["FL", "FR", "FC", "LFE", "SL", "SR"]
        );
    }

    #[test]
    fn sides_before_rears_cannot_be_named() {
        // The masks with the right speakers describe another order than the file has.
        let seven = ["FL", "FR", "FC", "SL", "SR", "BL", "BR"];
        let eight = ["FL", "FR", "FC", "LFE", "SL", "SR", "BL", "BR"];
        assert_ne!(speakers(0x637), seven);
        assert_ne!(speakers(0x63F), eight);
        assert_eq!(channel_mask(7), 0);
        assert_eq!(channel_mask(8), 0);
    }

    #[test]
    fn other_counts_have_no_mask() {
        for channels in (0..=2).chain(9..=u16::MAX) {
            assert_eq!(channel_mask(channels), 0, "{channels}");
        }
    }
}
