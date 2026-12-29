//! Build 1.0.2.1 firearm hashes (docs/BGS-PHASE1-RE-SPEC.md, section 4).

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum WeaponClass {
    Pistol,
    Smg,
    Rifle,
    Shotgun,
    Sniper,
    Lmg,
    Revolver,
}

use WeaponClass::{Lmg, Pistol, Revolver, Rifle, Shotgun, Smg, Sniper};

pub const TABLE: &[(WeaponClass, &[u32])] = &[
    (Pistol, &[
        0x6370_1876, 0x362C_337E, 0xB46F_4EFE, 0x5875_B5DC, 0x58A6_DAA2, 0x9FCA_D864, 0xA0F6_D6A7,
        0x5694_B416, 0x7F02_43FE,
    ]),
    (Revolver, &[0x29EB_8AE0, 0x6390_0E61, 0xB094_2FB7, 0x796A_1F2A, 0xA96D_4140, 0x40C2_BFB8]),
    (Smg, &[
        0x78F7_8BAD, 0x5EA6_E528, 0x3B20_9582, 0x42A2_194A, 0x9B87_7501, 0xEDDA_1BF8, 0x241C_85A2,
        0x817F_229B,
    ]),
    (Rifle, &[
        0xD20C_3144, 0x298D_4E30, 0x1CDD_313E, 0x01B4_2DD9, 0x5DD5_E66D, 0xB371_B958, 0xE685_E32F,
        0xACBF_3E81, 0xCF33_9C0D, 0x7708_0F3E, 0xA13B_CF8E,
    ]),
    (Shotgun, &[
        0x73C0_E6BD, 0xF238_661C, 0x2E40_179C, 0xA4C5_1AAE, 0x218C_BD7D, 0x8A47_693C, 0x6231_5124,
        0x6EE1_85AC, 0xDD26_FA33, 0x3A7F_4DE1, 0xF6A4_9C8C, 0xE33B_F980,
    ]),
    (Sniper, &[0xF6F0_83A9, 0x2F82_4957, 0x13A8_DC79, 0x3DB0_3763, 0xC4E9_D4ED]),
    (Lmg, &[0xD188_2243, 0xF2FB_85F4]),
];

/// `None` for melee, unarmed, throwables, launchers and anything unknown.
pub fn classify(hash: u32) -> Option<WeaponClass> {
    TABLE.iter().find(|(_, hashes)| hashes.contains(&hash)).map(|(class, _)| *class)
}

/// Seconds between the shot and the casing leaving a manually cycled action.
pub fn action_delay_s(hash: u32) -> f64 {
    match hash {
        // Pump-action shotguns.
        0x73C0_E6BD | 0xF238_661C | 0xA4C5_1AAE | 0x8A47_693C | 0xE33B_F980 => 0.34,
        // Bolt-action snipers.
        0x13A8_DC79 | 0x3DB0_3763 | 0x2F82_4957 => 0.42,
        _ => 0.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_pumps_and_bolts_delay_ejection() {
        const PUMP: [u32; 5] = [0x73C0_E6BD, 0xF238_661C, 0xA4C5_1AAE, 0x8A47_693C, 0xE33B_F980];
        const BOLT: [u32; 3] = [0x13A8_DC79, 0x3DB0_3763, 0x2F82_4957];
        assert!(PUMP.iter().all(|&h| classify(h) == Some(Shotgun) && action_delay_s(h) == 0.34));
        assert!(BOLT.iter().all(|&h| classify(h) == Some(Sniper) && action_delay_s(h) == 0.42));
        // Everything else, semi-auto shotguns and snipers included, ejects at once.
        for &h in TABLE.iter().flat_map(|(_, hashes)| hashes.iter()) {
            if !PUMP.contains(&h) && !BOLT.contains(&h) {
                assert_eq!(action_delay_s(h), 0.0, "{h:#010x}");
            }
        }
        assert_eq!(action_delay_s(0), 0.0);
    }

    #[test]
    fn table_is_complete_and_unique() {
        let mut all: Vec<u32> = TABLE.iter().flat_map(|(_, h)| h.iter().copied()).collect();
        assert_eq!(all.len(), 53);
        all.sort_unstable();
        all.dedup();
        assert_eq!(all.len(), 53);
    }

    #[test]
    fn classifies() {
        assert_eq!(classify(0x7F02_43FE), Some(Pistol));
        assert_eq!(classify(0x29EB_8AE0), Some(Revolver));
        assert_eq!(classify(0xF2FB_85F4), Some(Lmg));
        assert_eq!(classify(0), None);
        assert_eq!(classify(0xA259_6AAC), None);
    }
}
