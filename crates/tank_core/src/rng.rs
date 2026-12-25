//! Self-contained deterministic SplitMix64 + Xoshiro256** RNG with 3 isolated streams.

use crate::fixed::Fnv1a64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SplitMix64(u64);

impl SplitMix64 {
    pub const fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Xoshiro256StarStar {
    pub s: [u64; 4],
}

impl Xoshiro256StarStar {
    pub fn from_seed(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        Self {
            s: [sm.next_u64(), sm.next_u64(), sm.next_u64(), sm.next_u64()],
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    pub fn hash_into(&self, h: &mut Fnv1a64) {
        for &w in &self.s {
            h.write_u64(w);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RngStreams {
    pub combat: Xoshiro256StarStar,
    pub spawn: Xoshiro256StarStar,
    pub bot: Xoshiro256StarStar,
}

impl RngStreams {
    pub fn from_match_seed(seed: u64) -> Self {
        Self {
            combat: Xoshiro256StarStar::from_seed(seed ^ 0x1111_2222_3333_4444),
            spawn: Xoshiro256StarStar::from_seed(seed ^ 0x5555_6666_7777_8888),
            bot: Xoshiro256StarStar::from_seed(seed ^ 0x9999_aaaa_bbbb_cccc),
        }
    }

    pub fn hash_into(&self, h: &mut Fnv1a64) {
        self.combat.hash_into(h);
        self.spawn.hash_into(h);
        self.bot.hash_into(h);
    }
}
