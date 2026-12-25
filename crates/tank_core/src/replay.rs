//! Deterministic ReplayHeader & 30-tick hash checkpoints.

pub const REPLAY_MAGIC: [u8; 4] = *b"TVX1";
pub const SIM_VERSION: u32 = 1;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplayHeader {
    pub magic: [u8; 4],
    pub sim_ver: u32,
    pub map_ver: u32,
    pub class_table_ver: u32,
    pub map_content_hash: u64,
    pub class_table_hash: u64,
    pub match_seed: u64,
    pub tick_rate: u16,
    pub decision_interval: u16,
    pub ff_pct: u8,
}
