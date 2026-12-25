//! Observation Schema v1.1 constants & zero-leak egocentric layout (Self 24, Terrain 16, Ally 9x15, Enemy 10x17, Global 7).

pub const SELF_DIM: usize = 24;
pub const TERRAIN_DIM: usize = 16;
pub const MAX_ALLY_SLOTS: usize = 9;
pub const ALLY_TOKEN_DIM: usize = 15;
pub const MAX_ENEMY_SLOTS: usize = 10;
pub const ENEMY_TOKEN_DIM: usize = 17;
pub const GLOBAL_DIM: usize = 7;

#[derive(Clone, Debug)]
pub struct TankObservation {
    pub self_vec: [f32; SELF_DIM],
    pub terrain_probes: [f32; TERRAIN_DIM],
    pub ally_tokens: [[f32; ALLY_TOKEN_DIM]; MAX_ALLY_SLOTS],
    pub ally_mask: [u8; MAX_ALLY_SLOTS],
    pub enemy_tokens: [[f32; ENEMY_TOKEN_DIM]; MAX_ENEMY_SLOTS],
    pub enemy_mask: [u8; MAX_ENEMY_SLOTS],
    pub global_vec: [f32; GLOBAL_DIM],
}

impl Default for TankObservation {
    fn default() -> Self {
        Self {
            self_vec: [0.0; SELF_DIM],
            terrain_probes: [0.0; TERRAIN_DIM],
            ally_tokens: [[0.0; ALLY_TOKEN_DIM]; MAX_ALLY_SLOTS],
            ally_mask: [0; MAX_ALLY_SLOTS],
            enemy_tokens: [[0.0; ENEMY_TOKEN_DIM]; MAX_ENEMY_SLOTS],
            enemy_mask: [0; MAX_ENEMY_SLOTS],
            global_vec: [0.0; GLOBAL_DIM],
        }
    }
}
