//! Rust integration tests for TankVex M3 C ABI contract, parity hashes, and fog isolation.

use std::ptr;

use tank_ffi::{
    tank_env_create, tank_env_destroy, tank_env_reset, tank_env_rule_bot_actions,
    tank_env_state_hash, tank_env_step, tank_ffi_get_layout, TankAbiLayout, TankEnvHandle,
    TankObsBuffers, TankRewardBuffers, TankStepInfo, TANK_ACTION_DIM, TANK_ACTION_MASK_DIM,
    TANK_CRITIC_TOKEN_DIM, TANK_ERR_BUFFER_TOO_SMALL, TANK_ERR_NULL_PTR, TANK_FFI_ABI_VERSION,
    TANK_OBS_SCHEMA_VERSION, TANK_OK,
};

struct OwnedBuffers {
    obs_self: Vec<f32>,
    obs_terrain: Vec<f32>,
    obs_ally: Vec<f32>,
    obs_ally_mask: Vec<u8>,
    obs_enemy: Vec<f32>,
    obs_enemy_mask: Vec<u8>,
    obs_global: Vec<f32>,
    critic_tokens: Vec<f32>,
    critic_mask: Vec<u8>,
    action_masks: Vec<u8>,
    fire_mask_reasons: Vec<u8>,
    r_win: Vec<f32>,
    r_hp: Vec<f32>,
    r_ff: Vec<f32>,
}

impl OwnedBuffers {
    fn new() -> Self {
        Self {
            obs_self: vec![0.0; 20 * 24],
            obs_terrain: vec![0.0; 20 * 16],
            obs_ally: vec![0.0; 20 * 9 * 15],
            obs_ally_mask: vec![0; 20 * 9],
            obs_enemy: vec![0.0; 20 * 10 * 17],
            obs_enemy_mask: vec![0; 20 * 10],
            obs_global: vec![0.0; 20 * 7],
            critic_tokens: vec![0.0; 20 * TANK_CRITIC_TOKEN_DIM],
            critic_mask: vec![0; 20],
            action_masks: vec![0; 20 * TANK_ACTION_MASK_DIM],
            fire_mask_reasons: vec![0; 20],
            r_win: vec![0.0; 20],
            r_hp: vec![0.0; 20],
            r_ff: vec![0.0; 20],
        }
    }

    fn obs_mut(&mut self) -> TankObsBuffers {
        TankObsBuffers {
            obs_self: self.obs_self.as_mut_ptr(),
            obs_self_len: self.obs_self.len(),
            obs_terrain: self.obs_terrain.as_mut_ptr(),
            obs_terrain_len: self.obs_terrain.len(),
            obs_ally: self.obs_ally.as_mut_ptr(),
            obs_ally_len: self.obs_ally.len(),
            obs_ally_mask: self.obs_ally_mask.as_mut_ptr(),
            obs_ally_mask_len: self.obs_ally_mask.len(),
            obs_enemy: self.obs_enemy.as_mut_ptr(),
            obs_enemy_len: self.obs_enemy.len(),
            obs_enemy_mask: self.obs_enemy_mask.as_mut_ptr(),
            obs_enemy_mask_len: self.obs_enemy_mask.len(),
            obs_global: self.obs_global.as_mut_ptr(),
            obs_global_len: self.obs_global.len(),
            critic_tokens: self.critic_tokens.as_mut_ptr(),
            critic_tokens_len: self.critic_tokens.len(),
            critic_mask: self.critic_mask.as_mut_ptr(),
            critic_mask_len: self.critic_mask.len(),
            action_masks: self.action_masks.as_mut_ptr(),
            action_masks_len: self.action_masks.len(),
            fire_mask_reasons: self.fire_mask_reasons.as_mut_ptr(),
            fire_mask_reasons_len: self.fire_mask_reasons.len(),
        }
    }

    fn rewards_mut(&mut self) -> TankRewardBuffers {
        TankRewardBuffers {
            r_win: self.r_win.as_mut_ptr(),
            r_win_len: self.r_win.len(),
            r_hp: self.r_hp.as_mut_ptr(),
            r_hp_len: self.r_hp.len(),
            r_ff: self.r_ff.as_mut_ptr(),
            r_ff_len: self.r_ff.len(),
        }
    }
}

#[test]
fn ffi_layout_and_error_codes() {
    let mut layout = TankAbiLayout {
        abi_version: 0,
        obs_schema_version: 0,
        max_tanks: 0,
        decision_interval_ticks: 0,
        self_dim: 0,
        terrain_dim: 0,
        max_ally_slots: 0,
        ally_token_dim: 0,
        max_enemy_slots: 0,
        enemy_token_dim: 0,
        global_dim: 0,
        critic_token_dim: 0,
        action_dim: 0,
        action_mask_dim: 0,
    };
    unsafe {
        assert_eq!(tank_ffi_get_layout(ptr::null_mut()), TANK_ERR_NULL_PTR);
        assert_eq!(tank_ffi_get_layout(&mut layout), TANK_OK);
        assert_eq!(layout.abi_version, TANK_FFI_ABI_VERSION);
        assert_eq!(layout.obs_schema_version, TANK_OBS_SCHEMA_VERSION);
        assert_eq!(layout.max_tanks, 20);
        assert_eq!(layout.action_mask_dim, 26);

        let mut handle: *mut TankEnvHandle = ptr::null_mut();
        assert_eq!(tank_env_create(0, &mut handle), TANK_OK);
        assert!(!handle.is_null());

        let mut bufs = OwnedBuffers::new();
        let mut obs = bufs.obs_mut();
        obs.obs_self_len = 10;
        let mut info = TankStepInfo::default();
        assert_eq!(
            tank_env_reset(handle, 42, 0, 0, 10, 2.0, 1.0, &mut obs, &mut info),
            TANK_ERR_BUFFER_TOO_SMALL
        );
        assert_eq!(tank_env_destroy(handle), TANK_OK);
    }
}

#[test]
fn ffi_exact_parity_with_m1_bench_and_zero_fog_leak() {
    unsafe {
        let mut handle: *mut TankEnvHandle = ptr::null_mut();
        assert_eq!(tank_env_create(0, &mut handle), TANK_OK);
        let mut bufs = OwnedBuffers::new();
        let mut info = TankStepInfo::default();

        // 1. Dummy action 14,400-tick exact hash parity (0x7426ba8002665cdc)
        let mut obs = bufs.obs_mut();
        assert_eq!(
            tank_env_reset(handle, 42, 0, 0, 10, 2.0, 1.0, &mut obs, &mut info),
            TANK_OK
        );
        assert!(bufs.obs_enemy_mask.iter().all(|&m| m == 0));
        assert!(bufs.obs_enemy.iter().all(|&v| v == 0.0));
        for i in 0..20 {
            assert_eq!(
                bufs.action_masks[i * TANK_ACTION_MASK_DIM + 25],
                0,
                "fire action mask must be 0 when no valid target is visible"
            );
        }

        let mut dummy_actions = [0u8; 20 * TANK_ACTION_DIM];
        for chunk in dummy_actions.as_chunks_mut::<4>().0 {
            chunk[0] = 0;
            chunk[1] = 2;
            chunk[2] = 0;
            chunk[3] = 1;
        }
        for _ in 0..2_400 {
            let mut obs_w = bufs.obs_mut();
            let mut rew_w = bufs.rewards_mut();
            assert_eq!(
                tank_env_step(
                    handle,
                    dummy_actions.as_ptr(),
                    dummy_actions.len(),
                    6,
                    &mut obs_w,
                    &mut rew_w,
                    &mut info
                ),
                TANK_OK
            );
        }
        let mut hash = 0u64;
        assert_eq!(tank_env_state_hash(handle, &mut hash), TANK_OK);
        assert_eq!(hash, 0x7426_ba80_0266_5cdc);

        // 2. RuleBot 4-personality 5 Hz exact hash parity (0xc7018a0feab38ccb)
        let mut obs2 = bufs.obs_mut();
        assert_eq!(
            tank_env_reset(handle, 42, 0, 0, 10, 2.0, 1.0, &mut obs2, &mut info),
            TANK_OK
        );
        let mut rb_actions = [0u8; 20 * TANK_ACTION_DIM];
        for _ in 0..2_400 {
            assert_eq!(
                tank_env_rule_bot_actions(handle, 0, rb_actions.as_mut_ptr(), rb_actions.len()),
                TANK_OK
            );
            let mut obs_w = bufs.obs_mut();
            let mut rew_w = bufs.rewards_mut();
            assert_eq!(
                tank_env_step(
                    handle,
                    rb_actions.as_ptr(),
                    rb_actions.len(),
                    6,
                    &mut obs_w,
                    &mut rew_w,
                    &mut info
                ),
                TANK_OK
            );
        }
        assert_eq!(tank_env_state_hash(handle, &mut hash), TANK_OK);
        assert_eq!(hash, 0xc701_8a0f_eab3_8ccb);

        assert_eq!(tank_env_destroy(handle), TANK_OK);
    }
}
