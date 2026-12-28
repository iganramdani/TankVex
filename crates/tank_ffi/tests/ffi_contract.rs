//! Rust integration tests for TankVex M3 C ABI contract, parity hashes, and fog isolation.

use std::ptr;

use tank_ffi::{
    tank_env_create, tank_env_destroy, tank_env_get_actor_obs, tank_env_reset,
    tank_env_reset_sized, tank_env_rule_bot_actions, tank_env_state_hash, tank_env_step,
    tank_env_step_sandbox_actions, tank_ffi_get_layout, TankAbiLayout, TankEnvHandle,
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
        let max_tanks = 100usize;
        Self {
            obs_self: vec![0.0; max_tanks * 24],
            obs_terrain: vec![0.0; max_tanks * 16],
            obs_ally: vec![0.0; max_tanks * 9 * 15],
            obs_ally_mask: vec![0; max_tanks * 9],
            obs_enemy: vec![0.0; max_tanks * 10 * 17],
            obs_enemy_mask: vec![0; max_tanks * 10],
            obs_global: vec![0.0; max_tanks * 7],
            critic_tokens: vec![0.0; max_tanks * TANK_CRITIC_TOKEN_DIM],
            critic_mask: vec![0; max_tanks],
            action_masks: vec![0; max_tanks * TANK_ACTION_MASK_DIM],
            fire_mask_reasons: vec![0; max_tanks],
            r_win: vec![0.0; max_tanks],
            r_hp: vec![0.0; max_tanks],
            r_ff: vec![0.0; max_tanks],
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
        assert_eq!(layout.max_tanks, 100);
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

        // 1. Dummy action 14,400-tick exact hash parity with m1_bench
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

        let mut dummy_actions = [0u8; 40 * TANK_ACTION_DIM];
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
        assert_eq!(hash, 0xd604_e0a4_ce69_5682);

        // Batch B: FFI atomic pre-validation negative-path test (bad out_obs must NOT mutate state)
        let mut bad_obs = bufs.obs_mut();
        bad_obs.obs_self = std::ptr::null_mut();
        let mut rew_w = bufs.rewards_mut();
        assert_eq!(
            tank_env_step(
                handle,
                dummy_actions.as_ptr(),
                dummy_actions.len(),
                6,
                &mut bad_obs,
                &mut rew_w,
                &mut info
            ),
            TANK_ERR_NULL_PTR
        );
        let mut hash_after_null = 0u64;
        assert_eq!(tank_env_state_hash(handle, &mut hash_after_null), TANK_OK);
        assert_eq!(hash_after_null, hash);

        let mut short_obs = bufs.obs_mut();
        short_obs.obs_self_len = 1;
        assert_eq!(
            tank_env_step(
                handle,
                dummy_actions.as_ptr(),
                dummy_actions.len(),
                6,
                &mut short_obs,
                &mut rew_w,
                &mut info
            ),
            TANK_ERR_BUFFER_TOO_SMALL
        );
        let mut hash_after_short = 0u64;
        assert_eq!(tank_env_state_hash(handle, &mut hash_after_short), TANK_OK);
        assert_eq!(hash_after_short, hash);

        // 2. RuleBot 4-personality 5 Hz exact hash parity with m1_bench
        let mut obs2 = bufs.obs_mut();
        assert_eq!(
            tank_env_reset(handle, 42, 0, 0, 10, 2.0, 1.0, &mut obs2, &mut info),
            TANK_OK
        );
        let mut rb_actions = [0u8; 40 * TANK_ACTION_DIM];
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
        assert_eq!(hash, 0xe90b_e2cb_1b75_3c9e);

        // 3. Procedural map (map_id=3) + 20v20 (40 active tanks) determinism smoke
        let mut obs3 = bufs.obs_mut();
        assert_eq!(
            tank_env_reset(handle, 777, 3, 0, 20, 2.0, 1.0, &mut obs3, &mut info),
            TANK_OK
        );
        assert_eq!(info.active_tanks, 40);
        assert_eq!(info.team0_alive, 20);
        assert_eq!(info.team1_alive, 20);
        for _ in 0..20 {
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
        let mut proc_h1 = 0u64;
        assert_eq!(tank_env_state_hash(handle, &mut proc_h1), TANK_OK);

        let mut obs4 = bufs.obs_mut();
        assert_eq!(
            tank_env_reset(handle, 777, 3, 0, 20, 2.0, 1.0, &mut obs4, &mut info),
            TANK_OK
        );
        for _ in 0..20 {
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
        let mut proc_h2 = 0u64;
        assert_eq!(tank_env_state_hash(handle, &mut proc_h2), TANK_OK);
        assert_eq!(
            proc_h1, proc_h2,
            "Procedural map_id=3 must be deterministic"
        );

        assert_eq!(tank_env_destroy(handle), TANK_OK);
    }
}

#[test]
fn ffi_event_counts_accumulate_and_reset() {
    use tank_ffi::{
        tank_env_create, tank_env_destroy, tank_env_get_event_counts, tank_env_reset,
        tank_env_rule_bot_actions, tank_env_step, TankEnvHandle, TankStepInfo, TANK_ACTION_DIM,
        TANK_ERR_BUFFER_TOO_SMALL, TANK_EVENT_KIND_COUNT, TANK_OK,
    };
    let mut handle: *mut TankEnvHandle = std::ptr::null_mut();
    unsafe {
        assert_eq!(tank_env_create(0, &mut handle), TANK_OK);
        let mut bufs = OwnedBuffers::new();
        let mut obs = bufs.obs_mut();
        let mut rew = bufs.rewards_mut();
        let mut info = TankStepInfo::default();
        assert_eq!(
            tank_env_reset(handle, 42, 0, 0, 10, 2.0, 1.0, &mut obs, &mut info),
            TANK_OK
        );
        let mut tiny = [0u32; 4];
        assert_eq!(
            tank_env_get_event_counts(handle, tiny.as_mut_ptr(), tiny.len()),
            TANK_ERR_BUFFER_TOO_SMALL
        );
        let mut counts = [0u32; TANK_EVENT_KIND_COUNT];
        let mut actions = vec![0u8; 40 * TANK_ACTION_DIM];
        for _ in 0..800 {
            assert_eq!(
                tank_env_rule_bot_actions(handle, 1, actions.as_mut_ptr(), actions.len()),
                TANK_OK
            );
            assert_eq!(
                tank_env_step(
                    handle,
                    actions.as_ptr(),
                    actions.len(),
                    6,
                    &mut obs,
                    &mut rew,
                    &mut info
                ),
                TANK_OK
            );
            if info.done != 0 {
                break;
            }
        }
        assert_eq!(
            tank_env_get_event_counts(handle, counts.as_mut_ptr(), counts.len()),
            TANK_OK
        );
        let combat_hits = counts[3] + counts[4] + counts[5] + counts[6];
        assert!(
            combat_hits > 0,
            "Expected non-zero combat shell outcomes, got {:?}",
            counts
        );
        assert_eq!(
            tank_env_reset(handle, 42, 0, 0, 10, 2.0, 1.0, &mut obs, &mut info),
            TANK_OK
        );
        assert_eq!(
            tank_env_get_event_counts(handle, counts.as_mut_ptr(), counts.len()),
            TANK_OK
        );
        assert_eq!(
            counts.iter().sum::<u32>(),
            0,
            "Reset must clear event_counts"
        );
        assert_eq!(tank_env_destroy(handle), TANK_OK);
    }
}

#[test]
fn ffi_sandbox_render_state_and_paint_circle() {
    use tank_ffi::{
        tank_env_copy_map_cells, tank_env_get_map_info, tank_env_get_render_state,
        tank_env_paint_circle, tank_env_step_sandbox, TANK_EVENT_STRIDE, TANK_MAX_RENDER_EVENTS,
        TANK_PROJ_STRIDE, TANK_RENDER_STRIDE,
    };
    unsafe {
        let mut handle: *mut TankEnvHandle = ptr::null_mut();
        assert_eq!(tank_env_create(3, &mut handle), TANK_OK);
        let mut bufs = OwnedBuffers::new();
        let mut obs = bufs.obs_mut();
        let mut info = TankStepInfo::default();
        assert_eq!(
            tank_env_reset(handle, 4242, 3, 0, 20, 2.0, 1.0, &mut obs, &mut info),
            TANK_OK
        );

        let (mut w_mm, mut h_mm, mut gw, mut gh) = (0i32, 0i32, 0u32, 0u32);
        assert_eq!(
            tank_env_get_map_info(handle, &mut w_mm, &mut h_mm, &mut gw, &mut gh),
            TANK_OK
        );
        assert_eq!((w_mm, h_mm, gw, gh), (1_500_000, 1_500_000, 300, 300));

        // Paint forest (flag=4) at (750_000, 750_000) radius 25_000 and verify map cell copy
        assert_eq!(
            tank_env_paint_circle(handle, 750_000, 750_000, 25_000, 4, 0),
            TANK_OK
        );
        let mut cells = vec![0u8; (gw * gh) as usize];
        assert_eq!(
            tank_env_copy_map_cells(handle, cells.as_mut_ptr(), cells.len()),
            TANK_OK
        );
        assert_ne!(cells[150 * 300 + 150] & 4, 0);

        // Step sandbox 60 ticks and fetch Zero-GC render state
        assert_eq!(tank_env_step_sandbox(handle, 60, 0, &mut info), TANK_OK);
        assert_eq!(info.tick, 60);
        assert_eq!(info.active_tanks, 40);

        let mut tanks = vec![0.0f32; 40 * TANK_RENDER_STRIDE];
        let mut projs = vec![0.0f32; 128 * TANK_PROJ_STRIDE];
        let mut events = vec![0.0f32; TANK_MAX_RENDER_EVENTS * TANK_EVENT_STRIDE];
        let (mut proj_cnt, mut ev_cnt) = (0u32, 0u32);
        assert_eq!(
            tank_env_get_render_state(
                handle,
                tanks.as_mut_ptr(),
                tanks.len(),
                projs.as_mut_ptr(),
                projs.len(),
                &mut proj_cnt,
                events.as_mut_ptr(),
                events.len(),
                &mut ev_cnt,
                &mut info,
            ),
            TANK_OK
        );
        assert!(tanks[0] > 0.0 && tanks[1] > 0.0);

        // Dynamic 3500m map + 50v50 (100 tanks) + actor obs + action-driven sandbox step
        assert_eq!(
            tank_env_reset_sized(handle, 999, 3, 3_500_000, 4, 50, &mut info),
            TANK_OK
        );
        assert_eq!(info.active_tanks, 100);
        assert_eq!(
            tank_env_get_map_info(handle, &mut w_mm, &mut h_mm, &mut gw, &mut gh),
            TANK_OK
        );
        assert_eq!(w_mm, 3_500_000);
        assert_eq!(h_mm, 3_500_000);
        assert_eq!(gw, 700);

        let mut a_self = vec![0.0f32; 100 * 24];
        let mut a_terr = vec![0.0f32; 100 * 16];
        let mut a_ally = vec![0.0f32; 100 * 9 * 15];
        let mut a_amask = vec![0.0f32; 100 * 9];
        let mut a_enemy = vec![0.0f32; 100 * 10 * 17];
        let mut a_emask = vec![0.0f32; 100 * 10];
        let mut a_glob = vec![0.0f32; 100 * 7];
        let mut a_actmask = vec![0u8; 100 * TANK_ACTION_MASK_DIM];
        assert_eq!(
            tank_env_get_actor_obs(
                handle,
                a_self.as_mut_ptr(),
                a_self.len(),
                a_terr.as_mut_ptr(),
                a_terr.len(),
                a_ally.as_mut_ptr(),
                a_ally.len(),
                a_amask.as_mut_ptr(),
                a_amask.len(),
                a_enemy.as_mut_ptr(),
                a_enemy.len(),
                a_emask.as_mut_ptr(),
                a_emask.len(),
                a_glob.as_mut_ptr(),
                a_glob.len(),
                a_actmask.as_mut_ptr(),
                a_actmask.len(),
            ),
            TANK_OK
        );
        // Stop action is always legal (mask[8] == 1)
        assert_eq!(a_actmask[8], 1);
        assert_eq!(a_actmask[99 * TANK_ACTION_MASK_DIM + 8], 1);

        let mut nn_actions = vec![0u8; 100 * TANK_ACTION_DIM];
        for i in 0..100 {
            nn_actions[i * 4] = 0; // Forward
            nn_actions[i * 4 + 1] = 2; // 100% speed
            nn_actions[i * 4 + 2] = 10; // Scan Front
            nn_actions[i * 4 + 3] = 0; // Hold fire
        }
        assert_eq!(
            tank_env_step_sandbox_actions(
                handle,
                nn_actions.as_ptr(),
                nn_actions.len(),
                6,
                &mut info
            ),
            TANK_OK
        );
        assert_eq!(info.tick, 6);
        assert_eq!(info.active_tanks, 100);

        assert_eq!(tank_env_destroy(handle), TANK_OK);
    }
}
