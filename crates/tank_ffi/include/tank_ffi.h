/* TankVex M3 Versioned C ABI Header (Zero-GC Flat Preallocated Buffers)
 * Single FFI contract shared by Python ctypes/NumPy training, CI, and Android JNI.
 */
#ifndef TANK_FFI_H
#define TANK_FFI_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TANK_FFI_ABI_VERSION 1u
#define TANK_OBS_SCHEMA_VERSION 13u

#define TANK_MAX_TANKS 100u
#define TANK_DECISION_INTERVAL_TICKS 6u
#define TANK_MAX_MATCH_TICKS 14400u

#define TANK_SELF_DIM 24u
#define TANK_TERRAIN_DIM 16u
#define TANK_MAX_ALLY_SLOTS 9u
#define TANK_ALLY_TOKEN_DIM 15u
#define TANK_MAX_ENEMY_SLOTS 10u
#define TANK_ENEMY_TOKEN_DIM 17u
#define TANK_GLOBAL_DIM 7u

#define TANK_CRITIC_TOKEN_DIM 20u
#define TANK_ACTION_DIM 4u
#define TANK_ACTION_MASK_DIM 26u /* move_dir[9] + speed[3] + target[12] + fire[2] */
#define TANK_EVENT_KIND_COUNT 14u

/* Integer error codes (Rust never panics across FFI boundary) */
#define TANK_OK 0
#define TANK_ERR_NULL_PTR -1
#define TANK_ERR_INVALID_ARG -2
#define TANK_ERR_BUFFER_TOO_SMALL -3
#define TANK_ERR_PANIC -4
#define TANK_ERR_MAP_LOAD -5

/* Opaque Rust environment handle (created/destroyed strictly by tank_ffi) */
typedef struct TankEnvHandle TankEnvHandle;

typedef struct TankAbiLayout {
    uint32_t abi_version;
    uint32_t obs_schema_version;
    uint32_t max_tanks;
    uint32_t decision_interval_ticks;
    uint32_t self_dim;
    uint32_t terrain_dim;
    uint32_t max_ally_slots;
    uint32_t ally_token_dim;
    uint32_t max_enemy_slots;
    uint32_t enemy_token_dim;
    uint32_t global_dim;
    uint32_t critic_token_dim;
    uint32_t action_dim;
    uint32_t action_mask_dim;
} TankAbiLayout;

typedef struct TankStepInfo {
    uint32_t tick;
    uint32_t active_tanks;
    uint8_t done;        /* 0 = running, 1 = elimination, 2 = timeout */
    uint8_t winner;      /* 0 = team 0, 1 = team 1, 2 = draw/ongoing */
    uint8_t team0_alive;
    uint8_t team1_alive;
    uint32_t _pad;
    uint64_t state_hash;
} TankStepInfo;

typedef struct TankObsBuffers {
    float *obs_self;           /* len >= max_tanks * self_dim */
    size_t obs_self_len;
    float *obs_terrain;        /* len >= max_tanks * terrain_dim */
    size_t obs_terrain_len;
    float *obs_ally;           /* len >= max_tanks * max_ally_slots * ally_token_dim */
    size_t obs_ally_len;
    uint8_t *obs_ally_mask;    /* len >= max_tanks * max_ally_slots */
    size_t obs_ally_mask_len;
    float *obs_enemy;          /* len >= max_tanks * max_enemy_slots * enemy_token_dim */
    size_t obs_enemy_len;
    uint8_t *obs_enemy_mask;   /* len >= max_tanks * max_enemy_slots */
    size_t obs_enemy_mask_len;
    float *obs_global;         /* len >= max_tanks * global_dim */
    size_t obs_global_len;
    float *critic_tokens;      /* len >= max_tanks * critic_token_dim (training-only) */
    size_t critic_tokens_len;
    uint8_t *critic_mask;      /* len >= max_tanks */
    size_t critic_mask_len;
    uint8_t *action_masks;     /* len >= max_tanks * action_mask_dim */
    size_t action_masks_len;
    uint8_t *fire_mask_reasons;/* len >= max_tanks (FireMaskReason u8) */
    size_t fire_mask_reasons_len;
} TankObsBuffers;

typedef struct TankRewardBuffers {
    float *r_win;    /* len >= max_tanks */
    size_t r_win_len;
    float *r_hp;     /* len >= max_tanks */
    size_t r_hp_len;
    float *r_ff;     /* len >= max_tanks */
    size_t r_ff_len;
} TankRewardBuffers;

int32_t tank_ffi_get_layout(TankAbiLayout *out_layout);

int32_t tank_env_create(uint32_t map_id, TankEnvHandle **out_handle);
int32_t tank_env_destroy(TankEnvHandle *handle);

int32_t tank_env_reset(
    TankEnvHandle *handle,
    uint64_t seed,
    uint32_t map_id,
    uint32_t comp_mode,
    uint32_t n_per_team,
    float phase_id,
    float ff_weight,
    TankObsBuffers *out_obs,
    TankStepInfo *out_info
);

int32_t tank_env_step(
    TankEnvHandle *handle,
    const uint8_t *actions_u8,
    size_t actions_len,
    uint32_t ticks_per_step,
    TankObsBuffers *out_obs,
    TankRewardBuffers *out_rewards,
    TankStepInfo *out_info
);

int32_t tank_env_rule_bot_actions(
    const TankEnvHandle *handle,
    uint32_t personality_mode,
    uint8_t *out_actions_u8,
    size_t out_actions_len
);

int32_t tank_env_state_hash(
    const TankEnvHandle *handle,
    uint64_t *out_hash
);

#define TANK_RENDER_STRIDE 12u
#define TANK_PROJ_STRIDE 5u
#define TANK_EVENT_STRIDE 4u
#define TANK_MAX_RENDER_EVENTS 32u

int32_t tank_env_get_event_counts(
    const TankEnvHandle *handle,
    uint32_t *out_counts,
    size_t out_len
);

int32_t tank_env_get_map_info(
    const TankEnvHandle *handle,
    int32_t *out_width_mm,
    int32_t *out_height_mm,
    uint32_t *out_grid_w,
    uint32_t *out_grid_h
);

int32_t tank_env_copy_map_cells(
    const TankEnvHandle *handle,
    uint8_t *out_cells,
    size_t out_len
);

int32_t tank_env_paint_circle(
    TankEnvHandle *handle,
    int32_t cx_mm,
    int32_t cy_mm,
    int32_t radius_mm,
    uint8_t flag,
    uint8_t clear
);

int32_t tank_env_step_sandbox(
    TankEnvHandle *handle,
    uint32_t ticks,
    uint32_t personality_mode,
    TankStepInfo *out_info
);

int32_t tank_env_reset_sized(
    TankEnvHandle *handle,
    uint64_t seed,
    uint32_t map_id,
    int32_t map_size_mm,
    uint32_t comp_mode,
    uint32_t n_per_team,
    TankStepInfo *out_info
);

int32_t tank_env_get_actor_obs(
    TankEnvHandle *handle,
    float *out_self,
    size_t out_self_len,
    float *out_terrain,
    size_t out_terrain_len,
    float *out_ally,
    size_t out_ally_len,
    float *out_ally_mask,
    size_t out_ally_mask_len,
    float *out_enemy,
    size_t out_enemy_len,
    float *out_enemy_mask,
    size_t out_enemy_mask_len,
    float *out_global,
    size_t out_global_len,
    uint8_t *out_action_masks,
    size_t out_action_masks_len
);

int32_t tank_env_step_sandbox_actions(
    TankEnvHandle *handle,
    const uint8_t *actions_u8,
    size_t actions_len,
    uint32_t ticks,
    TankStepInfo *out_info
);

int32_t tank_env_get_render_state(
    const TankEnvHandle *handle,
    float *out_tanks,
    size_t out_tanks_len,
    float *out_projs,
    size_t out_projs_len,
    uint32_t *out_proj_count,
    float *out_events,
    size_t out_events_len,
    uint32_t *out_event_count,
    TankStepInfo *out_info
);

#ifdef __cplusplus
}
#endif

#endif /* TANK_FFI_H */
