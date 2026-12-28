//! Android JNI Bridge for `com.tankvex.sim.NativeTankSim`.
//! Compiled only for `target_os = "android"`; delegates directly to the Zero-GC C ABI.

use std::ptr;

use jni::objects::{JByteArray, JClass, JFloatArray, JIntArray};
use jni::sys::{jboolean, jint, jlong};
use jni::JNIEnv;

use crate::{
    tank_env_copy_map_cells, tank_env_create, tank_env_destroy, tank_env_get_actor_obs,
    tank_env_get_map_info, tank_env_get_render_state, tank_env_paint_circle, tank_env_reset_sized,
    tank_env_step_sandbox, tank_env_step_sandbox_actions, TankEnvHandle, TankStepInfo,
    TANK_ACTION_DIM, TANK_ACTION_MASK_DIM, TANK_EVENT_STRIDE, TANK_MAX_RENDER_EVENTS, TANK_OK,
    TANK_PROJ_STRIDE, TANK_RENDER_STRIDE,
};
use tank_core::class_table::TankClass;
use tank_core::map::{MapGrid, DEFAULT_MAP_HEIGHT_MM, DEFAULT_MAP_WIDTH_MM};
use tank_core::observation::{
    ALLY_TOKEN_DIM, ENEMY_TOKEN_DIM, GLOBAL_DIM, MAX_ALLY_SLOTS, MAX_ENEMY_SLOTS, SELF_DIM,
    TERRAIN_DIM,
};
use tank_core::state::{WorldState, MAX_PROJECTILES, MAX_TANKS};

fn select_sandbox_class(comp_mode: u32, slot: usize) -> TankClass {
    match comp_mode {
        0 => match slot % 4 {
            0 => TankClass::Light,
            1 => TankClass::Medium,
            2 => TankClass::Heavy,
            _ => TankClass::Artillery,
        },
        1 => match slot % 3 {
            0 => TankClass::Light,
            1 => TankClass::Medium,
            _ => TankClass::Heavy,
        },
        _ => TankClass::Medium,
    }
}

#[no_mangle]
pub extern "system" fn Java_com_tankvex_sim_NativeTankSim_nativeCreate(
    _env: JNIEnv,
    _cls: JClass,
    map_id: jint,
) -> jlong {
    let mut handle: *mut TankEnvHandle = ptr::null_mut();
    let rc = unsafe { tank_env_create(map_id.max(0) as u32, &mut handle) };
    if rc == TANK_OK {
        handle as jlong
    } else {
        0
    }
}

#[no_mangle]
pub extern "system" fn Java_com_tankvex_sim_NativeTankSim_nativeDestroy(
    _env: JNIEnv,
    _cls: JClass,
    handle: jlong,
) {
    if handle != 0 {
        unsafe {
            let _ = tank_env_destroy(handle as *mut TankEnvHandle);
        }
    }
}

#[no_mangle]
pub extern "system" fn Java_com_tankvex_sim_NativeTankSim_nativeReset(
    _env: JNIEnv,
    _cls: JClass,
    handle: jlong,
    seed: jlong,
    map_id: jint,
    comp_mode: jint,
    n_per_team: jint,
) -> jint {
    if handle == 0 {
        return -1;
    }
    let map_u32 = map_id.clamp(0, 3) as u32;
    let n_u = (n_per_team.clamp(1, (MAX_TANKS / 2) as i32)) as usize;
    let env_h = unsafe { &mut *(handle as *mut TankEnvHandle) };
    env_h.active_map_idx = map_u32 as usize;
    if map_u32 == 3 {
        env_h.maps[3] =
            MapGrid::generate_procedural(seed as u64, DEFAULT_MAP_WIDTH_MM, DEFAULT_MAP_HEIGHT_MM);
    }
    env_h.event_counts.fill(0);
    env_h.recent_event_count = 0;
    env_h.win_awarded = false;
    let mut state = WorldState::new(seed as u64);
    env_h.maps[env_h.active_map_idx].spawn_teams(&mut state, n_u, |i| {
        select_sandbox_class(comp_mode.max(0) as u32, i)
    });
    env_h.state = state;
    TANK_OK
}

#[no_mangle]
pub extern "system" fn Java_com_tankvex_sim_NativeTankSim_nativeGetMapDims(
    env: JNIEnv,
    _cls: JClass,
    handle: jlong,
    out_dims: JIntArray,
) -> jint {
    if handle == 0 {
        return -1;
    }
    let mut w_mm = 0i32;
    let mut h_mm = 0i32;
    let mut gw = 0u32;
    let mut gh = 0u32;
    let rc = unsafe {
        tank_env_get_map_info(
            handle as *const TankEnvHandle,
            &mut w_mm,
            &mut h_mm,
            &mut gw,
            &mut gh,
        )
    };
    if rc != TANK_OK {
        return rc;
    }
    let vals = [w_mm, h_mm, gw as i32, gh as i32];
    if env.set_int_array_region(&out_dims, 0, &vals).is_err() {
        return -3;
    }
    TANK_OK
}

#[no_mangle]
pub extern "system" fn Java_com_tankvex_sim_NativeTankSim_nativeCopyMapCells(
    env: JNIEnv,
    _cls: JClass,
    handle: jlong,
    out_cells: JByteArray,
) -> jint {
    if handle == 0 {
        return -1;
    }
    let len = match env.get_array_length(&out_cells) {
        Ok(n) if n > 0 => n as usize,
        _ => return -3,
    };
    let mut buf = vec![0u8; len];
    let rc = unsafe {
        tank_env_copy_map_cells(handle as *const TankEnvHandle, buf.as_mut_ptr(), buf.len())
    };
    if rc != TANK_OK {
        return rc;
    }
    let signed: &[i8] = unsafe { std::slice::from_raw_parts(buf.as_ptr() as *const i8, buf.len()) };
    if env.set_byte_array_region(&out_cells, 0, signed).is_err() {
        return -3;
    }
    TANK_OK
}

#[no_mangle]
pub extern "system" fn Java_com_tankvex_sim_NativeTankSim_nativePaintCircle(
    _env: JNIEnv,
    _cls: JClass,
    handle: jlong,
    cx_mm: jint,
    cy_mm: jint,
    radius_mm: jint,
    flag: jint,
    clear: jboolean,
) -> jint {
    if handle == 0 {
        return -1;
    }
    unsafe {
        tank_env_paint_circle(
            handle as *mut TankEnvHandle,
            cx_mm,
            cy_mm,
            radius_mm,
            (flag & 0xFF) as u8,
            if clear != 0 { 1 } else { 0 },
        )
    }
}

#[no_mangle]
pub extern "system" fn Java_com_tankvex_sim_NativeTankSim_nativeStepSandbox(
    env: JNIEnv,
    _cls: JClass,
    handle: jlong,
    ticks: jint,
    personality_mode: jint,
    out_info: JIntArray,
) -> jint {
    if handle == 0 {
        return -1;
    }
    let mut info = TankStepInfo::default();
    let rc = unsafe {
        tank_env_step_sandbox(
            handle as *mut TankEnvHandle,
            ticks.clamp(1, 60) as u32,
            personality_mode.max(0) as u32,
            &mut info,
        )
    };
    if rc != TANK_OK {
        return rc;
    }
    let vals = [
        info.tick as i32,
        info.active_tanks as i32,
        info.done as i32,
        info.winner as i32,
        info.team0_alive as i32,
        info.team1_alive as i32,
    ];
    if env.set_int_array_region(&out_info, 0, &vals).is_err() {
        return -3;
    }
    TANK_OK
}

#[no_mangle]
pub extern "system" fn Java_com_tankvex_sim_NativeTankSim_nativeGetRenderState(
    env: JNIEnv,
    _cls: JClass,
    handle: jlong,
    out_tanks: JFloatArray,
    out_projs: JFloatArray,
    out_events: JFloatArray,
    out_counts: JIntArray,
) -> jint {
    if handle == 0 {
        return -1;
    }
    let mut tanks_buf = [0.0f32; MAX_TANKS * TANK_RENDER_STRIDE];
    let mut projs_buf = [0.0f32; MAX_PROJECTILES * TANK_PROJ_STRIDE];
    let mut events_buf = [0.0f32; TANK_MAX_RENDER_EVENTS * TANK_EVENT_STRIDE];
    let mut proj_cnt = 0u32;
    let mut ev_cnt = 0u32;
    let mut info = TankStepInfo::default();

    let rc = unsafe {
        tank_env_get_render_state(
            handle as *const TankEnvHandle,
            tanks_buf.as_mut_ptr(),
            tanks_buf.len(),
            projs_buf.as_mut_ptr(),
            projs_buf.len(),
            &mut proj_cnt,
            events_buf.as_mut_ptr(),
            events_buf.len(),
            &mut ev_cnt,
            &mut info,
        )
    };
    if rc != TANK_OK {
        return rc;
    }
    let active = (info.active_tanks as usize).min(MAX_TANKS);
    let p_len = (proj_cnt as usize).min(MAX_PROJECTILES) * TANK_PROJ_STRIDE;
    let e_len = (ev_cnt as usize).min(TANK_MAX_RENDER_EVENTS) * TANK_EVENT_STRIDE;

    if env
        .set_float_array_region(&out_tanks, 0, &tanks_buf[..active * TANK_RENDER_STRIDE])
        .is_err()
    {
        return -3;
    }
    if p_len > 0
        && env
            .set_float_array_region(&out_projs, 0, &projs_buf[..p_len])
            .is_err()
    {
        return -3;
    }
    if e_len > 0
        && env
            .set_float_array_region(&out_events, 0, &events_buf[..e_len])
            .is_err()
    {
        return -3;
    }
    let counts = [
        active as i32,
        proj_cnt as i32,
        ev_cnt as i32,
        info.tick as i32,
        info.team0_alive as i32,
        info.team1_alive as i32,
        info.done as i32,
        info.winner as i32,
    ];
    if env.set_int_array_region(&out_counts, 0, &counts).is_err() {
        return -3;
    }
    TANK_OK
}

#[no_mangle]
pub extern "system" fn Java_com_tankvex_sim_NativeTankSim_nativeResetSized(
    _env: JNIEnv,
    _cls: JClass,
    handle: jlong,
    seed: jlong,
    map_id: jint,
    map_size_mm: jint,
    comp_mode: jint,
    n_per_team: jint,
) -> jint {
    if handle == 0 {
        return -1;
    }
    let mut info = TankStepInfo::default();
    let n_u = n_per_team.clamp(1, (MAX_TANKS / 2) as i32) as u32;
    unsafe {
        tank_env_reset_sized(
            handle as *mut TankEnvHandle,
            seed as u64,
            map_id.clamp(0, 3) as u32,
            map_size_mm,
            comp_mode.max(0) as u32,
            n_u,
            &mut info,
        )
    }
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "system" fn Java_com_tankvex_sim_NativeTankSim_nativeGetActorObs(
    env: JNIEnv,
    _cls: JClass,
    handle: jlong,
    out_self: JFloatArray,
    out_terrain: JFloatArray,
    out_ally: JFloatArray,
    out_ally_mask: JFloatArray,
    out_enemy: JFloatArray,
    out_enemy_mask: JFloatArray,
    out_global: JFloatArray,
    out_action_masks: JByteArray,
) -> jint {
    if handle == 0 {
        return -1;
    }
    let env_h = unsafe { &mut *(handle as *mut TankEnvHandle) };
    let active = env_h.state.active_tanks.min(MAX_TANKS);
    if active == 0 {
        return TANK_OK;
    }
    let mut buf_self = vec![0.0f32; active * SELF_DIM];
    let mut buf_terrain = vec![0.0f32; active * TERRAIN_DIM];
    let mut buf_ally = vec![0.0f32; active * MAX_ALLY_SLOTS * ALLY_TOKEN_DIM];
    let mut buf_ally_mask = vec![0.0f32; active * MAX_ALLY_SLOTS];
    let mut buf_enemy = vec![0.0f32; active * MAX_ENEMY_SLOTS * ENEMY_TOKEN_DIM];
    let mut buf_enemy_mask = vec![0.0f32; active * MAX_ENEMY_SLOTS];
    let mut buf_global = vec![0.0f32; active * GLOBAL_DIM];
    let mut buf_act_masks = vec![0u8; active * TANK_ACTION_MASK_DIM];

    let rc = unsafe {
        tank_env_get_actor_obs(
            handle as *mut TankEnvHandle,
            buf_self.as_mut_ptr(),
            buf_self.len(),
            buf_terrain.as_mut_ptr(),
            buf_terrain.len(),
            buf_ally.as_mut_ptr(),
            buf_ally.len(),
            buf_ally_mask.as_mut_ptr(),
            buf_ally_mask.len(),
            buf_enemy.as_mut_ptr(),
            buf_enemy.len(),
            buf_enemy_mask.as_mut_ptr(),
            buf_enemy_mask.len(),
            buf_global.as_mut_ptr(),
            buf_global.len(),
            buf_act_masks.as_mut_ptr(),
            buf_act_masks.len(),
        )
    };
    if rc != TANK_OK {
        return rc;
    }

    if env.set_float_array_region(&out_self, 0, &buf_self).is_err()
        || env
            .set_float_array_region(&out_terrain, 0, &buf_terrain)
            .is_err()
        || env.set_float_array_region(&out_ally, 0, &buf_ally).is_err()
        || env
            .set_float_array_region(&out_ally_mask, 0, &buf_ally_mask)
            .is_err()
        || env
            .set_float_array_region(&out_enemy, 0, &buf_enemy)
            .is_err()
        || env
            .set_float_array_region(&out_enemy_mask, 0, &buf_enemy_mask)
            .is_err()
        || env
            .set_float_array_region(&out_global, 0, &buf_global)
            .is_err()
    {
        return -3;
    }
    let signed_masks: &[i8] = unsafe {
        std::slice::from_raw_parts(buf_act_masks.as_ptr() as *const i8, buf_act_masks.len())
    };
    if env
        .set_byte_array_region(&out_action_masks, 0, signed_masks)
        .is_err()
    {
        return -3;
    }
    active as jint
}

#[no_mangle]
pub extern "system" fn Java_com_tankvex_sim_NativeTankSim_nativeStepSandboxActions(
    env: JNIEnv,
    _cls: JClass,
    handle: jlong,
    actions: JByteArray,
    ticks: jint,
    out_info: JIntArray,
) -> jint {
    if handle == 0 {
        return -1;
    }
    let len = match env.get_array_length(&actions) {
        Ok(n) if n > 0 => n as usize,
        _ => return -3,
    };
    let mut signed = vec![0i8; len];
    if env.get_byte_array_region(&actions, 0, &mut signed).is_err() {
        return -3;
    }
    let unsigned: &[u8] =
        unsafe { std::slice::from_raw_parts(signed.as_ptr() as *const u8, signed.len()) };
    let mut info = TankStepInfo::default();
    let rc = unsafe {
        tank_env_step_sandbox_actions(
            handle as *mut TankEnvHandle,
            unsigned.as_ptr(),
            unsigned.len(),
            ticks.clamp(1, 60) as u32,
            &mut info,
        )
    };
    if rc != TANK_OK {
        return rc;
    }
    let vals = [
        info.tick as i32,
        info.active_tanks as i32,
        info.done as i32,
        info.winner as i32,
        info.team0_alive as i32,
        info.team1_alive as i32,
    ];
    if env.set_int_array_region(&out_info, 0, &vals).is_err() {
        return -3;
    }
    TANK_OK
}
