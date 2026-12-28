//! Deterministic Map JSON loader, dynamic multi-size terrain grid, sandbox brush,
//! procedural map generator, and M1 map validator.

use crate::rng::Xoshiro256StarStar;
use serde::Deserialize;
use std::collections::VecDeque;

pub const DEFAULT_MAP_WIDTH_MM: i32 = 1_500_000;
pub const DEFAULT_MAP_HEIGHT_MM: i32 = 1_500_000;
pub const MIN_MAP_SIZE_MM: i32 = 1_000_000;
pub const MAX_MAP_SIZE_MM: i32 = 5_000_000;
pub const CELL_SIZE_MM: i32 = 5_000;

pub const CELL_BLOCKER: u8 = 1 << 0;
pub const CELL_COVER: u8 = 1 << 1;
pub const CELL_FOREST: u8 = 1 << 2;
pub const CELL_RIDGE: u8 = 1 << 3;

#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
pub struct SpawnSpec {
    pub team: u8,
    pub slot: u8,
    pub x_mm: i32,
    pub y_mm: i32,
    pub heading_brads: u16,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
pub struct RectZone {
    pub x_mm: i32,
    pub y_mm: i32,
    pub w_mm: i32,
    pub h_mm: i32,
    pub kind: String,
}

#[derive(Clone, Debug, Deserialize)]
pub struct MapJson {
    pub map_id: String,
    pub map_version: u32,
    pub width_mm: i32,
    pub height_mm: i32,
    pub cell_size_mm: i32,
    pub grid_w: usize,
    pub grid_h: usize,
    pub symmetry: String,
    pub spawns: Vec<SpawnSpec>,
    pub obstacles: Vec<RectZone>,
    pub cover: Vec<RectZone>,
    pub forest: Vec<RectZone>,
    pub ridge: Vec<RectZone>,
    pub content_hash: String,
}

#[derive(Clone, Debug)]
pub struct MapGrid {
    pub map_id: String,
    pub map_version: u32,
    pub width_mm: i32,
    pub height_mm: i32,
    pub grid_w: usize,
    pub grid_h: usize,
    pub cells: Vec<u8>,
    pub spawns: Vec<SpawnSpec>,
}

fn snap_cell_mm(val: i32) -> i32 {
    (val / CELL_SIZE_MM) * CELL_SIZE_MM
}

fn build_3platoon_spawns(size_mm: i32) -> Vec<SpawnSpec> {
    let s = size_mm as i64;
    // 5 rows per team safely behind the 25.5% spawn screen and clear of the 30m map edge.
    // On 1500m: y = 255m, 210m, 165m, 120m, 75m (45m row spacing).
    let y_front = snap_cell_mm(((s * 170) / 1_000) as i32).max(165_000);
    let row_step = snap_cell_mm(((s * 30) / 1_000) as i32).max(30_000);
    let rows: [i32; 5] = [
        y_front,
        snap_cell_mm(y_front - row_step).max(135_000),
        snap_cell_mm(y_front - row_step * 2).max(105_000),
        snap_cell_mm(y_front - row_step * 3).max(75_000),
        snap_cell_mm(y_front - row_step * 4).max(45_000),
    ];

    // Left platoon (4 cols/row), Center platoon (3 cols/row), Right platoon (4 cols/row)
    // All columns lie strictly behind the rot180 spawn screens / central ruin.
    let left_x_pct: [i64; 4] = [110, 160, 210, 260];
    let center_x_pct: [i64; 3] = [440, 500, 560];
    let right_x_pct: [i64; 4] = [740, 790, 840, 890];

    let mut left_pts = Vec::with_capacity(20);
    let mut center_pts = Vec::with_capacity(15);
    let mut right_pts = Vec::with_capacity(20);
    for (r_idx, &y) in rows.iter().enumerate() {
        let stagger: i64 = if r_idx % 2 == 1 { 12 } else { 0 };
        for &xp in &left_x_pct {
            left_pts.push((snap_cell_mm(((s * (xp + stagger)) / 1_000) as i32), y));
        }
        for &xp in &center_x_pct {
            center_pts.push((snap_cell_mm(((s * xp) / 1_000) as i32), y));
        }
        for &xp in &right_x_pct {
            right_pts.push((snap_cell_mm(((s * (xp - stagger)) / 1_000) as i32), y));
        }
    }

    // Interleave slots 0..49 across Center, Left, Right from front to back
    // so 10v10, 20v20, 30v30, and 50v50 all deploy evenly across 3 platoons.
    let mut team0_pts = Vec::with_capacity(50);
    let (mut li, mut ci, mut ri) = (0usize, 0usize, 0usize);
    while team0_pts.len() < 50 {
        if ci < center_pts.len() {
            team0_pts.push(center_pts[ci]);
            ci += 1;
        }
        if li < left_pts.len() && team0_pts.len() < 50 {
            team0_pts.push(left_pts[li]);
            li += 1;
        }
        if ri < right_pts.len() && team0_pts.len() < 50 {
            team0_pts.push(right_pts[ri]);
            ri += 1;
        }
    }

    let mut spawns = Vec::with_capacity(100);
    for (slot, &(x, y)) in team0_pts.iter().enumerate() {
        spawns.push(SpawnSpec {
            team: 0,
            slot: slot as u8,
            x_mm: x,
            y_mm: y,
            heading_brads: 16_384,
        });
    }
    for (slot, &(x, y)) in team0_pts.iter().enumerate() {
        spawns.push(SpawnSpec {
            team: 1,
            slot: slot as u8,
            x_mm: size_mm - x,
            y_mm: size_mm - y,
            heading_brads: 49_152,
        });
    }
    spawns
}

fn push_rot180_pair(
    zones: &mut Vec<RectZone>,
    size_mm: i32,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    kind: &str,
) {
    let rx = size_mm - (x + w);
    let ry = size_mm - (y + h);
    zones.push(RectZone {
        x_mm: x,
        y_mm: y,
        w_mm: w,
        h_mm: h,
        kind: kind.to_string(),
    });
    if rx != x || ry != y {
        zones.push(RectZone {
            x_mm: rx,
            y_mm: ry,
            w_mm: w,
            h_mm: h,
            kind: kind.to_string(),
        });
    }
}

fn rect_near_spawns(spawns: &[SpawnSpec], x: i32, y: i32, w: i32, h: i32, margin: i32) -> bool {
    let x0 = x - margin;
    let y0 = y - margin;
    let x1 = x + w + margin;
    let y1 = y + h + margin;
    spawns
        .iter()
        .any(|s| s.x_mm >= x0 && s.x_mm <= x1 && s.y_mm >= y0 && s.y_mm <= y1)
}

impl MapGrid {
    pub fn from_json_str(raw: &str) -> Result<Self, String> {
        let parsed: MapJson = serde_json::from_str(raw).map_err(|e| e.to_string())?;
        Self::validate_and_build(&parsed)
    }

    pub fn validate_and_build(m: &MapJson) -> Result<Self, String> {
        if m.width_mm != m.height_mm || !(MIN_MAP_SIZE_MM..=MAX_MAP_SIZE_MM).contains(&m.width_mm) {
            return Err(format!(
                "Map must be square within {}..={} mm, got {}x{}",
                MIN_MAP_SIZE_MM, MAX_MAP_SIZE_MM, m.width_mm, m.height_mm
            ));
        }
        if m.cell_size_mm != CELL_SIZE_MM || m.width_mm % CELL_SIZE_MM != 0 {
            return Err("Cell size must be 5000 mm and evenly divide map dimensions".into());
        }
        let expected_grid = (m.width_mm / CELL_SIZE_MM) as usize;
        if m.grid_w != expected_grid || m.grid_h != expected_grid {
            return Err(format!(
                "Grid must be {}x{} at 5000 mm/cell, got {}x{}",
                expected_grid, expected_grid, m.grid_w, m.grid_h
            ));
        }
        if m.symmetry != "rot180" {
            return Err("Map symmetry must be rot180".into());
        }

        // Verify rot180 symmetry for all zones
        for list in [&m.obstacles, &m.cover, &m.forest, &m.ridge] {
            for r in list {
                let rx = m.width_mm - (r.x_mm + r.w_mm);
                let ry = m.height_mm - (r.y_mm + r.h_mm);
                let found = list.iter().any(|o| {
                    o.x_mm == rx
                        && o.y_mm == ry
                        && o.w_mm == r.w_mm
                        && o.h_mm == r.h_mm
                        && o.kind == r.kind
                });
                if !found {
                    return Err(format!("rot180 symmetry violation on zone {}", r.kind));
                }
            }
        }

        let grid_w = m.grid_w;
        let grid_h = m.grid_h;
        let mut cells = vec![0u8; grid_w * grid_h];
        let mut stamp = |zones: &[RectZone], flag: u8| {
            for z in zones {
                let gx0 = (z.x_mm / CELL_SIZE_MM).clamp(0, grid_w as i32) as usize;
                let gy0 = (z.y_mm / CELL_SIZE_MM).clamp(0, grid_h as i32) as usize;
                let gx1 = ((z.x_mm + z.w_mm + CELL_SIZE_MM - 1) / CELL_SIZE_MM)
                    .clamp(0, grid_w as i32) as usize;
                let gy1 = ((z.y_mm + z.h_mm + CELL_SIZE_MM - 1) / CELL_SIZE_MM)
                    .clamp(0, grid_h as i32) as usize;
                for gy in gy0..gy1 {
                    for gx in gx0..gx1 {
                        cells[gy * grid_w + gx] |= flag;
                    }
                }
            }
        };
        stamp(&m.obstacles, CELL_BLOCKER);
        stamp(&m.cover, CELL_COVER);
        stamp(&m.forest, CELL_FOREST);
        stamp(&m.ridge, CELL_RIDGE);

        let grid = Self {
            map_id: m.map_id.clone(),
            map_version: m.map_version,
            width_mm: m.width_mm,
            height_mm: m.height_mm,
            grid_w,
            grid_h,
            cells,
            spawns: m.spawns.clone(),
        };

        // Check spawn validity, LOS blocked, and >= 10m (2x2 cell) nav connectivity
        let t0: Vec<&SpawnSpec> = m.spawns.iter().filter(|s| s.team == 0).collect();
        let t1: Vec<&SpawnSpec> = m.spawns.iter().filter(|s| s.team == 1).collect();
        if t0.is_empty() || t0.len() != t1.len() {
            return Err("Teams must have equal non-empty spawns".into());
        }
        for s in &m.spawns {
            let gx = (s.x_mm / CELL_SIZE_MM).clamp(0, (grid_w - 1) as i32) as usize;
            let gy = (s.y_mm / CELL_SIZE_MM).clamp(0, (grid_h - 1) as i32) as usize;
            if grid.is_blocked_cell(gx, gy) {
                return Err(format!("Spawn ({}, {}) overlaps obstacle", s.team, s.slot));
            }
        }
        for a in &t0 {
            for b in &t1 {
                if grid.has_clear_los_mm(a.x_mm, a.y_mm, b.x_mm, b.y_mm) {
                    return Err("Opposing spawns must not have clear LOS".into());
                }
            }
        }
        if !grid.connected_10m_corridor(t0[0].x_mm, t0[0].y_mm, t1[0].x_mm, t1[0].y_mm) {
            return Err("Spawns are not connected by >= 10m corridor".into());
        }

        Ok(grid)
    }

    /// Zero-GC Sandbox brush helper for WorldBox-style live terrain painting.
    pub fn paint_circle_mm(
        &mut self,
        cx_mm: i32,
        cy_mm: i32,
        radius_mm: i32,
        flag: u8,
        clear: bool,
    ) {
        if radius_mm <= 0 || self.grid_w == 0 || self.grid_h == 0 {
            return;
        }
        let r = radius_mm as i64;
        let r_sq = r * r;
        let cx = cx_mm as i64;
        let cy = cy_mm as i64;
        let gx0 = ((cx_mm - radius_mm) / CELL_SIZE_MM).clamp(0, (self.grid_w - 1) as i32) as usize;
        let gy0 = ((cy_mm - radius_mm) / CELL_SIZE_MM).clamp(0, (self.grid_h - 1) as i32) as usize;
        let gx1 = ((cx_mm + radius_mm) / CELL_SIZE_MM).clamp(0, (self.grid_w - 1) as i32) as usize;
        let gy1 = ((cy_mm + radius_mm) / CELL_SIZE_MM).clamp(0, (self.grid_h - 1) as i32) as usize;
        for gy in gy0..=gy1 {
            let cell_cy = (gy as i64) * (CELL_SIZE_MM as i64) + (CELL_SIZE_MM as i64 / 2);
            let dy = cell_cy - cy;
            let dy_sq = dy * dy;
            let row = gy * self.grid_w;
            for gx in gx0..=gx1 {
                let cell_cx = (gx as i64) * (CELL_SIZE_MM as i64) + (CELL_SIZE_MM as i64 / 2);
                let dx = cell_cx - cx;
                if dx * dx + dy_sq <= r_sq {
                    if clear {
                        self.cells[row + gx] &= !flag;
                    } else {
                        self.cells[row + gx] |= flag;
                    }
                }
            }
        }
    }

    /// Deterministic rot180-symmetric procedural map generator (`map_id = 3`).
    pub fn generate_procedural(seed: u64, width_mm: i32, height_mm: i32) -> Self {
        let raw_size = width_mm
            .max(height_mm)
            .clamp(MIN_MAP_SIZE_MM, MAX_MAP_SIZE_MM);
        let size_mm = snap_cell_mm(raw_size).max(MIN_MAP_SIZE_MM);
        let grid_n = (size_mm / CELL_SIZE_MM) as usize;
        let spawns = build_3platoon_spawns(size_mm);

        let build_base_screens = |obs: &mut Vec<RectZone>| {
            let s = size_mm as i64;
            // Central blocker + symmetric spawn-screen blockers leaving wide >100m flank corridors
            let cw = snap_cell_mm(((s * 240) / 1_000) as i32).max(40_000);
            let ch = snap_cell_mm(((s * 45) / 1_000) as i32).max(20_000);
            let cx = snap_cell_mm((size_mm - cw) / 2);
            let cy = snap_cell_mm((size_mm - ch) / 2);
            push_rot180_pair(obs, size_mm, cx, cy, cw, ch, "proc_central_ruin");

            // Left & right spawn screens on Team 0 side (mirrored automatically to Team 1 side)
            let sw = snap_cell_mm(((s * 340) / 1_000) as i32).max(60_000);
            let sh = snap_cell_mm(((s * 30) / 1_000) as i32).max(15_000);
            let sy = snap_cell_mm(((s * 255) / 1_000) as i32);
            let lx = snap_cell_mm(((s * 80) / 1_000) as i32);
            let rx = snap_cell_mm(((s * 580) / 1_000) as i32);
            push_rot180_pair(obs, size_mm, lx, sy, sw, sh, "proc_spawn_screen_l");
            push_rot180_pair(obs, size_mm, rx, sy, sw, sh, "proc_spawn_screen_r");
        };

        let mut rng = Xoshiro256StarStar::from_seed(seed ^ 0x5052_4f43_4d41_5033);
        let s = size_mm as i64;
        let spawn_margin = 65_000;

        for _attempt in 0..16 {
            let mut obstacles = Vec::new();
            let mut cover = Vec::new();
            let mut forest = Vec::new();
            let mut ridge = Vec::new();
            build_base_screens(&mut obstacles);

            let rand_mm = |rng: &mut Xoshiro256StarStar, lo_pct: i64, hi_pct: i64| -> i32 {
                let lo = ((s * lo_pct) / 1_000) as i32;
                let hi = ((s * hi_pct) / 1_000) as i32;
                let span = (hi - lo).max(CELL_SIZE_MM) as u64;
                snap_cell_mm(lo + (rng.next_u64() % span) as i32)
            };

            // 4 symmetric obstacle pairs in mid-field
            for _ in 0..4 {
                let w = rand_mm(&mut rng, 30, 65).max(20_000);
                let h = rand_mm(&mut rng, 30, 65).max(20_000);
                let x = rand_mm(&mut rng, 100, 820)
                    .min(size_mm - 90_000 - w)
                    .max(90_000);
                let y = rand_mm(&mut rng, 280, 480)
                    .min(size_mm / 2 - h)
                    .max(220_000);
                if !rect_near_spawns(&spawns, x, y, w, h, spawn_margin) {
                    push_rot180_pair(&mut obstacles, size_mm, x, y, w, h, "proc_boulder");
                }
            }
            // 5 symmetric cover wall pairs
            for _ in 0..5 {
                let w = rand_mm(&mut rng, 20, 50).max(15_000);
                let h = rand_mm(&mut rng, 20, 45).max(15_000);
                let x = rand_mm(&mut rng, 80, 860)
                    .min(size_mm - 70_000 - w)
                    .max(70_000);
                let y = rand_mm(&mut rng, 220, 490)
                    .min(size_mm / 2 - h)
                    .max(190_000);
                push_rot180_pair(&mut cover, size_mm, x, y, w, h, "proc_cover");
            }
            // 3 symmetric dense forest pairs
            for _ in 0..3 {
                let w = rand_mm(&mut rng, 70, 140).max(40_000);
                let h = rand_mm(&mut rng, 70, 140).max(40_000);
                let x = rand_mm(&mut rng, 70, 780)
                    .min(size_mm - 60_000 - w)
                    .max(60_000);
                let y = rand_mm(&mut rng, 190, 450)
                    .min(size_mm / 2 - h)
                    .max(170_000);
                push_rot180_pair(&mut forest, size_mm, x, y, w, h, "proc_forest");
            }
            // 2 symmetric ridge pairs
            for _ in 0..2 {
                let w = rand_mm(&mut rng, 80, 130).max(45_000);
                let h = rand_mm(&mut rng, 80, 130).max(45_000);
                let x = rand_mm(&mut rng, 90, 780)
                    .min(size_mm - 70_000 - w)
                    .max(70_000);
                let y = rand_mm(&mut rng, 240, 440)
                    .min(size_mm / 2 - h)
                    .max(200_000);
                push_rot180_pair(&mut ridge, size_mm, x, y, w, h, "proc_ridge");
            }

            let candidate = MapJson {
                map_id: format!("procedural_{}_{}", size_mm / 1_000, seed),
                map_version: 2,
                width_mm: size_mm,
                height_mm: size_mm,
                cell_size_mm: CELL_SIZE_MM,
                grid_w: grid_n,
                grid_h: grid_n,
                symmetry: "rot180".to_string(),
                spawns: spawns.clone(),
                obstacles,
                cover,
                forest,
                ridge,
                content_hash: String::new(),
            };
            if let Ok(grid) = Self::validate_and_build(&candidate) {
                return grid;
            }
        }

        // Guaranteed-valid deterministic fallback layout
        let mut fallback_obs = Vec::new();
        build_base_screens(&mut fallback_obs);
        let fallback = MapJson {
            map_id: format!("procedural_fallback_{}_{}", size_mm / 1_000, seed),
            map_version: 2,
            width_mm: size_mm,
            height_mm: size_mm,
            cell_size_mm: CELL_SIZE_MM,
            grid_w: grid_n,
            grid_h: grid_n,
            symmetry: "rot180".to_string(),
            spawns,
            obstacles: fallback_obs,
            cover: Vec::new(),
            forest: Vec::new(),
            ridge: Vec::new(),
            content_hash: String::new(),
        };
        Self::validate_and_build(&fallback).expect("fallback procedural map must be valid")
    }

    #[inline]
    pub fn cell_flags(&self, gx: usize, gy: usize) -> u8 {
        self.cells[gy * self.grid_w + gx]
    }

    #[inline]
    pub fn is_blocked_cell(&self, gx: usize, gy: usize) -> bool {
        (self.cell_flags(gx, gy) & CELL_BLOCKER) != 0
    }

    /// Deterministic integer raycast LOS check across 5 m cells.
    pub fn has_clear_los_mm(&self, x0: i32, y0: i32, x1: i32, y1: i32) -> bool {
        let max_delta = (x1 as i64 - x0 as i64)
            .abs()
            .max((y1 as i64 - y0 as i64).abs());
        let steps = (max_delta / 2_500).max(1);
        let max_gx = (self.grid_w - 1) as i64;
        let max_gy = (self.grid_h - 1) as i64;
        for i in 0..=steps {
            let x = (x0 as i64) + ((x1 as i64 - x0 as i64) * i) / steps;
            let y = (y0 as i64) + ((y1 as i64 - y0 as i64) * i) / steps;
            let gx = (x / CELL_SIZE_MM as i64).clamp(0, max_gx) as usize;
            let gy = (y / CELL_SIZE_MM as i64).clamp(0, max_gy) as usize;
            if self.is_blocked_cell(gx, gy) {
                return false;
            }
        }
        true
    }

    pub fn connected_10m_corridor(&self, x0: i32, y0: i32, x1: i32, y1: i32) -> bool {
        let grid_w = self.grid_w;
        let grid_h = self.grid_h;
        let passable_2x2 = |gx: usize, gy: usize| -> bool {
            gx + 1 < grid_w
                && gy + 1 < grid_h
                && !self.is_blocked_cell(gx, gy)
                && !self.is_blocked_cell(gx + 1, gy)
                && !self.is_blocked_cell(gx, gy + 1)
                && !self.is_blocked_cell(gx + 1, gy + 1)
        };
        let sx = (x0 / CELL_SIZE_MM).clamp(0, (grid_w - 2) as i32) as usize;
        let sy = (y0 / CELL_SIZE_MM).clamp(0, (grid_h - 2) as i32) as usize;
        let tx = (x1 / CELL_SIZE_MM).clamp(0, (grid_w - 2) as i32) as usize;
        let ty = (y1 / CELL_SIZE_MM).clamp(0, (grid_h - 2) as i32) as usize;
        if !passable_2x2(sx, sy) || !passable_2x2(tx, ty) {
            return false;
        }
        let mut visited = vec![false; grid_w * grid_h];
        let mut q = VecDeque::new();
        visited[sy * grid_w + sx] = true;
        q.push_back((sx, sy));
        while let Some((cx, cy)) = q.pop_front() {
            if cx == tx && cy == ty {
                return true;
            }
            for (dx, dy) in [(1isize, 0isize), (-1, 0), (0, 1), (0, -1)] {
                let nx = cx as isize + dx;
                let ny = cy as isize + dy;
                if nx >= 0 && ny >= 0 {
                    let (ux, uy) = (nx as usize, ny as usize);
                    if ux + 1 < grid_w
                        && uy + 1 < grid_h
                        && !visited[uy * grid_w + ux]
                        && passable_2x2(ux, uy)
                    {
                        visited[uy * grid_w + ux] = true;
                        q.push_back((ux, uy));
                    }
                }
            }
        }
        false
    }

    /// Deterministic integer swept-segment vs terrain blocker raycast.
    /// Returns earliest Q15 hit fraction along (x0,y0)->(x1,y1) in [0..=32768], or None if clear.
    pub fn swept_segment_first_blocker_t_q15(
        &self,
        x0: i64,
        y0: i64,
        x1: i64,
        y1: i64,
    ) -> Option<i64> {
        let max_delta = (x1 - x0).abs().max((y1 - y0).abs());
        let steps = (max_delta / 1_000).max(1);
        let max_gx = (self.grid_w - 1) as i64;
        let max_gy = (self.grid_h - 1) as i64;
        for i in 0..=steps {
            let x = x0 + ((x1 - x0) * i) / steps;
            let y = y0 + ((y1 - y0) * i) / steps;
            if x < 0 || x >= self.width_mm as i64 || y < 0 || y >= self.height_mm as i64 {
                return Some((i * 32_768) / steps);
            }
            let gx = (x / CELL_SIZE_MM as i64).clamp(0, max_gx) as usize;
            let gy = (y / CELL_SIZE_MM as i64).clamp(0, max_gy) as usize;
            if self.is_blocked_cell(gx, gy) {
                return Some((i * 32_768) / steps);
            }
        }
        None
    }

    /// Shared deterministic spawn helper reading `self.spawns` (sorted by slot) for both teams.
    pub fn spawn_teams<F>(
        &self,
        state: &mut crate::state::WorldState,
        n_per_team: usize,
        mut class_for: F,
    ) where
        F: FnMut(usize) -> crate::class_table::TankClass,
    {
        let mut t0: Vec<&SpawnSpec> = self.spawns.iter().filter(|s| s.team == 0).collect();
        let mut t1: Vec<&SpawnSpec> = self.spawns.iter().filter(|s| s.team == 1).collect();
        t0.sort_by_key(|s| s.slot);
        t1.sort_by_key(|s| s.slot);
        for i in 0..n_per_team {
            let cls = class_for(i);
            let s0 = t0[i % t0.len()];
            let s1 = t1[i % t1.len()];
            state.spawn_tank(0, cls, s0.x_mm, s0.y_mm, s0.heading_brads);
            state.spawn_tank(1, cls, s1.x_mm, s1.y_mm, s1.heading_brads);
        }
    }
}
