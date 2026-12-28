//! 5 Hz symmetric LOS geometry cache (with pair-safe cell-crossing invalidation) + asymmetric detection.

use crate::fixed::isqrt_i64;
use crate::map::{MapGrid, CELL_SIZE_MM};
use crate::state::MAX_TANKS;

pub const FIRING_REVEAL_RANGE_MM: i64 = 600_000;

#[derive(Clone, Debug)]
pub struct LosCache {
    pub geom_clear: [[bool; MAX_TANKS]; MAX_TANKS],
    pub valid: [[bool; MAX_TANKS]; MAX_TANKS],
    pub last_cell: [(u16, u16); MAX_TANKS],
}

impl Default for LosCache {
    fn default() -> Self {
        Self {
            geom_clear: [[false; MAX_TANKS]; MAX_TANKS],
            valid: [[false; MAX_TANKS]; MAX_TANKS],
            last_cell: [(u16::MAX, u16::MAX); MAX_TANKS],
        }
    }
}

impl LosCache {
    /// Updates cached grid cells for all active tanks and invalidates every pair
    /// involving any tank that crossed a 5 m cell boundary.
    pub fn sync_tank_cells(
        &mut self,
        active_tanks: usize,
        grid_w: usize,
        grid_h: usize,
        x_mm: &[i32],
        y_mm: &[i32],
    ) {
        let max_gx = grid_w.saturating_sub(1) as i32;
        let max_gy = grid_h.saturating_sub(1) as i32;
        let n = active_tanks.min(MAX_TANKS).min(x_mm.len()).min(y_mm.len());
        for i in 0..n {
            let cur = (
                (x_mm[i] / CELL_SIZE_MM).clamp(0, max_gx) as u16,
                (y_mm[i] / CELL_SIZE_MM).clamp(0, max_gy) as u16,
            );
            if cur != self.last_cell[i] {
                self.last_cell[i] = cur;
                for j in 0..MAX_TANKS {
                    self.valid[i][j] = false;
                    self.valid[j][i] = false;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn query_or_update(
        &mut self,
        map: &MapGrid,
        a: usize,
        ax: i32,
        ay: i32,
        b: usize,
        bx: i32,
        by: i32,
        force: bool,
    ) -> bool {
        if force || !self.valid[a][b] {
            let clear = map.has_clear_los_mm(ax, ay, bx, by);
            self.geom_clear[a][b] = clear;
            self.geom_clear[b][a] = clear;
            self.valid[a][b] = true;
            self.valid[b][a] = true;
        }
        self.geom_clear[a][b]
    }
}

#[inline]
pub fn distance_mm(ax: i32, ay: i32, bx: i32, by: i32) -> i64 {
    let dx = (bx as i64) - (ax as i64);
    let dy = (by as i64) - (ay as i64);
    isqrt_i64(dx * dx + dy * dy)
}
