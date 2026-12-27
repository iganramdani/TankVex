//! Fixed-capacity 128-slot priority EventRing (Zero-GC, Auto-Director interest events).

pub const EVENT_RING_CAP: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum EventKind {
    None = 0,
    DustCosmetic = 1,
    FirstContact = 2,
    Ricochet = 3,
    NonPenetration = 4,
    Penetration = 5,
    FlankHit = 6,
    ModuleDisabled = 7,
    TankDestroyed = 8,
    FriendlyFire = 9,
    CrewKo = 10,
    AmmoRackDetonation = 11,
    FireStart = 12,
    FireBurnout = 13,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SimEvent {
    pub kind: EventKind,
    pub tick: u32,
    pub actor_id: u8,
    pub target_id: u8,
    pub value: i32,
}

impl Default for SimEvent {
    fn default() -> Self {
        Self {
            kind: EventKind::None,
            tick: 0,
            actor_id: 0,
            target_id: 0,
            value: 0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct EventRing {
    pub events: [SimEvent; EVENT_RING_CAP],
    pub len: usize,
    pub overflow_count: u64,
}

impl Default for EventRing {
    fn default() -> Self {
        Self {
            events: [SimEvent::default(); EVENT_RING_CAP],
            len: 0,
            overflow_count: 0,
        }
    }
}

impl EventRing {
    pub fn clear(&mut self) {
        self.len = 0;
    }

    pub fn as_slice(&self) -> &[SimEvent] {
        &self.events[..self.len]
    }

    pub fn push(&mut self, ev: SimEvent) {
        if self.len < EVENT_RING_CAP {
            self.events[self.len] = ev;
            self.len += 1;
            return;
        }
        // Priority eviction: evict the lowest-priority event if strictly lower than incoming.
        let mut lowest_pos: Option<usize> = None;
        let mut lowest_rank = ev.kind as u8;
        for (idx, existing) in self.events[..self.len].iter().enumerate() {
            let rank = existing.kind as u8;
            if rank < lowest_rank {
                lowest_rank = rank;
                lowest_pos = Some(idx);
            }
        }
        if let Some(pos) = lowest_pos {
            self.events[pos] = ev;
        }
        self.overflow_count += 1;
    }
}
