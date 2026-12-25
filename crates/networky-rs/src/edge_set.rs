//! Compact open-addressed hash set of packed `u64` undirected edges
//! (`(min(u, v) << 32) | max(u, v)` with `u < v`) using Knuth Algorithm R
//! backward-shift deletion (no tombstones).

use crate::{NetworkError, pack_edge};
use NetworkError::TooLarge;

/// Shared `O(1)` simple-graph edge membership table used by generators
/// (e.g. `SmallWorld`) and batch edge-swap rewiring (`EdgeRewirer`).
pub(crate) struct EdgeSet {
    slots: Vec<u64>,
    mask: usize,
    shift: u32,
    len: usize,
}

impl EdgeSet {
    /// Sentinel value; valid canonical edges satisfy `a < b < n <= u32::MAX`,
    /// so the high 32 bits are strictly less than `u32::MAX` and `pack_edge(a, b) != u64::MAX`.
    const EMPTY: u64 = u64::MAX;

    pub(crate) fn with_capacity(min_edges: usize) -> Result<Self, NetworkError> {
        let min_cap = min_edges.checked_mul(2).ok_or(TooLarge)?;
        let cap = min_cap.checked_next_power_of_two().ok_or(TooLarge)?.max(8);
        let mut slots = Vec::new();
        slots.try_reserve_exact(cap).map_err(|_| TooLarge)?;
        slots.resize(cap, Self::EMPTY);
        Ok(Self {
            slots,
            mask: cap - 1,
            shift: 64 - cap.trailing_zeros(),
            len: 0,
        })
    }

    pub(crate) fn from_edges(edges: &[(u32, u32)]) -> Result<Self, NetworkError> {
        let mut set = Self::with_capacity(edges.len())?;
        for &(a, b) in edges {
            set.insert_within_capacity(pack_edge(a, b));
        }
        Ok(set)
    }

    #[inline]
    fn index(&self, key: u64) -> usize {
        (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> self.shift) as usize
    }

    #[inline]
    pub(crate) fn contains(&self, key: u64) -> bool {
        let mut idx = self.index(key);
        loop {
            let slot = self.slots[idx];
            if slot == key {
                return true;
            }
            if slot == Self::EMPTY {
                return false;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    /// Insert `key` when the caller knows capacity is already sufficient
    /// (e.g. fixed-edge-count swaps where removals balance insertions).
    /// Returns `true` if the key was newly inserted.
    #[inline]
    pub(crate) fn insert_within_capacity(&mut self, key: u64) -> bool {
        debug_assert!(self.len + 1 < self.slots.len());
        let mut idx = self.index(key);
        loop {
            let slot = self.slots[idx];
            if slot == Self::EMPTY {
                self.slots[idx] = key;
                self.len += 1;
                return true;
            }
            if slot == key {
                return false;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    /// Insert `key`, doubling table capacity at 50% load factor if needed.
    /// Returns `Ok(true)` if newly inserted, `Ok(false)` if already present.
    pub(crate) fn try_insert(&mut self, key: u64) -> Result<bool, NetworkError> {
        if (self.len + 1) * 2 > self.slots.len() {
            self.grow()?;
        }
        Ok(self.insert_within_capacity(key))
    }

    fn grow(&mut self) -> Result<(), NetworkError> {
        let new_cap = self.slots.len().checked_mul(2).ok_or(TooLarge)?;
        let mut new_slots = Vec::new();
        new_slots.try_reserve_exact(new_cap).map_err(|_| TooLarge)?;
        new_slots.resize(new_cap, Self::EMPTY);
        let new_mask = new_cap - 1;
        let new_shift = 64 - new_cap.trailing_zeros();
        for &entry in &self.slots {
            if entry != Self::EMPTY {
                let mut idx = (entry.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> new_shift) as usize;
                while new_slots[idx] != Self::EMPTY {
                    idx = (idx + 1) & new_mask;
                }
                new_slots[idx] = entry;
            }
        }
        self.slots = new_slots;
        self.mask = new_mask;
        self.shift = new_shift;
        Ok(())
    }

    /// Remove `key` using Knuth Algorithm R backward-shift deletion (no tombstones).
    /// Returns `true` if `key` was present.
    #[inline]
    pub(crate) fn remove(&mut self, key: u64) -> bool {
        let mut idx = self.index(key);
        loop {
            let slot = self.slots[idx];
            if slot == key {
                break;
            }
            if slot == Self::EMPTY {
                return false;
            }
            idx = (idx + 1) & self.mask;
        }
        self.len -= 1;
        let mut hole = idx;
        let mut cur = (hole + 1) & self.mask;
        loop {
            let entry = self.slots[cur];
            if entry == Self::EMPTY {
                self.slots[hole] = Self::EMPTY;
                return true;
            }
            let home = self.index(entry);
            let dist_cur = cur.wrapping_sub(home) & self.mask;
            let dist_hole = hole.wrapping_sub(home) & self.mask;
            if dist_hole < dist_cur {
                self.slots[hole] = entry;
                hole = cur;
            }
            cur = (cur + 1) & self.mask;
        }
    }
}
