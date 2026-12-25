//! Deterministic pseudo-random number generators for reproducible layouts.

/// SplitMix64 PRNG with full 64-bit state and strong statistical quality.
#[derive(Clone, Copy, Debug)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Create a new generator from a 64-bit seed.
    #[inline]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Generate the next 64-bit unsigned integer.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform `f64` in `[0.0, 1.0)` with 53 bits of precision.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * SCALE
    }

    /// Uniform `f64` in `[-1.0, 1.0)`.
    #[inline]
    pub fn next_signed(&mut self) -> f64 {
        self.next_f64() * 2.0 - 1.0
    }

    /// Uniform `usize` in `0..bound` (returns `0` if `bound <= 1`) using branchless Lemire scaling.
    #[inline]
    pub fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        ((u128::from(self.next_u64()) * (bound as u128)) >> 64) as usize
    }

    /// Deterministic Fisher–Yates shuffle.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        let len = slice.len();
        for i in (1..len).rev() {
            let j = self.next_usize(i + 1);
            slice.swap(i, j);
        }
    }
}

/// Mulberry32 PRNG matching the lightweight 32-bit generator used in NetworkY.
#[derive(Clone, Copy, Debug)]
pub struct Mulberry32 {
    state: u32,
}

impl Mulberry32 {
    /// Create a new generator from a 32-bit seed.
    #[inline]
    pub const fn new(seed: u32) -> Self {
        Self { state: seed }
    }

    /// Generate the next 32-bit unsigned integer.
    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        self.state = self.state.wrapping_add(0x6d2b_79f5);
        let mut t = self.state;
        t = (t ^ (t >> 15)).wrapping_mul(t | 1);
        t ^= t.wrapping_add((t ^ (t >> 7)).wrapping_mul(t | 61));
        t ^ (t >> 14)
    }

    /// Uniform `f64` in `[0.0, 1.0)`.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        f64::from(self.next_u32()) / 4_294_967_296.0
    }
}

/// Deterministic unit 2D direction associated with a single node ID.
#[inline]
pub(crate) fn deterministic_unit_2d(id: usize) -> (f64, f64) {
    let mut rng = SplitMix64::new(
        (id as u64)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ 0x243f_6a88_85a3_08d3,
    );
    let angle = rng.next_f64() * std::f64::consts::TAU;
    let (s, c) = angle.sin_cos();
    (c, s)
}

/// Deterministic unit 3D direction associated with a single node ID.
#[inline]
pub(crate) fn deterministic_unit_3d(id: usize) -> (f64, f64, f64) {
    let mut rng = SplitMix64::new(
        (id as u64)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ 0x1319_8a2e_0370_7344,
    );
    let z = rng.next_signed();
    let r = (1.0 - z * z).max(0.0).sqrt();
    let angle = rng.next_f64() * std::f64::consts::TAU;
    let (s, c) = angle.sin_cos();
    (r * c, r * s, z)
}

/// Deterministic strictly antisymmetric 2D unit direction for breaking exact point coincidences.
///
/// Guarantees `deterministic_nudge_2d(j, i) == (-nx, -ny)` for all `i != j` so equal
/// coincident bodies conserve zero net resultant force.
#[inline]
pub(crate) fn deterministic_nudge_2d(i: usize, j: usize) -> (f64, f64) {
    let (lo, hi, sign) = if i <= j {
        (i as u64, j as u64, 1.0)
    } else {
        (j as u64, i as u64, -1.0)
    };
    let mut rng = SplitMix64::new(
        lo.wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .wrapping_add(hi.wrapping_mul(0xbf58_476d_1ce4_e5b9))
            ^ 0x243f_6a88_85a3_08d3,
    );
    let angle = rng.next_f64() * std::f64::consts::TAU;
    let (s, c) = angle.sin_cos();
    (sign * c, sign * s)
}

/// Deterministic strictly antisymmetric 3D unit direction for breaking exact point coincidences.
///
/// Guarantees `deterministic_nudge_3d(j, i) == (-nx, -ny, -nz)` for all `i != j` so equal
/// coincident bodies conserve zero net resultant force.
#[inline]
pub(crate) fn deterministic_nudge_3d(i: usize, j: usize) -> (f64, f64, f64) {
    let (lo, hi, sign) = if i <= j {
        (i as u64, j as u64, 1.0)
    } else {
        (j as u64, i as u64, -1.0)
    };
    let mut rng = SplitMix64::new(
        lo.wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .wrapping_add(hi.wrapping_mul(0xbf58_476d_1ce4_e5b9))
            ^ 0x1319_8a2e_0370_7344,
    );
    let z = rng.next_signed();
    let r = (1.0 - z * z).max(0.0).sqrt();
    let angle = rng.next_f64() * std::f64::consts::TAU;
    let (s, c) = angle.sin_cos();
    (sign * r * c, sign * r * s, sign * z)
}
