//! Core geometric types, layout containers, compact graph helpers, and disconnected component packing.

use crate::rng::SplitMix64;
use networky::Network;
use std::ops::{Add, AddAssign, Mul, Sub, SubAssign};

/// A 2D Cartesian coordinate.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Point2 {
    pub x: f64,
    pub y: f64,
}

impl Point2 {
    /// Origin `(0.0, 0.0)`.
    pub const ZERO: Self = Self { x: 0.0, y: 0.0 };

    #[inline]
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }

    #[inline]
    pub fn dot(self, other: Self) -> f64 {
        self.x * other.x + self.y * other.y
    }

    #[inline]
    pub fn norm_sq(self) -> f64 {
        self.x * self.x + self.y * self.y
    }

    #[inline]
    pub fn norm(self) -> f64 {
        self.norm_sq().sqrt()
    }

    #[inline]
    pub fn distance_sq(self, other: Self) -> f64 {
        (self - other).norm_sq()
    }

    #[inline]
    pub fn distance(self, other: Self) -> f64 {
        self.distance_sq(other).sqrt()
    }
}

impl Add for Point2 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            x: self.x + rhs.x,
            y: self.y + rhs.y,
        }
    }
}

impl AddAssign for Point2 {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.x += rhs.x;
        self.y += rhs.y;
    }
}

impl Sub for Point2 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            x: self.x - rhs.x,
            y: self.y - rhs.y,
        }
    }
}

impl SubAssign for Point2 {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.x -= rhs.x;
        self.y -= rhs.y;
    }
}

impl Mul<f64> for Point2 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: f64) -> Self {
        Self {
            x: self.x * rhs,
            y: self.y * rhs,
        }
    }
}

/// A 3D Cartesian coordinate.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Point3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Point3 {
    /// Origin `(0.0, 0.0, 0.0)`.
    pub const ZERO: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };

    #[inline]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    #[inline]
    pub fn dot(self, other: Self) -> f64 {
        self.x * other.x + self.y * other.y + self.z * other.z
    }

    #[inline]
    pub fn norm_sq(self) -> f64 {
        self.x * self.x + self.y * self.y + self.z * self.z
    }

    #[inline]
    pub fn norm(self) -> f64 {
        self.norm_sq().sqrt()
    }

    #[inline]
    pub fn distance_sq(self, other: Self) -> f64 {
        (self - other).norm_sq()
    }

    #[inline]
    pub fn distance(self, other: Self) -> f64 {
        self.distance_sq(other).sqrt()
    }
}

impl Add for Point3 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            x: self.x + rhs.x,
            y: self.y + rhs.y,
            z: self.z + rhs.z,
        }
    }
}

impl AddAssign for Point3 {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.x += rhs.x;
        self.y += rhs.y;
        self.z += rhs.z;
    }
}

impl Sub for Point3 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            x: self.x - rhs.x,
            y: self.y - rhs.y,
            z: self.z - rhs.z,
        }
    }
}

impl SubAssign for Point3 {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.x -= rhs.x;
        self.y -= rhs.y;
        self.z -= rhs.z;
    }
}

impl Mul<f64> for Point3 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: f64) -> Self {
        Self {
            x: self.x * rhs,
            y: self.y * rhs,
            z: self.z * rhs,
        }
    }
}

/// Result of a 2D graph layout algorithm.
#[derive(Clone, Debug, PartialEq)]
pub struct Layout2D {
    pub coords: Vec<Point2>,
    pub iterations: usize,
    pub converged: bool,
}

impl Layout2D {
    /// Axis-aligned bounding box `([min_x, min_y], [max_x, max_y])`.
    /// Returns zeros when `coords` is empty.
    pub fn bounds(&self) -> ([f64; 2], [f64; 2]) {
        bounds_2d(&self.coords)
    }

    /// Rescale and translate coordinates to fit within `[0, width] x [0, height]`
    /// while preserving aspect ratio and centering the layout in the target box.
    pub fn normalize(&mut self, width: f64, height: f64) {
        if self.coords.is_empty() {
            return;
        }
        let ([min_x, min_y], [max_x, max_y]) = self.bounds();
        let dx = max_x - min_x;
        let dy = max_y - min_y;
        let w = width.max(0.0);
        let h = height.max(0.0);

        if dx <= 1e-15 && dy <= 1e-15 {
            let cx = 0.5 * w;
            let cy = 0.5 * h;
            for p in &mut self.coords {
                p.x = cx;
                p.y = cy;
            }
            return;
        }

        let scale = if dx <= 1e-15 {
            h / dy
        } else if dy <= 1e-15 {
            w / dx
        } else {
            (w / dx).min(h / dy)
        };

        let scaled_w = dx * scale;
        let scaled_h = dy * scale;
        let off_x = 0.5 * (w - scaled_w);
        let off_y = 0.5 * (h - scaled_h);

        for p in &mut self.coords {
            p.x = (p.x - min_x) * scale + off_x;
            p.y = (p.y - min_y) * scale + off_y;
        }
    }

    /// Flatten coordinates into `[x0, y0, x1, y1, ...]` for FFI, Wasm, or Python interop.
    pub fn as_flat_f64(&self) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.coords.len() * 2);
        for p in &self.coords {
            out.push(p.x);
            out.push(p.y);
        }
        out
    }
}

/// Result of a 3D graph layout algorithm.
#[derive(Clone, Debug, PartialEq)]
pub struct Layout3D {
    pub coords: Vec<Point3>,
    pub iterations: usize,
    pub converged: bool,
}

impl Layout3D {
    /// Axis-aligned bounding box `([min_x, min_y, min_z], [max_x, max_y, max_z])`.
    /// Returns zeros when `coords` is empty.
    pub fn bounds(&self) -> ([f64; 3], [f64; 3]) {
        bounds_3d(&self.coords)
    }

    /// Rescale and translate coordinates to fit within `[0, width] x [0, height] x [0, depth]`
    /// while preserving aspect ratio and centering the layout in the target box.
    pub fn normalize(&mut self, width: f64, height: f64, depth: f64) {
        if self.coords.is_empty() {
            return;
        }
        let ([min_x, min_y, min_z], [max_x, max_y, max_z]) = self.bounds();
        let dx = max_x - min_x;
        let dy = max_y - min_y;
        let dz = max_z - min_z;
        let w = width.max(0.0);
        let h = height.max(0.0);
        let d = depth.max(0.0);

        if dx <= 1e-15 && dy <= 1e-15 && dz <= 1e-15 {
            let (cx, cy, cz) = (0.5 * w, 0.5 * h, 0.5 * d);
            for p in &mut self.coords {
                p.x = cx;
                p.y = cy;
                p.z = cz;
            }
            return;
        }

        let mut scale = f64::INFINITY;
        if dx > 1e-15 {
            scale = scale.min(w / dx);
        }
        if dy > 1e-15 {
            scale = scale.min(h / dy);
        }
        if dz > 1e-15 {
            scale = scale.min(d / dz);
        }
        if !scale.is_finite() {
            scale = 1.0;
        }

        let off_x = 0.5 * (w - dx * scale);
        let off_y = 0.5 * (h - dy * scale);
        let off_z = 0.5 * (d - dz * scale);

        for p in &mut self.coords {
            p.x = (p.x - min_x) * scale + off_x;
            p.y = (p.y - min_y) * scale + off_y;
            p.z = (p.z - min_z) * scale + off_z;
        }
    }

    /// Flatten coordinates into `[x0, y0, z0, x1, y1, z1, ...]`.
    pub fn as_flat_f64(&self) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.coords.len() * 3);
        for p in &self.coords {
            out.push(p.x);
            out.push(p.y);
            out.push(p.z);
        }
        out
    }
}

pub(crate) fn bounds_2d(coords: &[Point2]) -> ([f64; 2], [f64; 2]) {
    if coords.is_empty() {
        return ([0.0, 0.0], [0.0, 0.0]);
    }
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for &p in coords {
        if p.x < min_x {
            min_x = p.x;
        }
        if p.y < min_y {
            min_y = p.y;
        }
        if p.x > max_x {
            max_x = p.x;
        }
        if p.y > max_y {
            max_y = p.y;
        }
    }
    ([min_x, min_y], [max_x, max_y])
}

pub(crate) fn bounds_3d(coords: &[Point3]) -> ([f64; 3], [f64; 3]) {
    if coords.is_empty() {
        return ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]);
    }
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut min_z = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut max_z = f64::NEG_INFINITY;
    for &p in coords {
        if p.x < min_x {
            min_x = p.x;
        }
        if p.y < min_y {
            min_y = p.y;
        }
        if p.z < min_z {
            min_z = p.z;
        }
        if p.x > max_x {
            max_x = p.x;
        }
        if p.y > max_y {
            max_y = p.y;
        }
        if p.z > max_z {
            max_z = p.z;
        }
    }
    ([min_x, min_y, min_z], [max_x, max_y, max_z])
}

/// Arrange disconnected components into a compact golden-ratio shelf bounding box.
///
/// Each component retains its internal relative coordinates. Components are sorted by
/// descending height and packed onto shelves targeting a golden-ratio (`~1.618:1`) aspect
/// ratio with `padding` clearance between bounding boxes, then centered around `(0, 0)`.
pub fn pack_components(coords: &mut [Point2], components: &[Vec<usize>], padding: f64) {
    if components.len() <= 1 {
        return;
    }
    let pad = padding.max(0.0);
    let min_box = if pad > 0.0 { pad * 0.5 } else { 0.5 };

    struct CompBox {
        comp_idx: usize,
        first_node: usize,
        min_x: f64,
        min_y: f64,
        w: f64,
        h: f64,
    }

    let mut boxes = Vec::with_capacity(components.len());
    let mut total_area = 0.0;
    let mut max_w = 0.0_f64;

    for (ci, comp) in components.iter().enumerate() {
        if comp.is_empty() {
            continue;
        }
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for &u in comp {
            let p = coords[u];
            min_x = min_x.min(p.x);
            min_y = min_y.min(p.y);
            max_x = max_x.max(p.x);
            max_y = max_y.max(p.y);
        }
        let w = (max_x - min_x).max(min_box);
        let h = (max_y - min_y).max(min_box);
        let first_node = *comp.iter().min().unwrap_or(&0);
        total_area += (w + pad) * (h + pad);
        max_w = max_w.max(w);
        boxes.push(CompBox {
            comp_idx: ci,
            first_node,
            min_x,
            min_y,
            w,
            h,
        });
    }

    if boxes.len() <= 1 {
        return;
    }

    // Sort tallest first (then widest, then deterministic node ID).
    boxes.sort_by(|a, b| {
        b.h.total_cmp(&a.h)
            .then_with(|| b.w.total_cmp(&a.w))
            .then_with(|| a.first_node.cmp(&b.first_node))
    });

    let golden_ratio = 0.5 * (1.0 + 5.0_f64.sqrt());
    let target_width = (total_area * golden_ratio).sqrt().max(max_w);

    let mut cur_x = 0.0;
    let mut cur_y = 0.0;
    let mut shelf_h = 0.0_f64;

    for b in &boxes {
        if cur_x > 0.0 && cur_x + b.w > target_width {
            cur_x = 0.0;
            cur_y += shelf_h + pad;
            shelf_h = 0.0;
        }
        let comp = &components[b.comp_idx];
        // Center degenerate 0-width / 0-height components inside their box.
        let mut raw_max_x = f64::NEG_INFINITY;
        let mut raw_max_y = f64::NEG_INFINITY;
        for &u in comp {
            raw_max_x = raw_max_x.max(coords[u].x);
            raw_max_y = raw_max_y.max(coords[u].y);
        }
        let extra_x = 0.5 * (b.w - (raw_max_x - b.min_x)).max(0.0);
        let extra_y = 0.5 * (b.h - (raw_max_y - b.min_y)).max(0.0);
        let dx = cur_x + extra_x - b.min_x;
        let dy = cur_y + extra_y - b.min_y;
        for &u in comp {
            coords[u].x += dx;
            coords[u].y += dy;
        }
        cur_x += b.w + pad;
        shelf_h = shelf_h.max(b.h);
    }

    // Center packed coordinates around origin.
    let ([min_x, min_y], [max_x, max_y]) = bounds_2d(coords);
    let cx = 0.5 * (min_x + max_x);
    let cy = 0.5 * (min_y + max_y);
    for p in coords.iter_mut() {
        p.x -= cx;
        p.y -= cy;
    }
}

/// Arrange disconnected 3D components into a compact 3D shelf box centered at the origin.
pub fn pack_components_3d(coords: &mut [Point3], components: &[Vec<usize>], padding: f64) {
    if components.len() <= 1 {
        return;
    }
    let pad = padding.max(0.0);
    let min_box = if pad > 0.0 { pad * 0.5 } else { 0.5 };

    struct CompBox3 {
        comp_idx: usize,
        first_node: usize,
        min_x: f64,
        min_y: f64,
        min_z: f64,
        w: f64,
        h: f64,
        d: f64,
    }

    let mut boxes = Vec::with_capacity(components.len());
    let mut total_vol = 0.0;
    let mut max_w = 0.0_f64;
    let mut max_h = 0.0_f64;

    for (ci, comp) in components.iter().enumerate() {
        if comp.is_empty() {
            continue;
        }
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut min_z = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        let mut max_z = f64::NEG_INFINITY;
        for &u in comp {
            let p = coords[u];
            min_x = min_x.min(p.x);
            min_y = min_y.min(p.y);
            min_z = min_z.min(p.z);
            max_x = max_x.max(p.x);
            max_y = max_y.max(p.y);
            max_z = max_z.max(p.z);
        }
        let w = (max_x - min_x).max(min_box);
        let h = (max_y - min_y).max(min_box);
        let d = (max_z - min_z).max(min_box);
        let first_node = *comp.iter().min().unwrap_or(&0);
        total_vol += (w + pad) * (h + pad) * (d + pad);
        max_w = max_w.max(w);
        max_h = max_h.max(h);
        boxes.push(CompBox3 {
            comp_idx: ci,
            first_node,
            min_x,
            min_y,
            min_z,
            w,
            h,
            d,
        });
    }

    if boxes.len() <= 1 {
        return;
    }

    boxes.sort_by(|a, b| {
        b.d.total_cmp(&a.d)
            .then_with(|| b.h.total_cmp(&a.h))
            .then_with(|| b.w.total_cmp(&a.w))
            .then_with(|| a.first_node.cmp(&b.first_node))
    });

    let side = total_vol.cbrt();
    let target_w = side.max(max_w);
    let target_h = side.max(max_h);

    let mut cur_x = 0.0;
    let mut cur_y = 0.0;
    let mut cur_z = 0.0;
    let mut row_h = 0.0_f64;
    let mut layer_d = 0.0_f64;

    for b in &boxes {
        if cur_x > 0.0 && cur_x + b.w > target_w {
            cur_x = 0.0;
            cur_y += row_h + pad;
            row_h = 0.0;
        }
        if cur_y > 0.0 && cur_y + b.h > target_h {
            cur_x = 0.0;
            cur_y = 0.0;
            cur_z += layer_d + pad;
            row_h = 0.0;
            layer_d = 0.0;
        }
        let dx = cur_x - b.min_x;
        let dy = cur_y - b.min_y;
        let dz = cur_z - b.min_z;
        for &u in &components[b.comp_idx] {
            coords[u].x += dx;
            coords[u].y += dy;
            coords[u].z += dz;
        }
        cur_x += b.w + pad;
        row_h = row_h.max(b.h);
        layer_d = layer_d.max(b.d);
    }

    let ([min_x, min_y, min_z], [max_x, max_y, max_z]) = bounds_3d(coords);
    let cx = 0.5 * (min_x + max_x);
    let cy = 0.5 * (min_y + max_y);
    let cz = 0.5 * (min_z + max_z);
    for p in coords.iter_mut() {
        p.x -= cx;
        p.y -= cy;
        p.z -= cz;
    }
}

/// Deterministic initial 2D coordinates on a square of side `2 * scale`.
pub(crate) fn initial_positions_2d(n: usize, scale: f64, seed: u64) -> Vec<Point2> {
    let mut rng = SplitMix64::new(seed ^ 0x517c_c1b7_2722_0a95);
    (0..n)
        .map(|_| Point2::new(rng.next_signed() * scale, rng.next_signed() * scale))
        .collect()
}

/// Deterministic initial 3D coordinates inside a cube of side `2 * scale`.
pub(crate) fn initial_positions_3d(n: usize, scale: f64, seed: u64) -> Vec<Point3> {
    let mut rng = SplitMix64::new(seed ^ 0x94d0_49bb_1331_11eb);
    (0..n)
        .map(|_| {
            Point3::new(
                rng.next_signed() * scale,
                rng.next_signed() * scale,
                rng.next_signed() * scale,
            )
        })
        .collect()
}

/// Compact CSR adjacency view independent of `Network<N, E>` payload types (always `Sync`).
#[derive(Clone, Debug)]
pub(crate) struct CompactGraph {
    pub n: usize,
    pub offsets: Vec<usize>,
    pub neighbors: Vec<u32>,
    pub endpoints: Vec<(u32, u32)>,
}

impl CompactGraph {
    pub fn from_network<N, E>(net: &Network<N, E>) -> Self {
        Self {
            n: net.node_count(),
            offsets: net.csr_offsets().to_vec(),
            neighbors: net.csr_neighbor_nodes(),
            endpoints: net.endpoints().to_vec(),
        }
    }

    pub fn from_edges(n: usize, mut edges: Vec<(u32, u32)>) -> Self {
        edges.sort_unstable();
        edges.dedup();
        let mut offsets = vec![0usize; n + 1];
        for &(u, v) in &edges {
            offsets[u as usize + 1] += 1;
            offsets[v as usize + 1] += 1;
        }
        for i in 1..=n {
            offsets[i] += offsets[i - 1];
        }
        let mut cursor = offsets[..n].to_vec();
        let mut neighbors = vec![0u32; edges.len() * 2];
        for &(u, v) in &edges {
            let pu = cursor[u as usize];
            neighbors[pu] = v;
            cursor[u as usize] = pu + 1;
            let pv = cursor[v as usize];
            neighbors[pv] = u;
            cursor[v as usize] = pv + 1;
        }
        Self {
            n,
            offsets,
            neighbors,
            endpoints: edges,
        }
    }

    #[inline]
    pub fn neighbors(&self, u: usize) -> &[u32] {
        &self.neighbors[self.offsets[u]..self.offsets[u + 1]]
    }

    #[inline]
    pub fn degree(&self, u: usize) -> usize {
        self.offsets[u + 1] - self.offsets[u]
    }

    /// Connected components as sorted node index lists, ordered by first appearance.
    pub fn connected_components(&self) -> Vec<Vec<usize>> {
        let mut visited = vec![false; self.n];
        let mut queue = Vec::new();
        let mut components = Vec::new();

        for start in 0..self.n {
            if visited[start] {
                continue;
            }
            visited[start] = true;
            queue.clear();
            queue.push(start);
            let mut head = 0;
            while head < queue.len() {
                let u = queue[head];
                head += 1;
                for &v_u32 in self.neighbors(u) {
                    let v = v_u32 as usize;
                    if !visited[v] {
                        visited[v] = true;
                        queue.push(v);
                    }
                }
            }
            let mut comp = queue.clone();
            comp.sort_unstable();
            components.push(comp);
        }
        components
    }

    /// Extract the induced subgraph on `nodes` (which must be strictly sorted unique indices),
    /// reusing a pre-initialized `local_id` buffer filled with `u32::MAX` to stay `O(|V_c| + |E_c|)`.
    pub fn induced_subgraph_with_scratch(&self, nodes: &[usize], local_id: &mut [u32]) -> Self {
        let nc = nodes.len();
        for (i, &u) in nodes.iter().enumerate() {
            local_id[u] = i as u32;
        }
        let mut edges = Vec::new();
        for (li, &u) in nodes.iter().enumerate() {
            let lu = li as u32;
            for &v_u32 in self.neighbors(u) {
                let lv = local_id[v_u32 as usize];
                if lv != u32::MAX && lu < lv {
                    edges.push((lu, lv));
                }
            }
        }
        for &u in nodes {
            local_id[u] = u32::MAX;
        }
        Self::from_edges(nc, edges)
    }

    /// Extract the induced subgraph on `nodes` (which must be strictly sorted unique indices).
    #[allow(dead_code)]
    pub fn induced_subgraph(&self, nodes: &[usize]) -> Self {
        let mut local_id = vec![u32::MAX; self.n];
        self.induced_subgraph_with_scratch(nodes, &mut local_id)
    }

    /// Unweighted BFS shortest-path hop distances from `source`.
    /// Unreachable vertices have distance `u32::MAX`.
    pub fn bfs_distances(&self, source: usize, dist: &mut Vec<u32>, queue: &mut Vec<u32>) {
        dist.clear();
        dist.resize(self.n, u32::MAX);
        queue.clear();
        if source >= self.n {
            return;
        }
        dist[source] = 0;
        queue.push(source as u32);
        let mut head = 0;
        while head < queue.len() {
            let u = queue[head] as usize;
            head += 1;
            let next_d = dist[u] + 1;
            for &v_u32 in self.neighbors(u) {
                let v = v_u32 as usize;
                if dist[v] == u32::MAX {
                    dist[v] = next_d;
                    queue.push(v_u32);
                }
            }
        }
    }
}
