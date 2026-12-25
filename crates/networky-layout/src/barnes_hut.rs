//! Flat-array, zero-unsafe Barnes–Hut 2D Quadtree and 3D Octree.
//!
//! Bodies are partitioned in-place into cache-contiguous leaf slices, and all tree
//! nodes live in a single flat `Vec` indexed by `u32`. Coincident points are handled
//! safely via leaf capacity and a strict depth/size floor so construction never
//! stack-overflows or loops infinitely.

use crate::geometry::{Point2, Point3};
use crate::rng::{
    deterministic_nudge_2d, deterministic_nudge_3d, deterministic_unit_2d, deterministic_unit_3d,
};

const LEAF_CAPACITY: usize = 4;
const MAX_DEPTH: u8 = 32;
const COINCIDENT_DIST_SQ: f64 = 1e-24;
/// Near-field bounding-box safety cutoff (2x the point coincidence radius) so internal
/// cells whose bounds could contain any body within `COINCIDENT_DIST_SQ` are always opened.
const NEAR_FIELD_BOX_DIST_SQ: f64 = 4.0 * COINCIDENT_DIST_SQ;
const COINCIDENT_NUDGE_INV_R: f64 = 1e6;
/// Minimum leaf size before switching an exact-coincident terminal leaf to O(1)
/// momentum-conserving aggregate evaluation under approximate (`theta > 0`) queries.
const COINCIDENT_LEAF_FAST_THRESHOLD: usize = 32;

#[derive(Clone, Copy, Debug)]
struct Body2 {
    x: f64,
    y: f64,
    mass: f64,
    id: u32,
}

#[derive(Clone, Copy, Debug)]
struct QuadNode {
    cx: f64,
    cy: f64,
    half: f64,
    com_x: f64,
    com_y: f64,
    mass: f64,
    children: [u32; 4],
    start: u32,
    len: u32,
}

/// Flat-array 2D Barnes–Hut Quadtree supporting reusable allocation across iterations.
#[derive(Clone, Debug, Default)]
pub struct QuadTree {
    nodes: Vec<QuadNode>,
    bodies: Vec<Body2>,
    scratch: Vec<Body2>,
    build_stack: Vec<(u32, usize, usize, u8)>,
    /// Precomputed mass-weighted direction sums `sum_j m_j * u_j` for large exact-coincident leaves.
    coincident_sums: Vec<Point2>,
}

impl QuadTree {
    /// Build a new 2D Quadtree from positions and per-body masses.
    pub fn build(coords: &[Point2], masses: &[f64]) -> Self {
        let mut tree = Self::default();
        tree.rebuild(coords, masses);
        tree
    }

    /// Rebuild the Quadtree in-place, reusing existing heap buffers.
    pub fn rebuild(&mut self, coords: &[Point2], masses: &[f64]) {
        assert_eq!(coords.len(), masses.len());
        let n = coords.len();
        self.nodes.clear();
        self.bodies.clear();
        self.build_stack.clear();
        self.coincident_sums.clear();

        if n == 0 {
            return;
        }

        self.bodies.reserve(n);
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for (i, (&p, &m)) in coords.iter().zip(masses.iter()).enumerate() {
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
            self.bodies.push(Body2 {
                x: p.x,
                y: p.y,
                mass: m,
                id: i as u32,
            });
        }

        if self.scratch.len() < n {
            self.scratch.resize(
                n,
                Body2 {
                    x: 0.0,
                    y: 0.0,
                    mass: 0.0,
                    id: 0,
                },
            );
        }

        let cx = 0.5 * (min_x + max_x);
        let cy = 0.5 * (min_y + max_y);
        let root_half = (0.5 * (max_x - min_x).max(max_y - min_y)).max(1e-6) * 1.001;
        let min_half = root_half * 1e-12;

        self.nodes.reserve(n);
        self.nodes.push(QuadNode {
            cx,
            cy,
            half: root_half,
            com_x: 0.0,
            com_y: 0.0,
            mass: 0.0,
            children: [0; 4],
            start: 0,
            len: 0,
        });
        self.build_stack.push((0, 0, n, 0));

        while let Some((node_idx, start, end, depth)) = self.build_stack.pop() {
            let len = end - start;
            let (ncx, ncy, half) = {
                let node = &self.nodes[node_idx as usize];
                (node.cx, node.cy, node.half)
            };

            let mut total_mass = 0.0;
            let mut sum_x = 0.0;
            let mut sum_y = 0.0;
            let mut counts = [0usize; 4];

            for b in &self.bodies[start..end] {
                total_mass += b.mass;
                sum_x += b.x * b.mass;
                sum_y += b.y * b.mass;
                let q = ((b.x >= ncx) as usize) | (((b.y >= ncy) as usize) << 1);
                counts[q] += 1;
            }

            let (com_x, com_y) = if total_mass > 0.0 {
                (sum_x / total_mass, sum_y / total_mass)
            } else {
                (ncx, ncy)
            };

            if len <= LEAF_CAPACITY || depth >= MAX_DEPTH || half <= min_half {
                let mut coincident_slot = 0u32;
                if len > COINCIDENT_LEAF_FAST_THRESHOLD {
                    let b0 = self.bodies[start];
                    let all_coincident = self.bodies[start + 1..end]
                        .iter()
                        .all(|b| b.x == b0.x && b.y == b0.y);
                    if all_coincident {
                        let mut sx = 0.0;
                        let mut sy = 0.0;
                        for b in &self.bodies[start..end] {
                            let (ux, uy) = deterministic_unit_2d(b.id as usize);
                            sx += b.mass * ux;
                            sy += b.mass * uy;
                        }
                        self.coincident_sums.push(Point2::new(sx, sy));
                        coincident_slot = self.coincident_sums.len() as u32;
                    }
                }
                let node = &mut self.nodes[node_idx as usize];
                node.com_x = com_x;
                node.com_y = com_y;
                node.mass = total_mass;
                node.children[0] = coincident_slot;
                node.start = start as u32;
                node.len = len as u32;
                continue;
            }

            let mut offsets = [start; 4];
            offsets[1] = offsets[0] + counts[0];
            offsets[2] = offsets[1] + counts[1];
            offsets[3] = offsets[2] + counts[2];
            let mut cursors = offsets;

            for &b in &self.bodies[start..end] {
                let q = ((b.x >= ncx) as usize) | (((b.y >= ncy) as usize) << 1);
                let dst = cursors[q];
                self.scratch[dst] = b;
                cursors[q] = dst + 1;
            }
            self.bodies[start..end].copy_from_slice(&self.scratch[start..end]);

            let child_half = 0.5 * half;
            let mut children = [0u32; 4];
            for q in 0..4 {
                if counts[q] == 0 {
                    continue;
                }
                let child_idx = self.nodes.len() as u32;
                children[q] = child_idx;
                let qcx = if (q & 1) != 0 {
                    ncx + child_half
                } else {
                    ncx - child_half
                };
                let qcy = if (q & 2) != 0 {
                    ncy + child_half
                } else {
                    ncy - child_half
                };
                self.nodes.push(QuadNode {
                    cx: qcx,
                    cy: qcy,
                    half: child_half,
                    com_x: 0.0,
                    com_y: 0.0,
                    mass: 0.0,
                    children: [0; 4],
                    start: 0,
                    len: 0,
                });
                self.build_stack
                    .push((child_idx, offsets[q], offsets[q] + counts[q], depth + 1));
            }

            let node = &mut self.nodes[node_idx as usize];
            node.com_x = com_x;
            node.com_y = com_y;
            node.mass = total_mass;
            node.children = children;
        }
    }

    /// Number of internal + leaf nodes currently stored in the tree.
    #[inline]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Root center-of-mass and total mass, if non-empty.
    pub fn root_center_of_mass(&self) -> Option<(Point2, f64)> {
        self.nodes
            .first()
            .map(|r| (Point2::new(r.com_x, r.com_y), r.mass))
    }

    /// Compute the inverse-distance repulsive force field at `pos` (excluding body `self_id`):
    ///
    /// `sum_{j != self_id} mass_j * (pos - pos_j) / ||pos - pos_j||^2`
    ///
    /// When `theta <= 0.0`, every internal cell is opened so the result matches exact
    /// all-pairs repulsion to floating-point machine precision.
    pub fn repulsive_force(&self, self_id: usize, pos: Point2, theta: f64) -> Point2 {
        if self.nodes.is_empty() {
            return Point2::ZERO;
        }
        let self_u32 = self_id as u32;
        let use_approx = theta > 0.0;
        let theta_sq = theta * theta;

        let mut fx = 0.0;
        let mut fy = 0.0;
        let mut stack = [0u32; 256];
        let mut sp = 1usize;
        stack[0] = 0;

        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp] as usize];
            if node.len > 0 {
                let start = node.start as usize;
                let end = start + node.len as usize;
                let coincident_slot = node.children[0];
                if use_approx && coincident_slot != 0 {
                    // All bodies in this large terminal leaf share exact position `b0`.
                    let b0 = self.bodies[start];
                    let dx = pos.x - b0.x;
                    let dy = pos.y - b0.y;
                    let dist_sq = dx * dx + dy * dy;
                    if dist_sq > COINCIDENT_DIST_SQ {
                        let factor = node.mass / dist_sq;
                        fx += dx * factor;
                        fy += dy * factor;
                    } else {
                        let sum_md = self.coincident_sums[(coincident_slot - 1) as usize];
                        let (ux, uy) = deterministic_unit_2d(self_id);
                        let scale = COINCIDENT_NUDGE_INV_R / (node.len as f64).sqrt();
                        fx += (node.mass * ux - sum_md.x) * scale;
                        fy += (node.mass * uy - sum_md.y) * scale;
                    }
                    continue;
                }
                for b in &self.bodies[start..end] {
                    if b.id == self_u32 {
                        continue;
                    }
                    let dx = pos.x - b.x;
                    let dy = pos.y - b.y;
                    let dist_sq = dx * dx + dy * dy;
                    if dist_sq > COINCIDENT_DIST_SQ {
                        let factor = b.mass / dist_sq;
                        fx += dx * factor;
                        fy += dy * factor;
                    } else {
                        let (nx, ny) = deterministic_nudge_2d(self_id, b.id as usize);
                        let factor = b.mass * COINCIDENT_NUDGE_INV_R;
                        fx += nx * factor;
                        fy += ny * factor;
                    }
                }
            } else {
                let dx = pos.x - node.com_x;
                let dy = pos.y - node.com_y;
                let dist_sq = dx * dx + dy * dy;
                let size = 2.0 * node.half;
                // Minimum squared distance from `pos` to the cell's axis-aligned bounding box.
                // Opening any cell within the near-field cutoff guarantees coincident/near-coincident
                // clusters obey the exact leaf near-coincidence rule even when theta > 0.
                let bx = ((pos.x - node.cx).abs() - node.half).max(0.0);
                let by = ((pos.y - node.cy).abs() - node.half).max(0.0);
                let box_dist_sq = bx * bx + by * by;

                if use_approx
                    && box_dist_sq > NEAR_FIELD_BOX_DIST_SQ
                    && dist_sq > COINCIDENT_DIST_SQ
                    && size * size < theta_sq * dist_sq
                {
                    let factor = node.mass / dist_sq;
                    fx += dx * factor;
                    fy += dy * factor;
                } else {
                    for &c in &node.children {
                        if c != 0 {
                            stack[sp] = c;
                            sp += 1;
                        }
                    }
                }
            }
        }

        Point2::new(fx, fy)
    }
}

/// Exact `O(N)` per-node inverse-distance repulsive force field in 2D.
pub fn exact_repulsive_force_2d(coords: &[Point2], masses: &[f64], self_id: usize) -> Point2 {
    let pos = coords[self_id];
    let mut fx = 0.0;
    let mut fy = 0.0;
    for (j, (&other, &mass)) in coords.iter().zip(masses.iter()).enumerate() {
        if j == self_id {
            continue;
        }
        let dx = pos.x - other.x;
        let dy = pos.y - other.y;
        let dist_sq = dx * dx + dy * dy;
        if dist_sq > COINCIDENT_DIST_SQ {
            let factor = mass / dist_sq;
            fx += dx * factor;
            fy += dy * factor;
        } else {
            let (nx, ny) = deterministic_nudge_2d(self_id, j);
            let factor = mass * COINCIDENT_NUDGE_INV_R;
            fx += nx * factor;
            fy += ny * factor;
        }
    }
    Point2::new(fx, fy)
}

#[derive(Clone, Copy, Debug)]
struct Body3 {
    x: f64,
    y: f64,
    z: f64,
    mass: f64,
    id: u32,
}

#[derive(Clone, Copy, Debug)]
struct OctNode {
    cx: f64,
    cy: f64,
    cz: f64,
    half: f64,
    com_x: f64,
    com_y: f64,
    com_z: f64,
    mass: f64,
    children: [u32; 8],
    start: u32,
    len: u32,
}

/// Flat-array 3D Barnes–Hut Octree supporting reusable allocation across iterations.
#[derive(Clone, Debug, Default)]
pub struct OctTree {
    nodes: Vec<OctNode>,
    bodies: Vec<Body3>,
    scratch: Vec<Body3>,
    build_stack: Vec<(u32, usize, usize, u8)>,
    /// Precomputed mass-weighted direction sums `sum_j m_j * u_j` for large exact-coincident leaves.
    coincident_sums: Vec<Point3>,
}

impl OctTree {
    /// Build a new 3D Octree from positions and per-body masses.
    pub fn build(coords: &[Point3], masses: &[f64]) -> Self {
        let mut tree = Self::default();
        tree.rebuild(coords, masses);
        tree
    }

    /// Rebuild the Octree in-place, reusing existing heap buffers.
    pub fn rebuild(&mut self, coords: &[Point3], masses: &[f64]) {
        assert_eq!(coords.len(), masses.len());
        let n = coords.len();
        self.nodes.clear();
        self.bodies.clear();
        self.build_stack.clear();
        self.coincident_sums.clear();

        if n == 0 {
            return;
        }

        self.bodies.reserve(n);
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut min_z = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        let mut max_z = f64::NEG_INFINITY;
        for (i, (&p, &m)) in coords.iter().zip(masses.iter()).enumerate() {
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
            self.bodies.push(Body3 {
                x: p.x,
                y: p.y,
                z: p.z,
                mass: m,
                id: i as u32,
            });
        }

        if self.scratch.len() < n {
            self.scratch.resize(
                n,
                Body3 {
                    x: 0.0,
                    y: 0.0,
                    z: 0.0,
                    mass: 0.0,
                    id: 0,
                },
            );
        }

        let cx = 0.5 * (min_x + max_x);
        let cy = 0.5 * (min_y + max_y);
        let cz = 0.5 * (min_z + max_z);
        let span = (max_x - min_x).max(max_y - min_y).max(max_z - min_z);
        let root_half = (0.5 * span).max(1e-6) * 1.001;
        let min_half = root_half * 1e-12;

        self.nodes.reserve(n);
        self.nodes.push(OctNode {
            cx,
            cy,
            cz,
            half: root_half,
            com_x: 0.0,
            com_y: 0.0,
            com_z: 0.0,
            mass: 0.0,
            children: [0; 8],
            start: 0,
            len: 0,
        });
        self.build_stack.push((0, 0, n, 0));

        while let Some((node_idx, start, end, depth)) = self.build_stack.pop() {
            let len = end - start;
            let (ncx, ncy, ncz, half) = {
                let node = &self.nodes[node_idx as usize];
                (node.cx, node.cy, node.cz, node.half)
            };

            let mut total_mass = 0.0;
            let mut sum_x = 0.0;
            let mut sum_y = 0.0;
            let mut sum_z = 0.0;
            let mut counts = [0usize; 8];

            for b in &self.bodies[start..end] {
                total_mass += b.mass;
                sum_x += b.x * b.mass;
                sum_y += b.y * b.mass;
                sum_z += b.z * b.mass;
                let oct = ((b.x >= ncx) as usize)
                    | (((b.y >= ncy) as usize) << 1)
                    | (((b.z >= ncz) as usize) << 2);
                counts[oct] += 1;
            }

            let (com_x, com_y, com_z) = if total_mass > 0.0 {
                (
                    sum_x / total_mass,
                    sum_y / total_mass,
                    sum_z / total_mass,
                )
            } else {
                (ncx, ncy, ncz)
            };

            if len <= LEAF_CAPACITY || depth >= MAX_DEPTH || half <= min_half {
                let mut coincident_slot = 0u32;
                if len > COINCIDENT_LEAF_FAST_THRESHOLD {
                    let b0 = self.bodies[start];
                    let all_coincident = self.bodies[start + 1..end]
                        .iter()
                        .all(|b| b.x == b0.x && b.y == b0.y && b.z == b0.z);
                    if all_coincident {
                        let mut sx = 0.0;
                        let mut sy = 0.0;
                        let mut sz = 0.0;
                        for b in &self.bodies[start..end] {
                            let (ux, uy, uz) = deterministic_unit_3d(b.id as usize);
                            sx += b.mass * ux;
                            sy += b.mass * uy;
                            sz += b.mass * uz;
                        }
                        self.coincident_sums.push(Point3::new(sx, sy, sz));
                        coincident_slot = self.coincident_sums.len() as u32;
                    }
                }
                let node = &mut self.nodes[node_idx as usize];
                node.com_x = com_x;
                node.com_y = com_y;
                node.com_z = com_z;
                node.mass = total_mass;
                node.children[0] = coincident_slot;
                node.start = start as u32;
                node.len = len as u32;
                continue;
            }

            let mut offsets = [start; 8];
            for o in 1..8 {
                offsets[o] = offsets[o - 1] + counts[o - 1];
            }
            let mut cursors = offsets;

            for &b in &self.bodies[start..end] {
                let oct = ((b.x >= ncx) as usize)
                    | (((b.y >= ncy) as usize) << 1)
                    | (((b.z >= ncz) as usize) << 2);
                let dst = cursors[oct];
                self.scratch[dst] = b;
                cursors[oct] = dst + 1;
            }
            self.bodies[start..end].copy_from_slice(&self.scratch[start..end]);

            let child_half = 0.5 * half;
            let mut children = [0u32; 8];
            for oct in 0..8 {
                if counts[oct] == 0 {
                    continue;
                }
                let child_idx = self.nodes.len() as u32;
                children[oct] = child_idx;
                let ocx = if (oct & 1) != 0 {
                    ncx + child_half
                } else {
                    ncx - child_half
                };
                let ocy = if (oct & 2) != 0 {
                    ncy + child_half
                } else {
                    ncy - child_half
                };
                let ocz = if (oct & 4) != 0 {
                    ncz + child_half
                } else {
                    ncz - child_half
                };
                self.nodes.push(OctNode {
                    cx: ocx,
                    cy: ocy,
                    cz: ocz,
                    half: child_half,
                    com_x: 0.0,
                    com_y: 0.0,
                    com_z: 0.0,
                    mass: 0.0,
                    children: [0; 8],
                    start: 0,
                    len: 0,
                });
                self.build_stack
                    .push((child_idx, offsets[oct], offsets[oct] + counts[oct], depth + 1));
            }

            let node = &mut self.nodes[node_idx as usize];
            node.com_x = com_x;
            node.com_y = com_y;
            node.com_z = com_z;
            node.mass = total_mass;
            node.children = children;
        }
    }

    /// Number of internal + leaf nodes currently stored in the tree.
    #[inline]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Root center-of-mass and total mass, if non-empty.
    pub fn root_center_of_mass(&self) -> Option<(Point3, f64)> {
        self.nodes
            .first()
            .map(|r| (Point3::new(r.com_x, r.com_y, r.com_z), r.mass))
    }

    /// Compute the 3D inverse-distance repulsive force field at `pos` (excluding body `self_id`):
    ///
    /// `sum_{j != self_id} mass_j * (pos - pos_j) / ||pos - pos_j||^2`
    pub fn repulsive_force(&self, self_id: usize, pos: Point3, theta: f64) -> Point3 {
        if self.nodes.is_empty() {
            return Point3::ZERO;
        }
        let self_u32 = self_id as u32;
        let use_approx = theta > 0.0;
        let theta_sq = theta * theta;

        let mut fx = 0.0;
        let mut fy = 0.0;
        let mut fz = 0.0;
        let mut stack = [0u32; 384];
        let mut sp = 1usize;
        stack[0] = 0;

        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp] as usize];
            if node.len > 0 {
                let start = node.start as usize;
                let end = start + node.len as usize;
                let coincident_slot = node.children[0];
                if use_approx && coincident_slot != 0 {
                    let b0 = self.bodies[start];
                    let dx = pos.x - b0.x;
                    let dy = pos.y - b0.y;
                    let dz = pos.z - b0.z;
                    let dist_sq = dx * dx + dy * dy + dz * dz;
                    if dist_sq > COINCIDENT_DIST_SQ {
                        let factor = node.mass / dist_sq;
                        fx += dx * factor;
                        fy += dy * factor;
                        fz += dz * factor;
                    } else {
                        let sum_md = self.coincident_sums[(coincident_slot - 1) as usize];
                        let (ux, uy, uz) = deterministic_unit_3d(self_id);
                        let scale = COINCIDENT_NUDGE_INV_R / (node.len as f64).sqrt();
                        fx += (node.mass * ux - sum_md.x) * scale;
                        fy += (node.mass * uy - sum_md.y) * scale;
                        fz += (node.mass * uz - sum_md.z) * scale;
                    }
                    continue;
                }
                for b in &self.bodies[start..end] {
                    if b.id == self_u32 {
                        continue;
                    }
                    let dx = pos.x - b.x;
                    let dy = pos.y - b.y;
                    let dz = pos.z - b.z;
                    let dist_sq = dx * dx + dy * dy + dz * dz;
                    if dist_sq > COINCIDENT_DIST_SQ {
                        let factor = b.mass / dist_sq;
                        fx += dx * factor;
                        fy += dy * factor;
                        fz += dz * factor;
                    } else {
                        let (nx, ny, nz) = deterministic_nudge_3d(self_id, b.id as usize);
                        let factor = b.mass * COINCIDENT_NUDGE_INV_R;
                        fx += nx * factor;
                        fy += ny * factor;
                        fz += nz * factor;
                    }
                }
            } else {
                let dx = pos.x - node.com_x;
                let dy = pos.y - node.com_y;
                let dz = pos.z - node.com_z;
                let dist_sq = dx * dx + dy * dy + dz * dz;
                let size = 2.0 * node.half;
                let bx = ((pos.x - node.cx).abs() - node.half).max(0.0);
                let by = ((pos.y - node.cy).abs() - node.half).max(0.0);
                let bz = ((pos.z - node.cz).abs() - node.half).max(0.0);
                let box_dist_sq = bx * bx + by * by + bz * bz;

                if use_approx
                    && box_dist_sq > NEAR_FIELD_BOX_DIST_SQ
                    && dist_sq > COINCIDENT_DIST_SQ
                    && size * size < theta_sq * dist_sq
                {
                    let factor = node.mass / dist_sq;
                    fx += dx * factor;
                    fy += dy * factor;
                    fz += dz * factor;
                } else {
                    for &c in &node.children {
                        if c != 0 {
                            stack[sp] = c;
                            sp += 1;
                        }
                    }
                }
            }
        }

        Point3::new(fx, fy, fz)
    }
}

/// Exact `O(N)` per-node inverse-distance repulsive force field in 3D.
pub fn exact_repulsive_force_3d(coords: &[Point3], masses: &[f64], self_id: usize) -> Point3 {
    let pos = coords[self_id];
    let mut fx = 0.0;
    let mut fy = 0.0;
    let mut fz = 0.0;
    for (j, (&other, &mass)) in coords.iter().zip(masses.iter()).enumerate() {
        if j == self_id {
            continue;
        }
        let dx = pos.x - other.x;
        let dy = pos.y - other.y;
        let dz = pos.z - other.z;
        let dist_sq = dx * dx + dy * dy + dz * dz;
        if dist_sq > COINCIDENT_DIST_SQ {
            let factor = mass / dist_sq;
            fx += dx * factor;
            fy += dy * factor;
            fz += dz * factor;
        } else {
            let (nx, ny, nz) = deterministic_nudge_3d(self_id, j);
            let factor = mass * COINCIDENT_NUDGE_INV_R;
            fx += nx * factor;
            fy += ny * factor;
            fz += nz * factor;
        }
    }
    Point3::new(fx, fy, fz)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::SplitMix64;

    #[test]
    fn quadtree_exact_and_approximate_accuracy() {
        let mut rng = SplitMix64::new(12345);
        let n = 250;
        let coords: Vec<Point2> = (0..n)
            .map(|_| Point2::new(rng.next_signed() * 100.0, rng.next_signed() * 100.0))
            .collect();
        let masses: Vec<f64> = (0..n).map(|i| 1.0 + (i % 7) as f64).collect();

        let tree = QuadTree::build(&coords, &masses);
        let (com, total_mass) = tree.root_center_of_mass().unwrap();
        let expected_mass: f64 = masses.iter().sum();
        assert!((total_mass - expected_mass).abs() < 1e-12);
        let expected_cx: f64 = coords
            .iter()
            .zip(&masses)
            .map(|(p, &m)| p.x * m)
            .sum::<f64>()
            / expected_mass;
        let expected_cy: f64 = coords
            .iter()
            .zip(&masses)
            .map(|(p, &m)| p.y * m)
            .sum::<f64>()
            / expected_mass;
        assert!((com.x - expected_cx).abs() < 1e-12);
        assert!((com.y - expected_cy).abs() < 1e-12);

        let mut max_exact_err = 0.0_f64;
        let mut sum_approx_err_sq = 0.0_f64;
        let mut sum_exact_norm_sq = 0.0_f64;

        for i in 0..n {
            let exact = exact_repulsive_force_2d(&coords, &masses, i);
            let bh_zero = tree.repulsive_force(i, coords[i], 0.0);
            let err_zero = (exact - bh_zero).norm() / exact.norm().max(1.0);
            max_exact_err = max_exact_err.max(err_zero);

            let bh_half = tree.repulsive_force(i, coords[i], 0.5);
            sum_approx_err_sq += (exact - bh_half).norm_sq();
            sum_exact_norm_sq += exact.norm_sq();
        }

        assert!(
            max_exact_err < 1e-12,
            "theta=0.0 relative error too large: {max_exact_err:e}"
        );
        let rel_l2 = (sum_approx_err_sq / sum_exact_norm_sq).sqrt();
        assert!(
            rel_l2 < 0.01,
            "theta=0.5 relative error {rel_l2:.5} exceeded 1%"
        );
    }

    #[test]
    fn octtree_exact_and_approximate_accuracy() {
        let mut rng = SplitMix64::new(67890);
        let n = 220;
        let coords: Vec<Point3> = (0..n)
            .map(|_| {
                Point3::new(
                    rng.next_signed() * 50.0,
                    rng.next_signed() * 50.0,
                    rng.next_signed() * 50.0,
                )
            })
            .collect();
        let masses: Vec<f64> = (0..n).map(|i| 1.0 + (i % 5) as f64).collect();

        let tree = OctTree::build(&coords, &masses);
        let mut max_exact_err = 0.0_f64;
        let mut sum_approx_err_sq = 0.0_f64;
        let mut sum_exact_norm_sq = 0.0_f64;

        for i in 0..n {
            let exact = exact_repulsive_force_3d(&coords, &masses, i);
            let bh_zero = tree.repulsive_force(i, coords[i], 0.0);
            let err_zero = (exact - bh_zero).norm() / exact.norm().max(1.0);
            max_exact_err = max_exact_err.max(err_zero);

            let bh_half = tree.repulsive_force(i, coords[i], 0.5);
            sum_approx_err_sq += (exact - bh_half).norm_sq();
            sum_exact_norm_sq += exact.norm_sq();
        }

        assert!(
            max_exact_err < 1e-12,
            "3D theta=0.0 relative error too large: {max_exact_err:e}"
        );
        let rel_l2 = (sum_approx_err_sq / sum_exact_norm_sq).sqrt();
        assert!(
            rel_l2 < 0.01,
            "3D theta=0.5 relative error {rel_l2:.5} exceeded 1%"
        );
    }

    #[test]
    fn coincident_points_do_not_overflow_or_nan() {
        let coords2 = vec![Point2::new(1.0, 2.0); 50];
        let masses = vec![1.0; 50];
        let qt = QuadTree::build(&coords2, &masses);
        for (i, &p) in coords2.iter().enumerate() {
            let f = qt.repulsive_force(i, p, 0.8);
            assert!(f.x.is_finite() && f.y.is_finite());
        }

        let coords3 = vec![Point3::new(-3.0, 0.5, 4.0); 50];
        let ot = OctTree::build(&coords3, &masses);
        for (i, &p) in coords3.iter().enumerate() {
            let f = ot.repulsive_force(i, p, 0.8);
            assert!(f.x.is_finite() && f.y.is_finite() && f.z.is_finite());
        }
    }
}
