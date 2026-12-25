//! Adaptive exact 2D orientation predicates (Shewchuk expansion arithmetic) and
//! conservative spatial-grid edge crossing counts.

use crate::geometry::Point2;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

#[inline]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let x = a + b;
    let b_virt = x - a;
    let a_virt = x - b_virt;
    let b_round = b - b_virt;
    let a_round = a - a_virt;
    (x, a_round + b_round)
}

#[inline]
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let x = a * b;
    let y = a.mul_add(b, -x);
    (x, y)
}

/// Add scalar `b` to a non-overlapping ascending expansion `e[..elen]`, writing the
/// zero-eliminated exact non-overlapping result into `h` and returning its length.
#[inline]
fn grow_expansion_zeroelim(e: &[f64], b: f64, h: &mut [f64]) -> usize {
    let mut q = b;
    let mut h_idx = 0usize;
    for &enow in e {
        let (qnew, hh) = two_sum(q, enow);
        q = qnew;
        if hh != 0.0 {
            h[h_idx] = hh;
            h_idx += 1;
        }
    }
    if q != 0.0 || h_idx == 0 {
        h[h_idx] = q;
        h_idx += 1;
    }
    h_idx
}

#[inline]
fn power_of_two_unit_scale(max_abs: f64) -> f64 {
    let bits = max_abs.to_bits();
    let biased_exp = ((bits >> 52) & 0x7ff) as i32;
    let exp = if biased_exp == 0 {
        -1022
    } else {
        biased_exp - 1023
    };
    let target_biased = (1023 - exp).clamp(1, 2046) as u64;
    f64::from_bits(target_biased << 52)
}

/// Exact fallback for `orient2d_sign` using exact non-overlapping floating-point expansions
/// for `det = (ax*by - ay*bx) + (bx*cy - by*cx) + (cx*ay - cy*ax)`.
fn orient2d_sign_exact(a: Point2, b: Point2, c: Point2) -> i8 {
    let mut ax = a.x;
    let mut ay = a.y;
    let mut bx = b.x;
    let mut by = b.y;
    let mut cx = c.x;
    let mut cy = c.y;

    let mut max_c = ax
        .abs()
        .max(ay.abs())
        .max(bx.abs())
        .max(by.abs())
        .max(cx.abs())
        .max(cy.abs());
    if max_c == 0.0 || !max_c.is_finite() {
        return 0;
    }
    // Exact power-of-two rescaling prevents product overflow/underflow without rounding mantissas.
    if max_c < 1e-140 {
        // Lift subnormals into normal range first if needed.
        if max_c < f64::MIN_POSITIVE {
            let lift = f64::from_bits((1023 + 54) << 52); // 2^54
            ax *= lift;
            ay *= lift;
            bx *= lift;
            by *= lift;
            cx *= lift;
            cy *= lift;
            max_c *= lift;
        }
        let s = power_of_two_unit_scale(max_c);
        ax *= s;
        ay *= s;
        bx *= s;
        by *= s;
        cx *= s;
        cy *= s;
    } else if max_c > 1e140 {
        let s = power_of_two_unit_scale(max_c);
        ax *= s;
        ay *= s;
        bx *= s;
        by *= s;
        cx *= s;
        cy *= s;
    }

    let (p0_hi, p0_lo) = two_prod(ax, by);
    let (p1_hi, p1_lo) = two_prod(-ay, bx);
    let (p2_hi, p2_lo) = two_prod(bx, cy);
    let (p3_hi, p3_lo) = two_prod(-by, cx);
    let (p4_hi, p4_lo) = two_prod(cx, ay);
    let (p5_hi, p5_lo) = two_prod(-cy, ax);

    let terms = [
        p0_lo, p0_hi, p1_lo, p1_hi, p2_lo, p2_hi, p3_lo, p3_hi, p4_lo, p4_hi, p5_lo, p5_hi,
    ];
    let mut buf_a = [0.0_f64; 16];
    let mut buf_b = [0.0_f64; 16];
    let mut len = 1usize;
    buf_a[0] = terms[0];
    let mut in_a = true;

    for &t in &terms[1..] {
        if t == 0.0 {
            continue;
        }
        if in_a {
            len = grow_expansion_zeroelim(&buf_a[..len], t, &mut buf_b);
        } else {
            len = grow_expansion_zeroelim(&buf_b[..len], t, &mut buf_a);
        }
        in_a = !in_a;
    }

    let final_slice = if in_a { &buf_a[..len] } else { &buf_b[..len] };
    let top = final_slice[len - 1];
    if top > 0.0 {
        1
    } else if top < 0.0 {
        -1
    } else {
        0
    }
}

/// Exact sign (`-1`, `0`, `+1`) of `(b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)`.
///
/// Uses an adaptive floating-point filter for the fast path and falls back to exact
/// Shewchuk expansion arithmetic whenever catastrophic cancellation or underflow/overflow
/// could affect the sign.
#[inline]
pub(crate) fn orient2d_sign(a: Point2, b: Point2, c: Point2) -> i8 {
    // Shewchuk's CCW error bound A = (3 + 16 * eps) * eps where eps = 2^-53.
    const CCW_ERRBOUND_A: f64 = 3.330_669_073_875_471_6e-16;
    const SAFE_MIN_DETSUM: f64 = 1e-290;

    let detleft = (b.x - a.x) * (c.y - a.y);
    let detright = (b.y - a.y) * (c.x - a.x);
    let det = detleft - detright;
    let detsum = detleft.abs() + detright.abs();

    if det.is_finite() && detsum > SAFE_MIN_DETSUM && det.abs() > CCW_ERRBOUND_A * detsum {
        if det > 0.0 { 1 } else { -1 }
    } else {
        orient2d_sign_exact(a, b, c)
    }
}

/// Exact test whether open segments `(a, b)` and `(c, d)` properly intersect
/// (strictly interior to both segments, non-collinear), immune to scaling and cancellation.
#[inline]
pub(crate) fn segments_properly_intersect(a: Point2, b: Point2, c: Point2, d: Point2) -> bool {
    if !a.x.is_finite()
        || !a.y.is_finite()
        || !b.x.is_finite()
        || !b.y.is_finite()
        || !c.x.is_finite()
        || !c.y.is_finite()
        || !d.x.is_finite()
        || !d.y.is_finite()
    {
        return false;
    }
    // Cheap AABB reject first.
    if a.x.max(b.x) <= c.x.min(d.x)
        || c.x.max(d.x) <= a.x.min(b.x)
        || a.y.max(b.y) <= c.y.min(d.y)
        || c.y.max(d.y) <= a.y.min(b.y)
    {
        return false;
    }
    let o1 = super::orient2d_sign(a, b, c);
    if o1 == 0 {
        return false;
    }
    let o2 = super::orient2d_sign(a, b, d);
    if o2 == 0 || o1 == o2 {
        return false;
    }
    let o3 = super::orient2d_sign(c, d, a);
    if o3 == 0 {
        return false;
    }
    let o4 = super::orient2d_sign(c, d, b);
    o4 != 0 && o3 != o4
}

/// Exact segment-intersection crossing count using conservative uniform spatial-grid
/// supercover rasterization and exact `(e1 < e2)` candidate-pair deduplication
/// (never relying on rounded intersection coordinates).
pub(crate) fn count_edge_crossings(endpoints: &[(u32, u32)], coords: &[Point2]) -> usize {
    let m = endpoints.len();
    if m <= 1 || coords.is_empty() {
        return 0;
    }

    if m <= 256 {
        return super::count_edge_crossings_exact_bruteforce(endpoints, coords);
    }

    let n = coords.len();
    // Compute bounding box of all finite in-bounds edge endpoints.
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for &(u, v) in endpoints {
        let ui = u as usize;
        let vi = v as usize;
        if ui >= n || vi >= n {
            continue;
        }
        let pu = coords[ui];
        let pv = coords[vi];
        if !pu.x.is_finite() || !pu.y.is_finite() || !pv.x.is_finite() || !pv.y.is_finite() {
            continue;
        }
        min_x = min_x.min(pu.x).min(pv.x);
        min_y = min_y.min(pu.y).min(pv.y);
        max_x = max_x.max(pu.x).max(pv.x);
        max_y = max_y.max(pu.y).max(pv.y);
    }
    if !min_x.is_finite() || !max_x.is_finite() || !min_y.is_finite() || !max_y.is_finite() {
        return 0;
    }
    let span_x = max_x - min_x;
    let span_y = max_y - min_y;
    if span_x == 0.0 || span_y == 0.0 {
        return 0;
    }

    let g = ((m as f64).sqrt().round() as usize).clamp(8, 128);
    let g_f64 = g as f64;
    let inv_cw = g_f64 / span_x;
    let inv_ch = g_f64 / span_y;
    if !inv_cw.is_finite() || !inv_ch.is_finite() {
        return super::count_edge_crossings_exact_bruteforce(endpoints, coords);
    }
    let num_cells = g * g;

    // Rasterize each edge into all grid cells it passes through (conservative supercover)
    // and store both per-edge CSR (`edge_cell_offsets`, `edge_cell_ids`) and per-cell CSR
    // (`bucket_offsets`, `bucket_edges` sorted strictly ascending by edge index).
    let mut edge_cell_offsets: Vec<usize> = Vec::with_capacity(m + 1);
    let mut edge_cell_ids: Vec<u32> = Vec::with_capacity(m * 4);
    let mut bucket_counts = vec![0usize; num_cells + 1];
    let mut scratch_cells: Vec<usize> = Vec::with_capacity(64);
    edge_cell_offsets.push(0);

    for &(u, v) in endpoints {
        let ui = u as usize;
        let vi = v as usize;
        if ui < n && vi < n {
            let a = coords[ui];
            let b = coords[vi];
            if a.x.is_finite() && a.y.is_finite() && b.x.is_finite() && b.y.is_finite() {
                scratch_cells.clear();
                rasterize_segment_cells(a, b, min_x, min_y, inv_cw, inv_ch, g, &mut scratch_cells);
                for &cid in &scratch_cells {
                    edge_cell_ids.push(cid as u32);
                    bucket_counts[cid + 1] += 1;
                }
            }
        }
        edge_cell_offsets.push(edge_cell_ids.len());
    }

    for i in 1..=num_cells {
        bucket_counts[i] += bucket_counts[i - 1];
    }
    let mut cursor = bucket_counts[..num_cells].to_vec();
    let mut bucket_edges = vec![0u32; edge_cell_ids.len()];
    for e_idx in 0..m {
        let c_start = edge_cell_offsets[e_idx];
        let c_end = edge_cell_offsets[e_idx + 1];
        for &cid_u32 in &edge_cell_ids[c_start..c_end] {
            let cid = cid_u32 as usize;
            let pos = cursor[cid];
            bucket_edges[pos] = e_idx as u32;
            cursor[cid] = pos + 1;
        }
    }

    // For each edge `e1`, scan only `e2 > e1` in cells containing `e1`.
    // Because `bucket_edges[cid]` is strictly increasing, reverse iteration stops immediately
    // at `e2 <= e1`. Multi-cell edges deduplicate candidate `e2` via a per-worker stamp array.
    let eval_edge = |stamp: &mut [u32], e1: usize| -> usize {
        let c_start = edge_cell_offsets[e1];
        let c_end = edge_cell_offsets[e1 + 1];
        if c_start == c_end {
            return 0;
        }
        let (u1, v1) = endpoints[e1];
        let p1 = coords[u1 as usize];
        let p2 = coords[v1 as usize];
        let mut local = 0usize;

        if c_end - c_start == 1 {
            // Single-cell edge: no duplicate candidate `e2` can occur.
            let cid = edge_cell_ids[c_start] as usize;
            let slice = &bucket_edges[bucket_counts[cid]..bucket_counts[cid + 1]];
            for &e2_u32 in slice.iter().rev() {
                let e2 = e2_u32 as usize;
                if e2 <= e1 {
                    break;
                }
                let (u2, v2) = endpoints[e2];
                if u1 == u2 || u1 == v2 || v1 == u2 || v1 == v2 {
                    continue;
                }
                if super::segments_properly_intersect(
                    p1,
                    p2,
                    coords[u2 as usize],
                    coords[v2 as usize],
                ) {
                    local += 1;
                }
            }
            return local;
        }

        let mark = e1 as u32;
        for &cid_u32 in &edge_cell_ids[c_start..c_end] {
            let cid = cid_u32 as usize;
            let slice = &bucket_edges[bucket_counts[cid]..bucket_counts[cid + 1]];
            for &e2_u32 in slice.iter().rev() {
                let e2 = e2_u32 as usize;
                if e2 <= e1 {
                    break;
                }
                if stamp[e2] == mark {
                    continue;
                }
                stamp[e2] = mark;
                let (u2, v2) = endpoints[e2];
                if u1 == u2 || u1 == v2 || v1 == u2 || v1 == v2 {
                    continue;
                }
                if super::segments_properly_intersect(
                    p1,
                    p2,
                    coords[u2 as usize],
                    coords[v2 as usize],
                ) {
                    local += 1;
                }
            }
        }
        local
    };

    #[cfg(feature = "parallel")]
    {
        (0..m)
            .into_par_iter()
            .map_init(|| vec![u32::MAX; m], |stamp, e1| eval_edge(stamp, e1))
            .sum()
    }
    #[cfg(not(feature = "parallel"))]
    {
        let mut stamp = vec![u32::MAX; m];
        let mut total = 0usize;
        for e1 in 0..m {
            total += eval_edge(&mut stamp, e1);
        }
        total
    }
}

/// Conservative supercover rasterization of segment `(a, b)` onto a `g x g` grid.
/// Guarantees every grid cell intersecting the segment (including boundary/corner grazes
/// within floating-point tolerance) is emitted without duplicates.
#[allow(clippy::too_many_arguments)]
fn rasterize_segment_cells(
    a: Point2,
    b: Point2,
    min_x: f64,
    min_y: f64,
    inv_cw: f64,
    inv_ch: f64,
    g: usize,
    out: &mut Vec<usize>,
) {
    let g_f64 = g as f64;
    let gx0 = ((a.x - min_x) * inv_cw).clamp(0.0, g_f64);
    let gy0 = ((a.y - min_y) * inv_ch).clamp(0.0, g_f64);
    let gx1 = ((b.x - min_x) * inv_cw).clamp(0.0, g_f64);
    let gy1 = ((b.y - min_y) * inv_ch).clamp(0.0, g_f64);

    let eps = 1e-9;
    let x_lo = ((gx0.min(gx1) - eps).floor() as isize).clamp(0, (g - 1) as isize) as usize;
    let x_hi = ((gx0.max(gx1) + eps).floor() as isize).clamp(0, (g - 1) as isize) as usize;
    let y_lo = ((gy0.min(gy1) - eps).floor() as isize).clamp(0, (g - 1) as isize) as usize;
    let y_hi = ((gy0.max(gy1) + eps).floor() as isize).clamp(0, (g - 1) as isize) as usize;

    // Fast path for short segments whose padded AABB spans at most 16 cells.
    if (x_hi - x_lo + 1) * (y_hi - y_lo + 1) <= 16 {
        for cy in y_lo..=y_hi {
            for cx in x_lo..=x_hi {
                out.push(cy * g + cx);
            }
        }
        return;
    }

    // Column-strip conservative sweep along the major axis: visits O(dx + dy) cells
    // and guarantees 100% coverage even for grazing grid-line intersections.
    let dx = gx1 - gx0;
    let dy = gy1 - gy0;

    if dx.abs() >= dy.abs() {
        let (sx0, sy0, sx1, sy1) = if gx0 <= gx1 {
            (gx0, gy0, gx1, gy1)
        } else {
            (gx1, gy1, gx0, gy0)
        };
        let slope = if sx1 > sx0 {
            (sy1 - sy0) / (sx1 - sx0)
        } else {
            0.0
        };
        for cx in x_lo..=x_hi {
            let lx = (cx as f64).clamp(sx0, sx1);
            let rx = ((cx + 1) as f64).clamp(sx0, sx1);
            let y_a = sy0 + (lx - sx0) * slope;
            let y_b = sy0 + (rx - sx0) * slope;
            let cy0 = ((y_a.min(y_b) - eps).floor() as isize).clamp(0, (g - 1) as isize) as usize;
            let cy1 = ((y_a.max(y_b) + eps).floor() as isize).clamp(0, (g - 1) as isize) as usize;
            for cy in cy0..=cy1 {
                out.push(cy * g + cx);
            }
        }
    } else {
        let (sx0, sy0, sx1, sy1) = if gy0 <= gy1 {
            (gx0, gy0, gx1, gy1)
        } else {
            (gx1, gy1, gx0, gy0)
        };
        let inv_slope = if sy1 > sy0 {
            (sx1 - sx0) / (sy1 - sy0)
        } else {
            0.0
        };
        for cy in y_lo..=y_hi {
            let ly = (cy as f64).clamp(sy0, sy1);
            let ry = ((cy + 1) as f64).clamp(sy0, sy1);
            let x_a = sx0 + (ly - sy0) * inv_slope;
            let x_b = sx0 + (ry - sy0) * inv_slope;
            let cx0 = ((x_a.min(x_b) - eps).floor() as isize).clamp(0, (g - 1) as isize) as usize;
            let cx1 = ((x_a.max(x_b) + eps).floor() as isize).clamp(0, (g - 1) as isize) as usize;
            for cx in cx0..=cx1 {
                out.push(cy * g + cx);
            }
        }
    }
}

/// Reference exact `O(M^2)` crossing counter (used for small `M <= 256` and parity tests).
pub(crate) fn count_edge_crossings_exact_bruteforce(
    endpoints: &[(u32, u32)],
    coords: &[Point2],
) -> usize {
    let m = endpoints.len();
    let n = coords.len();
    let mut crossings = 0usize;
    for i in 0..m {
        let (u1, v1) = endpoints[i];
        let u1i = u1 as usize;
        let v1i = v1 as usize;
        if u1i >= n || v1i >= n {
            continue;
        }
        let p1 = coords[u1i];
        let p2 = coords[v1i];
        for &(u2, v2) in &endpoints[(i + 1)..] {
            if u1 == u2 || u1 == v2 || v1 == u2 || v1 == v2 {
                continue;
            }
            let u2i = u2 as usize;
            let v2i = v2 as usize;
            if u2i >= n || v2i >= n {
                continue;
            }
            if super::segments_properly_intersect(p1, p2, coords[u2i], coords[v2i]) {
                crossings += 1;
            }
        }
    }
    crossings
}
