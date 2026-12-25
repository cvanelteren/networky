//! Spatial-hash node overlap removal in 2D.

use crate::geometry::Point2;
use crate::rng::deterministic_nudge_2d;
use std::f64::consts::TAU;

/// Safe finite grid cell index bounds (exact in `f64` and far from `i64::MIN`/`i64::MAX`
/// so neighbor offsets `±1` can never overflow even for huge finite coordinates like `1e20`).
const CELL_COORD_MIN: f64 = -4_503_599_627_370_496.0; // -2^52
const CELL_COORD_MAX: f64 = 4_503_599_627_370_496.0; // +2^52

/// Coincident run size threshold above which an exact-coincident overlapping pileup
/// uses an `O(k)` sunflower spread instead of `O(k^2)` pairwise pushes.
const COINCIDENT_PILEUP_THRESHOLD: usize = 64;

#[inline]
fn clean_radius(r: f64) -> f64 {
    if r.is_finite() && r > 0.0 { r } else { 0.0 }
}

#[inline]
fn to_cell_coord(v: f64, inv_cell: f64) -> i64 {
    let scaled = (v * inv_cell).floor();
    if scaled.is_finite() {
        scaled.clamp(CELL_COORD_MIN, CELL_COORD_MAX) as i64
    } else if scaled.is_sign_positive() {
        CELL_COORD_MAX as i64
    } else if scaled.is_sign_negative() {
        CELL_COORD_MIN as i64
    } else {
        0
    }
}

/// Separate overlapping circular nodes in 2D using a flat spatial-grid broadphase
/// and iterative minimum-translation separation.
///
/// Preserves the overall centroid and keeps bounding-box growth tight. Returns the
/// number of iterations executed.
///
/// # Panics
/// Panics if `coords.len() != radii.len()`.
pub fn remove_overlaps(
    coords: &mut [Point2],
    radii: &[f64],
    padding: f64,
    max_iter: usize,
) -> usize {
    assert_eq!(coords.len(), radii.len());
    let n = coords.len();
    if n <= 1 || max_iter == 0 {
        return 0;
    }

    let pad = if padding.is_finite() {
        padding.max(0.0)
    } else {
        0.0
    };
    let mut max_r = 0.0_f64;
    let mut min_pos_r = f64::INFINITY;
    for &r in radii {
        let cr = clean_radius(r);
        if cr > max_r {
            max_r = cr;
        }
        if cr > 0.0 && cr < min_pos_r {
            min_pos_r = cr;
        }
    }
    if max_r == 0.0 && pad == 0.0 {
        // No pair can ever have positive required separation (`r_u + r_v + pad == 0`).
        return 1;
    }

    let cell_size = (2.0 * max_r + pad).max(1e-6);
    let inv_cell = 1.0 / cell_size;

    // Record initial centroid so separation does not drift.
    let mut init_cx = 0.0;
    let mut init_cy = 0.0;
    for &p in coords.iter() {
        init_cx += p.x;
        init_cy += p.y;
    }
    init_cx /= n as f64;
    init_cy /= n as f64;

    let mut entries: Vec<((i64, i64), u32)> = Vec::with_capacity(n);
    let mut cells: Vec<((i64, i64), usize, usize)> = Vec::with_capacity(n);
    let mut cell_max_r: Vec<f64> = Vec::with_capacity(n);
    let mut suffix_max_r: Vec<f64> = Vec::new();
    let mut skip_to: Vec<usize> = Vec::new();
    let mut disp = vec![Point2::ZERO; n];
    let mut hit_count = vec![0u32; n];

    let mut iters_done = 0usize;
    let ref_r = if min_pos_r.is_finite() {
        min_pos_r
    } else {
        max_r
    };
    let stop_tol = 1e-6 * (2.0 * ref_r + pad).max(1e-6);
    let max_step = cell_size;

    for iter in 0..max_iter {
        iters_done = iter + 1;

        entries.clear();
        for (u, &p) in coords.iter().enumerate() {
            let cx = to_cell_coord(p.x, inv_cell);
            let cy = to_cell_coord(p.y, inv_cell);
            entries.push(((cx, cy), u as u32));
        }
        // Sort by cell key first, then by `(x, y, u)` inside each cell for fast x-sweep pruning.
        entries.sort_unstable_by(|&(c1, u1), &(c2, u2)| {
            c1.cmp(&c2)
                .then_with(|| coords[u1 as usize].x.total_cmp(&coords[u2 as usize].x))
                .then_with(|| coords[u1 as usize].y.total_cmp(&coords[u2 as usize].y))
                .then_with(|| u1.cmp(&u2))
        });

        cells.clear();
        cell_max_r.clear();
        let mut idx = 0;
        while idx < n {
            let key = entries[idx].0;
            let start = idx;
            let mut local_max_r = clean_radius(radii[entries[idx].1 as usize]);
            idx += 1;
            while idx < n && entries[idx].0 == key {
                let r = clean_radius(radii[entries[idx].1 as usize]);
                if r > local_max_r {
                    local_max_r = r;
                }
                idx += 1;
            }
            cells.push((key, start, idx));
            cell_max_r.push(local_max_r);
        }

        disp.fill(Point2::ZERO);
        hit_count.fill(0);
        let mut max_overlap = 0.0_f64;

        let check_pair = |u: usize,
                          v: usize,
                          coords: &[Point2],
                          disp: &mut [Point2],
                          hit_count: &mut [u32],
                          max_overlap: &mut f64| {
            let min_dist = clean_radius(radii[u]) + clean_radius(radii[v]) + pad;
            if min_dist <= 0.0 {
                return;
            }
            let dx = coords[u].x - coords[v].x;
            let dy = coords[u].y - coords[v].y;
            if !dx.is_finite() || !dy.is_finite() {
                return;
            }
            let dist_sq = dx * dx + dy * dy;
            if dist_sq >= min_dist * min_dist {
                return;
            }
            let (nx, ny, dist) = if dist_sq > 1e-24 {
                let d = dist_sq.sqrt();
                (dx / d, dy / d, d)
            } else {
                let (ux, uy) = deterministic_nudge_2d(u, v);
                (ux, uy, 0.0)
            };
            let overlap = min_dist - dist;
            if overlap > *max_overlap {
                *max_overlap = overlap;
            }
            let push = 0.5 * overlap;
            disp[u].x += nx * push;
            disp[u].y += ny * push;
            disp[v].x -= nx * push;
            disp[v].y -= ny * push;
            hit_count[u] += 1;
            hit_count[v] += 1;
        };

        const FORWARD_OFFSETS: [(i64, i64); 4] = [(1, 0), (-1, 1), (0, 1), (1, 1)];

        for (cell_idx, &(cell_key, start, end)) in cells.iter().enumerate() {
            let count = end - start;
            let max_ra = cell_max_r[cell_idx];

            // Pairs within the same cell using x-sorted sweep with suffix max radius.
            if count > 1 && (2.0 * max_ra + pad > 0.0) {
                suffix_max_r.resize(count, 0.0);
                let mut run_max = 0.0_f64;
                for i in (0..count).rev() {
                    let r = clean_radius(radii[entries[start + i].1 as usize]);
                    if r > run_max {
                        run_max = r;
                    }
                    suffix_max_r[i] = run_max;
                }

                // Detect true exact-coincident runs of > 64 genuinely overlapping nodes so
                // mass pileups spread in O(k) without ever displacing already separated disks.
                skip_to.clear();
                if count > COINCIDENT_PILEUP_THRESHOLD {
                    skip_to.resize(count, 0);
                    let mut r_start = 0usize;
                    while r_start < count {
                        let p0 = coords[entries[start + r_start].1 as usize];
                        let mut r_end = r_start + 1;
                        while r_end < count {
                            let p = coords[entries[start + r_end].1 as usize];
                            if p.x == p0.x && p.y == p0.y {
                                r_end += 1;
                            } else {
                                break;
                            }
                        }
                        if r_end - r_start > COINCIDENT_PILEUP_THRESHOLD {
                            // Verify actual overlap inside this coincident run before spreading.
                            let mut run_max_r = 0.0_f64;
                            let mut has_positive_overlap = pad > 0.0;
                            let mut positive_r_count = 0usize;
                            for k in r_start..r_end {
                                let r = clean_radius(radii[entries[start + k].1 as usize]);
                                if r > run_max_r {
                                    run_max_r = r;
                                }
                                if r > 0.0 {
                                    positive_r_count += 1;
                                }
                            }
                            if positive_r_count >= 2 {
                                has_positive_overlap = true;
                            }
                            if has_positive_overlap {
                                let run_step = (2.0 * run_max_r + pad).max(1e-6);
                                let golden_angle = TAU * 0.381_966_011_250_105_1;
                                for (rank, k) in (r_start..r_end).enumerate() {
                                    let u = entries[start + k].1 as usize;
                                    let r = run_step * 0.5 * ((rank + 1) as f64).sqrt();
                                    let theta = (rank as f64) * golden_angle;
                                    let (s, c) = theta.sin_cos();
                                    disp[u].x += r * c;
                                    disp[u].y += r * s;
                                    hit_count[u] += 1;
                                    skip_to[k] = r_end;
                                }
                                max_overlap = max_overlap.max(run_step);
                            }
                        }
                        r_start = r_end;
                    }
                }

                for i in 0..count {
                    let u = entries[start + i].1 as usize;
                    let ru = clean_radius(radii[u]);
                    let xu = coords[u].x;
                    let j_start = if !skip_to.is_empty() && skip_to[i] > i + 1 {
                        skip_to[i]
                    } else {
                        i + 1
                    };
                    for j in j_start..count {
                        let v = entries[start + j].1 as usize;
                        if coords[v].x - xu >= ru + suffix_max_r[j] + pad {
                            break;
                        }
                        check_pair(u, v, coords, &mut disp, &mut hit_count, &mut max_overlap);
                    }
                }
            }

            // Pairs with the 4 forward neighbor cells using checked cell offsets and x-sweep
            // (never skipping dense cells).
            for (ox, oy) in FORWARD_OFFSETS {
                let (Some(nx), Some(ny)) = (cell_key.0.checked_add(ox), cell_key.1.checked_add(oy))
                else {
                    continue;
                };
                let nkey = (nx, ny);
                if let Ok(cidx) = cells.binary_search_by_key(&nkey, |&(k, _, _)| k) {
                    let max_rb = cell_max_r[cidx];
                    if max_ra + max_rb + pad <= 0.0 {
                        continue;
                    }
                    let (_, nstart, nend) = cells[cidx];
                    let b_slice = &entries[nstart..nend];
                    for &(_, u_u32) in &entries[start..end] {
                        let u = u_u32 as usize;
                        let ru = clean_radius(radii[u]);
                        let reach = ru + max_rb + pad;
                        if reach <= 0.0 {
                            continue;
                        }
                        let xu = coords[u].x;
                        let lo_x = xu - reach;
                        let hi_x = xu + reach;
                        let first =
                            b_slice.partition_point(|&(_, v_u32)| coords[v_u32 as usize].x <= lo_x);
                        for &(_, v_u32) in &b_slice[first..] {
                            let v = v_u32 as usize;
                            if coords[v].x >= hi_x {
                                break;
                            }
                            check_pair(u, v, coords, &mut disp, &mut hit_count, &mut max_overlap);
                        }
                    }
                }
            }
        }

        if max_overlap <= stop_tol {
            break;
        }

        let mut cur_cx = 0.0;
        let mut cur_cy = 0.0;
        for u in 0..n {
            if hit_count[u] > 0 {
                // Damp multi-neighbor pileups smoothly to prevent oscillation.
                let damp = 1.0 / (hit_count[u] as f64).sqrt();
                let mut dx = disp[u].x * damp;
                let mut dy = disp[u].y * damp;
                let norm = (dx * dx + dy * dy).sqrt();
                if norm > max_step {
                    let s = max_step / norm;
                    dx *= s;
                    dy *= s;
                }
                coords[u].x += dx;
                coords[u].y += dy;
            }
            cur_cx += coords[u].x;
            cur_cy += coords[u].y;
        }

        // Re-center to prevent drift.
        cur_cx /= n as f64;
        cur_cy /= n as f64;
        let shift_x = cur_cx - init_cx;
        let shift_y = cur_cy - init_cy;
        for p in coords.iter_mut() {
            p.x -= shift_x;
            p.y -= shift_y;
        }
    }

    iters_done
}
