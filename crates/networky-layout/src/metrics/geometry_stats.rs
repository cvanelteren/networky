//! Edge length statistics, bounding-box aspect ratio, and exact `O(N log N)`
//! closest-pair distance computation.

use crate::geometry::{Point2, bounds_2d};

pub(super) fn edge_length_stats(endpoints: &[(u32, u32)], coords: &[Point2]) -> (f64, f64) {
    if endpoints.is_empty() || coords.is_empty() {
        return (0.0, 0.0);
    }
    let n = coords.len();
    let mut count = 0usize;
    let mut sum = 0.0;
    for &(u, v) in endpoints {
        let ui = u as usize;
        let vi = v as usize;
        if ui >= n || vi >= n {
            continue;
        }
        let len = (coords[ui].x - coords[vi].x).hypot(coords[ui].y - coords[vi].y);
        sum += len;
        count += 1;
    }
    if count == 0 {
        return (0.0, 0.0);
    }
    let m = count as f64;
    let mean = sum / m;
    if mean == 0.0 || !mean.is_finite() {
        return (0.0, 0.0);
    }
    let inv_mean = 1.0 / mean;
    let mut rel_var_sum = 0.0;
    for &(u, v) in endpoints {
        let ui = u as usize;
        let vi = v as usize;
        if ui >= n || vi >= n {
            continue;
        }
        let len = (coords[ui].x - coords[vi].x).hypot(coords[ui].y - coords[vi].y);
        let rel_diff = len * inv_mean - 1.0;
        rel_var_sum += rel_diff * rel_diff;
    }
    let cv = (rel_var_sum / m).sqrt();
    (mean, cv)
}

pub(super) fn layout_aspect_ratio(coords: &[Point2]) -> f64 {
    if coords.len() <= 1 {
        return 1.0;
    }
    let ([min_x, min_y], [max_x, max_y]) = bounds_2d(coords);
    let dx = (max_x - min_x).abs();
    let dy = (max_y - min_y).abs();
    let lo = dx.min(dy);
    let hi = dx.max(dy);
    if hi == 0.0 {
        1.0
    } else if lo <= 1e-15 * hi {
        f64::INFINITY
    } else {
        hi / lo
    }
}

/// Exact `O(N log N)` worst-case divide-and-conquer minimum pairwise Euclidean distance,
/// invariant to coordinate scale.
pub(crate) fn min_pairwise_distance(coords: &[Point2]) -> f64 {
    let n = coords.len();
    if n < 2 {
        return 0.0;
    }

    let ([min_x, min_y], [max_x, max_y]) = bounds_2d(coords);
    let span = (max_x - min_x).max(max_y - min_y);
    if span == 0.0 {
        return 0.0;
    }
    if !span.is_finite() {
        // Fallback when coordinates span infinity: compare directly with `hypot`.
        let mut pts: Vec<Point2> = coords.to_vec();
        pts.sort_unstable_by(|a, b| a.x.total_cmp(&b.x).then_with(|| a.y.total_cmp(&b.y)));
        let mut scratch = vec![Point2::ZERO; n];
        return closest_pair_hypot(&mut pts, &mut scratch);
    }

    let inv_span = 1.0 / span;
    let mut pts: Vec<Point2> = coords
        .iter()
        .map(|&p| Point2::new((p.x - min_x) * inv_span, (p.y - min_y) * inv_span))
        .collect();
    pts.sort_unstable_by(|a, b| a.x.total_cmp(&b.x).then_with(|| a.y.total_cmp(&b.y)));

    // Fast duplicate check.
    for w in pts.windows(2) {
        if w[0].x == w[1].x && w[0].y == w[1].y {
            return 0.0;
        }
    }

    let mut scratch = vec![Point2::ZERO; n];
    let best_sq = closest_pair_sq(&mut pts, &mut scratch);
    best_sq.sqrt() * span
}

/// Recursive `O(N log N)` divide-and-conquer closest pair returning squared distance and
/// leaving `pts` sorted by `y` ascending.
fn closest_pair_sq(pts: &mut [Point2], scratch: &mut [Point2]) -> f64 {
    let len = pts.len();
    if len <= 16 {
        let mut best_sq = f64::INFINITY;
        for i in 0..len {
            let pi = pts[i];
            for pj in &pts[(i + 1)..len] {
                let dx = pj.x - pi.x;
                let dy = pj.y - pi.y;
                let d2 = dx * dx + dy * dy;
                if d2 < best_sq {
                    best_sq = d2;
                }
            }
        }
        pts.sort_unstable_by(|a, b| a.y.total_cmp(&b.y).then_with(|| a.x.total_cmp(&b.x)));
        return best_sq;
    }

    let mid = len / 2;
    let mid_x = pts[mid].x;

    let (left, right) = pts.split_at_mut(mid);
    let (s_left, s_right) = scratch.split_at_mut(mid);
    let d_left = closest_pair_sq(left, s_left);
    let d_right = closest_pair_sq(right, s_right);
    let mut best_sq = d_left.min(d_right);

    // Merge left and right (both sorted by y) into `scratch[..len]` and copy back.
    let mut i = 0;
    let mut j = 0;
    let mut k = 0;
    while i < left.len() && j < right.len() {
        if left[i].y <= right[j].y {
            scratch[k] = left[i];
            i += 1;
        } else {
            scratch[k] = right[j];
            j += 1;
        }
        k += 1;
    }
    while i < left.len() {
        scratch[k] = left[i];
        i += 1;
        k += 1;
    }
    while j < right.len() {
        scratch[k] = right[j];
        j += 1;
        k += 1;
    }
    pts.copy_from_slice(&scratch[..len]);

    if best_sq == 0.0 {
        return 0.0;
    }

    // Collect strip points (already sorted by y) within `|x - mid_x|^2 < best_sq`.
    let mut strip_len = 0;
    for &p in pts.iter() {
        let dx = p.x - mid_x;
        if dx * dx < best_sq {
            scratch[strip_len] = p;
            strip_len += 1;
        }
    }

    // Packing bound guarantees at most 7 inner iterations per point (<= 2 for collinear x=const).
    for a in 0..strip_len {
        let pa = scratch[a];
        for pb in &scratch[(a + 1)..strip_len] {
            let dy = pb.y - pa.y;
            if dy * dy >= best_sq {
                break;
            }
            let dx = pb.x - pa.x;
            let d2 = dx * dx + dy * dy;
            if d2 < best_sq {
                best_sq = d2;
                if best_sq == 0.0 {
                    return 0.0;
                }
            }
        }
    }

    best_sq
}

fn closest_pair_hypot(pts: &mut [Point2], scratch: &mut [Point2]) -> f64 {
    let len = pts.len();
    if len <= 16 {
        let mut best = f64::INFINITY;
        for i in 0..len {
            let pi = pts[i];
            for pj in &pts[(i + 1)..len] {
                let d = (pj.x - pi.x).hypot(pj.y - pi.y);
                if d < best {
                    best = d;
                }
            }
        }
        pts.sort_unstable_by(|a, b| a.y.total_cmp(&b.y).then_with(|| a.x.total_cmp(&b.x)));
        return best;
    }

    let mid = len / 2;
    let mid_x = pts[mid].x;

    let (left, right) = pts.split_at_mut(mid);
    let (s_left, s_right) = scratch.split_at_mut(mid);
    let mut best = closest_pair_hypot(left, s_left).min(closest_pair_hypot(right, s_right));

    let mut i = 0;
    let mut j = 0;
    let mut k = 0;
    while i < left.len() && j < right.len() {
        if left[i].y <= right[j].y {
            scratch[k] = left[i];
            i += 1;
        } else {
            scratch[k] = right[j];
            j += 1;
        }
        k += 1;
    }
    while i < left.len() {
        scratch[k] = left[i];
        i += 1;
        k += 1;
    }
    while j < right.len() {
        scratch[k] = right[j];
        j += 1;
        k += 1;
    }
    pts.copy_from_slice(&scratch[..len]);

    if best == 0.0 {
        return 0.0;
    }

    let mut strip_len = 0;
    for &p in pts.iter() {
        if (p.x - mid_x).abs() < best {
            scratch[strip_len] = p;
            strip_len += 1;
        }
    }

    for a in 0..strip_len {
        let pa = scratch[a];
        for pb in &scratch[(a + 1)..strip_len] {
            let dy = pb.y - pa.y;
            if dy >= best {
                break;
            }
            let d = (pb.x - pa.x).hypot(dy);
            if d < best {
                best = d;
                if best == 0.0 {
                    return 0.0;
                }
            }
        }
    }

    best
}
