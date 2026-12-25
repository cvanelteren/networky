//! Fast spatial-hash node overlap removal and layout quality metrics.

mod crossings;
mod geometry_stats;
mod overlap;

pub use overlap::remove_overlaps;

pub(crate) use crossings::{
    count_edge_crossings, count_edge_crossings_exact_bruteforce, orient2d_sign,
    segments_properly_intersect,
};
pub(crate) use geometry_stats::min_pairwise_distance;

use crate::geometry::{CompactGraph, Layout2D, Point2, bounds_2d};
use geometry_stats::{edge_length_stats, layout_aspect_ratio};
use networky::Network;
use std::borrow::Cow;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Quantitative quality metrics for a 2D graph layout.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LayoutMetrics {
    /// Scale-invariant normalized stress in `[0.0, 1.0]` (lower is better; exact for
    /// `N <= 1_000`, deterministic 64-landmark sampled for larger graphs).
    pub normalized_stress: f64,
    /// Mean Euclidean length of all edges.
    pub edge_length_mean: f64,
    /// Coefficient of variation (`std_dev / mean`) of Euclidean edge lengths.
    pub edge_length_cv: f64,
    /// Exact count of proper non-adjacent edge crossings.
    pub edge_crossings: usize,
    /// Minimum Euclidean distance between any pair of distinct nodes.
    pub min_node_distance: f64,
    /// Bounding-box aspect ratio `max(width, height) / min(width, height)` (`>= 1.0`).
    pub aspect_ratio: f64,
}

/// Evaluate quantitative quality metrics for a 2D layout of `net`.
///
/// If `layout.coords.len() < net.node_count()`, metrics are safely evaluated over
/// the valid node prefix `0..layout.coords.len()` and edges whose endpoints lie
/// within bounds, without panicking.
pub fn layout_metrics<N, E>(net: &Network<N, E>, layout: &Layout2D) -> LayoutMetrics {
    let graph = CompactGraph::from_network(net);
    let coords = &layout.coords;
    let n = graph.n.min(coords.len());
    let valid_coords = &coords[..n];

    let endpoints: Cow<'_, [(u32, u32)]> = if coords.len() >= graph.n {
        Cow::Borrowed(&graph.endpoints)
    } else {
        Cow::Owned(
            graph
                .endpoints
                .iter()
                .copied()
                .filter(|&(u, v)| (u as usize) < n && (v as usize) < n)
                .collect(),
        )
    };

    let (edge_length_mean, edge_length_cv) = edge_length_stats(&endpoints, valid_coords);
    let edge_crossings = count_edge_crossings(&endpoints, valid_coords);
    let min_node_distance = min_pairwise_distance(valid_coords);
    let aspect_ratio = layout_aspect_ratio(valid_coords);
    let normalized_stress = compute_normalized_stress(&graph, valid_coords);

    LayoutMetrics {
        normalized_stress,
        edge_length_mean,
        edge_length_cv,
        edge_crossings,
        min_node_distance,
        aspect_ratio,
    }
}

/// Compute scale-invariant normalized stress:
/// `min_alpha [ sum w_ij (alpha * ||x_i - x_j|| - d_ij)^2 ] / [ sum w_ij d_ij^2 ]`
/// with `w_ij = d_ij^{-2}`.
///
/// Exact over all connected unordered pairs for `N <= 1_000`; deterministic 64-source
/// strided sampling for larger graphs.
fn compute_normalized_stress(graph: &CompactGraph, coords: &[Point2]) -> f64 {
    let n = graph.n.min(coords.len());
    if n <= 1 {
        return 0.0;
    }

    // Pre-translate and pre-scale coordinates by bounding-box span so stress is strictly
    // scale-invariant even at 1e-16 or 1e200.
    let ([min_x, min_y], [max_x, max_y]) = bounds_2d(&coords[..n]);
    let span = (max_x - min_x).max(max_y - min_y);
    let scaled_coords: Vec<Point2> = if span > 0.0 && span.is_finite() {
        let inv_span = 1.0 / span;
        coords[..n]
            .iter()
            .map(|&p| Point2::new((p.x - min_x) * inv_span, (p.y - min_y) * inv_span))
            .collect()
    } else {
        vec![Point2::ZERO; n]
    };

    let exact = n <= 1_000;
    let sources: Vec<usize> = if exact {
        (0..n).collect()
    } else {
        let sample_count = 64usize.min(n);
        (0..sample_count)
            .map(|i| (i * n) / sample_count)
            .collect()
    };

    let eval_source = |s: usize| -> (f64, f64, u64) {
        let mut dist = Vec::with_capacity(graph.n);
        let mut queue = Vec::with_capacity(graph.n);
        graph.bfs_distances(s, &mut dist, &mut queue);
        let ps = scaled_coords[s];
        let start_t = if exact { s + 1 } else { 0 };
        let mut a = 0.0;
        let mut b = 0.0;
        let mut c = 0u64;
        for t in start_t..n {
            if t == s {
                continue;
            }
            let d_u32 = dist[t];
            if d_u32 == 0 || d_u32 == u32::MAX {
                continue;
            }
            let d = f64::from(d_u32);
            let inv_d = 1.0 / d;
            let w = inv_d * inv_d;
            let r_sq = ps.distance_sq(scaled_coords[t]);
            let r = r_sq.sqrt();
            a += w * r_sq;
            b += inv_d * r; // w * d * r = (1/d^2) * d * r = r / d
            c += 1;
        }
        (a, b, c)
    };

    #[cfg(feature = "parallel")]
    let partials: Vec<(f64, f64, u64)> = if n >= 256 {
        sources.par_iter().map(|&s| eval_source(s)).collect()
    } else {
        sources.iter().map(|&s| eval_source(s)).collect()
    };

    #[cfg(not(feature = "parallel"))]
    let partials: Vec<(f64, f64, u64)> = sources.iter().map(|&s| eval_source(s)).collect();

    let mut sum_a = 0.0;
    let mut sum_b = 0.0;
    let mut sum_c = 0u64;
    for (a, b, c) in partials {
        sum_a += a;
        sum_b += b;
        sum_c += c;
    }

    if sum_c == 0 {
        return 0.0;
    }
    if sum_a == 0.0 || !sum_a.is_finite() {
        return 1.0;
    }
    let c_f64 = sum_c as f64;
    let ratio = (sum_b * sum_b) / (sum_a * c_f64);
    (1.0 - ratio).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::SplitMix64;
    use networky::{Generator, generate};

    #[test]
    fn spatial_grid_crossings_match_bruteforce_exact() {
        let net = generate(
            180,
            Generator::SmallWorld {
                degree: 6,
                rewire_pct: 30.0,
                seed: 101,
            },
        )
        .unwrap();
        // 540 edges -> exercises the spatial grid path (> 256).
        assert!(net.edge_count() > 256);

        let mut rng = SplitMix64::new(777);
        let coords: Vec<Point2> = (0..net.node_count())
            .map(|_| Point2::new(rng.next_signed() * 10.0, rng.next_signed() * 10.0))
            .collect();

        let grid_count = count_edge_crossings(net.endpoints(), &coords);
        let exact_count = count_edge_crossings_exact_bruteforce(net.endpoints(), &coords);
        assert_eq!(grid_count, exact_count);
        assert!(exact_count > 0);
    }

    #[test]
    fn spatial_grid_matches_bruteforce_on_50_seeded_257_edge_integer_grids() {
        for seed in 0..50u64 {
            let mut rng = SplitMix64::new(0x5eed_cafe_0000_0000 ^ seed);
            let m = 257usize;
            let mut coords = Vec::with_capacity(2 * m);
            let mut endpoints = Vec::with_capacity(m);
            for i in 0..m {
                let x1 = rng.next_usize(33) as f64;
                let y1 = rng.next_usize(33) as f64;
                let x2 = rng.next_usize(33) as f64;
                let y2 = rng.next_usize(33) as f64;
                coords.push(Point2::new(x1, y1));
                coords.push(Point2::new(x2, y2));
                endpoints.push(((2 * i) as u32, (2 * i + 1) as u32));
            }
            let grid_count = count_edge_crossings(&endpoints, &coords);
            let brute_count = count_edge_crossings_exact_bruteforce(&endpoints, &coords);
            assert_eq!(
                grid_count, brute_count,
                "mismatch on seeded 257-edge integer grid seed={seed}"
            );
        }
    }

    #[test]
    fn min_pairwise_distance_matches_bruteforce() {
        let mut rng = SplitMix64::new(2025);
        let coords: Vec<Point2> = (0..120)
            .map(|_| Point2::new(rng.next_signed() * 20.0, rng.next_signed() * 20.0))
            .collect();
        let fast = min_pairwise_distance(&coords);
        let mut brute = f64::INFINITY;
        for i in 0..coords.len() {
            for j in (i + 1)..coords.len() {
                brute = brute.min(coords[i].distance(coords[j]));
            }
        }
        assert!((fast - brute).abs() < 1e-12);
    }
}
