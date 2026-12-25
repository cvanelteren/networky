//! Multilevel (`sfdp` / Yifan Hu style) 2D graph layout via heavy-edge coarsening,
//! coarse Stress SGD, and Barnes–Hut ForceAtlas2 uncoarsening refinement.

use crate::force::{ForceAtlas2Options, force_atlas2_graph};
use crate::geometry::{CompactGraph, Layout2D, Point2, bounds_2d};
use crate::mds::{StressSgdOptions, stress_sgd_2d_graph};
use crate::rng::SplitMix64;
use networky::Network;

/// Configuration for [`multilevel_layout`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MultilevelOptions {
    /// Stop coarsening once the coarse graph has at most this many nodes.
    pub min_coarse_nodes: usize,
    /// Maximum coarsening hierarchy levels.
    pub max_levels: usize,
    /// ForceAtlas2 refinement iterations on the finest level (coarser levels scale up slightly).
    pub refine_iterations: usize,
    /// Barnes–Hut opening angle during uncoarsening refinement.
    pub barnes_hut_theta: f64,
    /// Gravity strength during refinement.
    pub gravity: f64,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

impl Default for MultilevelOptions {
    fn default() -> Self {
        Self {
            min_coarse_nodes: 48,
            max_levels: 14,
            refine_iterations: 45,
            barnes_hut_theta: 0.8,
            gravity: 0.4,
            seed: 42,
        }
    }
}

struct CoarseLevel {
    graph: CompactGraph,
    /// Maps each fine node `u` in the previous level to its coarse node ID in `graph`.
    fine_to_coarse: Vec<usize>,
}

fn coarsen_heavy_edge(graph: &CompactGraph, seed: u64) -> CoarseLevel {
    let n = graph.n;
    let mut order: Vec<usize> = (0..n).collect();
    let mut rng = SplitMix64::new(seed);
    rng.shuffle(&mut order);

    let mut matched = vec![false; n];
    let mut fine_to_coarse = vec![0usize; n];
    let mut next_id = 0usize;

    for &u in &order {
        if matched[u] {
            continue;
        }
        // Heavy-edge / lowest-degree unmatched neighbor preference preserves mesh/backbone structure.
        let mut best_v = None;
        let mut best_score = usize::MAX;
        for &v_u32 in graph.neighbors(u) {
            let v = v_u32 as usize;
            if !matched[v] && v != u {
                let deg = graph.degree(v);
                if deg < best_score || (deg == best_score && Some(v) < best_v) {
                    best_score = deg;
                    best_v = Some(v);
                }
            }
        }
        matched[u] = true;
        fine_to_coarse[u] = next_id;
        if let Some(v) = best_v {
            matched[v] = true;
            fine_to_coarse[v] = next_id;
        }
        next_id += 1;
    }

    let mut coarse_edges: Vec<(u32, u32)> = Vec::with_capacity(graph.endpoints.len());
    for &(u, v) in &graph.endpoints {
        let cu = fine_to_coarse[u as usize] as u32;
        let cv = fine_to_coarse[v as usize] as u32;
        if cu != cv {
            let (a, b) = if cu < cv { (cu, cv) } else { (cv, cu) };
            coarse_edges.push((a, b));
        }
    }
    let coarse_graph = CompactGraph::from_edges(next_id, coarse_edges);
    CoarseLevel {
        graph: coarse_graph,
        fine_to_coarse,
    }
}

/// Multilevel (`sfdp` / Yifan Hu style) 2D layout:
///
/// 1. Recursively coarsens the graph via heavy-edge matching down to a compact core.
/// 2. Solves the coarsest graph with exact Stress SGD to eliminate global folding/twisting.
/// 3. Projects positions back down the hierarchy, refining each level with Barnes–Hut ForceAtlas2.
pub fn multilevel_layout<N, E>(net: &Network<N, E>, options: MultilevelOptions) -> Layout2D {
    multilevel_layout_with_callback(net, options, |_, _| {})
}

/// Multilevel 2D layout invoking `on_step(step, full_coords)` after each uncoarsening refinement
/// level (projected onto all `N` original nodes so callers can animate the hierarchy unfolding!).
pub fn multilevel_layout_with_callback<N, E>(
    net: &Network<N, E>,
    options: MultilevelOptions,
    mut on_step: impl FnMut(usize, &[Point2]),
) -> Layout2D {
    let fine = CompactGraph::from_network(net);
    let n = fine.n;
    if n == 0 {
        return Layout2D {
            coords: Vec::new(),
            iterations: 0,
            converged: true,
        };
    }
    if n == 1 {
        let coords = vec![Point2::ZERO];
        on_step(0, &coords);
        return Layout2D {
            coords,
            iterations: 0,
            converged: true,
        };
    }

    // Build coarsening hierarchy.
    let mut levels: Vec<CoarseLevel> = Vec::new();
    let min_n = options.min_coarse_nodes.max(8);
    let mut cur_n = n;
    for lvl in 0..options.max_levels {
        if cur_n <= min_n {
            break;
        }
        let prev_graph = levels.last().map(|l| &l.graph).unwrap_or(&fine);
        let next = coarsen_heavy_edge(
            prev_graph,
            options
                .seed
                .wrapping_add((lvl as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)),
        );
        let next_n = next.graph.n;
        if next_n == cur_n || (next_n as f64) > 0.88 * (cur_n as f64) {
            break;
        }
        cur_n = next_n;
        levels.push(next);
    }

    // Solve coarsest graph with Stress SGD.
    let coarsest = levels.last().map(|l| &l.graph).unwrap_or(&fine);
    let mut coords = stress_sgd_2d_graph(
        coarsest,
        StressSgdOptions {
            iterations: 45,
            seed: options.seed,
            ..Default::default()
        },
    )
    .coords;

    let project_to_fine = |lvl_idx: Option<usize>, lvl_coords: &[Point2]| -> Vec<Point2> {
        let mut out = vec![Point2::ZERO; n];
        for (u, slot) in out.iter_mut().enumerate() {
            let mut cid = u;
            if let Some(target) = lvl_idx {
                for l in &levels[..=target] {
                    cid = l.fine_to_coarse[cid];
                }
            }
            *slot = lvl_coords[cid];
        }
        out
    };

    let mut step = 0usize;
    if !levels.is_empty() {
        let proj = project_to_fine(Some(levels.len() - 1), &coords);
        on_step(step, &proj);
        step += 1;
    } else {
        on_step(step, &coords);
        step += 1;
    }

    let mut total_iters = 45usize;
    let mut rng = SplitMix64::new(options.seed ^ 0x517c_c1b7_2722_0a95);

    // Uncoarsen level by level and refine with ForceAtlas2.
    for lvl_idx in (0..levels.len()).rev() {
        let parent_map = &levels[lvl_idx].fine_to_coarse;
        let target_graph = if lvl_idx == 0 {
            &fine
        } else {
            &levels[lvl_idx - 1].graph
        };
        let ([min_x, min_y], [max_x, max_y]) = bounds_2d(&coords);
        let span = (max_x - min_x).max(max_y - min_y).max(1.0);
        // Scale coordinates gently as node count grows so edge lengths stay balanced.
        let growth = ((target_graph.n as f64) / (coords.len().max(1) as f64)).sqrt();
        let jitter = 0.03 * span * growth / (target_graph.n as f64).sqrt().max(1.0);

        let mut next_coords = Vec::with_capacity(target_graph.n);
        for &cid in parent_map {
            let p = coords[cid];
            let jx = (rng.next_f64() - 0.5) * 2.0 * jitter;
            let jy = (rng.next_f64() - 0.5) * 2.0 * jitter;
            next_coords.push(Point2::new(p.x * growth + jx, p.y * growth + jy));
        }

        let lvl_iters = if lvl_idx == 0 {
            options.refine_iterations.max(15)
        } else {
            (options.refine_iterations / 2).max(18)
        };
        let refined = force_atlas2_graph(
            target_graph,
            ForceAtlas2Options {
                iterations: lvl_iters,
                gravity: options.gravity,
                scaling_ratio: 2.0,
                barnes_hut_theta: options.barnes_hut_theta,
                seed: options.seed.wrapping_add(lvl_idx as u64 + 1),
                initial: Some(&next_coords),
                ..Default::default()
            },
        );
        coords = refined.coords;
        total_iters += refined.iterations;

        let proj = if lvl_idx == 0 {
            coords.clone()
        } else {
            project_to_fine(Some(lvl_idx - 1), &coords)
        };
        on_step(step, &proj);
        step += 1;
    }

    Layout2D {
        coords,
        iterations: total_iters,
        converged: true,
    }
}
