//! 2D and 3D Stress Majorization via Stochastic Gradient Descent
//! (Zheng, Pawar & Goodman, IEEE TVCG 2019).

use super::stress_pairs::{StressPair, build_stress_pairs, sgd_schedule};
use super::{PivotMdsOptions, StressSgdOptions, pivot_mds_2d_graph, pivot_mds_3d_graph};
use crate::geometry::{
    CompactGraph, Layout2D, Layout3D, Point2, Point3, pack_components, pack_components_3d,
};
use crate::rng::{SplitMix64, deterministic_nudge_2d, deterministic_nudge_3d};
use networky::Network;

/// Compute a 2D Stress Majorization layout via Stochastic Gradient Descent
/// (Zheng, Pawar & Goodman, IEEE TVCG 2019).
///
/// Uses all-pairs BFS shortest-path distances for components with `N <= exact_threshold`
/// and pivot-sparse landmark constraints for larger graphs, initialized via PivotMDS
/// when `options.initial` is `None`.
pub fn stress_sgd<N, E>(net: &Network<N, E>, options: StressSgdOptions<'_>) -> Layout2D {
    let graph = CompactGraph::from_network(net);
    stress_sgd_2d_graph(&graph, options)
}

/// Compute a 3D Stress Majorization layout via SGD.
pub fn stress_sgd_3d<N, E>(net: &Network<N, E>, options: StressSgdOptions<'_>) -> Layout3D {
    let graph = CompactGraph::from_network(net);
    stress_sgd_3d_graph(&graph, options)
}

pub(crate) fn stress_sgd_2d_graph(graph: &CompactGraph, options: StressSgdOptions<'_>) -> Layout2D {
    let n = graph.n;
    if n == 0 {
        return Layout2D {
            coords: Vec::new(),
            iterations: 0,
            converged: true,
        };
    }
    if n == 1 {
        let p = options
            .initial
            .and_then(|init| init.first().copied())
            .unwrap_or(Point2::ZERO);
        return Layout2D {
            coords: vec![p],
            iterations: 0,
            converged: true,
        };
    }

    let components = graph.connected_components();
    if components.len() == 1 {
        let init = match options.initial {
            Some(init) if init.len() == n => init.to_vec(),
            _ => {
                pivot_mds_2d_graph(
                    graph,
                    PivotMdsOptions {
                        pivots: 50,
                        seed: options.seed,
                        component_padding: options.component_padding,
                    },
                )
                .coords
            }
        };
        return stress_sgd_connected_2d(graph, init, options);
    }

    let mut coords = vec![Point2::ZERO; n];
    let mut local_id = vec![u32::MAX; n];
    let mut max_iters = 0usize;
    let mut all_converged = true;

    for (ci, comp) in components.iter().enumerate() {
        let nc = comp.len();
        if nc == 1 {
            coords[comp[0]] = Point2::ZERO;
            continue;
        }
        if nc == 2 {
            coords[comp[0]] = Point2::new(-0.5, 0.0);
            coords[comp[1]] = Point2::new(0.5, 0.0);
            continue;
        }
        let sub = graph.induced_subgraph_with_scratch(comp, &mut local_id);
        let sub_seed = options
            .seed
            .wrapping_add((ci as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let sub_init = match options.initial {
            Some(init) if init.len() == n => comp.iter().map(|&u| init[u]).collect(),
            _ => {
                pivot_mds_2d_graph(
                    &sub,
                    PivotMdsOptions {
                        pivots: 50,
                        seed: sub_seed,
                        component_padding: options.component_padding,
                    },
                )
                .coords
            }
        };
        let mut sub_opts = options;
        sub_opts.seed = sub_seed;
        sub_opts.initial = None;
        let sub_layout = stress_sgd_connected_2d(&sub, sub_init, sub_opts);
        max_iters = max_iters.max(sub_layout.iterations);
        all_converged &= sub_layout.converged;
        for (li, &u) in comp.iter().enumerate() {
            coords[u] = sub_layout.coords[li];
        }
    }

    pack_components(&mut coords, &components, options.component_padding);
    Layout2D {
        coords,
        iterations: max_iters,
        converged: all_converged,
    }
}

/// Compute a 2D Stress Majorization SGD layout, invoking `on_step(iter, coords)` at iteration `0`
/// and after every epoch on connected graphs (or at initial and final positions for disconnected graphs).
pub fn stress_sgd_with_callback<N, E>(
    net: &Network<N, E>,
    options: StressSgdOptions<'_>,
    mut on_step: impl FnMut(usize, &[Point2]),
) -> Layout2D {
    let graph = CompactGraph::from_network(net);
    let n = graph.n;
    if n <= 1 {
        let out = stress_sgd_2d_graph(&graph, options);
        on_step(0, &out.coords);
        return out;
    }
    let components = graph.connected_components();
    if components.len() == 1 {
        let init = match options.initial {
            Some(init) if init.len() == n => init.to_vec(),
            _ => {
                pivot_mds_2d_graph(
                    &graph,
                    PivotMdsOptions {
                        pivots: 50,
                        seed: options.seed,
                        component_padding: options.component_padding,
                    },
                )
                .coords
            }
        };
        return stress_sgd_connected_2d_with(&graph, init, options, on_step);
    }
    let out = stress_sgd_2d_graph(&graph, options);
    on_step(out.iterations, &out.coords);
    out
}

fn stress_sgd_connected_2d(
    graph: &CompactGraph,
    coords: Vec<Point2>,
    options: StressSgdOptions<'_>,
) -> Layout2D {
    stress_sgd_connected_2d_with(graph, coords, options, |_, _| {})
}

fn stress_sgd_connected_2d_with(
    graph: &CompactGraph,
    mut coords: Vec<Point2>,
    options: StressSgdOptions<'_>,
    mut on_step: impl FnMut(usize, &[Point2]),
) -> Layout2D {
    let (mut pairs, is_sparse) = build_stress_pairs(graph, options);
    if pairs.is_empty() || options.iterations == 0 {
        return Layout2D {
            coords,
            iterations: 0,
            converged: true,
        };
    }

    let (eta_max, lambda) = sgd_schedule(&pairs, options.iterations, options.eps, is_sparse);
    let mut rng = SplitMix64::new(options.seed ^ 0xa076_1d64_78bd_642f);

    // One full shuffle + fast per-epoch cache-block permutation avoids repeating
    // multi-megabyte random swaps while preserving stochastic epoch ordering.
    rng.shuffle(&mut pairs);
    const BLOCK: usize = 256;
    let num_blocks = pairs.len().div_ceil(BLOCK);
    let mut block_order: Vec<usize> = (0..num_blocks).collect();

    let mut iters_done = 0usize;
    let mut converged = false;
    on_step(0, &coords);

    for iter in 0..options.iterations {
        iters_done = iter + 1;
        let eta = eta_max * (-lambda * (iter as f64)).exp();
        if pairs.len() <= 8_192 {
            rng.shuffle(&mut pairs);
        } else {
            rng.shuffle(&mut block_order);
        }

        let mut max_delta = 0.0_f64;
        let reverse_block = iter % 2 == 1;

        let mut step_pair = |pair: StressPair| {
            let u = pair.u as usize;
            let v = pair.v as usize;
            let d = f64::from(pair.d);
            let w = 1.0 / (d * d);
            let mu = (w * eta).min(1.0);
            let u_ratio = f64::from(pair.u_ratio);
            let v_ratio = f64::from(pair.v_ratio);

            let pu = coords[u];
            let pv = coords[v];
            let dx = pu.x - pv.x;
            let dy = pu.y - pv.y;
            let dist = (dx * dx + dy * dy).sqrt();
            let (rx, ry) = if dist > 1e-12 {
                let mag = mu * (dist - d) / dist;
                (dx * mag, dy * mag)
            } else {
                let (nx, ny) = deterministic_nudge_2d(u, v);
                let mag = -mu * d;
                (nx * mag, ny * mag)
            };

            coords[u].x = pu.x - u_ratio * rx;
            coords[u].y = pu.y - u_ratio * ry;
            coords[v].x = pv.x + v_ratio * rx;
            coords[v].y = pv.y + v_ratio * ry;

            let max_ratio = u_ratio.max(v_ratio);
            let move_sq = (max_ratio * max_ratio) * (rx * rx + ry * ry);
            if move_sq > max_delta {
                max_delta = move_sq;
            }
        };

        if pairs.len() <= 8_192 {
            for &pair in &pairs {
                step_pair(pair);
            }
        } else {
            for &b in &block_order {
                let start = b * BLOCK;
                let end = (start + BLOCK).min(pairs.len());
                if reverse_block {
                    for &pair in pairs[start..end].iter().rev() {
                        step_pair(pair);
                    }
                } else {
                    for &pair in &pairs[start..end] {
                        step_pair(pair);
                    }
                }
            }
        }

        on_step(iters_done, &coords);

        if iter >= options.iterations / 2 && max_delta.sqrt() < 1e-4 {
            converged = true;
            break;
        }
    }

    Layout2D {
        coords,
        iterations: iters_done,
        converged,
    }
}

fn stress_sgd_3d_graph(graph: &CompactGraph, options: StressSgdOptions<'_>) -> Layout3D {
    let n = graph.n;
    if n == 0 {
        return Layout3D {
            coords: Vec::new(),
            iterations: 0,
            converged: true,
        };
    }
    if n == 1 {
        return Layout3D {
            coords: vec![Point3::ZERO],
            iterations: 0,
            converged: true,
        };
    }

    let components = graph.connected_components();
    if components.len() == 1 {
        let init = pivot_mds_3d_graph(
            graph,
            PivotMdsOptions {
                pivots: 50,
                seed: options.seed,
                component_padding: options.component_padding,
            },
        )
        .coords;
        return stress_sgd_connected_3d(graph, init, options);
    }

    let mut coords = vec![Point3::ZERO; n];
    let mut local_id = vec![u32::MAX; n];
    let mut max_iters = 0usize;
    let mut all_converged = true;

    for (ci, comp) in components.iter().enumerate() {
        let nc = comp.len();
        if nc == 1 {
            coords[comp[0]] = Point3::ZERO;
            continue;
        }
        if nc == 2 {
            coords[comp[0]] = Point3::new(-0.5, 0.0, 0.0);
            coords[comp[1]] = Point3::new(0.5, 0.0, 0.0);
            continue;
        }
        let sub = graph.induced_subgraph_with_scratch(comp, &mut local_id);
        let sub_seed = options
            .seed
            .wrapping_add((ci as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let sub_init = pivot_mds_3d_graph(
            &sub,
            PivotMdsOptions {
                pivots: 50,
                seed: sub_seed,
                component_padding: options.component_padding,
            },
        )
        .coords;
        let mut sub_opts = options;
        sub_opts.seed = sub_seed;
        sub_opts.initial = None;
        let sub_layout = stress_sgd_connected_3d(&sub, sub_init, sub_opts);
        max_iters = max_iters.max(sub_layout.iterations);
        all_converged &= sub_layout.converged;
        for (li, &u) in comp.iter().enumerate() {
            coords[u] = sub_layout.coords[li];
        }
    }

    pack_components_3d(&mut coords, &components, options.component_padding);
    Layout3D {
        coords,
        iterations: max_iters,
        converged: all_converged,
    }
}

fn stress_sgd_connected_3d(
    graph: &CompactGraph,
    mut coords: Vec<Point3>,
    options: StressSgdOptions<'_>,
) -> Layout3D {
    let (mut pairs, is_sparse) = build_stress_pairs(graph, options);
    if pairs.is_empty() || options.iterations == 0 {
        return Layout3D {
            coords,
            iterations: 0,
            converged: true,
        };
    }

    let (eta_max, lambda) = sgd_schedule(&pairs, options.iterations, options.eps, is_sparse);
    let mut rng = SplitMix64::new(options.seed ^ 0xe703_7ed1_a0b4_28db);
    rng.shuffle(&mut pairs);
    const BLOCK: usize = 256;
    let num_blocks = pairs.len().div_ceil(BLOCK);
    let mut block_order: Vec<usize> = (0..num_blocks).collect();

    let mut iters_done = 0usize;
    let mut converged = false;

    for iter in 0..options.iterations {
        iters_done = iter + 1;
        let eta = eta_max * (-lambda * (iter as f64)).exp();
        if pairs.len() <= 8_192 {
            rng.shuffle(&mut pairs);
        } else {
            rng.shuffle(&mut block_order);
        }

        let mut max_delta = 0.0_f64;
        let reverse_block = iter % 2 == 1;

        let mut step_pair = |pair: StressPair| {
            let u = pair.u as usize;
            let v = pair.v as usize;
            let d = f64::from(pair.d);
            let w = 1.0 / (d * d);
            let mu = (w * eta).min(1.0);
            let u_ratio = f64::from(pair.u_ratio);
            let v_ratio = f64::from(pair.v_ratio);

            let pu = coords[u];
            let pv = coords[v];
            let dx = pu.x - pv.x;
            let dy = pu.y - pv.y;
            let dz = pu.z - pv.z;
            let dist = (dx * dx + dy * dy + dz * dz).sqrt();
            let (rx, ry, rz) = if dist > 1e-12 {
                let mag = mu * (dist - d) / dist;
                (dx * mag, dy * mag, dz * mag)
            } else {
                let (nx, ny, nz) = deterministic_nudge_3d(u, v);
                let mag = -mu * d;
                (nx * mag, ny * mag, nz * mag)
            };

            coords[u].x = pu.x - u_ratio * rx;
            coords[u].y = pu.y - u_ratio * ry;
            coords[u].z = pu.z - u_ratio * rz;
            coords[v].x = pv.x + v_ratio * rx;
            coords[v].y = pv.y + v_ratio * ry;
            coords[v].z = pv.z + v_ratio * rz;

            let max_ratio = u_ratio.max(v_ratio);
            let move_sq = (max_ratio * max_ratio) * (rx * rx + ry * ry + rz * rz);
            if move_sq > max_delta {
                max_delta = move_sq;
            }
        };

        if pairs.len() <= 8_192 {
            for &pair in &pairs {
                step_pair(pair);
            }
        } else {
            for &b in &block_order {
                let start = b * BLOCK;
                let end = (start + BLOCK).min(pairs.len());
                if reverse_block {
                    for &pair in pairs[start..end].iter().rev() {
                        step_pair(pair);
                    }
                } else {
                    for &pair in &pairs[start..end] {
                        step_pair(pair);
                    }
                }
            }
        }

        if iter >= options.iterations / 2 && max_delta.sqrt() < 1e-4 {
            converged = true;
            break;
        }
    }

    Layout3D {
        coords,
        iterations: iters_done,
        converged,
    }
}
