//! Force-directed 2D and 3D graph layouts: ForceAtlas2 and Fruchterman–Reingold.
//!
//! Both algorithms reuse Barnes–Hut trees and scratch buffers across iterations
//! (zero allocations inside the simulation loop) and produce bit-exact identical
//! coordinates in serial and `--features parallel` builds.

use crate::barnes_hut::{
    OctTree, QuadTree, exact_repulsive_force_2d, exact_repulsive_force_3d,
};
use crate::geometry::{
    CompactGraph, Layout2D, Layout3D, Point2, Point3, bounds_2d, bounds_3d,
    initial_positions_2d, initial_positions_3d, pack_components, pack_components_3d,
};
use networky::Network;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

const EXACT_FALLBACK_N: usize = 32;
#[cfg(feature = "parallel")]
const PARALLEL_THRESHOLD_N: usize = 512;

/// Configuration for [`force_atlas2`] and [`force_atlas2_3d`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ForceAtlas2Options<'a> {
    /// Maximum number of simulation iterations.
    pub iterations: usize,
    /// Use LinLog attraction `ln(1 + d)` instead of linear attraction `d` (sharper clusters).
    pub lin_log: bool,
    /// Use distance-proportional strong gravity instead of constant-magnitude gravity.
    pub strong_gravity: bool,
    /// Gravity pull strength toward the origin.
    pub gravity: f64,
    /// Repulsion scaling constant `k_r`.
    pub scaling_ratio: f64,
    /// Barnes–Hut opening angle (`0.0` disables approximation and computes exact all-pairs).
    pub barnes_hut_theta: f64,
    /// Adaptive global speed jitter tolerance (Jacomy et al. 2014).
    pub jitter_tolerance: f64,
    /// Early-stopping threshold on relative maximum node displacement.
    pub convergence_tol: f64,
    /// Deterministic PRNG seed used when `initial` is `None`.
    pub seed: u64,
    /// Optional warm-start 2D positions (must have length `net.node_count()` if provided).
    pub initial: Option<&'a [Point2]>,
}

impl Default for ForceAtlas2Options<'_> {
    fn default() -> Self {
        Self {
            iterations: 200,
            lin_log: false,
            strong_gravity: false,
            gravity: 1.0,
            scaling_ratio: 2.0,
            barnes_hut_theta: 0.8,
            jitter_tolerance: 1.0,
            convergence_tol: 1e-4,
            seed: 42,
            initial: None,
        }
    }
}

/// Compute a 2D ForceAtlas2 layout (Jacomy et al., 2014).
pub fn force_atlas2<N, E>(net: &Network<N, E>, options: ForceAtlas2Options<'_>) -> Layout2D {
    let graph = CompactGraph::from_network(net);
    force_atlas2_graph_with(&graph, options, |_, _| {})
}

/// Compute a 2D ForceAtlas2 layout, invoking `on_step(iter, coords)` at iteration `0` (initial
/// positions) and after every iteration `1..=iterations`.
pub fn force_atlas2_with_callback<N, E>(
    net: &Network<N, E>,
    options: ForceAtlas2Options<'_>,
    on_step: impl FnMut(usize, &[Point2]),
) -> Layout2D {
    let graph = CompactGraph::from_network(net);
    force_atlas2_graph_with(&graph, options, on_step)
}

pub(crate) fn force_atlas2_graph(
    graph: &CompactGraph,
    options: ForceAtlas2Options<'_>,
) -> Layout2D {
    force_atlas2_graph_with(graph, options, |_, _| {})
}

fn force_atlas2_graph_with(
    graph: &CompactGraph,
    options: ForceAtlas2Options<'_>,
    mut on_step: impl FnMut(usize, &[Point2]),
) -> Layout2D {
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

    let init_scale = (n as f64).sqrt().max(1.0);
    let mut coords = match options.initial {
        Some(init) if init.len() == n => init.to_vec(),
        _ => initial_positions_2d(n, init_scale, options.seed),
    };

    let masses: Vec<f64> = (0..n).map(|u| graph.degree(u) as f64 + 1.0).collect();
    let mut forces = vec![Point2::ZERO; n];
    let mut prev_forces = vec![Point2::ZERO; n];
    let mut tree = QuadTree::default();

    let use_bh = options.barnes_hut_theta > 0.0 && n > EXACT_FALLBACK_N;
    let theta = options.barnes_hut_theta;
    let kr = options.scaling_ratio;
    let gravity = options.gravity;
    let strong_gravity = options.strong_gravity;
    let lin_log = options.lin_log;
    let max_step = 10.0 * init_scale;

    let mut speed = 1.0_f64;
    let mut iters_done = 0usize;
    let mut converged = false;
    on_step(0, &coords);

    for iter in 0..options.iterations {
        iters_done = iter + 1;
        if use_bh {
            tree.rebuild(&coords, &masses);
        }

        let compute_node = |u: usize| -> Point2 {
            let pos = coords[u];
            let m_u = masses[u];

            // Degree-weighted repulsion: k_r * (d_u + 1) * sum_v (d_v + 1) * (x_u - x_v) / ||x_u - x_v||^2
            let rep_field = if use_bh {
                tree.repulsive_force(u, pos, theta)
            } else {
                exact_repulsive_force_2d(&coords, &masses, u)
            };
            let mut fx = kr * m_u * rep_field.x;
            let mut fy = kr * m_u * rep_field.y;

            // Edge attraction in deterministic ascending neighbor order.
            for &v_u32 in graph.neighbors(u) {
                let other = coords[v_u32 as usize];
                let dx = other.x - pos.x;
                let dy = other.y - pos.y;
                if lin_log {
                    let dist = (dx * dx + dy * dy).sqrt();
                    if dist > 1e-12 {
                        let factor = (1.0 + dist).ln() / dist;
                        fx += dx * factor;
                        fy += dy * factor;
                    }
                } else {
                    fx += dx;
                    fy += dy;
                }
            }

            // Gravity toward origin.
            if gravity != 0.0 {
                if strong_gravity {
                    fx -= gravity * m_u * pos.x;
                    fy -= gravity * m_u * pos.y;
                } else {
                    let dist = pos.norm();
                    if dist > 1e-12 {
                        let factor = gravity * m_u / dist;
                        fx -= pos.x * factor;
                        fy -= pos.y * factor;
                    }
                }
            }

            Point2::new(fx, fy)
        };

        #[cfg(feature = "parallel")]
        if n >= PARALLEL_THRESHOLD_N {
            forces
                .par_iter_mut()
                .enumerate()
                .for_each(|(u, slot)| *slot = compute_node(u));
        } else {
            for (u, slot) in forces.iter_mut().enumerate() {
                *slot = compute_node(u);
            }
        }

        #[cfg(not(feature = "parallel"))]
        for (u, slot) in forces.iter_mut().enumerate() {
            *slot = compute_node(u);
        }

        // Deterministic sequential global swing & traction accumulation for bit-exactness.
        let mut total_swing = 0.0;
        let mut total_traction = 0.0;
        for u in 0..n {
            let f = forces[u];
            let fp = prev_forces[u];
            let swing = (f - fp).norm();
            let traction = 0.5 * (f + fp).norm();
            total_swing += masses[u] * swing;
            total_traction += masses[u] * traction;
        }

        let target_speed = if total_swing > 1e-12 {
            options.jitter_tolerance * total_traction / total_swing
        } else {
            speed
        };
        let rise = (target_speed - speed).min(0.5 * speed);
        speed = (speed + rise).clamp(1e-4, 10.0);

        let mut max_disp = 0.0_f64;
        for u in 0..n {
            let f = forces[u];
            let swing = (f - prev_forces[u]).norm();
            let local_speed = speed / (1.0 + speed * swing.sqrt());
            let mut dx = f.x * local_speed;
            let mut dy = f.y * local_speed;
            let step = (dx * dx + dy * dy).sqrt();
            if step > max_step {
                let s = max_step / step;
                dx *= s;
                dy *= s;
                max_disp = max_disp.max(max_step);
            } else {
                max_disp = max_disp.max(step);
            }
            coords[u].x += dx;
            coords[u].y += dy;
            prev_forces[u] = f;
        }

        on_step(iters_done, &coords);

        if iter >= 10 && options.convergence_tol > 0.0 {
            let ([min_x, min_y], [max_x, max_y]) = bounds_2d(&coords);
            let span = (max_x - min_x).max(max_y - min_y).max(1.0);
            if max_disp < options.convergence_tol * span {
                converged = true;
                break;
            }
        }
    }

    Layout2D {
        coords,
        iterations: iters_done,
        converged,
    }
}

/// Compute a 3D ForceAtlas2 layout (Jacomy et al., 2014).
pub fn force_atlas2_3d<N, E>(net: &Network<N, E>, options: ForceAtlas2Options<'_>) -> Layout3D {
    let graph = CompactGraph::from_network(net);
    force_atlas2_3d_with_initial(&graph, options, None)
}

/// Compute a 3D ForceAtlas2 layout with optional 3D warm-start positions.
pub fn force_atlas2_3d_warm<N, E>(
    net: &Network<N, E>,
    options: ForceAtlas2Options<'_>,
    initial: Option<&[Point3]>,
) -> Layout3D {
    let graph = CompactGraph::from_network(net);
    force_atlas2_3d_with_initial(&graph, options, initial)
}

fn force_atlas2_3d_with_initial(
    graph: &CompactGraph,
    options: ForceAtlas2Options<'_>,
    initial: Option<&[Point3]>,
) -> Layout3D {
    let n = graph.n;
    if n == 0 {
        return Layout3D {
            coords: Vec::new(),
            iterations: 0,
            converged: true,
        };
    }
    if n == 1 {
        let p = initial
            .and_then(|init| init.first().copied())
            .unwrap_or(Point3::ZERO);
        return Layout3D {
            coords: vec![p],
            iterations: 0,
            converged: true,
        };
    }

    let init_scale = (n as f64).cbrt().max(1.0);
    let mut coords = match initial {
        Some(init) if init.len() == n => init.to_vec(),
        _ => initial_positions_3d(n, init_scale, options.seed),
    };

    let masses: Vec<f64> = (0..n).map(|u| graph.degree(u) as f64 + 1.0).collect();
    let mut forces = vec![Point3::ZERO; n];
    let mut prev_forces = vec![Point3::ZERO; n];
    let mut tree = OctTree::default();

    let use_bh = options.barnes_hut_theta > 0.0 && n > EXACT_FALLBACK_N;
    let theta = options.barnes_hut_theta;
    let kr = options.scaling_ratio;
    let gravity = options.gravity;
    let strong_gravity = options.strong_gravity;
    let lin_log = options.lin_log;
    let max_step = 10.0 * init_scale;

    let mut speed = 1.0_f64;
    let mut iters_done = 0usize;
    let mut converged = false;

    for iter in 0..options.iterations {
        iters_done = iter + 1;
        if use_bh {
            tree.rebuild(&coords, &masses);
        }

        let compute_node = |u: usize| -> Point3 {
            let pos = coords[u];
            let m_u = masses[u];

            let rep_field = if use_bh {
                tree.repulsive_force(u, pos, theta)
            } else {
                exact_repulsive_force_3d(&coords, &masses, u)
            };
            let mut fx = kr * m_u * rep_field.x;
            let mut fy = kr * m_u * rep_field.y;
            let mut fz = kr * m_u * rep_field.z;

            for &v_u32 in graph.neighbors(u) {
                let other = coords[v_u32 as usize];
                let dx = other.x - pos.x;
                let dy = other.y - pos.y;
                let dz = other.z - pos.z;
                if lin_log {
                    let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                    if dist > 1e-12 {
                        let factor = (1.0 + dist).ln() / dist;
                        fx += dx * factor;
                        fy += dy * factor;
                        fz += dz * factor;
                    }
                } else {
                    fx += dx;
                    fy += dy;
                    fz += dz;
                }
            }

            if gravity != 0.0 {
                if strong_gravity {
                    fx -= gravity * m_u * pos.x;
                    fy -= gravity * m_u * pos.y;
                    fz -= gravity * m_u * pos.z;
                } else {
                    let dist = pos.norm();
                    if dist > 1e-12 {
                        let factor = gravity * m_u / dist;
                        fx -= pos.x * factor;
                        fy -= pos.y * factor;
                        fz -= pos.z * factor;
                    }
                }
            }

            Point3::new(fx, fy, fz)
        };

        #[cfg(feature = "parallel")]
        if n >= PARALLEL_THRESHOLD_N {
            forces
                .par_iter_mut()
                .enumerate()
                .for_each(|(u, slot)| *slot = compute_node(u));
        } else {
            for (u, slot) in forces.iter_mut().enumerate() {
                *slot = compute_node(u);
            }
        }

        #[cfg(not(feature = "parallel"))]
        for (u, slot) in forces.iter_mut().enumerate() {
            *slot = compute_node(u);
        }

        let mut total_swing = 0.0;
        let mut total_traction = 0.0;
        for u in 0..n {
            let f = forces[u];
            let fp = prev_forces[u];
            let swing = (f - fp).norm();
            let traction = 0.5 * (f + fp).norm();
            total_swing += masses[u] * swing;
            total_traction += masses[u] * traction;
        }

        let target_speed = if total_swing > 1e-12 {
            options.jitter_tolerance * total_traction / total_swing
        } else {
            speed
        };
        let rise = (target_speed - speed).min(0.5 * speed);
        speed = (speed + rise).clamp(1e-4, 10.0);

        let mut max_disp = 0.0_f64;
        for u in 0..n {
            let f = forces[u];
            let swing = (f - prev_forces[u]).norm();
            let local_speed = speed / (1.0 + speed * swing.sqrt());
            let mut dx = f.x * local_speed;
            let mut dy = f.y * local_speed;
            let mut dz = f.z * local_speed;
            let step = (dx * dx + dy * dy + dz * dz).sqrt();
            if step > max_step {
                let s = max_step / step;
                dx *= s;
                dy *= s;
                dz *= s;
                max_disp = max_disp.max(max_step);
            } else {
                max_disp = max_disp.max(step);
            }
            coords[u].x += dx;
            coords[u].y += dy;
            coords[u].z += dz;
            prev_forces[u] = f;
        }

        if iter >= 10 && options.convergence_tol > 0.0 {
            let ([min_x, min_y, min_z], [max_x, max_y, max_z]) = bounds_3d(&coords);
            let span = (max_x - min_x)
                .max(max_y - min_y)
                .max(max_z - min_z)
                .max(1.0);
            if max_disp < options.convergence_tol * span {
                converged = true;
                break;
            }
        }
    }

    Layout3D {
        coords,
        iterations: iters_done,
        converged,
    }
}

/// Configuration for [`fruchterman_reingold`] and [`fruchterman_reingold_3d`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FruchtermanReingoldOptions {
    /// Maximum number of cooling iterations.
    pub iterations: usize,
    /// Layout frame area (2D) or volume (3D) for optimal distance `k = c * (area / N)^(1/d)`.
    pub area: f64,
    /// Scale factor `c` in `k = c * sqrt(area / N)`.
    pub optimal_distance_scale: f64,
    /// Optional initial temperature (defaults to `0.1 * side`).
    pub initial_temperature: Option<f64>,
    /// Switch from exact `O(N^2)` repulsion to Barnes–Hut when `N > barnes_hut_threshold`.
    pub barnes_hut_threshold: usize,
    /// Barnes–Hut opening angle when active (`0.0` forces exact all-pairs).
    pub barnes_hut_theta: f64,
    /// Early-stopping threshold on relative maximum displacement.
    pub convergence_tol: f64,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Padding used when packing disconnected components.
    pub component_padding: f64,
}

impl Default for FruchtermanReingoldOptions {
    fn default() -> Self {
        Self {
            iterations: 100,
            area: 1.0,
            optimal_distance_scale: 1.0,
            initial_temperature: None,
            barnes_hut_threshold: 256,
            barnes_hut_theta: 0.8,
            convergence_tol: 1e-4,
            seed: 42,
            component_padding: 0.25,
        }
    }
}

/// Compute a 2D Fruchterman–Reingold spring-embedder layout.
///
/// Automatically uses Barnes–Hut repulsion when a component exceeds
/// [`FruchtermanReingoldOptions::barnes_hut_threshold`] and packs disconnected
/// components cleanly with [`pack_components`].
pub fn fruchterman_reingold<N, E>(
    net: &Network<N, E>,
    options: FruchtermanReingoldOptions,
) -> Layout2D {
    let graph = CompactGraph::from_network(net);
    fruchterman_reingold_graph(&graph, options)
}

pub(crate) fn fruchterman_reingold_graph(
    graph: &CompactGraph,
    options: FruchtermanReingoldOptions,
) -> Layout2D {
    let n = graph.n;
    if n == 0 {
        return Layout2D {
            coords: Vec::new(),
            iterations: 0,
            converged: true,
        };
    }
    if n == 1 {
        return Layout2D {
            coords: vec![Point2::ZERO],
            iterations: 0,
            converged: true,
        };
    }

    let components = graph.connected_components();
    if components.len() == 1 {
        return fr_connected_2d(graph, options);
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
            let k = options.optimal_distance_scale * (options.area.max(1e-6) / 2.0).sqrt();
            coords[comp[0]] = Point2::new(-0.5 * k, 0.0);
            coords[comp[1]] = Point2::new(0.5 * k, 0.0);
            continue;
        }
        let sub = graph.induced_subgraph_with_scratch(comp, &mut local_id);
        let mut sub_opts = options;
        sub_opts.area = options.area * (nc as f64 / n as f64);
        sub_opts.seed = options
            .seed
            .wrapping_add((ci as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let sub_layout = fr_connected_2d(&sub, sub_opts);
        max_iters = max_iters.max(sub_layout.iterations);
        all_converged &= sub_layout.converged;
        for (li, &u) in comp.iter().enumerate() {
            coords[u] = sub_layout.coords[li];
        }
    }

    let pad = if options.component_padding > 0.0 {
        options.component_padding
    } else {
        (options.area.max(1e-6) / n as f64).sqrt()
    };
    pack_components(&mut coords, &components, pad);

    Layout2D {
        coords,
        iterations: max_iters,
        converged: all_converged,
    }
}

/// Compute a 2D Fruchterman–Reingold layout, invoking `on_step(iter, coords)` on connected graphs
/// (or at initial and final positions for disconnected graphs).
pub fn fruchterman_reingold_with_callback<N, E>(
    net: &Network<N, E>,
    options: FruchtermanReingoldOptions,
    mut on_step: impl FnMut(usize, &[Point2]),
) -> Layout2D {
    let graph = CompactGraph::from_network(net);
    if graph.n <= 1 {
        let out = fruchterman_reingold(net, options);
        on_step(0, &out.coords);
        return out;
    }
    let components = graph.connected_components();
    if components.len() == 1 {
        return fr_connected_2d_with(&graph, options, on_step);
    }
    let out = fruchterman_reingold(net, options);
    on_step(out.iterations, &out.coords);
    out
}

fn fr_connected_2d(graph: &CompactGraph, options: FruchtermanReingoldOptions) -> Layout2D {
    fr_connected_2d_with(graph, options, |_, _| {})
}

fn fr_connected_2d_with(
    graph: &CompactGraph,
    options: FruchtermanReingoldOptions,
    mut on_step: impl FnMut(usize, &[Point2]),
) -> Layout2D {
    let n = graph.n;
    let area = options.area.max(1e-9);
    let side = area.sqrt();
    let k = (options.optimal_distance_scale * (area / n as f64).sqrt()).max(1e-9);
    let k_sq = k * k;
    let inv_k = 1.0 / k;

    let mut coords = initial_positions_2d(n, 0.5 * side, options.seed);
    let masses = vec![1.0_f64; n];
    let mut forces = vec![Point2::ZERO; n];
    let mut tree = QuadTree::default();

    let use_bh = n > options.barnes_hut_threshold && options.barnes_hut_theta > 0.0;
    let theta = options.barnes_hut_theta;
    let t0 = options.initial_temperature.unwrap_or(0.1 * side).max(1e-9);
    let iters = options.iterations;

    let mut iters_done = 0usize;
    let mut converged = false;
    on_step(0, &coords);

    for iter in 0..iters {
        iters_done = iter + 1;
        let temp = t0 * (1.0 - iter as f64 / iters as f64);
        if temp <= 1e-12 {
            converged = true;
            break;
        }

        if use_bh {
            tree.rebuild(&coords, &masses);
        }

        let compute_node = |u: usize| -> Point2 {
            let pos = coords[u];
            let rep = if use_bh {
                tree.repulsive_force(u, pos, theta)
            } else {
                exact_repulsive_force_2d(&coords, &masses, u)
            };
            let mut fx = k_sq * rep.x;
            let mut fy = k_sq * rep.y;

            for &v_u32 in graph.neighbors(u) {
                let other = coords[v_u32 as usize];
                let dx = other.x - pos.x;
                let dy = other.y - pos.y;
                let dist = (dx * dx + dy * dy).sqrt();
                let factor = dist * inv_k;
                fx += dx * factor;
                fy += dy * factor;
            }
            Point2::new(fx, fy)
        };

        #[cfg(feature = "parallel")]
        if n >= PARALLEL_THRESHOLD_N {
            forces
                .par_iter_mut()
                .enumerate()
                .for_each(|(u, slot)| *slot = compute_node(u));
        } else {
            for (u, slot) in forces.iter_mut().enumerate() {
                *slot = compute_node(u);
            }
        }

        #[cfg(not(feature = "parallel"))]
        for (u, slot) in forces.iter_mut().enumerate() {
            *slot = compute_node(u);
        }

        let mut max_disp = 0.0_f64;
        for u in 0..n {
            let f = forces[u];
            let norm = f.norm();
            if norm > 1e-15 {
                let step = norm.min(temp);
                let scale = step / norm;
                coords[u].x += f.x * scale;
                coords[u].y += f.y * scale;
                max_disp = max_disp.max(step);
            }
        }

        on_step(iters_done, &coords);

        if iter >= 5 && options.convergence_tol > 0.0 && max_disp < options.convergence_tol * k {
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

/// Compute a 3D Fruchterman–Reingold spring-embedder layout.
pub fn fruchterman_reingold_3d<N, E>(
    net: &Network<N, E>,
    options: FruchtermanReingoldOptions,
) -> Layout3D {
    let graph = CompactGraph::from_network(net);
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
        return fr_connected_3d(&graph, options);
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
            let k = options.optimal_distance_scale * (options.area.max(1e-6) / 2.0).cbrt();
            coords[comp[0]] = Point3::new(-0.5 * k, 0.0, 0.0);
            coords[comp[1]] = Point3::new(0.5 * k, 0.0, 0.0);
            continue;
        }
        let sub = graph.induced_subgraph_with_scratch(comp, &mut local_id);
        let mut sub_opts = options;
        sub_opts.area = options.area * (nc as f64 / n as f64);
        sub_opts.seed = options
            .seed
            .wrapping_add((ci as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let sub_layout = fr_connected_3d(&sub, sub_opts);
        max_iters = max_iters.max(sub_layout.iterations);
        all_converged &= sub_layout.converged;
        for (li, &u) in comp.iter().enumerate() {
            coords[u] = sub_layout.coords[li];
        }
    }

    let pad = if options.component_padding > 0.0 {
        options.component_padding
    } else {
        (options.area.max(1e-6) / n as f64).cbrt()
    };
    pack_components_3d(&mut coords, &components, pad);

    Layout3D {
        coords,
        iterations: max_iters,
        converged: all_converged,
    }
}

fn fr_connected_3d(graph: &CompactGraph, options: FruchtermanReingoldOptions) -> Layout3D {
    let n = graph.n;
    let vol = options.area.max(1e-9);
    let side = vol.cbrt();
    let k = (options.optimal_distance_scale * (vol / n as f64).cbrt()).max(1e-9);
    let k_sq = k * k;
    let inv_k = 1.0 / k;

    let mut coords = initial_positions_3d(n, 0.5 * side, options.seed);
    let masses = vec![1.0_f64; n];
    let mut forces = vec![Point3::ZERO; n];
    let mut tree = OctTree::default();

    let use_bh = n > options.barnes_hut_threshold && options.barnes_hut_theta > 0.0;
    let theta = options.barnes_hut_theta;
    let t0 = options.initial_temperature.unwrap_or(0.1 * side).max(1e-9);
    let iters = options.iterations;

    let mut iters_done = 0usize;
    let mut converged = false;

    for iter in 0..iters {
        iters_done = iter + 1;
        let temp = t0 * (1.0 - iter as f64 / iters as f64);
        if temp <= 1e-12 {
            converged = true;
            break;
        }

        if use_bh {
            tree.rebuild(&coords, &masses);
        }

        let compute_node = |u: usize| -> Point3 {
            let pos = coords[u];
            let rep = if use_bh {
                tree.repulsive_force(u, pos, theta)
            } else {
                exact_repulsive_force_3d(&coords, &masses, u)
            };
            let mut fx = k_sq * rep.x;
            let mut fy = k_sq * rep.y;
            let mut fz = k_sq * rep.z;

            for &v_u32 in graph.neighbors(u) {
                let other = coords[v_u32 as usize];
                let dx = other.x - pos.x;
                let dy = other.y - pos.y;
                let dz = other.z - pos.z;
                let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                let factor = dist * inv_k;
                fx += dx * factor;
                fy += dy * factor;
                fz += dz * factor;
            }
            Point3::new(fx, fy, fz)
        };

        #[cfg(feature = "parallel")]
        if n >= PARALLEL_THRESHOLD_N {
            forces
                .par_iter_mut()
                .enumerate()
                .for_each(|(u, slot)| *slot = compute_node(u));
        } else {
            for (u, slot) in forces.iter_mut().enumerate() {
                *slot = compute_node(u);
            }
        }

        #[cfg(not(feature = "parallel"))]
        for (u, slot) in forces.iter_mut().enumerate() {
            *slot = compute_node(u);
        }

        let mut max_disp = 0.0_f64;
        for u in 0..n {
            let f = forces[u];
            let norm = f.norm();
            if norm > 1e-15 {
                let step = norm.min(temp);
                let scale = step / norm;
                coords[u].x += f.x * scale;
                coords[u].y += f.y * scale;
                coords[u].z += f.z * scale;
                max_disp = max_disp.max(step);
            }
        }

        if iter >= 5 && options.convergence_tol > 0.0 && max_disp < options.convergence_tol * k {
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

#[cfg(test)]
mod tests {
    use super::*;
    use networky::{Generator, generate};

    #[cfg(feature = "parallel")]
    #[test]
    fn force_atlas2_serial_parallel_bit_exact() {
        let net = generate(
            600,
            Generator::SmallWorld {
                degree: 6,
                rewire_pct: 12.0,
                seed: 7,
            },
        )
        .unwrap();
        let opts = ForceAtlas2Options {
            iterations: 20,
            lin_log: true,
            strong_gravity: false,
            gravity: 1.0,
            scaling_ratio: 2.0,
            barnes_hut_theta: 0.8,
            seed: 99,
            ..Default::default()
        };

        // Run in default multi-threaded pool.
        let par_layout = force_atlas2(&net, opts);
        let par_3d = force_atlas2_3d(&net, opts);

        // Run in a dedicated single-threaded pool to verify bit-exact parity.
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let (seq_layout, seq_3d) =
            pool.install(|| (force_atlas2(&net, opts), force_atlas2_3d(&net, opts)));

        assert_eq!(par_layout.iterations, seq_layout.iterations);
        assert_eq!(par_layout.converged, seq_layout.converged);
        for (a, b) in par_layout.coords.iter().zip(&seq_layout.coords) {
            assert_eq!(a.x.to_bits(), b.x.to_bits());
            assert_eq!(a.y.to_bits(), b.y.to_bits());
        }

        assert_eq!(par_3d.iterations, seq_3d.iterations);
        for (a, b) in par_3d.coords.iter().zip(&seq_3d.coords) {
            assert_eq!(a.x.to_bits(), b.x.to_bits());
            assert_eq!(a.y.to_bits(), b.y.to_bits());
            assert_eq!(a.z.to_bits(), b.z.to_bits());
        }

        // Also check Fruchterman–Reingold bit-exact parity above Barnes–Hut + parallel threshold.
        let big = generate(600, Generator::ScaleFree { seed: 13 }).unwrap();
        let fr_opts = FruchtermanReingoldOptions {
            iterations: 15,
            barnes_hut_threshold: 256,
            seed: 55,
            ..Default::default()
        };
        let par_fr = fruchterman_reingold(&big, fr_opts);
        let seq_fr = pool.install(|| fruchterman_reingold(&big, fr_opts));
        for (a, b) in par_fr.coords.iter().zip(&seq_fr.coords) {
            assert_eq!(a.x.to_bits(), b.x.to_bits());
            assert_eq!(a.y.to_bits(), b.y.to_bits());
        }
    }

    #[test]
    fn force_atlas2_exact_and_bh_both_finite() {
        let net = generate(60, Generator::ScaleFree { seed: 42 }).unwrap();
        let l1 = force_atlas2(
            &net,
            ForceAtlas2Options {
                iterations: 30,
                barnes_hut_theta: 0.0,
                ..Default::default()
            },
        );
        let l2 = force_atlas2(
            &net,
            ForceAtlas2Options {
                iterations: 30,
                barnes_hut_theta: 0.8,
                strong_gravity: true,
                lin_log: true,
                ..Default::default()
            },
        );
        for p in l1.coords.iter().chain(&l2.coords) {
            assert!(p.x.is_finite() && p.y.is_finite());
        }
    }
}
