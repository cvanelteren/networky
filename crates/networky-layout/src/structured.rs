//! Community-clustered and geometric 2D layouts:
//! Leiden-clustered backbone, circular, onion-shell, and radial tree layouts.

use crate::force::{ForceAtlas2Options, force_atlas2_graph};
use crate::geometry::{CompactGraph, Layout2D, Point2, pack_components};
use crate::mds::{PivotMdsOptions, StressSgdOptions, pivot_mds_2d_graph, stress_sgd_2d_graph};
use crate::metrics::remove_overlaps;
use crate::spectral::fiedler_vector;
use networky::{LeidenOptions, Network, leiden, leiden_with, onion_decomposition};
use std::f64::consts::TAU;

/// Configuration for [`community_layout`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CommunityLayoutOptions {
    /// Options passed to `networky::leiden_with` for community partitioning.
    pub leiden: LeidenOptions,
    /// Number of global ForceAtlas2 polish iterations after community placement.
    pub polish_iterations: usize,
    /// Minimum clearance between community disks before polish.
    pub community_padding: f64,
    /// Deterministic PRNG seed for backbone, intra-community, and polish steps.
    pub seed: u64,
}

impl Default for CommunityLayoutOptions {
    fn default() -> Self {
        Self {
            leiden: LeidenOptions::default(),
            polish_iterations: 40,
            community_padding: 1.5,
            seed: 42,
        }
    }
}

/// Leiden-clustered backbone layout:
///
/// 1. Partitions the graph via `networky::leiden_with`.
/// 2. Lays out the community super-graph with Stress SGD.
/// 3. Assigns each community a disk proportional to `sqrt(|C|)` and separates disks with
///    [`remove_overlaps`].
/// 4. Lays out nodes inside each community independently and maps them into their disk.
/// 5. Runs a short global ForceAtlas2 polish so inter-community edges align cleanly.
pub fn community_layout<N, E>(net: &Network<N, E>, options: CommunityLayoutOptions) -> Layout2D {
    let graph = CompactGraph::from_network(net);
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

    let partition = leiden_with(net, options.leiden).unwrap_or_else(|_| leiden(net));
    let c_count = partition.community_count;
    if c_count <= 1 {
        let init = pivot_mds_2d_graph(
            &graph,
            PivotMdsOptions {
                pivots: 50,
                seed: options.seed,
                component_padding: 1.5,
            },
        );
        return force_atlas2_graph(
            &graph,
            ForceAtlas2Options {
                iterations: options.polish_iterations.max(60),
                lin_log: true,
                gravity: 0.5,
                scaling_ratio: 2.0,
                seed: options.seed,
                initial: Some(&init.coords),
                ..Default::default()
            },
        );
    }

    // Group node indices by community ID (strictly O(N)).
    let mut members: Vec<Vec<usize>> = vec![Vec::new(); c_count];
    for (u, &cid) in partition.membership.iter().enumerate() {
        members[cid as usize].push(u);
    }

    // Build unweighted community super-graph edges deterministically.
    let mut super_edges: Vec<(u32, u32)> = Vec::new();
    for &(u, v) in &graph.endpoints {
        let cu = partition.membership[u as usize];
        let cv = partition.membership[v as usize];
        if cu != cv {
            let (a, b) = if cu < cv { (cu, cv) } else { (cv, cu) };
            super_edges.push((a, b));
        }
    }
    let super_graph = CompactGraph::from_edges(c_count, super_edges);

    // Lay out community super-graph centers.
    let mut centers = if c_count <= 500 {
        stress_sgd_2d_graph(
            &super_graph,
            StressSgdOptions {
                iterations: 25,
                seed: options.seed,
                component_padding: options.community_padding.max(1.5),
                ..Default::default()
            },
        )
        .coords
    } else {
        pivot_mds_2d_graph(
            &super_graph,
            PivotMdsOptions {
                pivots: 50,
                seed: options.seed,
                component_padding: options.community_padding.max(1.5),
            },
        )
        .coords
    };

    // Proportional disk radii: area proportional to community size.
    let radii: Vec<f64> = members
        .iter()
        .map(|m| (m.len() as f64).sqrt().max(1.0))
        .collect();
    let mean_r: f64 = radii.iter().sum::<f64>() / (c_count as f64);

    // Scale super-graph spacing to match disk diameters before overlap removal.
    let target_edge_len = 2.2 * mean_r + options.community_padding;
    if !super_graph.endpoints.is_empty() {
        let mut sum_d = 0.0;
        for &(a, b) in &super_graph.endpoints {
            sum_d += centers[a as usize].distance(centers[b as usize]);
        }
        let mean_d = sum_d / (super_graph.endpoints.len() as f64);
        if mean_d > 1e-9 {
            let scale = target_edge_len / mean_d;
            for p in &mut centers {
                p.x *= scale;
                p.y *= scale;
            }
        }
    } else {
        for p in &mut centers {
            p.x *= target_edge_len;
            p.y *= target_edge_len;
        }
    }

    remove_overlaps(&mut centers, &radii, options.community_padding, 120);

    // Lay out each community internally and map into its assigned disk.
    let mut coords = vec![Point2::ZERO; n];
    let mut local_id = vec![u32::MAX; n];

    for (c, comp) in members.iter().enumerate() {
        let nc = comp.len();
        let center = centers[c];
        let radius = radii[c];
        if nc == 0 {
            continue;
        }
        if nc == 1 {
            coords[comp[0]] = center;
            continue;
        }
        if nc == 2 {
            let off = 0.4 * radius;
            coords[comp[0]] = Point2::new(center.x - off, center.y);
            coords[comp[1]] = Point2::new(center.x + off, center.y);
            continue;
        }

        let sub = graph.induced_subgraph_with_scratch(comp, &mut local_id);
        let sub_seed = options
            .seed
            .wrapping_add((c as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let local_pts = if nc <= 250 {
            stress_sgd_2d_graph(
                &sub,
                StressSgdOptions {
                    iterations: 15,
                    exact_threshold: 250,
                    seed: sub_seed,
                    component_padding: 0.5,
                    ..Default::default()
                },
            )
            .coords
        } else {
            pivot_mds_2d_graph(
                &sub,
                PivotMdsOptions {
                    pivots: 32,
                    seed: sub_seed,
                    component_padding: 0.5,
                },
            )
            .coords
        };

        // Center local coordinates and fit within 0.85 * radius.
        let mut mean_x = 0.0;
        let mut mean_y = 0.0;
        for &p in &local_pts {
            mean_x += p.x;
            mean_y += p.y;
        }
        mean_x /= nc as f64;
        mean_y /= nc as f64;

        let mut max_r = 0.0_f64;
        for &p in &local_pts {
            let dx = p.x - mean_x;
            let dy = p.y - mean_y;
            let r = (dx * dx + dy * dy).sqrt();
            if r > max_r {
                max_r = r;
            }
        }
        let scale = if max_r > 1e-12 {
            (0.85 * radius) / max_r
        } else {
            0.0
        };

        for (li, &u) in comp.iter().enumerate() {
            let p = local_pts[li];
            coords[u] = Point2::new(
                center.x + (p.x - mean_x) * scale,
                center.y + (p.y - mean_y) * scale,
            );
        }
    }

    if options.polish_iterations == 0 {
        return Layout2D {
            coords,
            iterations: 0,
            converged: true,
        };
    }

    // Short global ForceAtlas2 polish to align inter-community edges cleanly.
    force_atlas2_graph(
        &graph,
        ForceAtlas2Options {
            iterations: options.polish_iterations,
            lin_log: true,
            strong_gravity: false,
            gravity: 0.25,
            scaling_ratio: 1.5,
            barnes_hut_theta: 0.8,
            jitter_tolerance: 0.5,
            convergence_tol: 1e-4,
            seed: options.seed,
            initial: Some(&coords),
        },
    )
}

/// Vertex ordering strategy around the circle for [`circular_layout`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CircularOrder {
    /// Place nodes in ascending node-ID order.
    #[default]
    NodeId,
    /// Place nodes in breadth-first traversal order starting from `start`.
    Bfs { start: u32 },
    /// Order each connected component by its 1D normalized-Laplacian Fiedler vector.
    Spectral,
    /// Place higher-degree nodes first (tie-broken by node ID).
    Degree,
}

/// Arrange nodes uniformly on a unit circle according to `order`.
pub fn circular_layout<N, E>(net: &Network<N, E>, order: CircularOrder) -> Layout2D {
    let n = net.node_count();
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

    let graph = CompactGraph::from_network(net);
    let perm: Vec<usize> = match order {
        CircularOrder::NodeId => (0..n).collect(),
        CircularOrder::Bfs { start } => {
            let mut visited = vec![false; n];
            let mut result = Vec::with_capacity(n);
            let mut queue = Vec::with_capacity(n);
            let first = (start as usize).min(n - 1);

            let mut seeds = Vec::with_capacity(n);
            seeds.push(first);
            for u in 0..n {
                if u != first {
                    seeds.push(u);
                }
            }

            for s in seeds {
                if visited[s] {
                    continue;
                }
                visited[s] = true;
                queue.clear();
                queue.push(s);
                let mut head = 0;
                while head < queue.len() {
                    let u = queue[head];
                    head += 1;
                    result.push(u);
                    for &v_u32 in graph.neighbors(u) {
                        let v = v_u32 as usize;
                        if !visited[v] {
                            visited[v] = true;
                            queue.push(v);
                        }
                    }
                }
            }
            result
        }
        CircularOrder::Spectral => {
            let components = graph.connected_components();
            let mut result = Vec::with_capacity(n);
            let mut local_id = vec![u32::MAX; n];
            for (ci, comp) in components.iter().enumerate() {
                if comp.len() <= 2 {
                    result.extend_from_slice(comp);
                    continue;
                }
                let sub = graph.induced_subgraph_with_scratch(comp, &mut local_id);
                let fiedler = fiedler_vector(&sub, 42u64.wrapping_add(ci as u64));
                let mut idx: Vec<usize> = (0..comp.len()).collect();
                idx.sort_by(|&a, &b| {
                    fiedler[a]
                        .total_cmp(&fiedler[b])
                        .then_with(|| comp[a].cmp(&comp[b]))
                });
                for li in idx {
                    result.push(comp[li]);
                }
            }
            result
        }
        CircularOrder::Degree => {
            let mut idx: Vec<usize> = (0..n).collect();
            idx.sort_by(|&a, &b| {
                graph
                    .degree(b)
                    .cmp(&graph.degree(a))
                    .then_with(|| a.cmp(&b))
            });
            idx
        }
    };

    let mut coords = vec![Point2::ZERO; n];
    let inv_n = 1.0 / (n as f64);
    for (rank, &u) in perm.iter().enumerate() {
        let angle = TAU * (rank as f64) * inv_n;
        let (s, c) = angle.sin_cos();
        coords[u] = Point2::new(c, s);
    }

    Layout2D {
        coords,
        iterations: 1,
        converged: true,
    }
}

/// Configuration for [`onion_shell_layout`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OnionShellOptions {
    /// Radius of the innermost non-singleton shell.
    pub inner_radius: f64,
    /// Radial step between consecutive concentric shells.
    pub ring_spacing: f64,
    /// Order each outer shell by the circular mean angle of already-placed inner neighbors
    /// to reduce radial crossings (default `true`).
    pub order_by_inner_neighbors: bool,
}

impl Default for OnionShellOptions {
    fn default() -> Self {
        Self {
            inner_radius: 0.8,
            ring_spacing: 1.0,
            order_by_inner_neighbors: true,
        }
    }
}

/// Concentric onion-shell layout using `networky::onion_decomposition`.
///
/// Higher-core inner onion layers sit on tight inner circles while lower-core outer
/// shells and peripheral leaves sit on progressively larger outer rings.
pub fn onion_shell_layout<N, E>(net: &Network<N, E>, options: OnionShellOptions) -> Layout2D {
    let n = net.node_count();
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

    let decomp = onion_decomposition(net);
    let max_layer = decomp.max_layer as usize;
    let mut shells: Vec<Vec<usize>> = vec![Vec::new(); max_layer + 1];
    for (u, &layer) in decomp.layer.iter().enumerate() {
        shells[layer as usize].push(u);
    }

    let graph = CompactGraph::from_network(net);
    let mut coords = vec![Point2::ZERO; n];
    let mut placed = vec![false; n];
    let mut angles = vec![0.0_f64; n];

    let inner_r = options.inner_radius.max(0.1);
    let step_r = options.ring_spacing.max(0.1);
    let mut ring_index = 0usize;

    // Place from highest (innermost) onion layer down to lowest (outermost) layer.
    for layer_idx in (0..=max_layer).rev() {
        let shell = &mut shells[layer_idx];
        if shell.is_empty() {
            continue;
        }

        if ring_index == 0 && shell.len() == 1 {
            let u = shell[0];
            coords[u] = Point2::ZERO;
            placed[u] = true;
            angles[u] = 0.0;
            ring_index += 1;
            continue;
        }

        if options.order_by_inner_neighbors && ring_index > 0 {
            let mut keyed: Vec<(f64, usize)> = shell
                .iter()
                .map(|&u| {
                    let mut sum_sin = 0.0;
                    let mut sum_cos = 0.0;
                    let mut count = 0usize;
                    for &v_u32 in graph.neighbors(u) {
                        let v = v_u32 as usize;
                        if placed[v] {
                            let (s, c) = angles[v].sin_cos();
                            sum_sin += s;
                            sum_cos += c;
                            count += 1;
                        }
                    }
                    let key = if count > 0 && (sum_sin * sum_sin + sum_cos * sum_cos) > 1e-12 {
                        let a = sum_sin.atan2(sum_cos);
                        if a < 0.0 { a + TAU } else { a }
                    } else {
                        TAU * (u as f64) / (n as f64)
                    };
                    (key, u)
                })
                .collect();
            keyed.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            for (dst, (_, u)) in shell.iter_mut().zip(keyed) {
                *dst = u;
            }
        }

        let radius = if ring_index == 0 {
            inner_r
        } else {
            inner_r + (ring_index as f64) * step_r
        };

        let k = shell.len();
        let inv_k = 1.0 / (k as f64);
        // Subtle ring-dependent phase offset avoids collinear spoke stacking.
        let phase = if k > 1 {
            0.5 * TAU * inv_k * ((ring_index % 2) as f64)
        } else {
            0.0
        };
        for (i, &u) in shell.iter().enumerate() {
            let angle = (TAU * (i as f64) * inv_k + phase) % TAU;
            let (s, c) = angle.sin_cos();
            coords[u] = Point2::new(radius * c, radius * s);
            placed[u] = true;
            angles[u] = angle;
        }

        ring_index += 1;
    }

    Layout2D {
        coords,
        iterations: 1,
        converged: true,
    }
}

/// Radial BFS spanning-tree layout rooted at `root` with subtree-size-proportional
/// angular wedges. Disconnected components unreachable from `root` are laid out
/// independently around their highest-degree node and packed cleanly.
pub fn radial_tree_layout<N, E>(net: &Network<N, E>, root: u32) -> Layout2D {
    let n = net.node_count();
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

    let graph = CompactGraph::from_network(net);
    let root_idx = (root as usize).min(n - 1);

    let mut visited = vec![false; n];
    let mut coords = vec![Point2::ZERO; n];
    let mut components: Vec<Vec<usize>> = Vec::new();
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut depth = vec![0usize; n];
    let mut subtree_weight = vec![0usize; n];
    let mut wedge = vec![(0.0_f64, TAU); n];
    let mut order = Vec::with_capacity(n);

    // Helper to lay out one connected component as a radial BFS tree from `comp_root`.
    let mut layout_tree = |comp_root: usize, visited: &mut [bool]| {
        if visited[comp_root] {
            return;
        }
        order.clear();
        visited[comp_root] = true;
        depth[comp_root] = 0;
        order.push(comp_root);

        let mut head = 0;
        while head < order.len() {
            let u = order[head];
            head += 1;
            children[u].clear();
            for &v_u32 in graph.neighbors(u) {
                let v = v_u32 as usize;
                if !visited[v] {
                    visited[v] = true;
                    depth[v] = depth[u] + 1;
                    children[u].push(v);
                    order.push(v);
                }
            }
        }

        // Bottom-up leaf/subtree weight accumulation (non-recursive).
        for &u in order.iter().rev() {
            if children[u].is_empty() {
                subtree_weight[u] = 1;
            } else {
                let mut sum = 0usize;
                for &c in &children[u] {
                    sum += subtree_weight[c];
                }
                subtree_weight[u] = sum.max(1);
            }
        }

        // Top-down wedge allocation.
        coords[comp_root] = Point2::ZERO;
        wedge[comp_root] = (0.0, TAU);
        for &u in &order {
            if children[u].is_empty() {
                continue;
            }
            let (start, end) = wedge[u];
            let span = end - start;
            let total_w = subtree_weight[u] as f64;
            let mut cursor = start;
            for &c in &children[u] {
                let frac = (subtree_weight[c] as f64) / total_w;
                let next = cursor + span * frac;
                let mid = 0.5 * (cursor + next);
                let r = depth[c] as f64;
                let (s, cs) = mid.sin_cos();
                coords[c] = Point2::new(r * cs, r * s);
                wedge[c] = (cursor, next);
                cursor = next;
            }
        }

        components.push(order.clone());
    };

    layout_tree(root_idx, &mut visited);

    // Handle any remaining disconnected components deterministically, rooting each
    // secondary component at its highest-degree vertex (lowest ID tie-break).
    let mut comp_seen = visited.clone();
    let mut comp_queue = Vec::new();
    for u in 0..n {
        if visited[u] {
            continue;
        }
        comp_queue.clear();
        comp_seen[u] = true;
        comp_queue.push(u);
        let mut head = 0usize;
        let mut best_root = u;
        let mut best_deg = graph.degree(u);
        while head < comp_queue.len() {
            let cur = comp_queue[head];
            head += 1;
            let deg = graph.degree(cur);
            if deg > best_deg || (deg == best_deg && cur < best_root) {
                best_deg = deg;
                best_root = cur;
            }
            for &v_u32 in graph.neighbors(cur) {
                let v = v_u32 as usize;
                if !comp_seen[v] {
                    comp_seen[v] = true;
                    comp_queue.push(v);
                }
            }
        }
        layout_tree(best_root, &mut visited);
    }

    if components.len() > 1 {
        pack_components(&mut coords, &components, 1.5);
    }

    Layout2D {
        coords,
        iterations: 1,
        converged: true,
    }
}
