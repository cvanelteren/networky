//! PivotMDS (Brandes & Pich 2007), cyclic Jacobi symmetric eigensolver, and
//! deterministic maxmin pivot selection.

use super::PivotMdsOptions;
use crate::geometry::{
    CompactGraph, Layout2D, Layout3D, Point2, Point3, pack_components, pack_components_3d,
};
use networky::Network;

/// Deterministic cyclic Jacobi eigensolver for a dense symmetric `k x k` matrix (row-major).
///
/// Returns `(eigenvalues, eigenvectors_col_major)` sorted in descending eigenvalue order,
/// where column `c` (`eigenvectors[c * k .. (c + 1) * k]`) is the unit eigenvector for
/// `eigenvalues[c]`, sign-canonicalized so its largest-magnitude entry is positive.
pub(crate) fn jacobi_symmetric_eigen(matrix: &[f64], k: usize) -> (Vec<f64>, Vec<f64>) {
    if k == 0 {
        return (Vec::new(), Vec::new());
    }
    if k == 1 {
        return (vec![matrix[0]], vec![1.0]);
    }

    let mut a = matrix.to_vec();
    // Store eigenvectors row-major during rotations: v[row * k + col]
    let mut v = vec![0.0_f64; k * k];
    for i in 0..k {
        v[i * k + i] = 1.0;
    }

    let max_sweeps = 64usize;
    for _ in 0..max_sweeps {
        let mut max_off = 0.0_f64;
        for p in 0..k {
            for q in (p + 1)..k {
                let apq = a[p * k + q].abs();
                if apq > max_off {
                    max_off = apq;
                }
            }
        }
        if max_off <= 1e-13 {
            break;
        }

        for p in 0..k {
            for q in (p + 1)..k {
                let apq = a[p * k + q];
                if apq.abs() <= 1e-15 {
                    continue;
                }
                let app = a[p * k + p];
                let aqq = a[q * k + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * k + p] = app - t * apq;
                a[q * k + q] = aqq + t * apq;
                a[p * k + q] = 0.0;
                a[q * k + p] = 0.0;

                for r in 0..k {
                    if r != p && r != q {
                        let arp = a[r * k + p];
                        let arq = a[r * k + q];
                        let nrp = c * arp - s * arq;
                        let nrq = s * arp + c * arq;
                        a[r * k + p] = nrp;
                        a[p * k + r] = nrp;
                        a[r * k + q] = nrq;
                        a[q * k + r] = nrq;
                    }
                    let vrp = v[r * k + p];
                    let vrq = v[r * k + q];
                    v[r * k + p] = c * vrp - s * vrq;
                    v[r * k + q] = s * vrp + c * vrq;
                }
            }
        }
    }

    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by(|&i, &j| {
        a[j * k + j]
            .total_cmp(&a[i * k + i])
            .then_with(|| i.cmp(&j))
    });

    let mut eigenvalues = Vec::with_capacity(k);
    let mut vecs_col_major = vec![0.0_f64; k * k];
    for (out_col, &src_col) in order.iter().enumerate() {
        eigenvalues.push(a[src_col * k + src_col]);
        let mut max_abs = 0.0_f64;
        let mut sign = 1.0_f64;
        for r in 0..k {
            let val = v[r * k + src_col];
            if val.abs() > max_abs {
                max_abs = val.abs();
                sign = if val < 0.0 { -1.0 } else { 1.0 };
            }
        }
        let dst = &mut vecs_col_major[out_col * k..(out_col + 1) * k];
        for r in 0..k {
            dst[r] = v[r * k + src_col] * sign;
        }
    }

    (eigenvalues, vecs_col_major)
}

/// Deterministic maxmin-distance pivot selection on a connected component.
/// Returns `(pivots, dist_matrix_col_major)` where `dist_matrix_col_major[j * nc + u]` is
/// the BFS hop distance from pivot `j` to vertex `u`.
pub(crate) fn select_maxmin_pivots(
    graph: &CompactGraph,
    k: usize,
    seed: u64,
) -> (Vec<usize>, Vec<u32>) {
    let nc = graph.n;
    let k = k.clamp(1, nc);
    let mut pivots = Vec::with_capacity(k);
    let mut dists_col_major = vec![0u32; k * nc];
    let mut min_dist = vec![u32::MAX; nc];
    let mut dist_buf = Vec::with_capacity(nc);
    let mut queue = Vec::with_capacity(nc);

    // Start from a deterministic peripheral vertex (farthest from seed % nc).
    let start = (seed as usize) % nc;
    graph.bfs_distances(start, &mut dist_buf, &mut queue);
    let mut first_pivot = start;
    let mut max_d = 0u32;
    for (u, &d) in dist_buf.iter().enumerate() {
        if d != u32::MAX && d > max_d {
            max_d = d;
            first_pivot = u;
        }
    }

    let mut next_pivot = first_pivot;
    for j in 0..k {
        pivots.push(next_pivot);
        graph.bfs_distances(next_pivot, &mut dist_buf, &mut queue);
        let col = &mut dists_col_major[j * nc..(j + 1) * nc];
        let mut best_u = 0usize;
        let mut best_d = 0u32;
        for u in 0..nc {
            let d = if dist_buf[u] == u32::MAX {
                0
            } else {
                dist_buf[u]
            };
            col[u] = d;
            if d < min_dist[u] {
                min_dist[u] = d;
            }
            if min_dist[u] > best_d {
                best_d = min_dist[u];
                best_u = u;
            }
        }
        next_pivot = best_u;
    }

    (pivots, dists_col_major)
}

/// Compute a 2D PivotMDS layout (Brandes & Pich, 2007).
///
/// Handles disconnected graphs cleanly by running component-wise PivotMDS and
/// packing the resulting components into a compact golden-ratio bounding box.
pub fn pivot_mds<N, E>(net: &Network<N, E>, options: PivotMdsOptions) -> Layout2D {
    let graph = CompactGraph::from_network(net);
    pivot_mds_2d_graph(&graph, options)
}

/// Compute a 3D PivotMDS layout (Brandes & Pich, 2007).
pub fn pivot_mds_3d<N, E>(net: &Network<N, E>, options: PivotMdsOptions) -> Layout3D {
    let graph = CompactGraph::from_network(net);
    pivot_mds_3d_graph(&graph, options)
}

pub(crate) fn pivot_mds_2d_graph(graph: &CompactGraph, options: PivotMdsOptions) -> Layout2D {
    let n = graph.n;
    if n == 0 {
        return Layout2D {
            coords: Vec::new(),
            iterations: 1,
            converged: true,
        };
    }
    if n == 1 {
        return Layout2D {
            coords: vec![Point2::ZERO],
            iterations: 1,
            converged: true,
        };
    }

    let components = graph.connected_components();
    if components.len() == 1 {
        let coords = pivot_mds_connected_nd(graph, options.pivots, options.seed, 2);
        let pts = (0..n).map(|i| Point2::new(coords[0][i], coords[1][i])).collect();
        return Layout2D {
            coords: pts,
            iterations: 1,
            converged: true,
        };
    }

    let mut coords = vec![Point2::ZERO; n];
    let mut local_id = vec![u32::MAX; n];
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
        let axes = pivot_mds_connected_nd(&sub, options.pivots, sub_seed, 2);
        for (li, &u) in comp.iter().enumerate() {
            coords[u] = Point2::new(axes[0][li], axes[1][li]);
        }
    }

    pack_components(&mut coords, &components, options.component_padding);
    Layout2D {
        coords,
        iterations: 1,
        converged: true,
    }
}

pub(crate) fn pivot_mds_3d_graph(graph: &CompactGraph, options: PivotMdsOptions) -> Layout3D {
    let n = graph.n;
    if n == 0 {
        return Layout3D {
            coords: Vec::new(),
            iterations: 1,
            converged: true,
        };
    }
    if n == 1 {
        return Layout3D {
            coords: vec![Point3::ZERO],
            iterations: 1,
            converged: true,
        };
    }

    let components = graph.connected_components();
    if components.len() == 1 {
        let coords = pivot_mds_connected_nd(graph, options.pivots, options.seed, 3);
        let pts = (0..n)
            .map(|i| Point3::new(coords[0][i], coords[1][i], coords[2][i]))
            .collect();
        return Layout3D {
            coords: pts,
            iterations: 1,
            converged: true,
        };
    }

    let mut coords = vec![Point3::ZERO; n];
    let mut local_id = vec![u32::MAX; n];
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
        let axes = pivot_mds_connected_nd(&sub, options.pivots, sub_seed, 3);
        for (li, &u) in comp.iter().enumerate() {
            coords[u] = Point3::new(axes[0][li], axes[1][li], axes[2][li]);
        }
    }

    pack_components_3d(&mut coords, &components, options.component_padding);
    Layout3D {
        coords,
        iterations: 1,
        converged: true,
    }
}

/// Core PivotMDS projection on a connected graph, returning `dim` coordinate vectors of length `nc`.
fn pivot_mds_connected_nd(
    graph: &CompactGraph,
    max_pivots: usize,
    seed: u64,
    dim: usize,
) -> Vec<Vec<f64>> {
    let nc = graph.n;
    let mut result = vec![vec![0.0_f64; nc]; dim];
    if nc <= 1 {
        return result;
    }
    if nc == 2 {
        result[0][0] = -0.5;
        result[0][1] = 0.5;
        return result;
    }

    let k = max_pivots.clamp(2, nc);
    let (_pivots, dists_col) = select_maxmin_pivots(graph, k, seed);

    // Build row-major double-centered squared distance matrix C (nc x k).
    let mut c_mat = vec![0.0_f64; nc * k];
    let mut row_means = vec![0.0_f64; nc];
    let mut col_means = vec![0.0_f64; k];

    for j in 0..k {
        let col = &dists_col[j * nc..(j + 1) * nc];
        let mut csum = 0.0;
        for i in 0..nc {
            let d = f64::from(col[i]);
            let d2 = d * d;
            c_mat[i * k + j] = d2;
            row_means[i] += d2;
            csum += d2;
        }
        col_means[j] = csum / (nc as f64);
    }

    let inv_k = 1.0 / (k as f64);
    let mut grand_mean = 0.0;
    for &cm in &col_means {
        grand_mean += cm;
    }
    grand_mean *= inv_k;

    for i in 0..nc {
        let rm = row_means[i] * inv_k;
        let row = &mut c_mat[i * k..(i + 1) * k];
        for j in 0..k {
            row[j] = -0.5 * (row[j] - rm - col_means[j] + grand_mean);
        }
    }

    // Compute symmetric k x k Gram matrix G = C^T C.
    let mut gram = vec![0.0_f64; k * k];
    for i in 0..nc {
        let row = &c_mat[i * k..(i + 1) * k];
        for p in 0..k {
            let rp = row[p];
            let g_row = &mut gram[p * k..(p + 1) * k];
            for q in p..k {
                g_row[q] += rp * row[q];
            }
        }
    }
    for p in 0..k {
        for q in (p + 1)..k {
            gram[q * k + p] = gram[p * k + q];
        }
    }

    let (eigenvalues, eigvecs) = jacobi_symmetric_eigen(&gram, k);
    let nk_scale = (nc as f64 / k as f64).powf(0.25);

    for d in 0..dim.min(k) {
        let lambda = eigenvalues[d];
        if lambda <= 1e-12 {
            continue;
        }
        let scale = nk_scale * lambda.powf(-0.25);
        let v = &eigvecs[d * k..(d + 1) * k];
        let out = &mut result[d];
        for i in 0..nc {
            let row = &c_mat[i * k..(i + 1) * k];
            let mut acc = 0.0;
            for j in 0..k {
                acc += row[j] * v[j];
            }
            out[i] = acc * scale;
        }
    }

    result
}
