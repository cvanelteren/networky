//! Spectral normalized-Laplacian 2D and 3D graph layouts.
//!
//! Computes the smallest nontrivial eigenvectors of the normalized Laplacian
//! `L_norm = I - D^{-1/2} A D^{-1/2}` via shifted subspace power iteration on the
//! positive semidefinite operator `M = 2I - L_norm = I + D^{-1/2} A D^{-1/2}` with
//! deflation against the trivial eigenvector `D^{1/2} 1` and periodic Rayleigh–Ritz
//! Jacobi rotation. Disconnected graphs are laid out component-wise and packed cleanly.

use crate::geometry::{
    CompactGraph, Layout2D, Layout3D, Point2, Point3, pack_components, pack_components_3d,
};
use crate::mds::jacobi_symmetric_eigen;
use crate::rng::SplitMix64;
use networky::Network;

/// Configuration for [`spectral_layout_2d`] and [`spectral_layout_3d`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpectralOptions {
    /// Maximum subspace power iterations per connected component.
    pub max_iterations: usize,
    /// Convergence tolerance on the Rayleigh-quotient residual norm.
    pub tolerance: f64,
    /// Deterministic PRNG seed for the initial subspace basis.
    pub seed: u64,
    /// Padding between packed disconnected components.
    pub component_padding: f64,
}

impl Default for SpectralOptions {
    fn default() -> Self {
        Self {
            max_iterations: 400,
            tolerance: 1e-7,
            seed: 42,
            component_padding: 0.5,
        }
    }
}

/// Compute a 2D spectral layout using the two smallest nontrivial eigenvectors of the
/// normalized Laplacian `L_norm = I - D^{-1/2} A D^{-1/2}`.
pub fn spectral_layout_2d<N, E>(net: &Network<N, E>, options: SpectralOptions) -> Layout2D {
    let graph = CompactGraph::from_network(net);
    spectral_2d_graph(&graph, options)
}

/// Compute a 3D spectral layout using the three smallest nontrivial eigenvectors of the
/// normalized Laplacian `L_norm = I - D^{-1/2} A D^{-1/2}`.
pub fn spectral_layout_3d<N, E>(net: &Network<N, E>, options: SpectralOptions) -> Layout3D {
    let graph = CompactGraph::from_network(net);
    spectral_3d_graph(&graph, options)
}

pub(crate) fn spectral_2d_graph(graph: &CompactGraph, options: SpectralOptions) -> Layout2D {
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
        let (axes, iterations, converged) = spectral_connected(graph, 2, options);
        let coords = (0..n)
            .map(|i| Point2::new(axes[0][i], axes[1][i]))
            .collect();
        return Layout2D {
            coords,
            iterations,
            converged,
        };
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
        let mut sub_opts = options;
        sub_opts.seed = options
            .seed
            .wrapping_add((ci as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let (axes, iters, conv) = spectral_connected(&sub, 2, sub_opts);
        max_iters = max_iters.max(iters);
        all_converged &= conv;
        for (li, &u) in comp.iter().enumerate() {
            coords[u] = Point2::new(axes[0][li], axes[1][li]);
        }
    }

    pack_components(&mut coords, &components, options.component_padding);
    Layout2D {
        coords,
        iterations: max_iters,
        converged: all_converged,
    }
}

fn spectral_3d_graph(graph: &CompactGraph, options: SpectralOptions) -> Layout3D {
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
        let (axes, iterations, converged) = spectral_connected(graph, 3, options);
        let coords = (0..n)
            .map(|i| Point3::new(axes[0][i], axes[1][i], axes[2][i]))
            .collect();
        return Layout3D {
            coords,
            iterations,
            converged,
        };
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
        let mut sub_opts = options;
        sub_opts.seed = options
            .seed
            .wrapping_add((ci as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let (axes, iters, conv) = spectral_connected(&sub, 3, sub_opts);
        max_iters = max_iters.max(iters);
        all_converged &= conv;
        for (li, &u) in comp.iter().enumerate() {
            coords[u] = Point3::new(axes[0][li], axes[1][li], axes[2][li]);
        }
    }

    pack_components_3d(&mut coords, &components, options.component_padding);
    Layout3D {
        coords,
        iterations: max_iters,
        converged: all_converged,
    }
}

/// Compute 1D Fiedler ordering vector on a connected graph (used by circular spectral ordering).
pub(crate) fn fiedler_vector(graph: &CompactGraph, seed: u64) -> Vec<f64> {
    if graph.n <= 1 {
        return vec![0.0; graph.n];
    }
    let (axes, _, _) = spectral_connected(
        graph,
        1,
        SpectralOptions {
            max_iterations: 250,
            tolerance: 1e-6,
            seed,
            component_padding: 0.0,
        },
    );
    axes.into_iter().next().unwrap_or_default()
}

/// Apply `M = 2I - L_norm = I + D^{-1/2} A D^{-1/2}` to `x`, storing into `y`.
fn apply_shifted_norm_laplacian(
    graph: &CompactGraph,
    inv_sqrt_deg: &[f64],
    x: &[f64],
    y: &mut [f64],
) {
    for u in 0..graph.n {
        let mut acc = 0.0;
        for &v_u32 in graph.neighbors(u) {
            let v = v_u32 as usize;
            acc += inv_sqrt_deg[v] * x[v];
        }
        y[u] = x[u] + inv_sqrt_deg[u] * acc;
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

fn orthonormalize_against_phi0(vecs: &mut [Vec<f64>], phi0: &[f64], rng: &mut SplitMix64) {
    let n = phi0.len();
    for i in 0..vecs.len() {
        // Two passes of Modified Gram–Schmidt for numerical orthogonality.
        for _ in 0..2 {
            let p0 = dot(&vecs[i], phi0);
            for u in 0..n {
                vecs[i][u] -= p0 * phi0[u];
            }
            for j in 0..i {
                let pij = dot(&vecs[i], &vecs[j]);
                for u in 0..n {
                    vecs[i][u] -= pij * vecs[j][u];
                }
            }
        }
        let mut norm = dot(&vecs[i], &vecs[i]).sqrt();
        if norm < 1e-12 {
            // Re-seed collapsed basis vector deterministically.
            for slot in &mut vecs[i] {
                *slot = rng.next_signed();
            }
            let p0 = dot(&vecs[i], phi0);
            for u in 0..n {
                vecs[i][u] -= p0 * phi0[u];
            }
            for j in 0..i {
                let pij = dot(&vecs[i], &vecs[j]);
                for u in 0..n {
                    vecs[i][u] -= pij * vecs[j][u];
                }
            }
            norm = dot(&vecs[i], &vecs[i]).sqrt();
        }
        if norm > 1e-15 {
            let inv = 1.0 / norm;
            for x in &mut vecs[i] {
                *x *= inv;
            }
        }
    }
}

fn rayleigh_ritz(
    graph: &CompactGraph,
    inv_sqrt_deg: &[f64],
    basis: &mut [Vec<f64>],
    scratch_mv: &mut [Vec<f64>],
    scratch_out: &mut [Vec<f64>],
) -> Vec<f64> {
    let k = basis.len();
    let n = graph.n;
    for j in 0..k {
        apply_shifted_norm_laplacian(graph, inv_sqrt_deg, &basis[j], &mut scratch_mv[j]);
    }
    let mut h = vec![0.0_f64; k * k];
    for p in 0..k {
        for q in p..k {
            let val = dot(&basis[p], &scratch_mv[q]);
            h[p * k + q] = val;
            h[q * k + p] = val;
        }
    }
    let (eigvals, eigvecs) = jacobi_symmetric_eigen(&h, k);
    for out_j in 0..k {
        let coeffs = &eigvecs[out_j * k..(out_j + 1) * k];
        let dst = &mut scratch_out[out_j];
        dst.fill(0.0);
        for (src_j, &c) in coeffs.iter().enumerate() {
            let src = &basis[src_j];
            for u in 0..n {
                dst[u] += c * src[u];
            }
        }
    }
    for j in 0..k {
        basis[j].copy_from_slice(&scratch_out[j]);
    }
    eigvals
}

fn spectral_connected(
    graph: &CompactGraph,
    dim: usize,
    options: SpectralOptions,
) -> (Vec<Vec<f64>>, usize, bool) {
    let nc = graph.n;
    let mut axes = vec![vec![0.0_f64; nc]; dim];
    if nc <= 1 {
        return (axes, 0, true);
    }
    if nc == 2 {
        axes[0][0] = -0.5;
        axes[0][1] = 0.5;
        return (axes, 0, true);
    }

    let mut inv_sqrt_deg = vec![1.0_f64; nc];
    let mut phi0 = vec![0.0_f64; nc];
    let mut sum_deg = 0.0_f64;
    for u in 0..nc {
        let d = (graph.degree(u) as f64).max(1.0);
        inv_sqrt_deg[u] = 1.0 / d.sqrt();
        phi0[u] = d.sqrt();
        sum_deg += d;
    }
    let inv_phi0_norm = 1.0 / sum_deg.sqrt();
    for x in &mut phi0 {
        *x *= inv_phi0_norm;
    }

    let available = nc - 1;
    let target_dim = dim.min(available);
    // Use 2 guard vectors for rapid subspace convergence when eigenvalues cluster.
    let sub_k = (target_dim + 2).min(available);

    let mut rng = SplitMix64::new(options.seed ^ 0x3c6e_f372_fe94_f82b);
    let mut basis: Vec<Vec<f64>> = (0..sub_k)
        .map(|_| (0..nc).map(|_| rng.next_signed()).collect())
        .collect();
    orthonormalize_against_phi0(&mut basis, &phi0, &mut rng);

    let mut next_basis = vec![vec![0.0_f64; nc]; sub_k];
    let mut rr_scratch = vec![vec![0.0_f64; nc]; sub_k];

    let max_iters = options.max_iterations;
    let mut iters_done = 0usize;
    let mut converged = false;

    for iter in 0..max_iters {
        iters_done = iter + 1;
        for j in 0..sub_k {
            apply_shifted_norm_laplacian(graph, &inv_sqrt_deg, &basis[j], &mut next_basis[j]);
        }
        orthonormalize_against_phi0(&mut next_basis, &phi0, &mut rng);
        std::mem::swap(&mut basis, &mut next_basis);

        if (iter + 1) % 10 == 0 || iter + 1 == max_iters {
            let eigvals =
                rayleigh_ritz(graph, &inv_sqrt_deg, &mut basis, &mut next_basis, &mut rr_scratch);
            orthonormalize_against_phi0(&mut basis, &phi0, &mut rng);

            // Check residual ||M v_j - mu_j v_j||_2 on the target_dim leading eigenvectors.
            let mut max_res = 0.0_f64;
            for j in 0..target_dim {
                apply_shifted_norm_laplacian(graph, &inv_sqrt_deg, &basis[j], &mut next_basis[j]);
                let mu = eigvals[j];
                let mut res_sq = 0.0;
                for u in 0..nc {
                    let r = next_basis[j][u] - mu * basis[j][u];
                    res_sq += r * r;
                }
                max_res = max_res.max(res_sq.sqrt());
            }
            if max_res < options.tolerance {
                converged = true;
                break;
            }
        }
    }

    // Map normalized eigenvectors to D^{-1/2} phi_k (Koren's degree-normalized spectral coords)
    // and canonicalize sign + unit variance per axis.
    for d in 0..target_dim {
        let v = &basis[d];
        let mut out = vec![0.0_f64; nc];
        let mut mean = 0.0;
        for u in 0..nc {
            let val = v[u] * inv_sqrt_deg[u];
            out[u] = val;
            mean += val;
        }
        mean /= nc as f64;
        let mut norm_sq = 0.0;
        let mut max_abs = 0.0_f64;
        let mut sign = 1.0_f64;
        for x in &mut out {
            *x -= mean;
            norm_sq += *x * *x;
            if x.abs() > max_abs {
                max_abs = x.abs();
                sign = if *x < 0.0 { -1.0 } else { 1.0 };
            }
        }
        let rms = (norm_sq / (nc as f64)).sqrt();
        if rms > 1e-15 {
            let scale = sign / rms;
            for x in &mut out {
                *x *= scale;
            }
        }
        axes[d] = out;
    }

    (axes, iters_done, converged)
}
