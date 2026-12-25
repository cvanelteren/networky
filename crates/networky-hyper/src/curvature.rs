//! Hypergraph Forman–Ricci curvature following Leal, Restrepo, Stadler & Jost (2021).
//!
//! For each hyperedge `e`:
//! - Basic Forman–Ricci curvature: `F(e) = 2|e| - sum_{v in e} deg(v)`.
//! - Augmented Forman–Ricci curvature: accounts for higher-order overlaps (`|e ∩ e'| >= 2`)
//!   and superset cofaces (`e ⊂ e'`), matching Forman's cell-complex formula
//!   `#faces(e) + #cofaces(e) - #parallel_neighbors(e)`.
//! - Node curvature: arithmetic mean of incident hyperedge curvatures (`0.0` for isolates).
//!
//! On 2-uniform hypergraphs (simple graphs), [`hyper_forman_curvature`] equals
//! `4 - deg(u) - deg(v)`, matching [`networky::forman_ricci`] exactly.

use crate::Hypergraph;

/// Hypergraph Forman–Ricci curvature per hyperedge `e`:
/// `F(e) = 2 * |e| - sum_{v in e} deg(v)`.
pub fn hyper_forman_curvature<N, E>(hg: &Hypergraph<N, E>) -> Vec<f64> {
    let topo = hg.topology();
    let m = topo.edge_count();
    let mut out = Vec::with_capacity(m);
    for e in 0..m {
        let members = topo.edge_members(e);
        let deg_sum: usize = members.iter().map(|&u| topo.node_degree(u as usize)).sum();
        out.push((2 * members.len()) as f64 - deg_sum as f64);
    }
    out
}

/// Augmented hypergraph Forman–Ricci curvature per hyperedge `e`, accounting for
/// parallel/higher-overlap neighbors (`|e ∩ e'| >= 2`) and superset cofaces (`e ⊂ e'`):
///
/// `F_aug(e) = F(e) + sum_{e' != e, |e ∩ e'| >= 2} (|e ∩ e'| - 1) + 2 * |{e' : e ⊂ e'}|`
///           `= |e| + |{e' : e ⊂ e'}| - |{e' != e : |e ∩ e'| >= 1, not (e ⊂ e')}|`.
///
/// Uses the node-to-hyperedge inverted index with timestamped sparse scratch to avoid `O(m^2)`
/// scans on sparse hypergraphs. Always satisfies `F_aug(e) >= F(e)` and reduces to `F(e)` on
/// linear hypergraphs (including simple 2-uniform graphs with no higher-order faces).
pub fn augmented_hyper_forman_curvature<N, E>(hg: &Hypergraph<N, E>) -> Vec<f64> {
    let topo = hg.topology();
    let m = topo.edge_count();
    if m == 0 {
        return Vec::new();
    }

    let mut out = Vec::with_capacity(m);
    let mut seen = vec![0u32; m];
    let mut overlap = vec![0usize; m];
    let mut touched = Vec::new();

    for e in 0..m {
        let members = topo.edge_members(e);
        let k = members.len();
        let e_u32 = e as u32;
        let stamp = e_u32.wrapping_add(1);
        touched.clear();

        let mut deg_sum = 0usize;
        for &u in members {
            let inc = topo.incident_edges(u as usize);
            deg_sum += inc.len();
            for &e2 in inc {
                if e2 == e_u32 {
                    continue;
                }
                let idx = e2 as usize;
                if seen[idx] != stamp {
                    seen[idx] = stamp;
                    overlap[idx] = 1;
                    touched.push(e2);
                } else {
                    overlap[idx] += 1;
                }
            }
        }

        let base = (2 * k) as f64 - deg_sum as f64;
        let mut excess_overlap = 0usize;
        let mut cofaces = 0usize;
        for &e2 in &touched {
            let ov = overlap[e2 as usize];
            if ov >= 2 {
                excess_overlap += ov - 1;
            }
            // Since `ov == |e ∩ e2|`, `e` is a strict subset of `e2` iff `ov == |e| && |e2| > |e|`.
            if ov == k && topo.edge_size(e2 as usize) > k {
                cofaces += 1;
            }
        }

        out.push(base + excess_overlap as f64 + (2 * cofaces) as f64);
    }

    out
}

/// Mean incident [`hyper_forman_curvature`] per vertex (`0.0` for isolated vertices).
pub fn node_hyper_forman_curvature<N, E>(hg: &Hypergraph<N, E>) -> Vec<f64> {
    let edge_curv = hyper_forman_curvature(hg);
    node_mean_from_edge_values(hg, &edge_curv)
}

/// Mean incident [`augmented_hyper_forman_curvature`] per vertex (`0.0` for isolated vertices).
pub fn node_augmented_hyper_forman_curvature<N, E>(hg: &Hypergraph<N, E>) -> Vec<f64> {
    let edge_curv = augmented_hyper_forman_curvature(hg);
    node_mean_from_edge_values(hg, &edge_curv)
}

fn node_mean_from_edge_values<N, E>(hg: &Hypergraph<N, E>, edge_vals: &[f64]) -> Vec<f64> {
    hg.node_rows()
        .map(|inc| {
            if inc.is_empty() {
                0.0
            } else {
                let sum: f64 = inc.iter().map(|&e| edge_vals[e as usize]).sum();
                sum / inc.len() as f64
            }
        })
        .collect()
}
