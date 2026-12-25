//! Local structural centralities and seed selection matching NetworkX 3.5:
//! Laplacian centrality, VoteRank, and Backstrom–Kleinberg dispersion.

use crate::centrality::Error;
use crate::{Neighbor, Network};

/// Normalized Laplacian centrality on an unweighted simple undirected graph.
///
/// Computed in `O(n + m)` time and `O(n)` space via the exact Laplacian energy loss
/// `ΔE_i = d_i^2 + d_i + 2 * sum_{v in N(i)} d_v`, divided by full energy
/// `E_L = sum_u d_u^2 + 2m`. Matches NetworkX 3.5 `laplacian_centrality(G, normalized=True, weight=None)`.
///
/// Returns [`Error::EmptyGraph`] for an empty graph and [`Error::InvalidParameter`]
/// when the graph has zero Laplacian energy (no edges).
pub fn laplacian<N, E>(g: &Network<N, E>) -> Result<Vec<f64>, Error> {
    if g.node_count() == 0 {
        return Err(Error::EmptyGraph);
    }
    if g.edge_count() == 0 {
        return Err(ZERO_ENERGY);
    }
    let degree: Vec<f64> = g.rows().map(|row| row.len() as f64).collect();
    let energy = degree.iter().map(|d| d * d).sum::<f64>() + 2.0 * g.edge_count() as f64;
    Ok(g.rows()
        .zip(&degree)
        .map(|(row, &d)| {
            let neighbors: f64 = row.iter().map(|v| degree[v.node as usize]).sum();
            (d * d + d + 2.0 * neighbors) / energy
        })
        .collect())
}

const ZERO_ENERGY: Error =
    Error::InvalidParameter("graph with zero Laplacian energy cannot be normalized");

/// Normalized weighted Laplacian centrality using explicit non-negative edge strengths.
///
/// Computed in `O(n + m)` time without forming a dense Laplacian matrix via
/// `ΔE_i = s_i^2 + sum_{v in N(i)} (w_iv^2 + 2 * s_v * w_iv)`, divided by
/// `E_L = sum_u s_u^2 + 2 * sum_e w_e^2`. Matches NetworkX 3.5
/// `laplacian_centrality(G, normalized=True, weight=...)`.
///
/// Returns [`Error::EmptyGraph`] for an empty graph, [`Error::InvalidStrength`] if any
/// edge strength is negative or non-finite, [`Error::InvalidParameter`] if total edge
/// strength is zero. Scaling by the largest edge before squaring keeps the
/// normalized score invariant even when the original squares overflow.
pub fn laplacian_by<N, E>(
    g: &Network<N, E>,
    strength: impl Fn(&E) -> f64,
) -> Result<Vec<f64>, Error> {
    if g.node_count() == 0 {
        return Err(Error::EmptyGraph);
    }
    let mut weights = crate::centrality::collect_strengths(g.edges(), strength)?;
    let largest = weights.iter().copied().fold(0.0, f64::max);
    if largest == 0.0 {
        return Err(ZERO_ENERGY);
    }
    let mut sums = vec![0.0; g.node_count()];
    let mut squares = 0.0;
    for (&(u, v), w) in g.endpoints().iter().zip(&mut weights) {
        *w /= largest;
        sums[u as usize] += *w;
        sums[v as usize] += *w;
        squares += *w * *w;
    }
    let energy = sums.iter().map(|s| s * s).sum::<f64>() + 2.0 * squares;
    Ok(g.rows()
        .zip(&sums)
        .map(|(row, &s)| {
            let mut loss = s * s;
            for link in row {
                let w = weights[link.edge as usize];
                loss += w * (w + 2.0 * sums[link.node as usize]);
            }
            loss / energy
        })
        .collect())
}

/// Select up to `limit` influential seed nodes using VoteRank (NetworkX 3.5 parity).
///
/// Nodes begin with voting ability `1.0` and receive the sum of their neighbours'
/// voting abilities in sorted neighbour order. Each round selects the unselected node
/// with the highest positive score (ties broken by smallest node ID), sets its voting
/// ability to `0.0`, and reduces each neighbour's voting ability by `1 / avg_degree`
/// (clamped at `0.0`). Selection stops early once no remaining node has a positive score.
/// Returns an empty vector for an empty, edgeless, or `limit == 0` request.
pub fn voterank<N, E>(g: &Network<N, E>, limit: usize) -> Vec<u32> {
    let n = g.node_count();
    let target = limit.min(n);
    if target == 0 || g.edge_count() == 0 {
        return Vec::new();
    }

    let avg_degree = (2 * g.edge_count()) as f64 / n as f64;
    let penalty = 1.0 / avg_degree;

    let mut ability = vec![1.0_f64; n];
    let mut score: Vec<f64> = g.rows().map(|row| row.len() as f64).collect();
    let mut selected = vec![false; n];
    let mut dirty_mark = vec![0u32; n];
    let mut stamp = 0u32;
    let mut changed = Vec::new();
    let mut dirty = Vec::new();
    let mut chosen = Vec::with_capacity(target);

    for _ in 0..target {
        let mut best_node = None;
        let mut best_score = 0.0_f64;
        for u in 0..n {
            if !selected[u] && score[u] > best_score {
                best_score = score[u];
                best_node = Some(u);
            }
        }
        let Some(best) = best_node else {
            break;
        };

        chosen.push(best as u32);
        selected[best] = true;
        score[best] = 0.0;

        changed.clear();
        if ability[best] > 0.0 {
            ability[best] = 0.0;
            changed.push(best);
        }
        for link in g.neighbors(best as u32).unwrap() {
            let nbr = link.node as usize;
            let next_ab = (ability[nbr] - penalty).max(0.0);
            if next_ab != ability[nbr] {
                ability[nbr] = next_ab;
                changed.push(nbr);
            }
        }

        if changed.is_empty() {
            continue;
        }
        stamp = next_stamp(stamp, &mut dirty_mark);
        dirty.clear();
        for &c in &changed {
            for link in g.neighbors(c as u32).unwrap() {
                let w = link.node as usize;
                if !selected[w] && dirty_mark[w] != stamp {
                    dirty_mark[w] = stamp;
                    dirty.push(w);
                }
            }
        }
        for &w in &dirty {
            let mut sum = 0.0;
            for link in g.neighbors(w as u32).unwrap() {
                sum += ability[link.node as usize];
            }
            score[w] = sum;
        }
    }

    chosen
}

/// Normalized Backstrom–Kleinberg dispersion from ego `u` to `v` (NetworkX 3.5 defaults:
/// `normalized = True, alpha = 1.0, b = 0.0, c = 0.0`).
///
/// Counts unordered pairs `{s, t}` of common neighbours of `u` and `v` that are neither
/// directly linked nor connected via any mutual neighbour inside `N(u) \ {u, v}`, divided
/// by the number of common neighbours (or `0.0` when embeddedness is zero). Note that
/// dispersion is generally asymmetric: `dispersion(g, u, v) != dispersion(g, v, u)`.
///
/// Operates locally on sorted CSR neighbourhoods without `O(n)` scratch buffers.
/// Returns [`Error::InvalidParameter`] if `u` or `v` is out of bounds.
pub fn dispersion<N, E>(g: &Network<N, E>, u: u32, v: u32) -> Result<f64, Error> {
    let Some(u_row) = g.neighbors(u) else {
        return Err(Error::InvalidParameter("node u is out of bounds"));
    };
    let Some(v_row) = g.neighbors(v) else {
        return Err(Error::InvalidParameter("node v is out of bounds"));
    };

    let mut st = Vec::new();
    intersect_sorted(u_row, v_row, &mut st);
    let embeddedness = st.len();
    if embeddedness < 2 {
        return Ok(0.0);
    }

    let mut nbrs_s = Vec::new();
    let mut total = 0u64;
    for (i, &s) in st.iter().enumerate() {
        let s_row = g.neighbors(s).unwrap();
        intersect_ego(u_row, s_row, u, v, &mut nbrs_s);
        if nbrs_s.is_empty() {
            total += (embeddedness - 1 - i) as u64;
            continue;
        }
        for &t in &st[(i + 1)..] {
            if nbrs_s.binary_search(&t).is_ok() {
                continue;
            }
            let t_row = g.neighbors(t).unwrap();
            if is_disjoint_sorted(&nbrs_s, t_row) {
                total += 1;
            }
        }
    }

    Ok(total as f64 / embeddedness as f64)
}

/// Normalized dispersion `[u -> v, v -> u]` for every canonical undirected edge `(u, v)`.
///
/// Indexed by canonical edge ID (`0..g.edge_count()`, matching [`Network::endpoints`]).
/// Reuses `O(n)` stamp buffers across all ego nodes with no quadratic memory allocation.
pub fn dispersions<N, E>(g: &Network<N, E>) -> Vec<[f64; 2]> {
    let n = g.node_count();
    let m = g.edge_count();
    if m == 0 {
        return Vec::new();
    }

    let mut out = vec![[0.0; 2]; m];
    let mut u_mark = vec![0u32; n];
    let mut s_mark = vec![0u32; n];
    let mut u_stamp = 0u32;
    let mut s_stamp = 0u32;
    let mut st = Vec::new();

    for (u_idx, u_row) in g.rows().enumerate() {
        if u_row.len() < 3 {
            continue;
        }
        let u = u_idx as u32;
        u_stamp = next_stamp(u_stamp, &mut u_mark);
        for link in u_row {
            u_mark[link.node as usize] = u_stamp;
        }

        for link in u_row {
            let v = link.node;
            let edge_id = link.edge as usize;
            let v_row = g.neighbors(v).unwrap();
            if v_row.len() < 3 {
                continue;
            }

            // Exclude v from N(u) \ {u, v} while scoring ego u -> alter v.
            u_mark[v as usize] = 0;
            st.clear();
            for v_nbr in v_row {
                if u_mark[v_nbr.node as usize] == u_stamp {
                    st.push(v_nbr.node);
                }
            }

            let embeddedness = st.len();
            if embeddedness >= 2 {
                let mut total = 0u64;
                for (i, &s) in st.iter().enumerate() {
                    s_stamp = next_stamp(s_stamp, &mut s_mark);
                    let mut has_ego_nbr = false;
                    for s_nbr in g.neighbors(s).unwrap() {
                        let w = s_nbr.node as usize;
                        if u_mark[w] == u_stamp {
                            s_mark[w] = s_stamp;
                            has_ego_nbr = true;
                        }
                    }
                    if !has_ego_nbr {
                        total += (embeddedness - 1 - i) as u64;
                        continue;
                    }
                    for &t in &st[(i + 1)..] {
                        if s_mark[t as usize] == s_stamp {
                            continue;
                        }
                        let connected = g
                            .neighbors(t)
                            .unwrap()
                            .iter()
                            .any(|t_nbr| s_mark[t_nbr.node as usize] == s_stamp);
                        if !connected {
                            total += 1;
                        }
                    }
                }
                let slot = usize::from(u > v);
                out[edge_id][slot] = total as f64 / embeddedness as f64;
            }

            u_mark[v as usize] = u_stamp;
        }
    }

    out
}

fn next_stamp(current: u32, marks: &mut [u32]) -> u32 {
    if current == u32::MAX {
        marks.fill(0);
        1
    } else {
        current + 1
    }
}

fn intersect_sorted(a: &[Neighbor], b: &[Neighbor], out: &mut Vec<u32>) {
    out.clear();
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        let (na, nb) = (a[i].node, b[j].node);
        match na.cmp(&nb) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                out.push(na);
                i += 1;
                j += 1;
            }
        }
    }
}

fn intersect_ego(u_row: &[Neighbor], s_row: &[Neighbor], u: u32, v: u32, out: &mut Vec<u32>) {
    out.clear();
    let (mut i, mut j) = (0, 0);
    while i < u_row.len() && j < s_row.len() {
        let (nu, ns) = (u_row[i].node, s_row[j].node);
        match nu.cmp(&ns) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                if nu != u && nu != v {
                    out.push(nu);
                }
                i += 1;
                j += 1;
            }
        }
    }
}

fn is_disjoint_sorted(sorted_ids: &[u32], row: &[Neighbor]) -> bool {
    let (mut i, mut j) = (0, 0);
    while i < sorted_ids.len() && j < row.len() {
        match sorted_ids[i].cmp(&row[j].node) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => return false,
        }
    }
    true
}
