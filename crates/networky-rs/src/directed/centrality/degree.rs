//! Directed degree, strength, and group degree centralities.

use super::*;

// ============================================================================
// 1. Degree & Strength
// ============================================================================

/// In-degree of every node in node-ID order.
pub fn in_degree<N, E>(g: &DiNetwork<N, E>) -> Vec<u32> {
    g.in_rows().map(|row| row.len() as u32).collect()
}

/// Out-degree of every node in node-ID order.
pub fn out_degree<N, E>(g: &DiNetwork<N, E>) -> Vec<u32> {
    g.out_rows().map(|row| row.len() as u32).collect()
}

/// In-degree centrality (`in_deg / (n - 1)`), matching NetworkX 3.5
/// (`nx.in_degree_centrality`, where a singleton scores `1.0`).
pub fn in_degree_centrality<N, E>(g: &DiNetwork<N, E>) -> Vec<f64> {
    let n = g.node_count();
    if n <= 1 {
        return vec![1.0; n];
    }
    let inv = 1.0 / (n - 1) as f64;
    g.in_rows().map(|row| row.len() as f64 * inv).collect()
}

/// Out-degree centrality (`out_deg / (n - 1)`), matching NetworkX 3.5
/// (`nx.out_degree_centrality`, where a singleton scores `1.0`).
pub fn out_degree_centrality<N, E>(g: &DiNetwork<N, E>) -> Vec<f64> {
    let n = g.node_count();
    if n <= 1 {
        return vec![1.0; n];
    }
    let inv = 1.0 / (n - 1) as f64;
    g.out_rows().map(|row| row.len() as f64 * inv).collect()
}

/// Sum of incoming edge weights per node. Rejects negative or non-finite weights.
pub fn in_strength_by<N, E>(
    g: &DiNetwork<N, E>,
    weight: impl Fn(&E) -> f64,
) -> Result<Vec<f64>, CentralityError> {
    let mut scores = vec![0.0; g.node_count()];
    for (id, (&(_, v), data)) in g.endpoints().iter().zip(g.edges()).enumerate() {
        let w = weight(data);
        if !w.is_finite() || w < 0.0 {
            return Err(CentralityError::InvalidStrength(id as u32));
        }
        let slot = &mut scores[v as usize];
        *slot += w;
        if !slot.is_finite() {
            return Err(CentralityError::Overflow);
        }
    }
    Ok(scores)
}

/// Sum of outgoing edge weights per node. Rejects negative or non-finite weights.
pub fn out_strength_by<N, E>(
    g: &DiNetwork<N, E>,
    weight: impl Fn(&E) -> f64,
) -> Result<Vec<f64>, CentralityError> {
    let mut scores = vec![0.0; g.node_count()];
    for (id, (&(u, _), data)) in g.endpoints().iter().zip(g.edges()).enumerate() {
        let w = weight(data);
        if !w.is_finite() || w < 0.0 {
            return Err(CentralityError::InvalidStrength(id as u32));
        }
        let slot = &mut scores[u as usize];
        *slot += w;
        if !slot.is_finite() {
            return Err(CentralityError::Overflow);
        }
    }
    Ok(scores)
}

// ============================================================================
// 2. Group In/Out Degree Centrality
// ============================================================================

fn group_membership(n: usize, group: &[u32]) -> Result<Vec<bool>, CentralityError> {
    if group.is_empty() || group.len() >= n {
        return Err(CentralityError::InvalidParameter(
            "empty group or no nodes outside it",
        ));
    }
    let mut mask = vec![false; n];
    for &id in group {
        let slot = mask
            .get_mut(id as usize)
            .ok_or(CentralityError::InvalidParameter("node ID outside network"))?;
        if *slot {
            return Err(CentralityError::InvalidParameter("duplicate node ID"));
        }
        *slot = true;
    }
    Ok(mask)
}

/// Fraction of non-group nodes with at least one directed edge INTO `group`,
/// matching NetworkX 3.5 `nx.group_in_degree_centrality`.
pub fn group_in_degree_centrality<N, E>(
    g: &DiNetwork<N, E>,
    group: &[u32],
) -> Result<f64, CentralityError> {
    let n = g.node_count();
    let mut seen = group_membership(n, group)?;
    let mut count = 0usize;
    for &u in group {
        for link in g.topology().in_neighbors(u as usize) {
            let src = link.node as usize;
            if !seen[src] {
                seen[src] = true;
                count += 1;
            }
        }
    }
    Ok(count as f64 / (n - group.len()) as f64)
}

/// Fraction of non-group nodes with at least one directed edge FROM `group`,
/// matching NetworkX 3.5 `nx.group_out_degree_centrality`.
pub fn group_out_degree_centrality<N, E>(
    g: &DiNetwork<N, E>,
    group: &[u32],
) -> Result<f64, CentralityError> {
    let n = g.node_count();
    let mut seen = group_membership(n, group)?;
    let mut count = 0usize;
    for &u in group {
        for link in g.topology().out_neighbors(u as usize) {
            let dst = link.node as usize;
            if !seen[dst] {
                seen[dst] = true;
                count += 1;
            }
        }
    }
    Ok(count as f64 / (n - group.len()) as f64)
}
