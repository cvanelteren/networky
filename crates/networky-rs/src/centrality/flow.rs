//! Current flow and return-time statistics on connected undirected networks.
//!
//! Factor the grounded Laplacian once. Reuse the factorization across queries,
//! or use a direct method on the graph when only one score is needed.
use crate::centrality::{Error, Pairs, collect_strengths, distance::membership};
use crate::Network;

/// Dense factorization uses quadratic memory and up to cubic work.
pub const MAX_FLOW_NODES: usize = 1024;

/// Electrical network with the final node held at zero potential. The two
/// directions of an edge have the same conductance. Computation snapshots the
/// strengths and borrows only the immutable endpoints.
///
/// ```
/// use networky::Network;
/// use networky::Centrality;
/// let g=Network::from_edges(3,[(0,1),(1,2)])?;
/// let flow=g.current_flow()?;
/// assert_eq!(flow.closeness()?, [1./3., 0.5, 1./3.]);
/// assert_eq!(flow.betweenness()?, [0.,1.,0.]);
/// # Ok::<(),Box<dyn std::error::Error>>(())
/// ```
pub struct CurrentFlow<'a> {
    edges: &'a [(u32, u32)],
    conductance: Vec<f64>,
    scale: f64,
    inverse: Vec<f64>,
    n: usize,
    max_degree: f64,
}

/// Reusable current-flow calculations with unit conductance. The network must
/// be connected and have between two and [MAX_FLOW_NODES] nodes.
pub fn current_flow<N, E>(g: &Network<N, E>) -> Result<CurrentFlow<'_>, Error> {
    current_flow_by(g, |_| 1.0)
}

/// Edge strengths are conductances, so increasing one lowers resistance.
/// Zero-conductance edges carry no current. Positive edges must connect all
/// nodes. Reject numerically singular systems instead of returning bad scores.
pub fn current_flow_by<N, E>(
    g: &Network<N, E>,
    strength: impl Fn(&E) -> f64,
) -> Result<CurrentFlow<'_>, Error> {
    let n = g.node_count();
    if n == 0 {
        return Err(Error::EmptyGraph);
    }
    if n == 1 {
        return Err(Error::InvalidParameter(
            "current flow needs at least two nodes",
        ));
    }
    if n > MAX_FLOW_NODES {
        return Err(Error::TooLarge {
            nodes: n,
            limit: MAX_FLOW_NODES,
        });
    }
    let mut conductance = collect_strengths(g.edges(), strength)?;
    let scale = conductance.iter().copied().fold(0.0, f64::max);
    if scale == 0.0 {
        return Err(Error::Disconnected);
    }
    let mut matrix = vec![0.0; n * n];
    let mut degree = vec![0.0; n];
    for (&(u, v), w) in g.endpoints().iter().zip(&mut conductance) {
        let (u, v) = (u as usize, v as usize);
        let old = *w;
        *w /= scale;
        if old > 0.0 && *w == 0.0 {
            return Err(Error::IllConditioned);
        }
        degree[u] += *w;
        degree[v] += *w;
        matrix[u * n + v] = *w;
    }
    let max_degree = degree.into_iter().fold(0.0, f64::max);
    // Eliminate in network form (star to mesh). Store positive off-diagonal
    // conductances in the upper triangle. Summing the remaining conductances
    // for the pivot avoids subtracting two nearly equal diagonal terms.
    for i in 0..n - 1 {
        let (past, rest) = matrix.split_at_mut((i + 1) * n);
        let row = &mut past[i * n..];
        let pivot: f64 = row[i + 1..].iter().sum();
        if pivot == 0.0 {
            return Err(Error::Disconnected);
        }
        row[i] = 1.0 / pivot;
        if !row[i].is_finite() {
            return Err(Error::IllConditioned);
        }
        for j in i + 1..n - 1 {
            let ratio = row[j] / pivot;
            row[j] = ratio;
            if ratio == 0.0 {
                continue;
            }
            let offset = (j - i - 1) * n;
            let reduced = &mut rest[offset + j + 1..offset + n];
            for (dst, &w) in reduced.iter_mut().zip(&row[j + 1..]) {
                *dst += ratio * w;
            }
        }
        row[n - 1] = 0.0;
    }
    // Back substitution. The already inverted trailing block gives the
    // off-diagonal row C[i,*] = sum_j p_ij C[j,*] and then the diagonal.
    let mut buffer = vec![0.0; n];
    for i in (0..n - 1).rev() {
        let (top, bottom) = matrix.split_at_mut((i + 1) * n);
        let row = &mut top[i * n..];
        let out = &mut buffer[i + 1..n - 1];
        out.fill(0.0);
        for (&p, r) in row[i + 1..n - 1].iter().zip(bottom.chunks_exact(n)) {
            if p == 0.0 {
                continue;
            }
            for (dst, &x) in out.iter_mut().zip(&r[i + 1..n - 1]) {
                *dst += p * x;
            }
        }
        row[i] += row[i + 1..n - 1]
            .iter()
            .zip(out.iter())
            .map(|(p, v)| p * v)
            .sum::<f64>();
        if !row[i].is_finite() || row[i] * max_degree * f64::EPSILON > 1e-4 {
            return Err(Error::IllConditioned);
        }
        row[i + 1..n - 1].copy_from_slice(out);
        for (r, &x) in bottom.chunks_exact_mut(n).zip(out.iter()) {
            r[i] = x;
        }
    }
    Ok(CurrentFlow {
        edges: g.endpoints(),
        conductance,
        scale,
        inverse: matrix,
        n,
        max_degree,
    })
}

/// Reciprocal sum of effective resistances. Also called information centrality.
pub fn current_flow_closeness<N, E>(g: &Network<N, E>) -> Result<Vec<f64>, Error> {
    current_flow(g)?.closeness()
}

/// Normalized current-flow betweenness, excluding endpoints.
pub fn current_flow_betweenness<N, E>(g: &Network<N, E>) -> Result<Vec<f64>, Error> {
    current_flow(g)?.betweenness()
}

/// Current-flow betweenness for each edge in canonical order.
pub fn edge_current_flow_betweenness<N, E>(g: &Network<N, E>) -> Result<Vec<f64>, Error> {
    current_flow(g)?.edge_betweenness()
}

/// Standard deviation of the balanced random walk's return time. A smaller
/// score indicates a more central node. Use [current_flow_by] for strengths.
pub fn second_order<N, E>(g: &Network<N, E>) -> Result<Vec<f64>, Error> {
    current_flow(g)?.second_order()
}

enum FlowPairs<'a> {
    All,
    Subset(Pairs<'a>),
    Sample(&'a [(u32, u32)]),
}

impl CurrentFlow<'_> {
    /// Information centrality in the original conductance units.
    pub fn closeness(&self) -> Result<Vec<f64>, Error> {
        let n = self.n;
        let c = &self.inverse;
        let mut totals = vec![0.0; n];
        for i in 0..n {
            for j in i + 1..n {
                let r = (c[i * n + i] - c[i * n + j]) + (c[j * n + j] - c[j * n + i]);
                if r <= 0.0 || !r.is_finite() {
                    return Err(Error::IllConditioned);
                }
                totals[i] += r;
                totals[j] += r;
            }
        }
        for x in &mut totals {
            *x = self.scale / *x;
            if *x == 0.0 || !x.is_finite() {
                return Err(Error::Overflow);
            }
        }
        Ok(totals)
    }

    /// Normalized node scores, excluding source and sink. Requires three nodes.
    pub fn betweenness(&self) -> Result<Vec<f64>, Error> {
        self.flow_scores(FlowPairs::All, false)
    }

    /// Normalized scores by edge ID. Requires three nodes.
    pub fn edge_betweenness(&self) -> Result<Vec<f64>, Error> {
        self.flow_scores(FlowPairs::All, true)
    }

    /// NetworkX 3.5 subset convention, including its fixed endpoint correction
    /// of `-1/(n-2)`. A restricted set of pairs can yield negative scores.
    pub fn betweenness_subset(&self, pairs: Pairs<'_>) -> Result<Vec<f64>, Error> {
        self.flow_scores(FlowPairs::Subset(pairs), false)
    }

    /// Edge flow over all combinations of the two supplied node sets.
    pub fn edge_betweenness_subset(&self, pairs: Pairs<'_>) -> Result<Vec<f64>, Error> {
        self.flow_scores(FlowPairs::Subset(pairs), true)
    }

    /// Estimate normalized node betweenness on caller-supplied pairs of
    /// distinct nodes. Uniformly drawn pairs with replacement give an unbiased
    /// estimate. Store the pairs for replay across languages and RNGs.
    pub fn sampled_betweenness(&self, pairs: &[(u32, u32)]) -> Result<Vec<f64>, Error> {
        self.flow_scores(FlowPairs::Sample(pairs), false)
    }

    fn flow_scores(&self, pairs: FlowPairs<'_>, edges: bool) -> Result<Vec<f64>, Error> {
        let n = self.n;
        if n < 3 {
            return Err(Error::InvalidParameter(
                "flow betweenness needs at least three nodes",
            ));
        }
        let mut denominator = (n - 1) as f64 * (n - 2) as f64;
        match pairs {
            FlowPairs::All => {}
            FlowPairs::Subset(p) => {
                membership(n, p.sources)?;
                membership(n, p.targets)?;
                if !p.normalized {
                    denominator = 2.0;
                }
            }
            FlowPairs::Sample(sample) => {
                if sample.is_empty()
                    || sample
                        .iter()
                        .any(|&(s, t)| s == t || s.max(t) as usize >= n)
                {
                    return Err(Error::InvalidParameter(
                        "supply pairs of distinct valid node IDs",
                    ));
                }
                denominator = 2.0 * sample.len() as f64 * (n - 2) as f64 / n as f64;
            }
        }
        let mut scores = vec![0.0; if edges { self.edges.len() } else { n }];
        let mut row = vec![0.0; n];
        for (id, &(u, v)) in self.edges.iter().enumerate() {
            let (u, v) = (u as usize, v as usize);
            let a = &self.inverse[u * n..(u + 1) * n];
            let b = &self.inverse[v * n..(v + 1) * n];
            for ((x, &left), &right) in row.iter_mut().zip(a).zip(b) {
                *x = self.conductance[id] * (left - right);
            }
            let sum = match pairs {
                FlowPairs::All => {
                    // Sum |x_i-x_j| over all unordered pairs in O(n log n).
                    // Exactly k(n-k) pairs cross gap k in the sorted row.
                    row.sort_unstable_by(f64::total_cmp);
                    row.windows(2)
                        .enumerate()
                        .map(|(i, w)| {
                            let k = i + 1;
                            (w[1] - w[0]) * (k * (n - k)) as f64
                        })
                        .sum()
                }
                FlowPairs::Subset(p) => {
                    let mut sum = 0.0;
                    for &s in p.sources {
                        for &t in p.targets {
                            sum += (row[s as usize] - row[t as usize]).abs();
                        }
                    }
                    0.5 * sum
                }
                FlowPairs::Sample(sample) => {
                    for &(s, t) in sample {
                        let (s, t) = (s as usize, t as usize);
                        let flow = (row[s] - row[t]).abs();
                        if u != s && u != t {
                            scores[u] += flow;
                        }
                        if v != s && v != t {
                            scores[v] += flow;
                        }
                    }
                    continue;
                }
            };
            if edges {
                scores[id] = sum;
            } else {
                scores[u] += sum;
                scores[v] += sum;
            }
        }
        for value in &mut scores {
            *value /= denominator;
            if !edges && !matches!(pairs, FlowPairs::Sample(_)) {
                *value -= 1.0 / (n - 2) as f64;
                if matches!(pairs, FlowPairs::All) {
                    *value = value.max(0.0);
                }
            }
            if !value.is_finite() {
                return Err(Error::IllConditioned);
            }
        }
        Ok(scores)
    }

    /// Balance the walk with self-transitions up to the maximum strength d.
    /// For P = I - L/d, centering the grounded inverse gives the Moore–Penrose
    /// inverse L⁺. The sum of first hitting times to i from all other nodes is
    /// `n² d L⁺[i,i]`. This avoids solving one dense system per target.
    pub fn second_order(&self) -> Result<Vec<f64>, Error> {
        let n = self.n as f64;
        let means: Vec<f64> = self
            .inverse
            .chunks_exact(self.n)
            .map(|row| row.iter().sum::<f64>() / n)
            .collect();
        let grand = means.iter().sum::<f64>() / n;
        means
            .iter()
            .enumerate()
            .map(|(i, &mean)| {
                let diag = self.inverse[i * self.n + i] - 2.0 * mean + grand;
                let variance = 2.0 * n * n * self.max_degree * diag - n * (n - 1.0);
                if variance < -1.0e-10 || !variance.is_finite() {
                    Err(Error::IllConditioned)
                } else {
                    Ok(variance.max(0.0).sqrt())
                }
            })
            .collect()
    }
}
