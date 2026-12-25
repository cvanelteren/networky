//! Deterministic undirected simple-graph generators backed by Mulberry32.

use crate::edge_set::EdgeSet;
use crate::{Network, NetworkError, pack_edge, sort_edge_pairs};
use NetworkError::{InvalidParameter, LimitExceeded, TooLarge};

/// Resource bounds enforced by [`generate_with_limits`] before allocation or work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub max_nodes: u32,
    pub max_edges: u32,
    pub max_pair_checks: u64,
}

impl Default for Limits {
    /// Conservative defaults: `1_000_000` nodes, `5_000_000` edges, `50_000_000` pair checks.
    fn default() -> Self {
        Self {
            max_nodes: 1_000_000,
            max_edges: 5_000_000,
            max_pair_checks: 50_000_000,
        }
    }
}

/// Built-in undirected simple-graph generators for [`generate`] and [`generate_with_limits`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Generator {
    /// Circular lattice linking each node to `degree / 2` neighbours on each side
    /// (requires positive even `degree < nodes`).
    Ring { degree: u32 },
    /// One-attempt small-world variant: starts from [`Generator::Ring`] and, for each
    /// initial edge with probability `rewire_pct / 100`, proposes one replacement keeping
    /// the lower endpoint and skipping self-loops or duplicate edges (`rewire_pct` finite in `0..=100`).
    SmallWorld {
        degree: u32,
        rewire_pct: f64,
        seed: u32,
    },
    /// Erdős–Rényi `G(n, p)` graph with `p = mean_degree / (nodes - 1)` (`mean_degree < nodes`).
    Random { mean_degree: u32, seed: u32 },
    /// Scalable Erdős–Rényi `G(n, p)` graph with `p = mean_degree / (nodes - 1)`
    /// (`mean_degree < nodes`), sampled in `O(n + m)` time via geometric edge skipping
    /// instead of testing all `n * (n - 1) / 2` pairs.
    ///
    /// Unlike [`Generator::Random`], this variant is not bounded by
    /// [`Limits::max_pair_checks`] (it still enforces [`Limits::max_nodes`] and
    /// [`Limits::max_edges`]). Because geometric skipping consumes one Mulberry32 draw
    /// per emitted edge (plus one terminal draw) rather than one draw per unordered pair,
    /// its seed mapping differs from [`Generator::Random`] and does not produce the same
    /// edge set for a given `(nodes, mean_degree, seed)`.
    ///
    /// The expected number of links is `nodes * mean_degree / 2`. Leave
    /// headroom below the edge budget. The realized count depends on the
    /// seed. The first pair beyond that budget returns a limit error without
    /// truncating the sample or resampling the graph.
    ///
    /// For probabilities strictly between zero and one, skip lengths are
    /// `floor(ln(1 - u) / ln(1 - p))` in IEEE-754 `f64` using `ln_1p` for `p <= 0.5`
    /// (and `((nodes - 1 - mean_degree) / (nodes - 1)).ln()` for `p > 0.5`), where
    /// `u` is a 32-bit Mulberry32 draw in `[0, 1 - 2^-32]`. This bounds the largest
    /// single skip to `floor(ln(2^-32) / ln(1 - p))` (a `~2^-32` tail truncation per
    /// draw) and means exact cross-platform edge-for-edge reproducibility on boundary
    /// draws depends on matching `libm` `log1p`/`log` rounding.
    SparseRandom { mean_degree: u32, seed: u32 },
    /// Barabási–Albert preferential attachment seeded with `(0, 1)`, linking each new node
    /// to two distinct existing nodes (`2 * nodes - 3` edges).
    ScaleFree { seed: u32 },
    /// Star graph connecting hub `0` to every node `1..nodes`.
    Hub,
    /// Complete graph connecting every unordered pair of distinct nodes.
    All,
    /// Heap-indexed binary tree linking each node `i > 0` to parent `(i - 1) / 2`.
    BinaryTree,
    /// Non-wrapping square grid with `ceil(sqrt(nodes))` columns and 4-neighbour links.
    Lattice,
}

/// Generate a deterministic simple undirected [`crate::Network`] using [`Limits::default`]
/// (`1_000_000` nodes, `5_000_000` edges, `50_000_000` pair checks for [`Generator::Random`]).
pub fn generate(nodes: u32, kind: Generator) -> Result<Network, NetworkError> {
    generate_with_limits(nodes, kind, Limits::default())
}

/// Generate a deterministic simple undirected [`crate::Network`] subject to explicit [`Limits`].
pub fn generate_with_limits(
    nodes: u32,
    kind: Generator,
    limits: Limits,
) -> Result<Network, NetworkError> {
    if nodes < 2 {
        return Err(InvalidParameter {
            field: "nodes",
            reason: "must be at least 2",
        });
    }
    let n = u64::from(nodes);
    check_limit("node", n, u64::from(limits.max_nodes))?;
    let pairs: Vec<(u32, u32)> = match kind {
        Generator::Ring { degree } => ring_edges_sorted(nodes, degree, limits.max_edges)?,
        Generator::SmallWorld {
            degree,
            rewire_pct,
            seed,
        } => {
            if !rewire_pct.is_finite() || !(0.0..=100.0).contains(&rewire_pct) {
                return Err(InvalidParameter {
                    field: "rewire_pct",
                    reason: "must be finite and between 0 and 100",
                });
            }
            let mut edges = ring_edges_sorted(nodes, degree, limits.max_edges)?;
            if rewire_pct > 0.0 {
                let mut linked = EdgeSet::from_edges(&edges)?;
                let (mut rng, nf) = (Mulberry32(seed), f64::from(nodes));
                for edge in &mut edges {
                    let (a, b) = *edge;
                    if rng.unit() * 100.0 < rewire_pct {
                        let c = ((rng.unit() * nf) as u32).min(nodes - 1);
                        if c != a {
                            let pair = (a.min(c), a.max(c));
                            let new_key = pack_edge(pair.0, pair.1);
                            if !linked.contains(new_key) {
                                linked.remove(pack_edge(a, b));
                                linked.insert_within_capacity(new_key);
                                *edge = pair;
                            }
                        }
                    }
                }
                sort_edge_pairs(nodes as usize, &mut edges);
            }
            edges
        }
        Generator::Random { mean_degree, seed } => {
            if mean_degree >= nodes {
                return Err(InvalidParameter {
                    field: "mean_degree",
                    reason: "must be less than nodes",
                });
            }
            let pair_checks = if mean_degree == 0 { 0 } else { n * (n - 1) / 2 };
            check_limit("pair check", pair_checks, limits.max_pair_checks)?;
            let mut edges = Vec::new();
            if mean_degree > 0 {
                let (p, mut rng) = (
                    f64::from(mean_degree) / f64::from(nodes - 1),
                    Mulberry32(seed),
                );
                for a in 0..nodes {
                    for b in (a + 1)..nodes {
                        if rng.unit() < p {
                            check_limit(
                                "edge",
                                edges.len() as u64 + 1,
                                u64::from(limits.max_edges),
                            )?;
                            edges.try_reserve(1).map_err(|_| TooLarge)?;
                            edges.push((a, b));
                        }
                    }
                }
            }
            edges
        }
        Generator::SparseRandom { mean_degree, seed } => {
            sparse_random_edges(nodes, mean_degree, seed, limits.max_edges)?
        }
        Generator::ScaleFree { seed } => {
            let edge_count = 2 * n - 3;
            let mut edges = try_edges(edge_count, limits.max_edges)?;
            let mut ends = try_vec(usize::try_from(4 * n - 6).map_err(|_| TooLarge)?)?;
            let mut rng = Mulberry32(seed);
            edges.push((0, 1));
            ends.extend([0, 1]);
            for i in 2..nodes {
                let a = pick_end(&mut rng, &ends);
                let b = loop {
                    let c = pick_end(&mut rng, &ends);
                    if c != a {
                        break c;
                    }
                };
                // a < i and b < i, and each new node i increases monotonically,
                // so edges sharing first endpoint u are already emitted in strictly
                // ascending order of v.
                edges.push((a, i));
                edges.push((b, i));
                ends.extend([i, a, i, b]);
            }
            // Single O(n + m) stable counting scatter by u produces sorted (u, v).
            let n_usize = nodes as usize;
            let mut counts = try_zeroed_vec::<usize>(n_usize + 1)?;
            for &(u, _) in &edges {
                counts[u as usize + 1] += 1;
            }
            for i in 1..=n_usize {
                counts[i] += counts[i - 1];
            }
            let mut sorted = try_zeroed_vec::<(u32, u32)>(edges.len())?;
            for (u, v) in edges {
                let pos = counts[u as usize];
                sorted[pos] = (u, v);
                counts[u as usize] = pos + 1;
            }
            sorted
        }
        Generator::Hub => {
            let mut edges = try_edges(n - 1, limits.max_edges)?;
            edges.extend((1..nodes).map(|b| (0, b)));
            edges
        }
        Generator::All => {
            let mut edges = try_edges(n * (n - 1) / 2, limits.max_edges)?;
            for a in 0..nodes {
                edges.extend(((a + 1)..nodes).map(|b| (a, b)));
            }
            edges
        }
        Generator::BinaryTree => {
            let mut edges = try_edges(n - 1, limits.max_edges)?;
            edges.extend((1..nodes).map(|i| ((i - 1) / 2, i)));
            edges
        }
        Generator::Lattice => {
            let cols = f64::from(nodes).sqrt().ceil() as u32;
            let rows = n.div_ceil(u64::from(cols));
            let mut edges = try_edges(
                (n - rows) + n.saturating_sub(u64::from(cols)),
                limits.max_edges,
            )?;
            for i in 0..nodes {
                if i % cols + 1 < cols && i + 1 < nodes {
                    edges.push((i, i + 1));
                }
                if let Some(down) = i.checked_add(cols).filter(|&d| d < nodes) {
                    edges.push((i, down));
                }
            }
            edges
        }
    };

    Network::from_sorted_unique_edges(nodes, pairs)
}

fn check_nodes(nodes: u64) -> Result<u32, NetworkError> {
    if nodes < 2 {
        return Err(InvalidParameter {
            field: "nodes",
            reason: "must be at least 2",
        });
    }
    check_limit("node", nodes, u64::from(Limits::default().max_nodes))?;
    u32::try_from(nodes).map_err(|_| TooLarge)
}

fn check_probability(field: &'static str, p: f64) -> Result<(), NetworkError> {
    if (0.0..=1.0).contains(&p) {
        return Ok(());
    }
    Err(InvalidParameter {
        field,
        reason: "must be a probability between 0 and 1",
    })
}

/// Visit each index in `0..total` independently with probability `p`, ascending, by
/// geometric skipping in `O(p * total)` expected time.
fn sample_indices(
    total: u64,
    p: f64,
    rng: &mut Mulberry32,
    mut visit: impl FnMut(u64) -> Result<(), NetworkError>,
) -> Result<(), NetworkError> {
    if p <= 0.0 {
        return Ok(());
    }
    let log_q = (-p).ln_1p();
    let mut index = 0_u64;
    loop {
        if p < 1.0 {
            // Float to integer casts saturate, so a huge skip simply ends the scan.
            index = index.saturating_add(((-rng.unit()).ln_1p() / log_q) as u64);
        }
        if index >= total {
            return Ok(());
        }
        visit(index)?;
        index += 1;
    }
}

/// Erdos-Renyi `G(n, p)`: every pair is linked independently with probability `p`.
///
/// Runs in `O(n + m)` expected time and applies [`Limits::default`].
///
/// ```
/// let g = networky::erdos_renyi(100, 0.05, 42)?;
/// assert_eq!(g.node_count(), 100);
/// # Ok::<(), networky::NetworkError>(())
/// ```
pub fn erdos_renyi(nodes: u32, p: f64, seed: u32) -> Result<Network, NetworkError> {
    check_probability("p", p)?;
    stochastic_block_model(&[nodes], p, 0.0, seed).map(|(network, _)| network)
}

/// Planted-partition stochastic block model.
///
/// Nodes are numbered block by block. Pairs inside a block are linked with probability
/// `p_in` and pairs in different blocks with probability `p_out`. Returns the network
/// and the planted block of each node. Applies [`Limits::default`].
///
/// ```
/// let (g, blocks) = networky::stochastic_block_model(&[20, 20], 0.5, 0.02, 7)?;
/// assert_eq!(g.node_count(), 40);
/// assert_eq!((blocks[0], blocks[39]), (0, 1));
/// # Ok::<(), networky::NetworkError>(())
/// ```
pub fn stochastic_block_model(
    sizes: &[u32],
    p_in: f64,
    p_out: f64,
    seed: u32,
) -> Result<(Network, Vec<u32>), NetworkError> {
    check_probability("p_in", p_in)?;
    check_probability("p_out", p_out)?;
    let nodes = check_nodes(sizes.iter().map(|&s| u64::from(s)).sum())?;
    let max_edges = u64::from(Limits::default().max_edges);
    let mut rng = Mulberry32(seed);
    let mut edges: Vec<(u32, u32)> = Vec::new();
    let mut push = |u: u32, v: u32| {
        check_limit("edge", edges.len() as u64 + 1, max_edges)?;
        edges.push((u, v));
        Ok(())
    };
    let mut blocks = Vec::with_capacity(nodes as usize);
    let mut start = 0;
    for (block, &size) in sizes.iter().enumerate() {
        blocks.resize(blocks.len() + size as usize, block as u32);
        // Pairs (i, j) with i < j inside the block, walked row by row.
        let (n, mut row, mut row_start) = (u64::from(size), 0_u64, 0_u64);
        sample_indices(n * n.saturating_sub(1) / 2, p_in, &mut rng, |index| {
            while index - row_start >= n - 1 - row {
                row_start += n - 1 - row;
                row += 1;
            }
            let column = row + 1 + index - row_start;
            push(start + row as u32, start + column as u32)
        })?;
        // Pairs joining the block to every later node.
        let end = start + size;
        let rest = u64::from(nodes - end);
        sample_indices(n * rest, p_out, &mut rng, |index| {
            push(start + (index / rest) as u32, end + (index % rest) as u32)
        })?;
        start = end;
    }
    sort_edge_pairs(nodes as usize, &mut edges);
    Ok((Network::from_sorted_unique_edges(nodes, edges)?, blocks))
}

/// Barabasi-Albert preferential attachment with `links` edges per new node.
///
/// Growth starts from a star on `links + 1` nodes, so the result is connected and has
/// `links * (nodes - links)` edges. Applies [`Limits::default`]. Requires
/// `1 <= links < nodes`.
///
/// ```
/// let g = networky::barabasi_albert(50, 2, 42)?;
/// assert_eq!(g.edge_count(), 96);
/// # Ok::<(), networky::NetworkError>(())
/// ```
pub fn barabasi_albert(nodes: u32, links: u32, seed: u32) -> Result<Network, NetworkError> {
    check_nodes(u64::from(nodes))?;
    if links == 0 || links >= nodes {
        return Err(InvalidParameter {
            field: "links",
            reason: "must be at least 1 and below nodes",
        });
    }
    let count = u64::from(links) * u64::from(nodes - links);
    let mut edges = try_edges(count, Limits::default().max_edges)?;
    // Every node occurs once per incident edge, so uniform draws follow degree.
    let mut ends = try_vec(edges.capacity() * 2)?;
    for leaf in 1..=links {
        edges.push((0, leaf));
        ends.extend([0, leaf]);
    }
    let mut rng = Mulberry32(seed);
    let mut targets: Vec<u32> = Vec::with_capacity(links as usize);
    for node in links + 1..nodes {
        targets.clear();
        while targets.len() < links as usize {
            let target = pick_end(&mut rng, &ends);
            if !targets.contains(&target) {
                targets.push(target);
            }
        }
        for &target in &targets {
            edges.push((target, node));
            ends.extend([target, node]);
        }
    }
    sort_edge_pairs(nodes as usize, &mut edges);
    Network::from_sorted_unique_edges(nodes, edges)
}

/// Watts-Strogatz small world: a ring lattice whose edges are rewired with probability
/// `p`.
///
/// Each selected edge keeps its first endpoint and moves the other to a uniformly
/// chosen node, redrawing until the result is neither a loop nor a duplicate. The edge
/// count stays `nodes * degree / 2`. [`Generator::SmallWorld`] instead makes a single
/// attempt per edge. Requires a positive even `degree < nodes`. Applies
/// [`Limits::default`].
///
/// ```
/// let g = networky::watts_strogatz(60, 4, 0.1, 42)?;
/// assert_eq!(g.edge_count(), 120);
/// # Ok::<(), networky::NetworkError>(())
/// ```
pub fn watts_strogatz(
    nodes: u32,
    degree: u32,
    p: f64,
    seed: u32,
) -> Result<Network, NetworkError> {
    check_nodes(u64::from(nodes))?;
    check_probability("p", p)?;
    let mut linked = EdgeSet::from_edges(&ring_edges_sorted(
        nodes,
        degree,
        Limits::default().max_edges,
    )?)?;
    let mut degrees = vec![degree; nodes as usize];
    let mut edges = try_edges(
        u64::from(nodes) * u64::from(degree / 2),
        Limits::default().max_edges,
    )?;
    let mut rng = Mulberry32(seed);
    for step in 1..=degree / 2 {
        for u in 0..nodes {
            let old = ((u64::from(u) + u64::from(step)) % u64::from(nodes)) as u32;
            let mut end = old;
            // A node already linked to everyone has no free target left.
            if rng.unit() < p && degrees[u as usize] < nodes - 1 {
                end = loop {
                    let draw = ((rng.unit() * f64::from(nodes)) as u32).min(nodes - 1);
                    if draw != u && !linked.contains(pack_edge(u.min(draw), u.max(draw))) {
                        break draw;
                    }
                };
                linked.remove(pack_edge(u.min(old), u.max(old)));
                linked.insert_within_capacity(pack_edge(u.min(end), u.max(end)));
                degrees[old as usize] -= 1;
                degrees[end as usize] += 1;
            }
            edges.push((u.min(end), u.max(end)));
        }
    }
    sort_edge_pairs(nodes as usize, &mut edges);
    Network::from_sorted_unique_edges(nodes, edges)
}

fn sparse_random_edges(
    nodes: u32,
    mean_degree: u32,
    seed: u32,
    max_edges: u32,
) -> Result<Vec<(u32, u32)>, NetworkError> {
    if mean_degree >= nodes {
        return Err(InvalidParameter {
            field: "mean_degree",
            reason: "must be less than nodes",
        });
    }
    if mean_degree == 0 {
        return Ok(Vec::new());
    }
    let n = u64::from(nodes);
    let max_pairs = n * (n - 1) / 2;
    if mean_degree == nodes - 1 {
        let mut edges = try_edges(max_pairs, max_edges)?;
        for a in 0..nodes {
            edges.extend(((a + 1)..nodes).map(|b| (a, b)));
        }
        return Ok(edges);
    }

    let denom = f64::from(nodes - 1);
    let log_q = if mean_degree <= (nodes - 1) / 2 {
        (-f64::from(mean_degree) / denom).ln_1p()
    } else {
        (f64::from(nodes - 1 - mean_degree) / denom).ln()
    };

    let expected = n * u64::from(mean_degree) / 2;
    let mut edges = if expected <= u64::from(max_edges) {
        let slack = expected.isqrt().saturating_mul(4).saturating_add(16);
        let cap = expected
            .saturating_add(slack)
            .min(max_pairs)
            .min(u64::from(max_edges));
        try_vec(usize::try_from(cap).map_err(|_| TooLarge)?)?
    } else {
        Vec::new()
    };

    let mut rng = Mulberry32(seed);
    let mut a = 0u64;
    let mut b = 0u64;
    while a + 1 < n {
        let u = rng.unit();
        let skip = ((-u).ln_1p() / log_q).floor() as u64;
        b = b.saturating_add(1).saturating_add(skip);
        while b >= n {
            a += 1;
            if a + 1 >= n {
                break;
            }
            b = (b - n) + (a + 1);
        }
        if a + 1 >= n {
            break;
        }
        check_limit("edge", edges.len() as u64 + 1, u64::from(max_edges))?;
        edges.try_reserve(1).map_err(|_| TooLarge)?;
        edges.push((a as u32, b as u32));
    }
    Ok(edges)
}

/// Emit all `nodes * (degree / 2)` undirected ring edges directly in strictly
/// ascending `(u, v)` order (`u < v`) in `O(m)` time with zero tree allocations.
fn ring_edges_sorted(
    nodes: u32,
    degree: u32,
    max_edges: u32,
) -> Result<Vec<(u32, u32)>, NetworkError> {
    if degree == 0 || !degree.is_multiple_of(2) || degree >= nodes {
        return Err(InvalidParameter {
            field: "degree",
            reason: "must be a positive even integer below nodes",
        });
    }
    let half = degree / 2;
    let count = u64::from(nodes) * u64::from(half);
    let mut edges = try_edges(count, max_edges)?;
    for u in 0..nodes {
        let fwd_end = u.saturating_add(half).min(nodes - 1);
        for v in (u + 1)..=fwd_end {
            edges.push((u, v));
        }
        if u < half {
            for v in (nodes - half + u)..nodes {
                edges.push((u, v));
            }
        }
    }
    Ok(edges)
}

fn try_zeroed_vec<T: Default + Clone>(len: usize) -> Result<Vec<T>, NetworkError> {
    let mut out = Vec::new();
    out.try_reserve_exact(len).map_err(|_| TooLarge)?;
    out.resize(len, T::default());
    Ok(out)
}

fn pick_end(rng: &mut Mulberry32, ends: &[u32]) -> u32 {
    ends[((rng.unit() * ends.len() as f64) as usize).min(ends.len() - 1)]
}

fn try_edges(count: u64, max_edges: u32) -> Result<Vec<(u32, u32)>, NetworkError> {
    check_limit("edge", count, u64::from(max_edges))?;
    try_vec(usize::try_from(count).map_err(|_| TooLarge)?)
}

fn try_vec<T>(cap: usize) -> Result<Vec<T>, NetworkError> {
    let mut out = Vec::new();
    out.try_reserve_exact(cap).map_err(|_| TooLarge)?;
    Ok(out)
}

fn check_limit(resource: &'static str, requested: u64, limit: u64) -> Result<(), NetworkError> {
    if requested > limit {
        return Err(LimitExceeded {
            resource,
            requested,
            limit,
        });
    }
    Ok(())
}

/// Mulberry32 PRNG (seed `0` is valid).
pub(crate) struct Mulberry32(pub(crate) u32);

impl Mulberry32 {
    pub(crate) fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x6d2b_79f5);
        let mut bits = self.0;
        bits = (bits ^ (bits >> 15)).wrapping_mul(bits | 1);
        bits ^= bits.wrapping_add((bits ^ (bits >> 7)).wrapping_mul(bits | 61));
        f64::from(bits ^ (bits >> 14)) / 4_294_967_296.0
    }
}

#[cfg(test)]
#[test]
fn raw_stream_matches_known_mulberry32_draws() {
    for (seed, expected) in [
        (
            0,
            [
                1144304738u32,
                1416247,
                958946056,
                627933444,
                2007157716,
                2340967985,
            ],
        ),
        (
            42,
            [
                2581720956, 1925393290, 3661312704, 2876485805, 750819978, 2261697747,
            ],
        ),
        (
            u32::MAX,
            [
                3850105811, 813802916, 3073704848, 4054706436, 3630262831, 2315588663,
            ],
        ),
    ] {
        let mut rng = Mulberry32(seed);
        for value in expected {
            assert_eq!(rng.unit(), f64::from(value) / 4_294_967_296.0);
        }
    }
}
