//! Bipartite coloring, Hopcroft–Karp, and lexicographic-dual Hungarian matching.

use super::*;

// ============================================================================
// 1. Bipartite Utilities
// ============================================================================

/// Compute a canonical 2-coloring of `net` where the lowest-ID node in each
/// connected component receives `false`. Returns `None` if an odd cycle exists.
pub fn bipartite_coloring<N, E>(net: &Network<N, E>) -> Option<Vec<bool>> {
    let n = net.node_count();
    let mut color = vec![0u8; n]; // 0 = unvisited, 1 = false, 2 = true
    let mut queue = Vec::with_capacity(n);

    for start in 0..n {
        if color[start] != 0 {
            continue;
        }
        color[start] = 1;
        queue.clear();
        queue.push(start as u32);
        let mut head = 0;
        while head < queue.len() {
            let u = queue[head];
            head += 1;
            let cu = color[u as usize];
            let next_c = 3 - cu;
            for nbr in net.neighbors(u).unwrap_or(&[]) {
                let v = nbr.node as usize;
                if color[v] == 0 {
                    color[v] = next_c;
                    queue.push(nbr.node);
                } else if color[v] == cu {
                    return None;
                }
            }
        }
    }

    Some(color.into_iter().map(|c| c == 2).collect())
}

/// Return `true` iff `net` is bipartite (contains no odd cycles).
pub fn is_bipartite<N, E>(net: &Network<N, E>) -> bool {
    bipartite_coloring(net).is_some()
}

// ============================================================================
// 2. Hopcroft–Karp Maximum Bipartite Matching (Iterative, Flat CSR)
// ============================================================================

/// Compute an exact maximum-cardinality matching of a bipartite [`Network`]
/// using Hopcroft–Karp (`O(E sqrt(V))`, iterative, deterministic).
pub fn bipartite_maximum_matching<N, E>(net: &Network<N, E>) -> Result<Matching, MatchingError> {
    let coloring = bipartite_coloring(net).ok_or(MatchingError::NotBipartite)?;
    let n = net.node_count();
    if n < 2 || net.edge_count() == 0 {
        return Ok(Matching {
            pairs: Vec::new(),
            mate: vec![None; n],
        });
    }

    // Partition into left (false) and right (true); swap if left is larger for fewer DFS roots.
    let false_count = coloring.iter().filter(|&&c| !c).count();
    let left_color = false_count > n - false_count;

    let mut left_nodes = Vec::with_capacity(if left_color {
        n - false_count
    } else {
        false_count
    });
    for (u, &c) in coloring.iter().enumerate() {
        if c == left_color {
            left_nodes.push(u as u32);
        }
    }

    let mut mate = vec![NONE_USIZE; n];

    // Fast deterministic greedy initial matching pass.
    for &u in &left_nodes {
        let ui = u as usize;
        if mate[ui] != NONE_USIZE {
            continue;
        }
        for nbr in net.neighbors(u).unwrap_or(&[]) {
            let vi = nbr.node as usize;
            if mate[vi] == NONE_USIZE {
                mate[ui] = vi;
                mate[vi] = ui;
                break;
            }
        }
    }

    let mut dist = vec![NONE_U32; n];
    let mut iter = vec![0usize; n];
    let mut queue = Vec::with_capacity(left_nodes.len());
    let mut path_l = Vec::with_capacity(left_nodes.len());
    let mut path_r = Vec::with_capacity(left_nodes.len());

    loop {
        // Layered BFS from all unmatched left vertices.
        dist.fill(NONE_U32);
        queue.clear();
        for &u in &left_nodes {
            if mate[u as usize] == NONE_USIZE {
                dist[u as usize] = 0;
                queue.push(u);
            }
        }

        let mut found_dist = NONE_U32;
        let mut head = 0;
        while head < queue.len() {
            let u = queue[head];
            head += 1;
            let du = dist[u as usize];
            if du >= found_dist {
                continue;
            }
            for nbr in net.neighbors(u).unwrap_or(&[]) {
                let v = nbr.node as usize;
                let mv = mate[v];
                if mv == NONE_USIZE {
                    found_dist = du + 1;
                } else if dist[mv] == NONE_U32 {
                    dist[mv] = du + 1;
                    queue.push(mv as u32);
                }
            }
        }

        if found_dist == NONE_U32 {
            break;
        }

        // Iterative current-arc DFS to find a maximal set of vertex-disjoint shortest augmenting paths.
        iter.fill(0);
        for &start in &left_nodes {
            if mate[start as usize] != NONE_USIZE {
                continue;
            }
            path_l.clear();
            path_r.clear();
            path_l.push(start);

            'dfs: while let Some(&u) = path_l.last() {
                let ui = u as usize;
                let nbrs = net.neighbors(u).unwrap_or(&[]);
                let target_d = dist[ui] + 1;
                let mut advanced = false;

                while iter[ui] < nbrs.len() {
                    let v = nbrs[iter[ui]].node as usize;
                    iter[ui] += 1;
                    let mv = mate[v];
                    if mv == NONE_USIZE {
                        // Augment along the entire path.
                        mate[ui] = v;
                        mate[v] = ui;
                        for k in (0..path_r.len()).rev() {
                            let lu = path_l[k] as usize;
                            let rv = path_r[k] as usize;
                            mate[lu] = rv;
                            mate[rv] = lu;
                        }
                        break 'dfs;
                    } else if dist[mv] == target_d && target_d < found_dist {
                        path_r.push(v as u32);
                        path_l.push(mv as u32);
                        advanced = true;
                        break;
                    }
                }

                if !advanced {
                    dist[ui] = NONE_U32;
                    path_l.pop();
                    path_r.pop();
                }
            }
        }
    }

    Ok(Matching::from_mate_usize(&mate))
}

// ============================================================================
// 3. Maximum-Weight Bipartite Matching (Sparse Primal-Dual with Lexicographic Duals)
// ============================================================================

/// Lexicographic dual value `(cardinality_part, weight_part)`.
///
/// For `max_cardinality = true`, edges have weight `(1, w)`, giving exact maximum-weight
/// maximum-cardinality matching with zero big-M floating-point precision loss.
/// For `max_cardinality = false`, edges with `w > 0` have weight `(0, w)`.
#[derive(Clone, Copy, Debug)]
struct LexVal {
    c: i64,
    w: f64,
}

impl LexVal {
    const ZERO: Self = Self { c: 0, w: 0.0 };
    const INF: Self = Self {
        c: i64::MAX / 4,
        w: f64::INFINITY,
    };

    #[inline]
    fn add(self, other: Self) -> Self {
        Self {
            c: self.c + other.c,
            w: self.w + other.w,
        }
    }

    #[inline]
    fn sub(self, other: Self) -> Self {
        Self {
            c: self.c - other.c,
            w: self.w - other.w,
        }
    }

    #[inline]
    fn clamp_nonneg(self) -> Self {
        if self.c == 0 && self.w < 0.0 {
            Self { c: 0, w: 0.0 }
        } else {
            self
        }
    }

    #[inline]
    fn cmp_lex(self, other: Self) -> Ordering {
        self.c
            .cmp(&other.c)
            .then_with(|| self.w.total_cmp(&other.w))
    }

    #[inline]
    fn lt_lex(self, other: Self) -> bool {
        self.cmp_lex(other) == Ordering::Less
    }

    #[inline]
    fn ge_lex(self, other: Self) -> bool {
        self.cmp_lex(other) != Ordering::Less
    }
}

#[derive(Clone, Copy, Debug)]
struct MinLexEntry {
    dist: LexVal,
    node: u32,
}

impl PartialEq for MinLexEntry {
    fn eq(&self, other: &Self) -> bool {
        self.dist.c == other.dist.c
            && self.dist.w.to_bits() == other.dist.w.to_bits()
            && self.node == other.node
    }
}

impl Eq for MinLexEntry {}

impl PartialOrd for MinLexEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for MinLexEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reversed for min-heap behavior in BinaryHeap.
        other
            .dist
            .cmp_lex(self.dist)
            .then_with(|| other.node.cmp(&self.node))
    }
}

/// Compute an exact maximum-weight matching on a bipartite [`Network`] using a sparse
/// primal-dual shortest augmenting path (Hungarian / Jonker–Volgenant) algorithm.
///
/// - When `max_cardinality = false`, matches `nx.max_weight_matching(G, maxcardinality=False)`
///   (drops negative/zero-weight edges when they do not improve total weight).
/// - When `max_cardinality = true`, matches `nx.max_weight_matching(G, maxcardinality=True)`
///   (finds the maximum-weight matching among all maximum-cardinality matchings, handling
///   negative weights without precision loss).
pub fn bipartite_max_weight_matching<N, E>(
    net: &Network<N, E>,
    mut weight_fn: impl FnMut(&E) -> f64,
    max_cardinality: bool,
) -> Result<(Matching, f64), MatchingError> {
    let coloring = bipartite_coloring(net).ok_or(MatchingError::NotBipartite)?;
    let n = net.node_count();
    let m = net.edge_count();

    let mut raw_weights = Vec::with_capacity(m);
    for data in net.edges() {
        let w = weight_fn(data);
        if !w.is_finite() {
            return Err(MatchingError::InvalidWeight);
        }
        raw_weights.push(w);
    }

    if n < 2 || m == 0 {
        return Ok((
            Matching {
                pairs: Vec::new(),
                mate: vec![None; n],
            },
            0.0,
        ));
    }

    // Choose the smaller side as Left so there are at most n/2 phases.
    let false_count = coloring.iter().filter(|&&c| !c).count();
    let left_color = false_count > n - false_count;

    let mut left_orig = Vec::new();
    let mut right_orig = Vec::new();
    let mut local_id = vec![0usize; n];
    for (u, &c) in coloring.iter().enumerate() {
        if c == left_color {
            local_id[u] = left_orig.len();
            left_orig.push(u as u32);
        } else {
            local_id[u] = right_orig.len();
            right_orig.push(u as u32);
        }
    }
    let nl = left_orig.len();
    let nr = right_orig.len();

    // Build flat CSR adjacency from Left -> Right with edge weights.
    let card_w = i64::from(max_cardinality);
    let mut counts = vec![0usize; nl + 1];
    let mut kept = 0usize;
    for (&(u, v), &w) in net.endpoints().iter().zip(raw_weights.iter()) {
        if !max_cardinality && w <= 0.0 {
            continue;
        }
        let l = if coloring[u as usize] == left_color {
            local_id[u as usize]
        } else {
            local_id[v as usize]
        };
        counts[l + 1] += 1;
        kept += 1;
    }
    if kept == 0 {
        return Ok((
            Matching {
                pairs: Vec::new(),
                mate: vec![None; n],
            },
            0.0,
        ));
    }
    for i in 1..=nl {
        counts[i] += counts[i - 1];
    }
    let mut cursor = counts[..nl].to_vec();
    let mut adj_r = vec![0u32; kept];
    let mut adj_w = vec![0.0f64; kept];
    for (&(u, v), &w) in net.endpoints().iter().zip(raw_weights.iter()) {
        if !max_cardinality && w <= 0.0 {
            continue;
        }
        let (l, r) = if coloring[u as usize] == left_color {
            (local_id[u as usize], local_id[v as usize])
        } else {
            (local_id[v as usize], local_id[u as usize])
        };
        let pos = cursor[l];
        adj_r[pos] = r as u32;
        adj_w[pos] = w;
        cursor[l] = pos + 1;
    }

    // Initialize dual variables: u[l] = max incident edge weight (or ZERO if isolated), v[r] = ZERO.
    let mut u_dual = vec![LexVal::ZERO; nl];
    for l in 0..nl {
        let range = counts[l]..counts[l + 1];
        if !range.is_empty() {
            let mut best = f64::NEG_INFINITY;
            for &w in &adj_w[range] {
                if w > best {
                    best = w;
                }
            }
            u_dual[l] = LexVal { c: card_w, w: best };
        }
    }
    let mut v_dual = vec![LexVal::ZERO; nr];

    let mut match_l = vec![NONE_USIZE; nl];
    let mut match_r = vec![NONE_USIZE; nr];

    // Reusable Dijkstra scratch buffers with touched-list resets.
    let mut dist_l = vec![LexVal::INF; nl];
    let mut dist_r = vec![LexVal::INF; nr];
    let mut visited_r = vec![false; nr];
    let mut prev_l_of_r = vec![NONE_USIZE; nr];
    let mut touched_l = Vec::with_capacity(nl);
    let mut touched_r = Vec::with_capacity(nr);
    let mut heap: BinaryHeap<MinLexEntry> = BinaryHeap::with_capacity(nr);

    for l0 in 0..nl {
        if counts[l0] == counts[l0 + 1] {
            continue;
        }

        touched_l.clear();
        touched_r.clear();
        heap.clear();

        dist_l[l0] = LexVal::ZERO;
        touched_l.push(l0);

        let mut stop_dist = u_dual[l0];
        let mut stop_l = l0;

        // Relax outgoing edges of l0.
        let ul0 = u_dual[l0];
        for idx in counts[l0]..counts[l0 + 1] {
            let r = adj_r[idx] as usize;
            let slack = ul0
                .add(v_dual[r])
                .sub(LexVal {
                    c: card_w,
                    w: adj_w[idx],
                })
                .clamp_nonneg();
            if slack.lt_lex(dist_r[r]) {
                if dist_r[r].c == LexVal::INF.c {
                    touched_r.push(r);
                }
                dist_r[r] = slack;
                prev_l_of_r[r] = l0;
                heap.push(MinLexEntry {
                    dist: slack,
                    node: r as u32,
                });
            }
        }

        let mut found_free_r = NONE_USIZE;
        let mut delta = stop_dist;

        while let Some(top) = heap.pop() {
            let r = top.node as usize;
            if visited_r[r] {
                continue;
            }
            if top.dist.ge_lex(stop_dist) {
                delta = stop_dist;
                break;
            }
            visited_r[r] = true;

            let mr = match_r[r];
            if mr == NONE_USIZE {
                found_free_r = r;
                delta = top.dist;
                break;
            }

            // Follow matched edge r -> mr (slack 0).
            if dist_l[mr].c == LexVal::INF.c {
                touched_l.push(mr);
            }
            dist_l[mr] = top.dist;

            let cand_stop = top.dist.add(u_dual[mr]);
            if cand_stop.lt_lex(stop_dist) {
                stop_dist = cand_stop;
                stop_l = mr;
            }

            let umr = u_dual[mr];
            for idx in counts[mr]..counts[mr + 1] {
                let r2 = adj_r[idx] as usize;
                if visited_r[r2] {
                    continue;
                }
                let slack = umr
                    .add(v_dual[r2])
                    .sub(LexVal {
                        c: card_w,
                        w: adj_w[idx],
                    })
                    .clamp_nonneg();
                let cand = top.dist.add(slack);
                if cand.lt_lex(dist_r[r2]) {
                    if dist_r[r2].c == LexVal::INF.c {
                        touched_r.push(r2);
                    }
                    dist_r[r2] = cand;
                    prev_l_of_r[r2] = mr;
                    heap.push(MinLexEntry {
                        dist: cand,
                        node: r2 as u32,
                    });
                }
            }
        }

        if found_free_r == NONE_USIZE {
            delta = stop_dist;
        }

        // Primal-dual update for all vertices strictly within distance `delta`.
        for &l in &touched_l {
            if dist_l[l].lt_lex(delta) {
                u_dual[l] = u_dual[l].sub(delta.sub(dist_l[l])).clamp_nonneg();
            }
        }
        for &r in &touched_r {
            if dist_r[r].lt_lex(delta) {
                v_dual[r] = v_dual[r].add(delta.sub(dist_r[r])).clamp_nonneg();
            }
        }

        // Augment matching either to free right node `found_free_r` or by swapping out `stop_l`.
        if found_free_r != NONE_USIZE {
            let mut r = found_free_r;
            while r != NONE_USIZE {
                let l = prev_l_of_r[r];
                let prev_r = match_l[l];
                match_l[l] = r;
                match_r[r] = l;
                r = prev_r;
            }
        } else if stop_l != l0 {
            let mut r = match_l[stop_l];
            match_l[stop_l] = NONE_USIZE;
            while r != NONE_USIZE {
                let l = prev_l_of_r[r];
                let prev_r = match_l[l];
                match_l[l] = r;
                match_r[r] = l;
                r = prev_r;
            }
        }

        // Reset only touched entries for the next phase.
        for &l in &touched_l {
            dist_l[l] = LexVal::INF;
        }
        for &r in &touched_r {
            dist_r[r] = LexVal::INF;
            visited_r[r] = false;
            prev_l_of_r[r] = NONE_USIZE;
        }
    }

    // Reconstruct canonical Matching and exact weight sum.
    let mut mate_orig = vec![NONE_USIZE; n];
    for (l, &r) in match_l.iter().enumerate() {
        if r != NONE_USIZE {
            let u = left_orig[l] as usize;
            let v = right_orig[r] as usize;
            mate_orig[u] = v;
            mate_orig[v] = u;
        }
    }
    let matching = Matching::from_mate_usize(&mate_orig);
    let total_weight = matching.weight_by(net, |e| weight_fn(e))?;
    Ok((matching, total_weight))
}
