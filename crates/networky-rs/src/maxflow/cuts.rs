//! Stoer–Wagner global minimum cut and Gusfield/Gomory–Hu cut trees.

use super::*;

// ============================================================================
// 3. Stoer–Wagner Global Minimum Cut
// ============================================================================

#[derive(Clone, Copy, Debug)]
struct MaxFloatKey {
    weight: f64,
    node: u32,
}

impl PartialEq for MaxFloatKey {
    fn eq(&self, other: &Self) -> bool {
        self.weight.to_bits() == other.weight.to_bits() && self.node == other.node
    }
}

impl Eq for MaxFloatKey {}

impl PartialOrd for MaxFloatKey {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for MaxFloatKey {
    fn cmp(&self, other: &Self) -> Ordering {
        self.weight
            .total_cmp(&other.weight)
            .then_with(|| other.node.cmp(&self.node))
    }
}

/// Compute the exact global minimum cut of an unweighted undirected [`Network`]
/// using the Stoer–Wagner algorithm.
///
/// Disconnected graphs return a `0.0` cut with node `0`'s connected component in `side_a`.
pub fn global_min_cut<N, E>(net: &Network<N, E>) -> Result<GlobalMinCut, FlowError> {
    global_min_cut_by(net, |_| 1.0)
}

/// Compute the exact global minimum cut of a weighted undirected [`Network`]
/// using the Stoer–Wagner algorithm.
///
/// Uses a cache-friendly flat `O(V^3)` phase for dense/small graphs and a
/// DSU-compacted binary-heap `O(V M log V)` phase for larger sparse graphs.
/// Disconnected graphs return a `0.0` cut with node `0`'s positive-weight component in `side_a`.
pub fn global_min_cut_by<N, E>(
    net: &Network<N, E>,
    mut weight_fn: impl FnMut(&E) -> f64,
) -> Result<GlobalMinCut, FlowError> {
    let n = net.node_count();
    if n < 2 {
        return Err(FlowError::TooFewNodes);
    }

    let m = net.edge_count();
    let mut edge_weights = Vec::with_capacity(m);
    for data in net.edges() {
        let w = weight_fn(data);
        if !w.is_finite() || w < 0.0 {
            return Err(FlowError::InvalidCapacity);
        }
        edge_weights.push(w);
    }

    // Check connectivity over positive-weight edges first.
    let mut visited = vec![false; n];
    let mut queue = Vec::with_capacity(n);
    visited[0] = true;
    queue.push(0u32);
    let mut head = 0;
    while head < queue.len() {
        let u = queue[head];
        head += 1;
        for nbr in net.neighbors(u).unwrap_or(&[]) {
            if edge_weights[nbr.edge as usize] > 0.0 {
                let v = nbr.node as usize;
                if !visited[v] {
                    visited[v] = true;
                    queue.push(nbr.node);
                }
            }
        }
    }
    if queue.len() < n {
        let mut side_a = Vec::with_capacity(queue.len());
        let mut side_b = Vec::with_capacity(n - queue.len());
        for (i, &in_a) in visited.iter().enumerate() {
            if in_a {
                side_a.push(i as u32);
            } else {
                side_b.push(i as u32);
            }
        }
        return Ok(GlobalMinCut {
            value: 0.0,
            side_a,
            side_b,
        });
    }

    // Choose dense O(V^3) flat matrix when small or dense, sparse heap O(V M log V) otherwise.
    let (best_cut, best_side) = if n <= 256 || m.saturating_mul(8) >= n.saturating_mul(n) {
        stoer_wagner_dense(net, &edge_weights)
    } else {
        stoer_wagner_sparse(net, &edge_weights)
    };

    Ok(canonicalize_global_cut(n, best_cut, &best_side))
}

fn canonicalize_global_cut(n: usize, value: f64, cut_side: &[u32]) -> GlobalMinCut {
    let mut in_cut = vec![false; n];
    for &u in cut_side {
        in_cut[u as usize] = true;
    }
    let zero_in_cut = in_cut[0];
    let mut side_a = Vec::new();
    let mut side_b = Vec::new();
    for (i, &flag) in in_cut.iter().enumerate() {
        if flag == zero_in_cut {
            side_a.push(i as u32);
        } else {
            side_b.push(i as u32);
        }
    }
    GlobalMinCut {
        value,
        side_a,
        side_b,
    }
}

fn stoer_wagner_dense<N, E>(net: &Network<N, E>, edge_weights: &[f64]) -> (f64, Vec<u32>) {
    let n = net.node_count();
    let mut mat = vec![0.0f64; n * n];
    for (&(u, v), &w) in net.endpoints().iter().zip(edge_weights.iter()) {
        if w > 0.0 {
            let ui = u as usize;
            let vi = v as usize;
            mat[ui * n + vi] += w;
            mat[vi * n + ui] += w;
        }
    }

    let mut active: Vec<usize> = (0..n).collect();
    let mut members: Vec<Vec<u32>> = (0..n).map(|i| vec![i as u32]).collect();
    let mut weights = vec![0.0f64; n];
    let mut in_a = vec![false; n];

    let mut best_cut = f64::INFINITY;
    let mut best_side = Vec::new();

    while active.len() > 1 {
        let k = active.len();
        for &v in &active {
            weights[v] = 0.0;
            in_a[v] = false;
        }

        let mut prev = active[0];
        let mut last = active[0];
        let mut last_weight = 0.0;

        for step in 0..k {
            let chosen = if step == 0 {
                active[0]
            } else {
                let mut best_v = NONE_USIZE;
                let mut best_w = -1.0;
                for &v in &active {
                    if !in_a[v] && weights[v] > best_w {
                        best_w = weights[v];
                        best_v = v;
                    }
                }
                best_v
            };

            in_a[chosen] = true;
            prev = last;
            last = chosen;
            last_weight = weights[chosen];

            let row = chosen * n;
            for &v in &active {
                if !in_a[v] {
                    weights[v] += mat[row + v];
                }
            }
        }

        if last_weight < best_cut {
            best_cut = last_weight;
            best_side = members[last].clone();
            if best_cut <= 0.0 {
                break;
            }
        }

        // Contract `last` into `prev` (canonical: merge higher ID into lower ID).
        let (keep, drop) = if prev < last {
            (prev, last)
        } else {
            (last, prev)
        };
        let keep_row = keep * n;
        let drop_row = drop * n;
        for &v in &active {
            if v != keep && v != drop {
                let w = mat[drop_row + v];
                if w != 0.0 {
                    mat[keep_row + v] += w;
                    mat[v * n + keep] += w;
                }
            }
        }
        let mut moved = std::mem::take(&mut members[drop]);
        members[keep].append(&mut moved);
        if let Some(pos) = active.iter().position(|&x| x == drop) {
            active.swap_remove(pos);
            active.sort_unstable();
        }
    }

    (best_cut, best_side)
}

fn dsu_find(parent: &mut [u32], mut x: u32) -> u32 {
    let mut root = x;
    while parent[root as usize] != root {
        root = parent[root as usize];
    }
    while parent[x as usize] != root {
        let next = parent[x as usize];
        parent[x as usize] = root;
        x = next;
    }
    root
}

fn stoer_wagner_sparse<N, E>(net: &Network<N, E>, edge_weights: &[f64]) -> (f64, Vec<u32>) {
    let n = net.node_count();
    let mut adj: Vec<Vec<(u32, f64)>> = vec![Vec::new(); n];
    for (&(u, v), &w) in net.endpoints().iter().zip(edge_weights.iter()) {
        if w > 0.0 {
            adj[u as usize].push((v, w));
            adj[v as usize].push((u, w));
        }
    }

    let mut parent: Vec<u32> = (0..n as u32).collect();
    let mut is_active = vec![true; n];
    let mut members: Vec<Vec<u32>> = (0..n).map(|i| vec![i as u32]).collect();
    let mut active_count = n;

    let mut in_a = vec![false; n];
    let mut key = vec![0.0f64; n];
    let mut step_stamp = vec![0u32; n];
    let mut cur_stamp: u32 = 0;
    let mut touched: Vec<u32> = Vec::with_capacity(n);
    let mut acc = vec![0.0f64; n];
    let mut heap: BinaryHeap<MaxFloatKey> = BinaryHeap::with_capacity(n);

    let mut best_cut = f64::INFINITY;
    let mut best_side = Vec::new();

    // Always start MAS from active node 0 (node 0 always survives because keep = min(s, t)).
    while active_count > 1 {
        in_a.fill(false);
        key.fill(0.0);
        heap.clear();

        let start = 0usize;
        let mut prev = start;
        let mut last = start;
        let mut last_weight = 0.0;
        let mut added = 0usize;

        in_a[start] = true;
        added += 1;

        // Relax edges out of `start`.
        cur_stamp = cur_stamp.wrapping_add(1);
        if cur_stamp == 0 {
            step_stamp.fill(0);
            cur_stamp = 1;
        }
        touched.clear();
        for &(raw_v, w) in &adj[start] {
            let v = dsu_find(&mut parent, raw_v) as usize;
            if v != start && !in_a[v] {
                if step_stamp[v] != cur_stamp {
                    step_stamp[v] = cur_stamp;
                    touched.push(v as u32);
                }
                key[v] += w;
            }
        }
        for &v in &touched {
            heap.push(MaxFloatKey {
                weight: key[v as usize],
                node: v,
            });
        }

        while added < active_count {
            let next_node = loop {
                if let Some(top) = heap.pop() {
                    let u = top.node as usize;
                    if !in_a[u] && is_active[u] && top.weight.to_bits() == key[u].to_bits() {
                        break u;
                    }
                } else {
                    // Fallback if disconnected component appears (weight 0).
                    let fallback = (0..n).find(|&i| is_active[i] && !in_a[i]).unwrap();
                    break fallback;
                }
            };

            in_a[next_node] = true;
            added += 1;
            prev = last;
            last = next_node;
            last_weight = key[next_node];

            cur_stamp = cur_stamp.wrapping_add(1);
            if cur_stamp == 0 {
                step_stamp.fill(0);
                cur_stamp = 1;
            }
            touched.clear();
            for &(raw_v, w) in &adj[next_node] {
                let v = dsu_find(&mut parent, raw_v) as usize;
                if v != next_node && !in_a[v] {
                    if step_stamp[v] != cur_stamp {
                        step_stamp[v] = cur_stamp;
                        touched.push(v as u32);
                    }
                    key[v] += w;
                }
            }
            for &v in &touched {
                heap.push(MaxFloatKey {
                    weight: key[v as usize],
                    node: v,
                });
            }
        }

        if last_weight < best_cut {
            best_cut = last_weight;
            best_side = members[last].clone();
            if best_cut <= 0.0 {
                break;
            }
        }

        // Contract `drop` into `keep = min(prev, last)` and compact `adj[keep]`.
        let (keep, drop) = if prev < last {
            (prev, last)
        } else {
            (last, prev)
        };
        parent[drop] = keep as u32;
        is_active[drop] = false;
        active_count -= 1;

        let mut moved_members = std::mem::take(&mut members[drop]);
        members[keep].append(&mut moved_members);

        cur_stamp = cur_stamp.wrapping_add(1);
        if cur_stamp == 0 {
            step_stamp.fill(0);
            cur_stamp = 1;
        }
        touched.clear();
        let old_keep = std::mem::take(&mut adj[keep]);
        let old_drop = std::mem::take(&mut adj[drop]);
        for &(raw_v, w) in old_keep.iter().chain(old_drop.iter()) {
            let v = dsu_find(&mut parent, raw_v) as usize;
            if v != keep {
                if step_stamp[v] != cur_stamp {
                    step_stamp[v] = cur_stamp;
                    acc[v] = 0.0;
                    touched.push(v as u32);
                }
                acc[v] += w;
            }
        }
        let mut merged = old_keep;
        merged.clear();
        for &v in &touched {
            let w = acc[v as usize];
            if w > 0.0 {
                merged.push((v, w));
            }
        }
        adj[keep] = merged;
    }

    (best_cut, best_side)
}

// ============================================================================
// 4. Gomory–Hu Cut Tree (Gusfield's Algorithm)
// ============================================================================

/// Build the exact Gomory–Hu cut tree of an unweighted undirected [`Network`]
/// via `N - 1` Dinic s-t minimum-cut computations.
pub fn gomory_hu_tree<N, E>(net: &Network<N, E>) -> Result<GomoryHuTree, FlowError> {
    let n = net.node_count();
    if n == 0 {
        return Err(FlowError::TooFewNodes);
    }
    if n == 1 {
        return Ok(GomoryHuTree::from_edges(Vec::new()));
    }
    let flow_net = FlowNetwork::from_unit_network(net);
    gomory_hu_from_flow_network(&flow_net)
}

/// Build the exact Gomory–Hu cut tree of a weighted undirected [`Network`]
/// with edge capacities given by `cap_fn`.
pub fn gomory_hu_tree_by<N, E>(
    net: &Network<N, E>,
    cap_fn: impl FnMut(&E) -> f64,
) -> Result<GomoryHuTree, FlowError> {
    let n = net.node_count();
    if n == 0 {
        return Err(FlowError::TooFewNodes);
    }
    if n == 1 {
        return Ok(GomoryHuTree::from_edges(Vec::new()));
    }
    let flow_net = FlowNetwork::from_network(net, cap_fn)?;
    gomory_hu_from_flow_network(&flow_net)
}

fn gomory_hu_from_flow_network(flow_net: &FlowNetwork) -> Result<GomoryHuTree, FlowError> {
    let n = flow_net.nodes;
    let mut parent = vec![0usize; n];
    let mut fl = vec![0.0f64; n];
    let mut sc = DinicScratch::new(n);
    let mut in_source = vec![false; n];

    if let Some(mut res) = CsrResidualI64::try_from_flow_network(flow_net) {
        let init_caps: Vec<i64> = res.edges.iter().map(|e| e.cap).collect();
        for s in 1..n {
            let t = parent[s];
            for (e, &c) in res.edges.iter_mut().zip(init_caps.iter()) {
                e.cap = c;
            }
            let cut_val = run_dinic_i64(&mut res, s as u32, t as u32, &mut sc) as f64;

            // Compute source side of residual graph.
            in_source.fill(false);
            sc.queue.clear();
            in_source[s] = true;
            sc.queue.push(s as u32);
            let mut head = 0;
            while head < sc.queue.len() {
                let u = sc.queue[head] as usize;
                head += 1;
                for e in &res.edges[res.offsets[u]..res.offsets[u + 1]] {
                    if e.cap > 0 {
                        let v = e.to as usize;
                        if !in_source[v] {
                            in_source[v] = true;
                            sc.queue.push(e.to);
                        }
                    }
                }
            }

            fl[s] = cut_val;
            for i in 1..n {
                if i != s && parent[i] == t && in_source[i] {
                    parent[i] = s;
                }
            }
            if t != 0 && in_source[parent[t]] {
                let pt = parent[t];
                parent[s] = pt;
                parent[t] = s;
                fl[s] = fl[t];
                fl[t] = cut_val;
            }
        }
    } else {
        let mut res = CsrResidualF64::from_flow_network(flow_net);
        let init_caps: Vec<f64> = res.edges.iter().map(|e| e.cap).collect();
        for s in 1..n {
            let t = parent[s];
            for (e, &c) in res.edges.iter_mut().zip(init_caps.iter()) {
                e.cap = c;
            }
            let cut_val = run_dinic_f64(&mut res, s as u32, t as u32, &mut sc) * res.scale;

            in_source.fill(false);
            sc.queue.clear();
            in_source[s] = true;
            sc.queue.push(s as u32);
            let mut head = 0;
            while head < sc.queue.len() {
                let u = sc.queue[head] as usize;
                head += 1;
                for e in &res.edges[res.offsets[u]..res.offsets[u + 1]] {
                    if e.cap > NORM_EPS {
                        let v = e.to as usize;
                        if !in_source[v] {
                            in_source[v] = true;
                            sc.queue.push(e.to);
                        }
                    }
                }
            }

            fl[s] = cut_val;
            for i in 1..n {
                if i != s && parent[i] == t && in_source[i] {
                    parent[i] = s;
                }
            }
            if t != 0 && in_source[parent[t]] {
                let pt = parent[t];
                parent[s] = pt;
                parent[t] = s;
                fl[s] = fl[t];
                fl[t] = cut_val;
            }
        }
    }

    let mut tree_edges = Vec::with_capacity(n - 1);
    for s in 1..n {
        let t = parent[s];
        let a = (s as u32).min(t as u32);
        let b = (s as u32).max(t as u32);
        tree_edges.push((a, b, fl[s]));
    }
    tree_edges.sort_unstable_by_key(|&(a, b, _)| (a, b));
    Ok(GomoryHuTree::from_edges(tree_edges))
}
