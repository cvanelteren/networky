//! Sugiyama 4-phase layered DAG layout with cycle removal, layer assignment,
//! crossing minimization, and dummy-node-aware horizontal coordinate assignment.

use crate::geometry::{Layout2D, Point2};
use networky::DiNetwork;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

/// Layer assignment strategy for [`sugiyama_layout`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LayerAssignment {
    /// Longest-path layering with sink pull-up to minimize total edge span.
    #[default]
    LongestPath,
    /// Coffman–Graham bounded-width layering (at most `max_width` original nodes per layer).
    CoffmanGraham { max_width: usize },
}

/// Configuration for [`sugiyama_layout`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SugiyamaOptions {
    /// Vertical distance between adjacent layers.
    pub layer_spacing: f64,
    /// Minimum horizontal distance between adjacent nodes in the same layer.
    pub node_spacing: f64,
    /// Number of alternating top-down / bottom-up barycenter crossing-reduction sweeps.
    pub crossing_sweeps: usize,
    /// Number of iterative horizontal alignment sweeps.
    pub horizontal_iterations: usize,
    /// Layer assignment algorithm.
    pub layer_assignment: LayerAssignment,
    /// If `true`, layer 0 sits at the top (`y = 0`) and deeper layers go downward (`y < 0`).
    pub top_to_bottom: bool,
}

impl Default for SugiyamaOptions {
    fn default() -> Self {
        Self {
            layer_spacing: 1.5,
            node_spacing: 1.0,
            crossing_sweeps: 24,
            horizontal_iterations: 16,
            layer_assignment: LayerAssignment::LongestPath,
            top_to_bottom: true,
        }
    }
}

/// Result of [`sugiyama_layout`].
#[derive(Clone, Debug, PartialEq)]
pub struct SugiyamaLayout {
    /// Final 2D coordinates of the `n` original nodes (dummy nodes removed).
    pub layout: Layout2D,
    /// Assigned layer index (`0..num_layers`) for each original node `0..n`.
    pub layers: Vec<usize>,
    /// Routed polyline for each input directed edge `(u, v)` in original input order,
    /// starting at `u`'s coordinate and ending at `v`'s coordinate via any dummy bend points.
    pub edge_routes: Vec<Vec<Point2>>,
    /// Input edge indices temporarily reversed during Phase 1 cycle removal.
    pub reversed_edges: Vec<usize>,
    /// Final adjacent-layer edge crossing count in the proper layered graph.
    pub crossings: usize,
}

/// Compute a 4-phase Sugiyama layered layout directly from a [`DiNetwork`].
pub fn sugiyama_layout_directed<N, E>(
    net: &DiNetwork<N, E>,
    options: SugiyamaOptions,
) -> SugiyamaLayout {
    sugiyama_layout(net.node_count(), net.endpoints(), options)
}

/// Compute a 4-phase Sugiyama layered layout for an arbitrary directed edge list `(u, v)`.
///
/// Handles cyclic graphs (via greedy feedback-arc reversal), disconnected components,
/// multi-edges, and self-loops gracefully without panicking.
pub fn sugiyama_layout(
    n: usize,
    directed_edges: &[(u32, u32)],
    options: SugiyamaOptions,
) -> SugiyamaLayout {
    if n == 0 {
        return SugiyamaLayout {
            layout: Layout2D {
                coords: Vec::new(),
                iterations: 0,
                converged: true,
            },
            layers: Vec::new(),
            edge_routes: Vec::new(),
            reversed_edges: Vec::new(),
            crossings: 0,
        };
    }

    // -------------------------------------------------------------------------
    // Phase 1: Greedy feedback-arc cycle removal (Eades–Lin–Smyth)
    // -------------------------------------------------------------------------
    let mut out_adj = vec![Vec::<usize>::new(); n];
    let mut in_adj = vec![Vec::<usize>::new(); n];
    for &(u_u32, v_u32) in directed_edges {
        let u = u_u32 as usize;
        let v = v_u32 as usize;
        if u < n && v < n && u != v {
            out_adj[u].push(v);
            in_adj[v].push(u);
        }
    }

    let order_pos = feedback_arc_order(n, &out_adj, &in_adj);

    // Orient every valid non-self-loop edge forward along `order_pos` and deduplicate DAG edges.
    let mut dag_edges: Vec<(usize, usize)> = Vec::new();
    let mut dag_edge_map: HashMap<(usize, usize), usize> = HashMap::new();
    let mut input_edge_ref: Vec<Option<(usize, bool)>> = Vec::with_capacity(directed_edges.len());
    let mut reversed_edges = Vec::new();

    for (edge_idx, &(u_u32, v_u32)) in directed_edges.iter().enumerate() {
        let u = u_u32 as usize;
        let v = v_u32 as usize;
        if u >= n || v >= n || u == v {
            input_edge_ref.push(None);
            continue;
        }
        let (src, dst, reversed) = if order_pos[u] < order_pos[v] {
            (u, v, false)
        } else {
            reversed_edges.push(edge_idx);
            (v, u, true)
        };
        let dag_id = *dag_edge_map.entry((src, dst)).or_insert_with(|| {
            let id = dag_edges.len();
            dag_edges.push((src, dst));
            id
        });
        input_edge_ref.push(Some((dag_id, reversed)));
    }

    // Build DAG adjacency lists.
    let mut dag_out = vec![Vec::<usize>::new(); n];
    let mut dag_in = vec![Vec::<usize>::new(); n];
    for &(u, v) in &dag_edges {
        dag_out[u].push(v);
        dag_in[v].push(u);
    }

    // -------------------------------------------------------------------------
    // Phase 2: Layer assignment + dummy node insertion
    // -------------------------------------------------------------------------
    let orig_layers = match options.layer_assignment {
        LayerAssignment::LongestPath => assign_layers_longest_path(n, &dag_out, &dag_in),
        LayerAssignment::CoffmanGraham { max_width } => {
            assign_layers_coffman_graham(n, &dag_out, &dag_in, max_width.max(1))
        }
    };

    let num_layers = orig_layers.iter().copied().max().map_or(1, |m| m + 1);
    let mut node_layer = orig_layers.clone();
    let mut total_nodes = n;

    // For each unique DAG edge, record its full vertex chain (including intermediate dummy nodes).
    let mut dag_chains: Vec<Vec<usize>> = Vec::with_capacity(dag_edges.len());
    let mut proper_edges: Vec<(usize, usize)> = Vec::new();

    for &(u, v) in &dag_edges {
        let lu = orig_layers[u];
        let lv = orig_layers[v];
        debug_assert!(lv > lu);
        let span = lv - lu;
        let mut chain = Vec::with_capacity(span + 1);
        chain.push(u);
        let mut prev = u;
        for step in 1..span {
            let dummy = total_nodes;
            total_nodes += 1;
            node_layer.push(lu + step);
            chain.push(dummy);
            proper_edges.push((prev, dummy));
            prev = dummy;
        }
        chain.push(v);
        proper_edges.push((prev, v));
        dag_chains.push(chain);
    }

    let mut down_adj = vec![Vec::<usize>::new(); total_nodes];
    let mut up_adj = vec![Vec::<usize>::new(); total_nodes];
    for &(u, v) in &proper_edges {
        down_adj[u].push(v);
        up_adj[v].push(u);
    }

    let mut layers: Vec<Vec<usize>> = vec![Vec::new(); num_layers];
    for u in 0..total_nodes {
        layers[node_layer[u]].push(u);
    }

    // -------------------------------------------------------------------------
    // Phase 3: Crossing reduction (barycenter / median sweeps + adjacent swap)
    // -------------------------------------------------------------------------
    let mut pos_in_layer = vec![0usize; total_nodes];
    refresh_positions(&layers, &mut pos_in_layer);

    let mut best_layers = layers.clone();
    let mut best_crossings = total_crossings(&layers, &down_adj, &pos_in_layer);

    let sweeps = if num_layers <= 1 {
        0
    } else {
        options.crossing_sweeps
    };

    let mut sweeps_done = 0usize;
    for sweep in 0..sweeps {
        if best_crossings == 0 {
            break;
        }
        sweeps_done += 1;
        if sweep % 2 == 0 {
            // Top-down sweep
            for l in 1..num_layers {
                order_layer_by_barycenter(&mut layers[l], &up_adj, &pos_in_layer);
                refresh_single_layer(&layers[l], &mut pos_in_layer);
                transpose_layer(l, &mut layers, &up_adj, &down_adj, &mut pos_in_layer);
            }
        } else {
            // Bottom-up sweep
            for l in (0..num_layers - 1).rev() {
                order_layer_by_barycenter(&mut layers[l], &down_adj, &pos_in_layer);
                refresh_single_layer(&layers[l], &mut pos_in_layer);
                transpose_layer(l, &mut layers, &up_adj, &down_adj, &mut pos_in_layer);
            }
        }

        let c = total_crossings(&layers, &down_adj, &pos_in_layer);
        if c < best_crossings {
            best_crossings = c;
            best_layers = layers.clone();
        }
    }

    layers = best_layers;
    refresh_positions(&layers, &mut pos_in_layer);

    // -------------------------------------------------------------------------
    // Phase 4: Horizontal coordinate assignment
    // -------------------------------------------------------------------------
    let spacing = options.node_spacing.max(1e-3);
    let layer_step = options.layer_spacing.max(1e-3);
    let mut x = vec![0.0_f64; total_nodes];

    // Initial centered positions per layer.
    for layer in &layers {
        let len = layer.len();
        let offset = 0.5 * ((len.saturating_sub(1)) as f64) * spacing;
        for (i, &u) in layer.iter().enumerate() {
            x[u] = (i as f64) * spacing - offset;
        }
    }

    // Priority: dummy nodes highest (straight vertical long edges), then higher degree.
    let priority: Vec<usize> = (0..total_nodes)
        .map(|u| {
            if u >= n {
                usize::MAX / 2
            } else {
                up_adj[u].len() + down_adj[u].len()
            }
        })
        .collect();

    let h_iters = if num_layers <= 1 {
        0
    } else {
        options.horizontal_iterations
    };
    for iter in 0..h_iters {
        if iter % 2 == 0 {
            for layer in layers.iter().skip(1) {
                align_layer_x(layer, &up_adj, &priority, spacing, &mut x);
            }
        } else {
            for layer in layers[..num_layers - 1].iter().rev() {
                align_layer_x(layer, &down_adj, &priority, spacing, &mut x);
            }
        }
    }
    // Final two-sided centering polish.
    if num_layers > 1 {
        for layer in &layers {
            align_layer_both_x(layer, &up_adj, &down_adj, spacing, &mut x);
        }
    }

    // Center overall x around 0.
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    for &xv in &x {
        min_x = min_x.min(xv);
        max_x = max_x.max(xv);
    }
    if min_x.is_finite() && max_x.is_finite() {
        let mid_x = 0.5 * (min_x + max_x);
        for xv in &mut x {
            *xv -= mid_x;
        }
    }

    let y_sign = if options.top_to_bottom { -1.0 } else { 1.0 };
    let all_coords: Vec<Point2> = (0..total_nodes)
        .map(|u| Point2::new(x[u], y_sign * (node_layer[u] as f64) * layer_step))
        .collect();

    let orig_coords = all_coords[0..n].to_vec();

    // Construct routed polylines in original edge direction (u -> v).
    let mut edge_routes = Vec::with_capacity(directed_edges.len());
    for (edge_idx, &(u_u32, v_u32)) in directed_edges.iter().enumerate() {
        let u = u_u32 as usize;
        let v = v_u32 as usize;
        match input_edge_ref[edge_idx] {
            Some((dag_id, reversed)) => {
                let chain = &dag_chains[dag_id];
                let mut route: Vec<Point2> = chain.iter().map(|&id| all_coords[id]).collect();
                if reversed {
                    route.reverse();
                }
                edge_routes.push(route);
            }
            None => {
                if u < n && v < n {
                    edge_routes.push(vec![orig_coords[u], orig_coords[v]]);
                } else {
                    edge_routes.push(Vec::new());
                }
            }
        }
    }

    SugiyamaLayout {
        layout: Layout2D {
            coords: orig_coords,
            iterations: sweeps_done + h_iters,
            converged: true,
        },
        layers: orig_layers,
        edge_routes,
        reversed_edges,
        crossings: best_crossings,
    }
}

/// Eades–Lin–Smyth greedy feedback arc set ordering.
/// Returns `pos[u]` in `0..n` such that reversing edges `(u, v)` with `pos[u] > pos[v]`
/// produces an acyclic graph with a small feedback arc set.
fn feedback_arc_order(n: usize, out_adj: &[Vec<usize>], in_adj: &[Vec<usize>]) -> Vec<usize> {
    let mut removed = vec![false; n];
    let mut out_deg: Vec<usize> = out_adj.iter().map(Vec::len).collect();
    let mut in_deg: Vec<usize> = in_adj.iter().map(Vec::len).collect();
    let mut s1 = Vec::with_capacity(n);
    let mut s2 = Vec::with_capacity(n);
    let mut remaining = n;

    let mut sinks = Vec::new();
    let mut sources = Vec::new();
    for u in 0..n {
        if out_deg[u] == 0 {
            sinks.push(u);
        } else if in_deg[u] == 0 {
            sources.push(u);
        }
    }

    let remove_node = |u: usize,
                       removed: &mut [bool],
                       out_deg: &mut [usize],
                       in_deg: &mut [usize],
                       sinks: &mut Vec<usize>,
                       sources: &mut Vec<usize>| {
        removed[u] = true;
        for &v in &out_adj[u] {
            if !removed[v] {
                in_deg[v] -= 1;
                if in_deg[v] == 0 && out_deg[v] > 0 {
                    sources.push(v);
                }
            }
        }
        for &p in &in_adj[u] {
            if !removed[p] {
                out_deg[p] -= 1;
                if out_deg[p] == 0 {
                    sinks.push(p);
                }
            }
        }
    };

    while remaining > 0 {
        while let Some(u) = sinks.pop() {
            if removed[u] {
                continue;
            }
            s2.push(u);
            remaining -= 1;
            remove_node(
                u,
                &mut removed,
                &mut out_deg,
                &mut in_deg,
                &mut sinks,
                &mut sources,
            );
        }
        while let Some(u) = sources.pop() {
            if removed[u] {
                continue;
            }
            s1.push(u);
            remaining -= 1;
            remove_node(
                u,
                &mut removed,
                &mut out_deg,
                &mut in_deg,
                &mut sinks,
                &mut sources,
            );
        }
        if remaining == 0 {
            break;
        }
        // Pick remaining vertex maximizing (out_deg - in_deg), tie-broken by smallest ID.
        let mut best_u = 0usize;
        let mut best_diff = isize::MIN;
        for u in 0..n {
            if !removed[u] {
                let diff = out_deg[u] as isize - in_deg[u] as isize;
                if diff > best_diff {
                    best_diff = diff;
                    best_u = u;
                }
            }
        }
        s1.push(best_u);
        remaining -= 1;
        remove_node(
            best_u,
            &mut removed,
            &mut out_deg,
            &mut in_deg,
            &mut sinks,
            &mut sources,
        );
    }

    let mut pos = vec![0usize; n];
    let mut rank = 0usize;
    for &u in &s1 {
        pos[u] = rank;
        rank += 1;
    }
    for &u in s2.iter().rev() {
        pos[u] = rank;
        rank += 1;
    }
    pos
}

fn topological_order(n: usize, dag_out: &[Vec<usize>], dag_in: &[Vec<usize>]) -> Vec<usize> {
    let mut in_deg: Vec<usize> = dag_in.iter().map(Vec::len).collect();
    let mut queue = Vec::with_capacity(n);
    for (u, &d) in in_deg.iter().enumerate() {
        if d == 0 {
            queue.push(u);
        }
    }
    let mut head = 0;
    while head < queue.len() {
        let u = queue[head];
        head += 1;
        for &v in &dag_out[u] {
            in_deg[v] -= 1;
            if in_deg[v] == 0 {
                queue.push(v);
            }
        }
    }
    queue
}

/// Longest-path layering with sink-pull compaction to reduce edge spans.
fn assign_layers_longest_path(
    n: usize,
    dag_out: &[Vec<usize>],
    dag_in: &[Vec<usize>],
) -> Vec<usize> {
    let topo = topological_order(n, dag_out, dag_in);
    let mut layer = vec![0usize; n];
    for &u in &topo {
        let next = layer[u] + 1;
        for &v in &dag_out[u] {
            if next > layer[v] {
                layer[v] = next;
            }
        }
    }
    // Pull nodes with outgoing edges closer to their children to reduce dummy nodes.
    for &u in topo.iter().rev() {
        if !dag_out[u].is_empty() {
            let min_child = dag_out[u].iter().map(|&v| layer[v]).min().unwrap_or(1);
            if min_child > 0 && min_child - 1 > layer[u] {
                layer[u] = min_child - 1;
            }
        }
    }
    layer
}

/// Coffman–Graham bounded-width layer assignment (`max_width` original nodes per layer).
fn assign_layers_coffman_graham(
    n: usize,
    dag_out: &[Vec<usize>],
    dag_in: &[Vec<usize>],
    max_width: usize,
) -> Vec<usize> {
    // Step 1: Assign Coffman–Graham lexicographic labels 1..=n using a min-heap frontier.
    let mut label = vec![0usize; n];
    let mut in_rem: Vec<usize> = dag_in.iter().map(Vec::len).collect();
    let mut ready: BinaryHeap<Reverse<(Vec<usize>, usize)>> = BinaryHeap::new();
    for (u, &deg) in in_rem.iter().enumerate() {
        if deg == 0 {
            ready.push(Reverse((Vec::new(), u)));
        }
    }

    for cur_label in 1..=n {
        let Some(Reverse((_, chosen))) = ready.pop() else {
            break;
        };
        label[chosen] = cur_label;

        for &v in &dag_out[chosen] {
            in_rem[v] -= 1;
            if in_rem[v] == 0 {
                let mut preds: Vec<usize> = dag_in[v].iter().map(|&p| label[p]).collect();
                preds.sort_unstable_by(|a, b| b.cmp(a));
                ready.push(Reverse((preds, v)));
            }
        }
    }

    // Step 2: Bottom-up greedy assignment into layers of width <= max_width using a max-heap
    // eligible frontier keyed by `(label desc, node_id asc)` in O((N + E) log N).
    let mut out_rem: Vec<usize> = dag_out.iter().map(Vec::len).collect();
    let mut eligible: BinaryHeap<(usize, Reverse<usize>)> = BinaryHeap::new();
    for (u, &deg) in out_rem.iter().enumerate() {
        if deg == 0 {
            eligible.push((label[u], Reverse(u)));
        }
    }

    let mut rev_layer = vec![0usize; n];
    let mut placed_count = 0usize;
    let mut cur_layer = 0usize;
    let mut chosen_batch: Vec<usize> = Vec::with_capacity(max_width.min(n));

    while placed_count < n {
        chosen_batch.clear();
        while chosen_batch.len() < max_width {
            let Some((_, Reverse(u))) = eligible.pop() else {
                break;
            };
            rev_layer[u] = cur_layer;
            placed_count += 1;
            chosen_batch.push(u);
        }
        if chosen_batch.is_empty() {
            break;
        }
        for &u in &chosen_batch {
            for &p in &dag_in[u] {
                out_rem[p] -= 1;
                if out_rem[p] == 0 {
                    eligible.push((label[p], Reverse(p)));
                }
            }
        }
        cur_layer += 1;
    }

    let max_l = cur_layer.saturating_sub(1);
    rev_layer.into_iter().map(|l| max_l - l).collect()
}

fn refresh_single_layer(layer: &[usize], pos_in_layer: &mut [usize]) {
    for (idx, &u) in layer.iter().enumerate() {
        pos_in_layer[u] = idx;
    }
}

fn refresh_positions(layers: &[Vec<usize>], pos_in_layer: &mut [usize]) {
    for layer in layers {
        refresh_single_layer(layer, pos_in_layer);
    }
}

/// Exact crossing count between `upper` and `lower` using a Fenwick tree (BIT) in O(E log V).
fn count_adjacent_crossings(
    upper: &[usize],
    lower_len: usize,
    down_adj: &[Vec<usize>],
    pos_in_layer: &[usize],
) -> usize {
    if upper.len() <= 1 || lower_len <= 1 {
        return 0;
    }
    let mut bit = vec![0usize; lower_len + 1];
    let mut total_inserted = 0usize;
    let mut crossings = 0usize;

    for &u in upper {
        let nbrs = &down_adj[u];
        // First query strictly larger lower positions already inserted by earlier upper nodes.
        for &v in nbrs {
            let p = pos_in_layer[v] + 1; // 1-indexed
            let mut idx = p;
            let mut le_count = 0usize;
            while idx > 0 {
                le_count += bit[idx];
                idx &= idx - 1;
            }
            crossings += total_inserted - le_count;
        }
        // Then insert all lower positions for this upper node.
        for &v in nbrs {
            let mut idx = pos_in_layer[v] + 1;
            while idx <= lower_len {
                bit[idx] += 1;
                idx += idx & idx.wrapping_neg();
            }
            total_inserted += 1;
        }
    }
    crossings
}

fn total_crossings(
    layers: &[Vec<usize>],
    down_adj: &[Vec<usize>],
    pos_in_layer: &[usize],
) -> usize {
    let mut total = 0usize;
    for l in 0..layers.len().saturating_sub(1) {
        total += count_adjacent_crossings(&layers[l], layers[l + 1].len(), down_adj, pos_in_layer);
    }
    total
}

fn order_layer_by_barycenter(
    layer: &mut [usize],
    fixed_adj: &[Vec<usize>],
    pos_in_layer: &[usize],
) {
    if layer.len() <= 1 {
        return;
    }
    let mut keys: Vec<(f64, f64, usize, usize)> = Vec::with_capacity(layer.len());
    let mut scratch = Vec::new();
    for (cur_idx, &u) in layer.iter().enumerate() {
        let nbrs = &fixed_adj[u];
        if nbrs.is_empty() {
            // Keep isolated-to-adjacent-layer nodes near their relative position.
            let pos = cur_idx as f64;
            keys.push((pos, pos, cur_idx, u));
        } else {
            scratch.clear();
            let mut sum = 0.0;
            for &v in nbrs {
                let p = pos_in_layer[v];
                scratch.push(p);
                sum += p as f64;
            }
            scratch.sort_unstable();
            let bary = sum / (nbrs.len() as f64);
            let m = scratch.len();
            let med = if m % 2 == 1 {
                scratch[m / 2] as f64
            } else {
                0.5 * ((scratch[m / 2 - 1] + scratch[m / 2]) as f64)
            };
            keys.push((bary, med, cur_idx, u));
        }
    }

    keys.sort_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then_with(|| a.1.total_cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    for (dst, (_, _, _, u)) in layer.iter_mut().zip(keys) {
        *dst = u;
    }
}

/// Local pairwise crossing count between two adjacent nodes `u` (left) and `v` (right)
/// with respect to an adjacent fixed layer.
fn pair_crossings(u: usize, v: usize, adj: &[Vec<usize>], pos_in_layer: &[usize]) -> usize {
    let mut c = 0usize;
    for &nu in &adj[u] {
        let pu = pos_in_layer[nu];
        for &nv in &adj[v] {
            if pu > pos_in_layer[nv] {
                c += 1;
            }
        }
    }
    c
}

/// Adjacent-transpose pass to strictly decrease crossings around layer `l`.
fn transpose_layer(
    l: usize,
    layers: &mut [Vec<usize>],
    up_adj: &[Vec<usize>],
    down_adj: &[Vec<usize>],
    pos_in_layer: &mut [usize],
) {
    let len = layers[l].len();
    if len <= 1 {
        return;
    }
    let has_up = l > 0;
    let has_down = l + 1 < layers.len();

    for _ in 0..3 {
        let mut improved = false;
        for i in 0..(len - 1) {
            let u = layers[l][i];
            let v = layers[l][i + 1];
            let mut cur = 0usize;
            let mut swapped = 0usize;
            if has_up {
                cur += pair_crossings(u, v, up_adj, pos_in_layer);
                swapped += pair_crossings(v, u, up_adj, pos_in_layer);
            }
            if has_down {
                cur += pair_crossings(u, v, down_adj, pos_in_layer);
                swapped += pair_crossings(v, u, down_adj, pos_in_layer);
            }
            if swapped < cur {
                layers[l].swap(i, i + 1);
                pos_in_layer[v] = i;
                pos_in_layer[u] = i + 1;
                improved = true;
            }
        }
        if !improved {
            break;
        }
    }
}

/// Align layer `x` coordinates toward barycenters in one adjacent layer, respecting
/// priority order and strictly preserving layer ordering with `min_spacing`.
fn align_layer_x(
    layer: &[usize],
    adj: &[Vec<usize>],
    priority: &[usize],
    min_spacing: f64,
    x: &mut [f64],
) {
    let k = layer.len();
    if k == 0 {
        return;
    }
    let mut desired = vec![0.0_f64; k];
    for (i, &u) in layer.iter().enumerate() {
        let nbrs = &adj[u];
        if nbrs.is_empty() {
            desired[i] = x[u];
        } else {
            let sum: f64 = nbrs.iter().map(|&v| x[v]).sum();
            let avg = sum / (nbrs.len() as f64);
            // Dummy nodes snap strongly; regular nodes blend smoothly.
            let alpha = if priority[u] >= usize::MAX / 4 {
                0.85
            } else {
                0.65
            };
            desired[i] = x[u] + alpha * (avg - x[u]);
        }
    }
    project_monotone_spacing(&mut desired, min_spacing);
    for (i, &u) in layer.iter().enumerate() {
        x[u] = desired[i];
    }
}

fn align_layer_both_x(
    layer: &[usize],
    up_adj: &[Vec<usize>],
    down_adj: &[Vec<usize>],
    min_spacing: f64,
    x: &mut [f64],
) {
    let k = layer.len();
    if k == 0 {
        return;
    }
    let mut desired = vec![0.0_f64; k];
    for (i, &u) in layer.iter().enumerate() {
        let count = up_adj[u].len() + down_adj[u].len();
        if count == 0 {
            desired[i] = x[u];
        } else {
            let sum: f64 = up_adj[u]
                .iter()
                .chain(down_adj[u].iter())
                .map(|&v| x[v])
                .sum();
            desired[i] = 0.5 * (x[u] + sum / (count as f64));
        }
    }
    project_monotone_spacing(&mut desired, min_spacing);
    for (i, &u) in layer.iter().enumerate() {
        x[u] = desired[i];
    }
}

/// Exact `O(k)` least-squares projection onto `x[i+1] - x[i] >= spacing`
/// (Pool Adjacent Violators algorithm on shifted values `y[i] = x[i] - i * spacing`).
fn project_monotone_spacing(xs: &mut [f64], spacing: f64) {
    let k = xs.len();
    if k <= 1 {
        return;
    }
    // Each block stores (sum_y, count, start_idx).
    let mut stack: Vec<(f64, usize, usize)> = Vec::with_capacity(k);
    for (i, &val) in xs.iter().enumerate() {
        let y = val - (i as f64) * spacing;
        stack.push((y, 1, i));
        while stack.len() >= 2 {
            let len = stack.len();
            let (s1, c1, _) = stack[len - 2];
            let (s2, c2, _) = stack[len - 1];
            if s1 / (c1 as f64) > s2 / (c2 as f64) {
                stack.pop();
                let prev = stack.last_mut().unwrap();
                prev.0 += s2;
                prev.1 += c2;
            } else {
                break;
            }
        }
    }
    for (sum_y, count, start) in stack {
        let mean_y = sum_y / (count as f64);
        for (i, slot) in xs.iter_mut().enumerate().skip(start).take(count) {
            *slot = mean_y + (i as f64) * spacing;
        }
    }
}
