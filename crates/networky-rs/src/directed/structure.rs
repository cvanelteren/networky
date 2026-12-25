//! Structural decompositions and reachability algorithms for [`DiNetwork`].
//!
//! All traversals are iterative (safe on arbitrarily deep directed chains) and
//! produce canonical deterministic outputs independent of hash iteration order.

use crate::directed::DiNetwork;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// Internal iterative Tarjan SCC returning components in raw Tarjan emission order
/// (reverse topological order of the condensation DAG: sink SCCs first, source SCCs last).
pub(crate) fn tarjan_raw_sccs<N, E>(g: &DiNetwork<N, E>) -> Vec<Vec<u32>> {
    let n = g.node_count();
    if n == 0 {
        return Vec::new();
    }
    const UNVISITED: u32 = u32::MAX;
    let mut index = vec![UNVISITED; n];
    let mut lowlink = vec![0u32; n];
    let mut on_stack = vec![false; n];
    let mut tarjan_stack: Vec<u32> = Vec::with_capacity(n);
    // Iterative DFS call stack: (node, next_out_neighbor_index)
    let mut call_stack: Vec<(u32, usize)> = Vec::new();
    let mut next_index = 0u32;
    let mut sccs = Vec::new();

    for start in 0..n {
        if index[start] != UNVISITED {
            continue;
        }
        let s = start as u32;
        index[start] = next_index;
        lowlink[start] = next_index;
        next_index += 1;
        tarjan_stack.push(s);
        on_stack[start] = true;
        call_stack.push((s, 0));

        while let Some(&mut (u, ref mut edge_pos)) = call_stack.last_mut() {
            let u_idx = u as usize;
            let row = g.topology().out_neighbors(u_idx);
            if *edge_pos < row.len() {
                let v = row[*edge_pos].node;
                *edge_pos += 1;
                let v_idx = v as usize;
                if index[v_idx] == UNVISITED {
                    index[v_idx] = next_index;
                    lowlink[v_idx] = next_index;
                    next_index += 1;
                    tarjan_stack.push(v);
                    on_stack[v_idx] = true;
                    call_stack.push((v, 0));
                } else if on_stack[v_idx] && index[v_idx] < lowlink[u_idx] {
                    lowlink[u_idx] = index[v_idx];
                }
            } else {
                call_stack.pop();
                if let Some(&(parent, _)) = call_stack.last() {
                    let p_idx = parent as usize;
                    if lowlink[u_idx] < lowlink[p_idx] {
                        lowlink[p_idx] = lowlink[u_idx];
                    }
                }
                if lowlink[u_idx] == index[u_idx] {
                    let mut comp = Vec::new();
                    while let Some(w) = tarjan_stack.pop() {
                        on_stack[w as usize] = false;
                        comp.push(w);
                        if w == u {
                            break;
                        }
                    }
                    sccs.push(comp);
                }
            }
        }
    }

    sccs
}

/// Strongly connected components via iterative Tarjan's algorithm (`O(n + m)`).
///
/// Canonical deterministic ordering: nodes within each component are sorted
/// ascending, and components are sorted ascending by their smallest node ID.
pub fn strongly_connected_components<N, E>(g: &DiNetwork<N, E>) -> Vec<Vec<u32>> {
    let mut sccs = tarjan_raw_sccs(g);
    for comp in &mut sccs {
        comp.sort_unstable();
    }
    sccs.sort_unstable_by_key(|c| c[0]);
    sccs
}

/// Return `true` iff `g` is non-empty and every node can reach every other node
/// via directed paths (`O(n + m)` via forward + reverse BFS from node 0).
pub fn is_strongly_connected<N, E>(g: &DiNetwork<N, E>) -> bool {
    let n = g.node_count();
    if n == 0 {
        return false;
    }
    if n == 1 {
        return true;
    }
    let mut visited = vec![false; n];
    let mut queue = Vec::with_capacity(n);

    // Forward BFS from 0
    visited[0] = true;
    queue.push(0u32);
    let mut head = 0;
    while head < queue.len() {
        let u = queue[head] as usize;
        head += 1;
        for link in g.topology().out_neighbors(u) {
            let v = link.node as usize;
            if !visited[v] {
                visited[v] = true;
                queue.push(link.node);
            }
        }
    }
    if queue.len() != n {
        return false;
    }

    // Reverse BFS from 0
    visited.fill(false);
    queue.clear();
    visited[0] = true;
    queue.push(0u32);
    head = 0;
    while head < queue.len() {
        let u = queue[head] as usize;
        head += 1;
        for link in g.topology().in_neighbors(u) {
            let v = link.node as usize;
            if !visited[v] {
                visited[v] = true;
                queue.push(link.node);
            }
        }
    }
    queue.len() == n
}

/// Weakly connected components (treating arcs as undirected) in `O(n + m)`.
///
/// Canonical deterministic ordering: nodes within each component are sorted
/// ascending, and components are sorted ascending by their smallest node ID.
pub fn weakly_connected_components<N, E>(g: &DiNetwork<N, E>) -> Vec<Vec<u32>> {
    let n = g.node_count();
    if n == 0 {
        return Vec::new();
    }
    let mut visited = vec![false; n];
    let mut queue = Vec::new();
    let mut components = Vec::new();

    for start in 0..n {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        queue.clear();
        queue.push(start as u32);
        let mut head = 0;
        while head < queue.len() {
            let u = queue[head] as usize;
            head += 1;
            for link in g.topology().out_neighbors(u) {
                let v = link.node as usize;
                if !visited[v] {
                    visited[v] = true;
                    queue.push(link.node);
                }
            }
            for link in g.topology().in_neighbors(u) {
                let v = link.node as usize;
                if !visited[v] {
                    visited[v] = true;
                    queue.push(link.node);
                }
            }
        }
        let mut comp = queue.clone();
        comp.sort_unstable();
        components.push(comp);
    }

    components
}

/// Return `true` iff `g` is non-empty and its underlying undirected graph is connected.
pub fn is_weakly_connected<N, E>(g: &DiNetwork<N, E>) -> bool {
    let n = g.node_count();
    if n == 0 {
        return false;
    }
    if n == 1 {
        return true;
    }
    let mut visited = vec![false; n];
    let mut queue = Vec::with_capacity(n);
    visited[0] = true;
    queue.push(0u32);
    let mut head = 0;
    while head < queue.len() {
        let u = queue[head] as usize;
        head += 1;
        for link in g.topology().out_neighbors(u) {
            let v = link.node as usize;
            if !visited[v] {
                visited[v] = true;
                queue.push(link.node);
            }
        }
        for link in g.topology().in_neighbors(u) {
            let v = link.node as usize;
            if !visited[v] {
                visited[v] = true;
                queue.push(link.node);
            }
        }
    }
    queue.len() == n
}

/// Condensation DAG of `g`, returning `(dag, node_to_component)`.
///
/// Each node `c` in `dag` stores the sorted `Vec<u32>` of original node IDs in
/// SCC `c`, and `node_to_component[u]` maps original node `u` to its SCC index `c`.
pub fn condensation_dag<N, E>(g: &DiNetwork<N, E>) -> (DiNetwork<Vec<u32>, ()>, Vec<usize>) {
    let n = g.node_count();
    let sccs = strongly_connected_components(g);
    let num_c = sccs.len();
    let mut node_to_comp = vec![0usize; n];
    for (cid, comp) in sccs.iter().enumerate() {
        for &u in comp {
            node_to_comp[u as usize] = cid;
        }
    }

    // Build deduplicated inter-component arcs in ascending `(cu, cv)` order using
    // per-component visit stamps (O(n + m), zero hash maps).
    let mut seen_stamp = vec![u32::MAX; num_c];
    let mut row_targets = Vec::new();
    let mut dag_links = Vec::new();
    for (cu, comp) in sccs.iter().enumerate() {
        let cu_u32 = cu as u32;
        seen_stamp[cu] = cu_u32;
        row_targets.clear();
        for &u in comp {
            for link in g.topology().out_neighbors(u as usize) {
                let cv = node_to_comp[link.node as usize];
                if seen_stamp[cv] != cu_u32 {
                    seen_stamp[cv] = cu_u32;
                    row_targets.push(cv as u32);
                }
            }
        }
        row_targets.sort_unstable();
        for &cv in &row_targets {
            dag_links.push((cu_u32, cv, ()));
        }
    }

    let dag = DiNetwork::from_unique_parts(sccs, dag_links, true)
        .expect("condensation DAG has <= n nodes and <= m edges");
    (dag, node_to_comp)
}

/// Canonical lexicographically smallest topological ordering via Kahn's algorithm
/// with a min-heap (`BinaryHeap<Reverse<u32>>`). Returns `None` if `g` contains a cycle.
pub fn topological_sort<N, E>(g: &DiNetwork<N, E>) -> Option<Vec<u32>> {
    let n = g.node_count();
    let mut in_deg = Vec::with_capacity(n);
    let mut heap = BinaryHeap::new();
    for u in 0..n {
        let d = g.topology().in_degree(u) as u32;
        in_deg.push(d);
        if d == 0 {
            heap.push(Reverse(u as u32));
        }
    }

    let mut order = Vec::with_capacity(n);
    while let Some(Reverse(u)) = heap.pop() {
        order.push(u);
        for link in g.topology().out_neighbors(u as usize) {
            let v = link.node as usize;
            in_deg[v] -= 1;
            if in_deg[v] == 0 {
                heap.push(Reverse(link.node));
            }
        }
    }

    if order.len() == n { Some(order) } else { None }
}

/// Return `true` iff `g` is a directed acyclic graph (`O(n + m)` via queue-based Kahn).
pub fn is_dag<N, E>(g: &DiNetwork<N, E>) -> bool {
    let n = g.node_count();
    let mut in_deg = Vec::with_capacity(n);
    let mut queue = Vec::with_capacity(n);
    for u in 0..n {
        let d = g.topology().in_degree(u) as u32;
        in_deg.push(d);
        if d == 0 {
            queue.push(u as u32);
        }
    }
    let mut head = 0;
    while head < queue.len() {
        let u = queue[head] as usize;
        head += 1;
        for link in g.topology().out_neighbors(u) {
            let v = link.node as usize;
            in_deg[v] -= 1;
            if in_deg[v] == 0 {
                queue.push(link.node);
            }
        }
    }
    queue.len() == n
}

/// All nodes that have a non-empty directed path to `u` (excluding `u`), sorted ascending.
/// Returns an empty vector if `u` is out of range.
pub fn ancestors<N, E>(g: &DiNetwork<N, E>, u: u32) -> Vec<u32> {
    let n = g.node_count();
    let start = u as usize;
    if start >= n {
        return Vec::new();
    }
    let mut visited = vec![false; n];
    visited[start] = true;
    let mut queue = vec![u];
    let mut head = 0;
    while head < queue.len() {
        let cur = queue[head] as usize;
        head += 1;
        for link in g.topology().in_neighbors(cur) {
            let src = link.node as usize;
            if !visited[src] {
                visited[src] = true;
                queue.push(link.node);
            }
        }
    }
    queue.swap_remove(0);
    queue.sort_unstable();
    queue
}

/// All nodes reachable from `u` via a non-empty directed path (excluding `u`), sorted ascending.
/// Returns an empty vector if `u` is out of range.
pub fn descendants<N, E>(g: &DiNetwork<N, E>, u: u32) -> Vec<u32> {
    let n = g.node_count();
    let start = u as usize;
    if start >= n {
        return Vec::new();
    }
    let mut visited = vec![false; n];
    visited[start] = true;
    let mut queue = vec![u];
    let mut head = 0;
    while head < queue.len() {
        let cur = queue[head] as usize;
        head += 1;
        for link in g.topology().out_neighbors(cur) {
            let dst = link.node as usize;
            if !visited[dst] {
                visited[dst] = true;
                queue.push(link.node);
            }
        }
    }
    queue.swap_remove(0);
    queue.sort_unstable();
    queue
}

/// Longest directed path in a DAG (by edge count), returning `None` if `g` contains a cycle.
///
/// For an empty graph returns `Some(Vec::new())`. Ties are broken deterministically
/// by preferring smaller predecessor and endpoint node IDs.
pub fn dag_longest_path<N, E>(g: &DiNetwork<N, E>) -> Option<Vec<u32>> {
    let topo = topological_sort(g)?;
    let n = topo.len();
    if n == 0 {
        return Some(Vec::new());
    }
    const NONE: u32 = u32::MAX;
    let mut dist = vec![0u32; n];
    let mut pred = vec![NONE; n];

    for &u in &topo {
        let u_idx = u as usize;
        let cand = dist[u_idx] + 1;
        for link in g.topology().out_neighbors(u_idx) {
            let v_idx = link.node as usize;
            if cand > dist[v_idx] || (cand == dist[v_idx] && u < pred[v_idx]) {
                dist[v_idx] = cand;
                pred[v_idx] = u;
            }
        }
    }

    let mut best_end = 0usize;
    for v in 1..n {
        if dist[v] > dist[best_end] {
            best_end = v;
        }
    }

    let mut path = Vec::with_capacity(dist[best_end] as usize + 1);
    let mut cur = best_end as u32;
    while cur != NONE {
        path.push(cur);
        cur = pred[cur as usize];
    }
    path.reverse();
    Some(path)
}
