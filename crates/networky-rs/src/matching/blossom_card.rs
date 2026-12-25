//! Edmonds' Blossom maximum-cardinality matching for general graphs.

use super::*;

// ============================================================================
// 4. General-Graph Maximum-Cardinality Matching (Edmonds' Blossom Algorithm)
// ============================================================================

#[inline]
fn blossom_lca(
    mut a: usize,
    mut b: usize,
    base: &[usize],
    mate: &[usize],
    parent: &[usize],
    used: &mut [u32],
    stamp: u32,
) -> usize {
    loop {
        a = base[a];
        used[a] = stamp;
        if mate[a] == NONE_USIZE {
            break;
        }
        a = parent[mate[a]];
    }
    loop {
        b = base[b];
        if used[b] == stamp {
            return b;
        }
        b = parent[mate[b]];
    }
}

#[allow(clippy::too_many_arguments)]
fn mark_blossom_path(
    mut v: usize,
    b: usize,
    mut child: usize,
    base: &[usize],
    mate: &[usize],
    parent: &mut [usize],
    in_blossom: &mut [u32],
    stamp: u32,
) {
    while base[v] != b {
        in_blossom[base[v]] = stamp;
        in_blossom[base[mate[v]]] = stamp;
        parent[v] = child;
        child = mate[v];
        v = parent[mate[v]];
    }
}

/// Compute an exact maximum-cardinality matching on an arbitrary (possibly non-bipartite)
/// undirected [`Network`] using Edmonds' Blossom algorithm.
pub fn maximum_cardinality_matching<N, E>(net: &Network<N, E>) -> Matching {
    let n = net.node_count();
    if n < 2 || net.edge_count() == 0 {
        return Matching {
            pairs: Vec::new(),
            mate: vec![None; n],
        };
    }

    let mut mate = vec![NONE_USIZE; n];

    // Fast deterministic greedy pass matches most vertices in O(M).
    for &(u, v) in net.endpoints() {
        let ui = u as usize;
        let vi = v as usize;
        if mate[ui] == NONE_USIZE && mate[vi] == NONE_USIZE {
            mate[ui] = vi;
            mate[vi] = ui;
        }
    }

    let mut state = vec![0u8; n]; // 0 = unvisited, 1 = even, 2 = odd
    let mut parent = vec![NONE_USIZE; n];
    let mut base: Vec<usize> = (0..n).collect();
    let mut lca_used = vec![0u32; n];
    let mut in_blossom = vec![0u32; n];
    let mut lca_stamp: u32 = 0;
    let mut blossom_stamp: u32 = 0;
    let mut queue = Vec::with_capacity(n);
    let mut touched = Vec::with_capacity(n);

    for root in 0..n {
        if mate[root] != NONE_USIZE {
            continue;
        }

        touched.clear();
        queue.clear();
        state[root] = 1;
        base[root] = root;
        parent[root] = NONE_USIZE;
        touched.push(root);
        queue.push(root);

        let mut head = 0;
        'bfs: while head < queue.len() {
            let u = queue[head];
            head += 1;

            for nbr in net.neighbors(u as u32).unwrap_or(&[]) {
                let v = nbr.node as usize;
                if base[u] == base[v] || mate[u] == v {
                    continue;
                }

                if state[v] == 1 {
                    // Found odd cycle (blossom) between two Even nodes.
                    lca_stamp = lca_stamp.wrapping_add(1);
                    if lca_stamp == 0 {
                        lca_used.fill(0);
                        lca_stamp = 1;
                    }
                    let b = blossom_lca(u, v, &base, &mate, &parent, &mut lca_used, lca_stamp);

                    blossom_stamp = blossom_stamp.wrapping_add(1);
                    if blossom_stamp == 0 {
                        in_blossom.fill(0);
                        blossom_stamp = 1;
                    }
                    mark_blossom_path(
                        u,
                        b,
                        v,
                        &base,
                        &mate,
                        &mut parent,
                        &mut in_blossom,
                        blossom_stamp,
                    );
                    mark_blossom_path(
                        v,
                        b,
                        u,
                        &base,
                        &mate,
                        &mut parent,
                        &mut in_blossom,
                        blossom_stamp,
                    );

                    for &x in &touched {
                        if in_blossom[base[x]] == blossom_stamp {
                            base[x] = b;
                            if state[x] != 1 {
                                state[x] = 1;
                                queue.push(x);
                            }
                        }
                    }
                } else if state[v] == 0 {
                    parent[v] = u;
                    if mate[v] == NONE_USIZE {
                        // Augmenting path found from `v` back to `root`!
                        let mut cur = v;
                        while cur != NONE_USIZE {
                            let p = parent[cur];
                            let next = mate[p];
                            mate[cur] = p;
                            mate[p] = cur;
                            cur = next;
                        }
                        break 'bfs;
                    } else {
                        state[v] = 2;
                        base[v] = v;
                        touched.push(v);

                        let mv = mate[v];
                        state[mv] = 1;
                        base[mv] = mv;
                        parent[mv] = NONE_USIZE;
                        touched.push(mv);
                        queue.push(mv);
                    }
                }
            }
        }

        // Reset only touched vertices for next root.
        for &x in &touched {
            state[x] = 0;
            base[x] = x;
            parent[x] = NONE_USIZE;
        }
    }

    Matching::from_mate_usize(&mate)
}
