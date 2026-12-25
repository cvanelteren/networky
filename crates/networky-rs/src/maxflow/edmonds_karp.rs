//! Edmonds–Karp shortest-augmenting-path max-flow.

use super::*;

// ============================================================================
// 2. Edmonds–Karp Max-Flow
// ============================================================================

/// Compute exact maximum flow and minimum s-t cut using the Edmonds–Karp
/// shortest augmenting path algorithm.
pub fn edmonds_karp(
    flow_net: &FlowNetwork,
    source: u32,
    sink: u32,
) -> Result<MaxFlowResult, FlowError> {
    validate_st(flow_net.nodes, source, sink)?;
    let n = flow_net.nodes;
    let s = source as usize;
    let t = sink as usize;

    let mut parent_node = vec![NONE_U32; n];
    let mut parent_edge = vec![NONE_USIZE; n];
    let mut queue = Vec::with_capacity(n);

    if let Some(mut res) = CsrResidualI64::try_from_flow_network(flow_net) {
        let mut total_flow: i64 = 0;
        loop {
            parent_node.fill(NONE_U32);
            parent_node[s] = source;
            queue.clear();
            queue.push(source);
            let mut head = 0;
            'bfs_i64: while head < queue.len() {
                let u = queue[head] as usize;
                head += 1;
                let start = res.offsets[u];
                for (offset, &e) in res.edges[start..res.offsets[u + 1]].iter().enumerate() {
                    let e_idx = start + offset;
                    let v = e.to as usize;
                    if e.cap > 0 && parent_node[v] == NONE_U32 {
                        parent_node[v] = u as u32;
                        parent_edge[v] = e_idx;
                        if v == t {
                            break 'bfs_i64;
                        }
                        queue.push(e.to);
                    }
                }
            }
            if parent_node[t] == NONE_U32 {
                break;
            }
            let mut bn = i64::MAX;
            let mut cur = t;
            while cur != s {
                let e_idx = parent_edge[cur];
                bn = bn.min(res.edges[e_idx].cap);
                cur = parent_node[cur] as usize;
            }
            cur = t;
            while cur != s {
                let e_idx = parent_edge[cur];
                res.edges[e_idx].cap -= bn;
                let rev = res.edges[e_idx].rev as usize;
                res.edges[rev].cap += bn;
                cur = parent_node[cur] as usize;
            }
            total_flow += bn;
        }
        return Ok(res.extract_result(source, total_flow, &mut queue));
    }

    let mut res = CsrResidualF64::from_flow_network(flow_net);
    let mut total_flow: f64 = 0.0;
    loop {
        parent_node.fill(NONE_U32);
        parent_node[s] = source;
        queue.clear();
        queue.push(source);
        let mut head = 0;
        'bfs_f64: while head < queue.len() {
            let u = queue[head] as usize;
            head += 1;
            let start = res.offsets[u];
            for (offset, &e) in res.edges[start..res.offsets[u + 1]].iter().enumerate() {
                let e_idx = start + offset;
                let v = e.to as usize;
                if e.cap > NORM_EPS && parent_node[v] == NONE_U32 {
                    parent_node[v] = u as u32;
                    parent_edge[v] = e_idx;
                    if v == t {
                        break 'bfs_f64;
                    }
                    queue.push(e.to);
                }
            }
        }
        if parent_node[t] == NONE_U32 {
            break;
        }
        let mut bn = f64::INFINITY;
        let mut cur = t;
        while cur != s {
            let e_idx = parent_edge[cur];
            bn = bn.min(res.edges[e_idx].cap);
            cur = parent_node[cur] as usize;
        }
        if bn <= NORM_EPS {
            break;
        }
        cur = t;
        while cur != s {
            let e_idx = parent_edge[cur];
            let rem = res.edges[e_idx].cap - bn;
            res.edges[e_idx].cap = if rem <= NORM_EPS { 0.0 } else { rem };
            let rev = res.edges[e_idx].rev as usize;
            res.edges[rev].cap += bn;
            cur = parent_node[cur] as usize;
        }
        total_flow += bn;
    }
    Ok(res.extract_result(source, total_flow, &mut queue))
}
