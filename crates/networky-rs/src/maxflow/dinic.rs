//! Dinic's max-flow (iterative, flat CSR, reusable scratch).

use super::*;

// ============================================================================
// 1. Dinic's Max-Flow (Iterative, Flat CSR, Reusable Scratch)
// ============================================================================

pub(super) struct DinicScratch {
    pub(super) level: Vec<i32>,
    pub(super) iter: Vec<usize>,
    pub(super) queue: Vec<u32>,
    pub(super) path_node: Vec<u32>,
    pub(super) path_edge: Vec<usize>,
}

impl DinicScratch {
    pub(super) fn new(n: usize) -> Self {
        Self {
            level: vec![-1; n],
            iter: vec![0; n],
            queue: Vec::with_capacity(n),
            path_node: Vec::with_capacity(n),
            path_edge: Vec::with_capacity(n),
        }
    }
}

pub(super) fn run_dinic_i64(res: &mut CsrResidualI64, source: u32, sink: u32, sc: &mut DinicScratch) -> i64 {
    let s = source as usize;
    let t = sink as usize;
    let mut total_flow: i64 = 0;

    loop {
        // BFS to build level graph.
        sc.level.fill(-1);
        sc.level[s] = 0;
        sc.queue.clear();
        sc.queue.push(source);
        let mut head = 0;
        while head < sc.queue.len() {
            let u = sc.queue[head] as usize;
            head += 1;
            if sc.level[t] >= 0 && sc.level[u] >= sc.level[t] {
                break;
            }
            let next_level = sc.level[u] + 1;
            for e in &res.edges[res.offsets[u]..res.offsets[u + 1]] {
                if e.cap > 0 {
                    let v = e.to as usize;
                    if sc.level[v] < 0 {
                        sc.level[v] = next_level;
                        sc.queue.push(e.to);
                    }
                }
            }
        }
        if sc.level[t] < 0 {
            break;
        }

        // Reset current-arc pointers.
        sc.iter.copy_from_slice(&res.offsets[..res.n]);

        // Iterative blocking-flow DFS with direct retreat to earliest saturated edge.
        sc.path_node.clear();
        sc.path_edge.clear();
        sc.path_node.push(source);
        while let Some(&u_u32) = sc.path_node.last() {
            let u = u_u32 as usize;
            if u == t {
                let mut bn = i64::MAX;
                let mut retreat_idx = 0usize;
                for (idx, &e_idx) in sc.path_edge.iter().enumerate() {
                    let c = res.edges[e_idx].cap;
                    if c < bn {
                        bn = c;
                        retreat_idx = idx;
                    }
                }
                for &e_idx in &sc.path_edge {
                    res.edges[e_idx].cap -= bn;
                    let rev = res.edges[e_idx].rev as usize;
                    res.edges[rev].cap += bn;
                }
                total_flow += bn;
                sc.path_node.truncate(retreat_idx + 1);
                sc.path_edge.truncate(retreat_idx);
                let retreat_node = sc.path_node[retreat_idx] as usize;
                sc.iter[retreat_node] += 1;
                continue;
            }

            let end = res.offsets[u + 1];
            let target_level = sc.level[u] + 1;
            let mut advanced = false;
            while sc.iter[u] < end {
                let e_idx = sc.iter[u];
                let e = res.edges[e_idx];
                if e.cap > 0 && sc.level[e.to as usize] == target_level {
                    sc.path_node.push(e.to);
                    sc.path_edge.push(e_idx);
                    advanced = true;
                    break;
                }
                sc.iter[u] += 1;
            }
            if !advanced {
                sc.level[u] = -1;
                sc.path_node.pop();
                if sc.path_edge.pop().is_some() {
                    let parent = *sc.path_node.last().unwrap() as usize;
                    sc.iter[parent] += 1;
                }
            }
        }
    }

    total_flow
}

pub(super) fn run_dinic_f64(res: &mut CsrResidualF64, source: u32, sink: u32, sc: &mut DinicScratch) -> f64 {
    let s = source as usize;
    let t = sink as usize;
    let mut total_flow: f64 = 0.0;

    loop {
        sc.level.fill(-1);
        sc.level[s] = 0;
        sc.queue.clear();
        sc.queue.push(source);
        let mut head = 0;
        while head < sc.queue.len() {
            let u = sc.queue[head] as usize;
            head += 1;
            if sc.level[t] >= 0 && sc.level[u] >= sc.level[t] {
                break;
            }
            let next_level = sc.level[u] + 1;
            for e in &res.edges[res.offsets[u]..res.offsets[u + 1]] {
                if e.cap > NORM_EPS {
                    let v = e.to as usize;
                    if sc.level[v] < 0 {
                        sc.level[v] = next_level;
                        sc.queue.push(e.to);
                    }
                }
            }
        }
        if sc.level[t] < 0 {
            break;
        }

        sc.iter.copy_from_slice(&res.offsets[..res.n]);
        sc.path_node.clear();
        sc.path_edge.clear();
        sc.path_node.push(source);
        let mut phase_pushed = 0.0;

        while let Some(&u_u32) = sc.path_node.last() {
            let u = u_u32 as usize;
            if u == t {
                let mut bn = f64::INFINITY;
                for &e_idx in &sc.path_edge {
                    let c = res.edges[e_idx].cap;
                    if c < bn {
                        bn = c;
                    }
                }
                if bn <= NORM_EPS {
                    // Numerical guard: retreat past earliest tiny edge.
                    let retreat_idx = sc
                        .path_edge
                        .iter()
                        .position(|&e_idx| res.edges[e_idx].cap <= NORM_EPS)
                        .unwrap_or(0);
                    sc.path_node.truncate(retreat_idx + 1);
                    sc.path_edge.truncate(retreat_idx);
                    let retreat_node = sc.path_node[retreat_idx] as usize;
                    sc.iter[retreat_node] += 1;
                    continue;
                }
                let mut retreat_idx = sc.path_edge.len();
                for (idx, &e_idx) in sc.path_edge.iter().enumerate() {
                    let rem = res.edges[e_idx].cap - bn;
                    res.edges[e_idx].cap = if rem <= NORM_EPS { 0.0 } else { rem };
                    let rev = res.edges[e_idx].rev as usize;
                    res.edges[rev].cap += bn;
                    if res.edges[e_idx].cap <= NORM_EPS && retreat_idx == sc.path_edge.len() {
                        retreat_idx = idx;
                    }
                }
                if retreat_idx == sc.path_edge.len() {
                    // Fallback if ULP precision kept all capacities > NORM_EPS.
                    retreat_idx = sc
                        .path_edge
                        .iter()
                        .enumerate()
                        .min_by(|&(_, &a), &(_, &b)| {
                            res.edges[a]
                                .cap
                                .partial_cmp(&res.edges[b].cap)
                                .unwrap_or(Ordering::Equal)
                        })
                        .map_or(0, |(idx, _)| idx);
                    res.edges[sc.path_edge[retreat_idx]].cap = 0.0;
                }
                total_flow += bn;
                phase_pushed += bn;
                sc.path_node.truncate(retreat_idx + 1);
                sc.path_edge.truncate(retreat_idx);
                let retreat_node = sc.path_node[retreat_idx] as usize;
                sc.iter[retreat_node] += 1;
                continue;
            }

            let end = res.offsets[u + 1];
            let target_level = sc.level[u] + 1;
            let mut advanced = false;
            while sc.iter[u] < end {
                let e_idx = sc.iter[u];
                let e = res.edges[e_idx];
                if e.cap > NORM_EPS && sc.level[e.to as usize] == target_level {
                    sc.path_node.push(e.to);
                    sc.path_edge.push(e_idx);
                    advanced = true;
                    break;
                }
                sc.iter[u] += 1;
            }
            if !advanced {
                sc.level[u] = -1;
                sc.path_node.pop();
                if sc.path_edge.pop().is_some() {
                    let parent = *sc.path_node.last().unwrap() as usize;
                    sc.iter[parent] += 1;
                }
            }
        }

        if phase_pushed <= NORM_EPS {
            break;
        }
    }

    total_flow
}

pub(super) fn validate_st(n: usize, source: u32, sink: u32) -> Result<(), FlowError> {
    if (source as usize) >= n {
        return Err(FlowError::UnknownNode(source));
    }
    if (sink as usize) >= n {
        return Err(FlowError::UnknownNode(sink));
    }
    if source == sink {
        return Err(FlowError::SameSourceSink(source));
    }
    Ok(())
}

/// Compute exact maximum flow and minimum s-t cut using Dinic's algorithm.
///
/// Automatically uses an exact `i64` fast path when all edge capacities are exact
/// integers whose sum fits safely in `i64`, and a capacity-normalized `f64` path
/// with relative tolerance (`16 * f64::EPSILON`) otherwise.
pub fn dinic_max_flow(
    flow_net: &FlowNetwork,
    source: u32,
    sink: u32,
) -> Result<MaxFlowResult, FlowError> {
    validate_st(flow_net.nodes, source, sink)?;
    let mut sc = DinicScratch::new(flow_net.nodes);
    if let Some(mut res) = CsrResidualI64::try_from_flow_network(flow_net) {
        let value = run_dinic_i64(&mut res, source, sink, &mut sc);
        return Ok(res.extract_result(source, value, &mut sc.queue));
    }
    let mut res = CsrResidualF64::from_flow_network(flow_net);
    let value = run_dinic_f64(&mut res, source, sink, &mut sc);
    Ok(res.extract_result(source, value, &mut sc.queue))
}
