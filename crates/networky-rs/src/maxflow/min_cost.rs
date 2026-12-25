//! Min-cost max-flow and min-cost flow (SSP + Dijkstra + Johnson potentials).

use super::*;

// ============================================================================
// 5. Min-Cost Max-Flow & Min-Cost Flow (SSP + Dijkstra + Johnson Potentials)
// ============================================================================

#[derive(Clone, Copy)]
struct CostResEdge {
    to: u32,
    rev: u32,
    cap: i64,
    cost: i128,
}

#[derive(Clone, Copy)]
struct CostOrigRef {
    u: u32,
    v: u32,
    fwd_idx: u32,
    orig_cap: i64,
}

struct CsrCostResidual {
    n: usize,
    offsets: Vec<usize>,
    edges: Vec<CostResEdge>,
    orig: Vec<CostOrigRef>,
    has_negative_cost: bool,
}

struct RawCostEdge {
    u: u32,
    v: u32,
    cap: i64,
    cost: i64,
    record: bool,
}

impl CsrCostResidual {
    fn build(n: usize, raw_edges: &[RawCostEdge]) -> Self {
        let mut counts = vec![0usize; n + 1];
        let mut active = 0usize;
        let mut has_negative_cost = false;
        for e in raw_edges {
            if e.cap <= 0 {
                continue;
            }
            if e.cost < 0 {
                has_negative_cost = true;
            }
            active += 1;
        }
        for e in raw_edges {
            if e.cap <= 0 {
                continue;
            }
            counts[e.u as usize + 1] += 1;
            counts[e.v as usize + 1] += 1;
        }
        for i in 1..=n {
            counts[i] += counts[i - 1];
        }
        let mut cursor = counts[..n].to_vec();
        let mut edges = vec![
            CostResEdge {
                to: 0,
                rev: 0,
                cap: 0,
                cost: 0
            };
            active * 2
        ];
        let mut orig = Vec::with_capacity(active);
        for e in raw_edges {
            if e.cap <= 0 {
                continue;
            }
            let pu = cursor[e.u as usize];
            cursor[e.u as usize] = pu + 1;
            let pv = cursor[e.v as usize];
            cursor[e.v as usize] = pv + 1;
            let cost_i128 = i128::from(e.cost);
            edges[pu] = CostResEdge {
                to: e.v,
                rev: pv as u32,
                cap: e.cap,
                cost: cost_i128,
            };
            edges[pv] = CostResEdge {
                to: e.u,
                rev: pu as u32,
                cap: 0,
                cost: -cost_i128,
            };
            if e.record {
                orig.push(CostOrigRef {
                    u: e.u,
                    v: e.v,
                    fwd_idx: pu as u32,
                    orig_cap: e.cap,
                });
            }
        }
        Self {
            n,
            offsets: counts,
            edges,
            orig,
            has_negative_cost,
        }
    }
}

fn collect_int_cost_edges(flow_net: &FlowNetwork) -> Result<Vec<RawCostEdge>, FlowError> {
    let mut out = Vec::with_capacity(flow_net.edges.len());
    for e in &flow_net.edges {
        let cap = e.int_cap.ok_or(FlowError::InvalidCapacity)?;
        if cap < 0 {
            return Err(FlowError::InvalidCapacity);
        }
        if e.undirected {
            out.push(RawCostEdge {
                u: e.u,
                v: e.v,
                cap,
                cost: e.cost,
                record: true,
            });
            out.push(RawCostEdge {
                u: e.v,
                v: e.u,
                cap,
                cost: e.cost,
                record: true,
            });
        } else {
            out.push(RawCostEdge {
                u: e.u,
                v: e.v,
                cap,
                cost: e.cost,
                record: true,
            });
        }
    }
    Ok(out)
}

/// All-source SPFA over `0..active_nodes` returning valid Johnson potentials `pi`
/// or `Err(FlowError::NegativeCycle)` if any positive-capacity negative-cost cycle
/// exists anywhere in the subgraph.
fn spfa_potentials(res: &CsrCostResidual, active_nodes: usize) -> Result<Vec<i128>, FlowError> {
    let n = res.n;
    let mut dist = vec![INF_I128; n];
    let mut in_queue = vec![false; n];
    let mut path_len = vec![0usize; n];
    let mut queue = std::collections::VecDeque::with_capacity(active_nodes);

    for i in 0..active_nodes {
        dist[i] = 0;
        in_queue[i] = true;
        queue.push_back(i);
    }

    while let Some(u) = queue.pop_front() {
        in_queue[u] = false;
        let du = dist[u];
        let lu = path_len[u];
        for e in &res.edges[res.offsets[u]..res.offsets[u + 1]] {
            if e.cap > 0 {
                let v = e.to as usize;
                if v >= active_nodes {
                    continue;
                }
                let nd = du.checked_add(e.cost).ok_or(FlowError::Overflow)?;
                if nd <= -INF_I128 || nd >= INF_I128 {
                    return Err(FlowError::Overflow);
                }
                if nd < dist[v] {
                    dist[v] = nd;
                    path_len[v] = lu + 1;
                    if path_len[v] >= active_nodes {
                        return Err(FlowError::NegativeCycle);
                    }
                    if !in_queue[v] {
                        in_queue[v] = true;
                        queue.push_back(v);
                    }
                }
            }
        }
    }

    Ok(dist)
}

fn run_ssp(
    res: &mut CsrCostResidual,
    source: usize,
    sink: usize,
    flow_limit: Option<i64>,
    mut pi: Vec<i128>,
) -> Result<MinCostFlowResult, FlowError> {
    let n = res.n;
    let mut dist = vec![INF_I128; n];
    let mut parent_node = vec![NONE_U32; n];
    let mut parent_edge = vec![NONE_USIZE; n];
    let mut heap: BinaryHeap<Reverse<(i128, u32)>> = BinaryHeap::with_capacity(n);

    let mut total_flow: i64 = 0;
    let mut total_cost: i128 = 0;

    loop {
        if let Some(limit) = flow_limit
            && total_flow >= limit
        {
            break;
        }

        dist.fill(INF_I128);
        parent_node.fill(NONE_U32);
        heap.clear();
        dist[source] = 0;
        heap.push(Reverse((0i128, source as u32)));

        while let Some(Reverse((d, u_u32))) = heap.pop() {
            let u = u_u32 as usize;
            if d != dist[u] {
                continue;
            }
            let pu = pi[u];
            let start = res.offsets[u];
            for (offset, &e) in res.edges[start..res.offsets[u + 1]].iter().enumerate() {
                let e_idx = start + offset;
                if e.cap > 0 {
                    let v = e.to as usize;
                    let rc = e
                        .cost
                        .checked_add(pu)
                        .and_then(|x| x.checked_sub(pi[v]))
                        .ok_or(FlowError::Overflow)?;
                    debug_assert!(rc >= 0, "negative reduced cost {rc} in Johnson Dijkstra");
                    let nd = d.checked_add(rc).ok_or(FlowError::Overflow)?;
                    if nd >= INF_I128 {
                        return Err(FlowError::Overflow);
                    }
                    if nd < dist[v] {
                        dist[v] = nd;
                        parent_node[v] = u_u32;
                        parent_edge[v] = e_idx;
                        heap.push(Reverse((nd, e.to)));
                    }
                }
            }
        }

        if dist[sink] >= INF_I128 {
            break;
        }

        for v in 0..n {
            if dist[v] < INF_I128 {
                pi[v] = pi[v].checked_add(dist[v]).ok_or(FlowError::Overflow)?;
            }
        }

        let mut push = flow_limit.map_or(i64::MAX, |limit| limit - total_flow);
        let mut cur = sink;
        while cur != source {
            let e_idx = parent_edge[cur];
            push = push.min(res.edges[e_idx].cap);
            cur = parent_node[cur] as usize;
        }

        cur = sink;
        while cur != source {
            let e_idx = parent_edge[cur];
            res.edges[e_idx].cap -= push;
            let rev = res.edges[e_idx].rev as usize;
            res.edges[rev].cap += push;
            cur = parent_node[cur] as usize;
        }

        total_flow = total_flow.checked_add(push).ok_or(FlowError::Overflow)?;
        let path_cost = pi[sink]
            .checked_sub(pi[source])
            .ok_or(FlowError::Overflow)?;
        let delta_cost = i128::from(push)
            .checked_mul(path_cost)
            .ok_or(FlowError::Overflow)?;
        total_cost = total_cost
            .checked_add(delta_cost)
            .ok_or(FlowError::Overflow)?;
    }

    let mut raw_flows = Vec::new();
    for o in &res.orig {
        let f = o.orig_cap - res.edges[o.fwd_idx as usize].cap;
        if f > 0 {
            raw_flows.push((o.u, o.v, f));
        }
    }
    let edge_flows = aggregate_flows_i64(raw_flows)?;

    Ok(MinCostFlowResult {
        flow: total_flow,
        cost: total_cost,
        edge_flows,
    })
}

/// Compute the minimum-cost maximum flow from `source` to `sink` using exact `i64`
/// capacities/costs and `i128` cost accumulation.
///
/// Uses Successive Shortest Augmenting Path with Dijkstra + Johnson potentials.
/// When negative-cost edges are present, all-source SPFA initializes Johnson
/// potentials and rejects **any** positive-capacity negative-cost cycle anywhere
/// in the network (whether reachable from `source` or not) with
/// `Err(FlowError::NegativeCycle)`. Returns `Err(FlowError::Overflow)` if flow,
/// cost, or potentials would overflow `i64`/`i128`.
pub fn min_cost_max_flow(
    flow_net: &FlowNetwork,
    source: u32,
    sink: u32,
) -> Result<MinCostFlowResult, FlowError> {
    validate_st(flow_net.nodes, source, sink)?;
    let raw = collect_int_cost_edges(flow_net)?;
    let mut res = CsrCostResidual::build(flow_net.nodes, &raw);
    let pi = if res.has_negative_cost {
        spfa_potentials(&res, flow_net.nodes)?
    } else {
        vec![0i128; flow_net.nodes]
    };
    run_ssp(&mut res, source as usize, sink as usize, None, pi)
}

/// Route exactly `target_flow` units from `source` to `sink` at minimum total cost.
///
/// Rejects **any** positive-capacity negative-cost cycle anywhere in the network
/// (reachable or unreachable from `source`) with `Err(FlowError::NegativeCycle)`,
/// returns `Err(FlowError::InfeasibleDemand)` if the network cannot carry
/// `target_flow`, and returns `Err(FlowError::Overflow)` on arithmetic overflow.
pub fn min_cost_flow(
    flow_net: &FlowNetwork,
    source: u32,
    sink: u32,
    target_flow: i64,
) -> Result<MinCostFlowResult, FlowError> {
    validate_st(flow_net.nodes, source, sink)?;
    if target_flow < 0 {
        return Err(FlowError::InvalidCapacity);
    }
    let raw = collect_int_cost_edges(flow_net)?;
    let mut res = CsrCostResidual::build(flow_net.nodes, &raw);
    let pi = if res.has_negative_cost {
        spfa_potentials(&res, flow_net.nodes)?
    } else {
        vec![0i128; flow_net.nodes]
    };
    if target_flow == 0 {
        return Ok(MinCostFlowResult {
            flow: 0,
            cost: 0,
            edge_flows: Vec::new(),
        });
    }
    let result = run_ssp(
        &mut res,
        source as usize,
        sink as usize,
        Some(target_flow),
        pi,
    )?;
    if result.flow < target_flow {
        return Err(FlowError::InfeasibleDemand);
    }
    Ok(result)
}

/// Compute a minimum-cost flow satisfying node demands (NetworkX convention:
/// `demand < 0` is supply, `demand > 0` is demand, and `sum(demands) == 0`).
///
/// Rejects negative-cost cycles with `Err(FlowError::NegativeCycle)`, unsatisfied
/// demands with `Err(FlowError::InfeasibleDemand)`, and arithmetic overflow with
/// `Err(FlowError::Overflow)`.
pub fn min_cost_flow_with_demands(
    flow_net: &FlowNetwork,
    demands: &[i64],
) -> Result<MinCostFlowResult, FlowError> {
    let n = flow_net.nodes;
    if demands.len() != n {
        return Err(FlowError::InfeasibleDemand);
    }

    let mut balance: i128 = 0;
    let mut total_supply: i128 = 0;
    for &d in demands {
        balance += i128::from(d);
        if d < 0 {
            total_supply += -i128::from(d);
        }
    }
    if balance != 0 || total_supply > i128::from(i64::MAX) {
        return Err(FlowError::InfeasibleDemand);
    }
    let total_supply = total_supply as i64;

    let mut raw = collect_int_cost_edges(flow_net)?;
    let super_source = n as u32;
    let super_sink = (n + 1) as u32;
    for (i, &d) in demands.iter().enumerate() {
        if d < 0 {
            raw.push(RawCostEdge {
                u: super_source,
                v: i as u32,
                cap: -d,
                cost: 0,
                record: false,
            });
        } else if d > 0 {
            raw.push(RawCostEdge {
                u: i as u32,
                v: super_sink,
                cap: d,
                cost: 0,
                record: false,
            });
        }
    }

    let mut res = CsrCostResidual::build(n + 2, &raw);
    let pi = if res.has_negative_cost {
        let mut p = spfa_potentials(&res, n)?;
        let min_p = p[..n].iter().copied().min().unwrap_or(0);
        // All-source SPFA starts at 0 and only relaxes downward, so p[0..n] <= 0.
        // Setting pi[S] = 0 and pi[T] = min_p guarantees reduced cost >= 0 on all S->u and u->T edges.
        p[n] = 0;
        p[n + 1] = min_p;
        p
    } else {
        vec![0i128; n + 2]
    };

    if total_supply == 0 {
        return Ok(MinCostFlowResult {
            flow: 0,
            cost: 0,
            edge_flows: Vec::new(),
        });
    }

    let result = run_ssp(&mut res, n, n + 1, Some(total_supply), pi)?;
    if result.flow < total_supply {
        return Err(FlowError::InfeasibleDemand);
    }
    Ok(result)
}
