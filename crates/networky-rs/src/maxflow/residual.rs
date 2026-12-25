//! Flat CSR residual graphs (exact `i64` and normalized `f64`) and shared flow/cut extraction.

use super::*;

// ============================================================================
// Flat CSR Residual Graphs (exact i64 and f64)
// ============================================================================

#[derive(Clone, Copy)]
pub(super) struct ResEdgeF64 {
    pub(super) to: u32,
    pub(super) rev: u32,
    pub(super) cap: f64,
}

#[derive(Clone, Copy)]
pub(super) struct ResEdgeI64 {
    pub(super) to: u32,
    pub(super) rev: u32,
    pub(super) cap: i64,
}

/// Reference to an original edge's forward slot in the flat CSR residual graph.
#[derive(Clone, Copy)]
pub(super) struct OrigEdgeRef {
    pub(super) u: u32,
    pub(super) v: u32,
    pub(super) fwd_idx: u32,
    pub(super) orig_cap_f64: f64,
    pub(super) orig_cap_i64: i64,
    pub(super) undirected: bool,
}

/// Compute a bit-exact power-of-two capacity scale `(scale, Some(inv_scale))`
/// for normal `max_cap`, or `(max_cap, None)` for subnormal `max_cap`, so
/// normalized capacities have maximum in `[1.0, 4.0)` with zero mantissa loss.
#[inline]
pub(super) fn normalize_scale(max_cap: f64) -> (f64, Option<f64>) {
    if max_cap <= 0.0 || !max_cap.is_finite() {
        return (1.0, Some(1.0));
    }
    if max_cap < f64::MIN_POSITIVE {
        return (max_cap, None);
    }
    let raw_exp = ((max_cap.to_bits() >> 52) & 0x7ff) as i32 - 1023;
    let exp = raw_exp.clamp(-1022, 1022);
    let scale = f64::from_bits(((exp + 1023) as u64) << 52);
    let inv_scale = f64::from_bits(((-exp + 1023) as u64) << 52);
    (scale, Some(inv_scale))
}

pub(super) struct CsrResidualF64 {
    pub(super) n: usize,
    pub(super) scale: f64,
    pub(super) offsets: Vec<usize>,
    pub(super) edges: Vec<ResEdgeF64>,
    pub(super) orig: Vec<OrigEdgeRef>,
}

impl CsrResidualF64 {
    pub(super) fn from_flow_network(flow_net: &FlowNetwork) -> Self {
        let n = flow_net.nodes;
        let mut counts = vec![0usize; n + 1];
        let mut active = 0usize;
        let mut max_cap = 0.0f64;
        for e in &flow_net.edges {
            if e.u == e.v || e.cap <= 0.0 {
                continue;
            }
            if e.cap > max_cap {
                max_cap = e.cap;
            }
            counts[e.u as usize + 1] += 1;
            counts[e.v as usize + 1] += 1;
            active += 1;
        }
        let (scale, inv_scale) = normalize_scale(max_cap);
        for i in 1..=n {
            counts[i] += counts[i - 1];
        }
        let mut cursor = counts[..n].to_vec();
        let mut edges = vec![
            ResEdgeF64 {
                to: 0,
                rev: 0,
                cap: 0.0
            };
            active * 2
        ];
        let mut orig = Vec::with_capacity(active);
        for e in &flow_net.edges {
            if e.u == e.v || e.cap <= 0.0 {
                continue;
            }
            let norm_cap = match inv_scale {
                Some(inv) => e.cap * inv,
                None => e.cap / scale,
            };
            let pu = cursor[e.u as usize];
            let pv = cursor[e.v as usize];
            cursor[e.u as usize] = pu + 1;
            cursor[e.v as usize] = pv + 1;
            edges[pu] = ResEdgeF64 {
                to: e.v,
                rev: pv as u32,
                cap: norm_cap,
            };
            edges[pv] = ResEdgeF64 {
                to: e.u,
                rev: pu as u32,
                cap: if e.undirected { norm_cap } else { 0.0 },
            };
            orig.push(OrigEdgeRef {
                u: e.u,
                v: e.v,
                fwd_idx: pu as u32,
                orig_cap_f64: norm_cap,
                orig_cap_i64: 0,
                undirected: e.undirected,
            });
        }
        Self {
            n,
            scale,
            offsets: counts,
            edges,
            orig,
        }
    }

    pub(super) fn extract_result(&self, source: u32, norm_value: f64, queue: &mut Vec<u32>) -> MaxFlowResult {
        let mut raw_flows: Vec<(u32, u32, f64)> = Vec::new();
        for o in &self.orig {
            let rem = self.edges[o.fwd_idx as usize].cap;
            let f = o.orig_cap_f64 - rem;
            if f > NORM_EPS {
                raw_flows.push((o.u, o.v, f * self.scale));
            } else if o.undirected && f < -NORM_EPS {
                raw_flows.push((o.v, o.u, (-f) * self.scale));
            }
        }
        let flows = aggregate_flows_f64(raw_flows);
        let (source_side, sink_side) = residual_cut_f64(self, source, queue);
        MaxFlowResult {
            value: norm_value * self.scale,
            flows,
            source_side,
            sink_side,
        }
    }
}

pub(super) struct CsrResidualI64 {
    pub(super) n: usize,
    pub(super) offsets: Vec<usize>,
    pub(super) edges: Vec<ResEdgeI64>,
    pub(super) orig: Vec<OrigEdgeRef>,
}

impl CsrResidualI64 {
    pub(super) fn try_from_flow_network(flow_net: &FlowNetwork) -> Option<Self> {
        let n = flow_net.nodes;
        let mut total_cap: i128 = 0;
        let mut counts = vec![0usize; n + 1];
        let mut active = 0usize;
        for e in &flow_net.edges {
            let c = e.int_cap?;
            if e.u == e.v || c == 0 {
                continue;
            }
            total_cap = total_cap.checked_add(i128::from(c) * 2)?;
            if total_cap > i128::from(i64::MAX / 2) {
                return None;
            }
            counts[e.u as usize + 1] += 1;
            counts[e.v as usize + 1] += 1;
            active += 1;
        }
        for i in 1..=n {
            counts[i] += counts[i - 1];
        }
        let mut cursor = counts[..n].to_vec();
        let mut edges = vec![
            ResEdgeI64 {
                to: 0,
                rev: 0,
                cap: 0
            };
            active * 2
        ];
        let mut orig = Vec::with_capacity(active);
        for e in &flow_net.edges {
            let c = e.int_cap?;
            if e.u == e.v || c == 0 {
                continue;
            }
            let pu = cursor[e.u as usize];
            let pv = cursor[e.v as usize];
            cursor[e.u as usize] = pu + 1;
            cursor[e.v as usize] = pv + 1;
            edges[pu] = ResEdgeI64 {
                to: e.v,
                rev: pv as u32,
                cap: c,
            };
            edges[pv] = ResEdgeI64 {
                to: e.u,
                rev: pu as u32,
                cap: if e.undirected { c } else { 0 },
            };
            orig.push(OrigEdgeRef {
                u: e.u,
                v: e.v,
                fwd_idx: pu as u32,
                orig_cap_f64: c as f64,
                orig_cap_i64: c,
                undirected: e.undirected,
            });
        }
        Some(Self {
            n,
            offsets: counts,
            edges,
            orig,
        })
    }

    pub(super) fn extract_result(&self, source: u32, value: i64, queue: &mut Vec<u32>) -> MaxFlowResult {
        let mut raw_flows: Vec<(u32, u32, f64)> = Vec::new();
        for o in &self.orig {
            let rem = self.edges[o.fwd_idx as usize].cap;
            let f = o.orig_cap_i64 - rem;
            if f > 0 {
                raw_flows.push((o.u, o.v, f as f64));
            } else if o.undirected && f < 0 {
                raw_flows.push((o.v, o.u, (-f) as f64));
            }
        }
        let flows = aggregate_flows_f64(raw_flows);
        let (source_side, sink_side) = residual_cut_i64(self, source, queue);
        MaxFlowResult {
            value: value as f64,
            flows,
            source_side,
            sink_side,
        }
    }
}

pub(super) fn aggregate_flows_f64(mut raw: Vec<(u32, u32, f64)>) -> Vec<(u32, u32, f64)> {
    if raw.is_empty() {
        return raw;
    }
    raw.sort_unstable_by_key(|&(u, v, _)| (u, v));
    let mut out: Vec<(u32, u32, f64)> = Vec::with_capacity(raw.len());
    for (u, v, f) in raw {
        if let Some(last) = out.last_mut()
            && last.0 == u
            && last.1 == v
        {
            last.2 += f;
        } else {
            out.push((u, v, f));
        }
    }
    out.retain(|&(_, _, f)| f > 0.0);
    out
}

pub(super) fn aggregate_flows_i64(mut raw: Vec<(u32, u32, i64)>) -> Result<Vec<(u32, u32, i64)>, FlowError> {
    if raw.is_empty() {
        return Ok(raw);
    }
    raw.sort_unstable_by_key(|&(u, v, _)| (u, v));
    let mut out: Vec<(u32, u32, i64)> = Vec::with_capacity(raw.len());
    for (u, v, f) in raw {
        if let Some(last) = out.last_mut()
            && last.0 == u
            && last.1 == v
        {
            last.2 = last.2.checked_add(f).ok_or(FlowError::Overflow)?;
        } else {
            out.push((u, v, f));
        }
    }
    out.retain(|&(_, _, f)| f > 0);
    Ok(out)
}

pub(super) fn residual_cut_f64(
    res: &CsrResidualF64,
    source: u32,
    queue: &mut Vec<u32>,
) -> (Vec<u32>, Vec<u32>) {
    let n = res.n;
    let mut reachable = vec![false; n];
    queue.clear();
    reachable[source as usize] = true;
    queue.push(source);
    let mut head = 0;
    while head < queue.len() {
        let u = queue[head] as usize;
        head += 1;
        for e in &res.edges[res.offsets[u]..res.offsets[u + 1]] {
            if e.cap > NORM_EPS {
                let v = e.to as usize;
                if !reachable[v] {
                    reachable[v] = true;
                    queue.push(e.to);
                }
            }
        }
    }
    let mut source_side = Vec::new();
    let mut sink_side = Vec::new();
    for (i, &in_s) in reachable.iter().enumerate() {
        if in_s {
            source_side.push(i as u32);
        } else {
            sink_side.push(i as u32);
        }
    }
    (source_side, sink_side)
}

pub(super) fn residual_cut_i64(
    res: &CsrResidualI64,
    source: u32,
    queue: &mut Vec<u32>,
) -> (Vec<u32>, Vec<u32>) {
    let n = res.n;
    let mut reachable = vec![false; n];
    queue.clear();
    reachable[source as usize] = true;
    queue.push(source);
    let mut head = 0;
    while head < queue.len() {
        let u = queue[head] as usize;
        head += 1;
        for e in &res.edges[res.offsets[u]..res.offsets[u + 1]] {
            if e.cap > 0 {
                let v = e.to as usize;
                if !reachable[v] {
                    reachable[v] = true;
                    queue.push(e.to);
                }
            }
        }
    }
    let mut source_side = Vec::new();
    let mut sink_side = Vec::new();
    for (i, &in_s) in reachable.iter().enumerate() {
        if in_s {
            source_side.push(i as u32);
        } else {
            sink_side.push(i as u32);
        }
    }
    (source_side, sink_side)
}
