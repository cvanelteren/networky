//! Unweighted node betweenness drivers (serial, parallel, and sampled).

use super::node_scratch::{CachedParent, NodeBrandesScratch, detect_pendants};
use super::{BetweennessOptions, BrandesDist, UNVISITED, component_sizes};
use crate::centrality::{Error, distance::membership};
use crate::{CompactAdj, Network};

#[cfg(feature = "parallel")]
#[derive(Clone, Copy)]
enum NodeBatchStep {
    Direct { worker: usize },
    FromWorkerParent { source: u32, parent: u32, worker: usize },
    FromCache { source: u32, parent: u32 },
}

#[cfg(feature = "parallel")]
fn run_nodes_parallel<D: BrandesDist + Send, const ENDPOINTS: bool>(
    adj: &CompactAdj<'_>,
    comp_sizes: &[u32],
    worker_count: usize,
    scores: &mut [f64],
) -> Result<(), Error> {
    use rayon::prelude::*;

    let n = adj.node_count();
    let (pendant_parent, mut uses_left, total_pendants) = detect_pendants(adj, comp_sizes);
    let mut workers: Vec<NodeBrandesScratch<D>> = (0..worker_count)
        .map(|_| NodeBrandesScratch::<D>::new(n))
        .collect();

    if total_pendants == 0 {
        let mut batch = Vec::with_capacity(worker_count);
        let mut cursor = 0usize;
        while cursor < n {
            batch.clear();
            while batch.len() < worker_count && cursor < n {
                let s = cursor;
                cursor += 1;
                let csize = comp_sizes[s];
                if csize > 2 || (ENDPOINTS && csize == 2) {
                    batch.push(s as u32);
                }
            }
            if batch.is_empty() {
                break;
            }
            workers[..batch.len()]
                .par_iter_mut()
                .zip(batch.par_iter())
                .with_max_len(1)
                .for_each(|(w, &s)| {
                    w.run_source::<false, ENDPOINTS>(
                        adj,
                        s,
                        comp_sizes[s as usize] as usize,
                        None,
                    )
                });
            for w in &mut workers[..batch.len()] {
                w.merge_into::<ENDPOINTS>(scores)?;
            }
        }
        return Ok(());
    }

    let max_cached = (64 * 1024 * 1024 / (n * 16).max(1)).max(1);
    let mut cache: Vec<Option<CachedParent>> = (0..n).map(|_| None).collect();
    let mut in_batch_worker = vec![UNVISITED; n];
    let mut batch_parents = Vec::with_capacity(worker_count);
    let mut jobs = Vec::with_capacity(worker_count);
    let mut steps = Vec::with_capacity(worker_count * 2);
    let mut active_cached = 0usize;
    let mut cursor = 0usize;

    while cursor < n {
        jobs.clear();
        steps.clear();
        batch_parents.clear();

        while cursor < n {
            let s = cursor;
            let csize = comp_sizes[s];
            if !(csize > 2 || (ENDPOINTS && csize == 2)) {
                cursor += 1;
                continue;
            }
            let s_u32 = s as u32;
            let p_parent = pendant_parent[s];
            if p_parent == UNVISITED {
                // Non-pendant node (may itself be a parent of pendants).
                if cache[s].is_some() {
                    steps.push(NodeBatchStep::FromCache {
                        source: s_u32,
                        parent: s_u32,
                    });
                    cursor += 1;
                } else if in_batch_worker[s] != UNVISITED {
                    steps.push(NodeBatchStep::FromWorkerParent {
                        source: s_u32,
                        parent: s_u32,
                        worker: in_batch_worker[s] as usize,
                    });
                    cursor += 1;
                } else {
                    if jobs.len() == worker_count {
                        break;
                    }
                    let w = jobs.len();
                    jobs.push(s_u32);
                    if uses_left[s] > 1 && active_cached < max_cached {
                        in_batch_worker[s] = w as u32;
                        batch_parents.push(s);
                        active_cached += 1;
                        steps.push(NodeBatchStep::FromWorkerParent {
                            source: s_u32,
                            parent: s_u32,
                            worker: w,
                        });
                    } else {
                        steps.push(NodeBatchStep::Direct { worker: w });
                    }
                    cursor += 1;
                }
            } else {
                // Degree-1 pendant with parent `q = p_parent`.
                let q = p_parent as usize;
                if cache[q].is_some() {
                    steps.push(NodeBatchStep::FromCache {
                        source: s_u32,
                        parent: p_parent,
                    });
                    cursor += 1;
                } else if in_batch_worker[q] != UNVISITED {
                    steps.push(NodeBatchStep::FromWorkerParent {
                        source: s_u32,
                        parent: p_parent,
                        worker: in_batch_worker[q] as usize,
                    });
                    cursor += 1;
                } else {
                    if jobs.len() == worker_count {
                        break;
                    }
                    let w = jobs.len();
                    if uses_left[q] > 1 && active_cached < max_cached {
                        jobs.push(p_parent);
                        in_batch_worker[q] = w as u32;
                        batch_parents.push(q);
                        active_cached += 1;
                        steps.push(NodeBatchStep::FromWorkerParent {
                            source: s_u32,
                            parent: p_parent,
                            worker: w,
                        });
                    } else {
                        jobs.push(s_u32);
                        steps.push(NodeBatchStep::Direct { worker: w });
                    }
                    cursor += 1;
                }
            }
        }

        if steps.is_empty() {
            break;
        }

        if !jobs.is_empty() {
            workers[..jobs.len()]
                .par_iter_mut()
                .zip(jobs.par_iter())
                .with_max_len(1)
                .for_each(|(w, &src)| {
                    w.run_source::<false, ENDPOINTS>(
                        adj,
                        src,
                        comp_sizes[src as usize] as usize,
                        None,
                    )
                });
        }

        for &step in &steps {
            match step {
                NodeBatchStep::Direct { worker } => {
                    let src = workers[worker].order[0] as usize;
                    workers[worker].merge_into::<ENDPOINTS>(scores)?;
                    let owner = if pendant_parent[src] != UNVISITED {
                        pendant_parent[src] as usize
                    } else {
                        src
                    };
                    if uses_left[owner] > 0 {
                        uses_left[owner] -= 1;
                    }
                }
                NodeBatchStep::FromWorkerParent {
                    source,
                    parent,
                    worker,
                } => {
                    let q = parent as usize;
                    if cache[q].is_none() {
                        let cached = workers[worker].extract_cached_parent::<ENDPOINTS>(adj)?;
                        cache[q] = Some(cached);
                    }
                    let cached = cache[q].as_ref().unwrap();
                    if source == parent {
                        cached.merge_parent::<ENDPOINTS>(parent, scores);
                    } else {
                        cached.merge_pendant::<ENDPOINTS>(source, parent, scores);
                    }
                    uses_left[q] -= 1;
                    if uses_left[q] == 0 {
                        cache[q] = None;
                        active_cached -= 1;
                    }
                }
                NodeBatchStep::FromCache { source, parent } => {
                    let q = parent as usize;
                    let cached = cache[q].as_ref().unwrap();
                    if source == parent {
                        cached.merge_parent::<ENDPOINTS>(parent, scores);
                    } else {
                        cached.merge_pendant::<ENDPOINTS>(source, parent, scores);
                    }
                    uses_left[q] -= 1;
                    if uses_left[q] == 0 {
                        cache[q] = None;
                        active_cached -= 1;
                    }
                }
            }
        }

        for &q in &batch_parents {
            in_batch_worker[q] = UNVISITED;
        }
    }

    Ok(())
}

fn run_nodes_serial_all<D: BrandesDist, const ENDPOINTS: bool>(
    adj: &CompactAdj<'_>,
    comp_sizes: &[u32],
    scores: &mut [f64],
) -> Result<(), Error> {
    let n = adj.node_count();
    let (pendant_parent, mut uses_left, total_pendants) = detect_pendants(adj, comp_sizes);
    let mut scratch = NodeBrandesScratch::<D>::new(n);

    if total_pendants == 0 {
        for (s, &csize_u32) in comp_sizes.iter().enumerate() {
            let csize = csize_u32 as usize;
            if csize <= 2 && !(ENDPOINTS && csize == 2) {
                continue;
            }
            scratch.run_source::<true, ENDPOINTS>(adj, s as u32, csize, Some(scores));
            if scratch.overflow {
                return Err(Error::Overflow);
            }
        }
        return Ok(());
    }

    let max_cached = (64 * 1024 * 1024 / (n * 16).max(1)).max(1);
    let mut cache: Vec<Option<CachedParent>> = (0..n).map(|_| None).collect();
    let mut active_cached = 0usize;

    for s in 0..n {
        let csize = comp_sizes[s] as usize;
        if csize <= 2 && !(ENDPOINTS && csize == 2) {
            continue;
        }
        let s_u32 = s as u32;
        let p_parent = pendant_parent[s];
        if p_parent == UNVISITED {
            if let Some(cached) = cache[s].as_ref() {
                cached.merge_parent::<ENDPOINTS>(s_u32, scores);
                uses_left[s] -= 1;
                if uses_left[s] == 0 {
                    cache[s] = None;
                    active_cached -= 1;
                }
            } else if uses_left[s] > 1 && active_cached < max_cached {
                scratch.run_source::<false, ENDPOINTS>(adj, s_u32, csize, None);
                let cached = scratch.extract_cached_parent::<ENDPOINTS>(adj)?;
                cached.merge_parent::<ENDPOINTS>(s_u32, scores);
                uses_left[s] -= 1;
                if uses_left[s] > 0 {
                    cache[s] = Some(cached);
                    active_cached += 1;
                }
            } else {
                scratch.run_source::<true, ENDPOINTS>(adj, s_u32, csize, Some(scores));
                if scratch.overflow {
                    return Err(Error::Overflow);
                }
                if uses_left[s] > 0 {
                    uses_left[s] -= 1;
                }
            }
        } else {
            let q = p_parent as usize;
            if let Some(cached) = cache[q].as_ref() {
                cached.merge_pendant::<ENDPOINTS>(s_u32, p_parent, scores);
                uses_left[q] -= 1;
                if uses_left[q] == 0 {
                    cache[q] = None;
                    active_cached -= 1;
                }
            } else if uses_left[q] > 1 && active_cached < max_cached {
                scratch.run_source::<false, ENDPOINTS>(adj, p_parent, csize, None);
                let cached = scratch.extract_cached_parent::<ENDPOINTS>(adj)?;
                cached.merge_pendant::<ENDPOINTS>(s_u32, p_parent, scores);
                uses_left[q] -= 1;
                if uses_left[q] > 0 {
                    cache[q] = Some(cached);
                    active_cached += 1;
                }
            } else {
                scratch.run_source::<true, ENDPOINTS>(adj, s_u32, csize, Some(scores));
                if scratch.overflow {
                    return Err(Error::Overflow);
                }
                if uses_left[q] > 0 {
                    uses_left[q] -= 1;
                }
            }
        }
    }
    Ok(())
}

pub(super) fn betweenness_nodes_unweighted<N, E>(
    g: &Network<N, E>,
    options: BetweennessOptions,
    sources: Option<&[u32]>,
) -> Result<Vec<f64>, Error> {
    let n = g.node_count();
    let sampled = if let Some(ids) = sources {
        if ids.len() < 2 {
            return Err(Error::InvalidParameter("need at least two sampled nodes"));
        }
        Some(membership(n, ids)?)
    } else {
        None
    };

    if g.edge_count() < n {
        use crate::centrality::forest::{Score, scores};
        let kind = match (&sampled, sources) {
            (Some(mask), Some(ids)) => Score::Sampled {
                sources: mask,
                count: ids.len(),
            },
            _ => Score::Nodes {
                normalized: options.normalized,
                endpoints: options.endpoints,
            },
        };
        if let Some(result) = scores(g, kind) {
            return Ok(result);
        }
    }

    let mut scores = vec![0.0; n];
    if g.edge_count() == 0 || (!options.endpoints && n <= 2) {
        return Ok(scores);
    }

    let adj = g.compact_adj();
    let comp_sizes = component_sizes(&adj);
    let source_count = sources.map_or(n, <[u32]>::len);

    if let Some(ids) = sources {
        fn run_sampled<D: BrandesDist>(
            adj: &CompactAdj<'_>,
            comp_sizes: &[u32],
            ids: &[u32],
            endpoints: bool,
            scores: &mut [f64],
        ) -> Result<(), Error> {
            let mut scratch = NodeBrandesScratch::<D>::new(adj.node_count());
            if endpoints {
                for &s in ids {
                    let csize = comp_sizes[s as usize] as usize;
                    if csize <= 1 {
                        continue;
                    }
                    scratch.run_source::<true, true>(adj, s, csize, Some(scores));
                    if scratch.overflow {
                        return Err(Error::Overflow);
                    }
                }
            } else {
                for &s in ids {
                    let csize = comp_sizes[s as usize] as usize;
                    if csize <= 2 {
                        continue;
                    }
                    scratch.run_source::<true, false>(adj, s, csize, Some(scores));
                    if scratch.overflow {
                        return Err(Error::Overflow);
                    }
                }
            }
            Ok(())
        }
        if n <= u16::MAX as usize {
            run_sampled::<u16>(&adj, &comp_sizes, ids, options.endpoints, &mut scores)?;
        } else {
            run_sampled::<u32>(&adj, &comp_sizes, ids, options.endpoints, &mut scores)?;
        }
        return finish_node_scores(scores, options, sampled.as_deref(), source_count);
    }

    #[cfg(feature = "parallel")]
    if n >= 256 && rayon::current_num_threads() > 1 {
        let threads = rayon::current_num_threads().max(1);
        let max_by_mem = (256 * 1024 * 1024 / (n * 32).max(1)).max(1);
        let worker_count = threads.min(n).min(max_by_mem).max(1);
        if worker_count > 1 {
            if n <= u16::MAX as usize {
                if options.endpoints {
                    run_nodes_parallel::<u16, true>(&adj, &comp_sizes, worker_count, &mut scores)?;
                } else {
                    run_nodes_parallel::<u16, false>(&adj, &comp_sizes, worker_count, &mut scores)?;
                }
            } else if options.endpoints {
                run_nodes_parallel::<u32, true>(&adj, &comp_sizes, worker_count, &mut scores)?;
            } else {
                run_nodes_parallel::<u32, false>(&adj, &comp_sizes, worker_count, &mut scores)?;
            }
            return finish_node_scores(scores, options, sampled.as_deref(), source_count);
        }
    }

    if n <= u16::MAX as usize {
        if options.endpoints {
            run_nodes_serial_all::<u16, true>(&adj, &comp_sizes, &mut scores)?;
        } else {
            run_nodes_serial_all::<u16, false>(&adj, &comp_sizes, &mut scores)?;
        }
    } else if options.endpoints {
        run_nodes_serial_all::<u32, true>(&adj, &comp_sizes, &mut scores)?;
    } else {
        run_nodes_serial_all::<u32, false>(&adj, &comp_sizes, &mut scores)?;
    }

    finish_node_scores(scores, options, sampled.as_deref(), source_count)
}

fn finish_node_scores(
    mut scores: Vec<f64>,
    options: BetweennessOptions,
    sampled: Option<&[bool]>,
    source_count: usize,
) -> Result<Vec<f64>, Error> {
    let n = scores.len();
    let divisor = if !options.normalized {
        2.0
    } else if options.endpoints {
        n as f64 * (n - 1) as f64
    } else if n <= 2 {
        1.0
    } else {
        (n - 1) as f64 * (n - 2) as f64
    };
    for (v, value) in scores.iter_mut().enumerate() {
        let denominator = sampled.map_or(divisor, |in_sample| {
            (source_count - usize::from(in_sample[v])) as f64 * (n - 2) as f64
        });
        *value /= denominator;
        if !value.is_finite() {
            return Err(Error::Overflow);
        }
    }
    Ok(scores)
}
