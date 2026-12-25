//! Budget-bounded Rayon parallelism for unweighted sampled-source betweenness.
//!
//! Each worker reuses a contiguous 24-byte-per-node [`TraversalScratch`] buffer
//! (`distance: u32`, `order: u32`, `sigma: f64`, `dependency: f64`) across
//! batches without storing predecessor lists. Backward accumulation scans
//! neighbours directly and checks `distance[v] == distance[w] - 1`.
//!
//! Workers compute pivot dependencies in parallel batches and merge them into
//! the output sequentially in the exact input order of `sources`, preserving
//! bit-for-bit invariance across Rayon thread counts, effective worker counts,
//! and valid memory budgets, matching [`crate::centrality::betweenness_sampled`] and
//! unit-cost [`crate::centrality::betweenness_sampled_by_distance`].

use crate::centrality::{
    Error,
    sampled::{
        SCRATCH_BYTES_PER_NODE, TraversalScratch, fast_path, normalize_scores, validate_sources,
    },
};
use crate::Network;
use rayon::prelude::*;

/// Parallel unweighted sampled-source betweenness for networks with `Sync`
/// payloads.
///
/// Kept separate from [`crate::centrality::Centrality`] so serial centrality methods remain
/// available for networks with non-`Sync` node or edge payloads.
pub trait ParallelCentrality {
    /// See [`betweenness_sampled_parallel`].
    fn betweenness_sampled_parallel(
        &self,
        sources: &[u32],
        scratch_bytes: usize,
    ) -> Result<Vec<f64>, Error>;
}

impl<N: Sync, E: Sync> ParallelCentrality for Network<N, E> {
    fn betweenness_sampled_parallel(
        &self,
        sources: &[u32],
        scratch_bytes: usize,
    ) -> Result<Vec<f64>, Error> {
        betweenness_sampled_parallel(self, sources, scratch_bytes)
    }
}

/// Estimate normalized interior-node betweenness from distinct source IDs
/// using bounded parallel traversal scratch.
///
/// # Determinism and worker-count invariance
///
/// Results are bit-for-bit identical to [`crate::centrality::betweenness_sampled`] (and
/// unit-cost [`crate::centrality::betweenness_sampled_by_distance`]) across all Rayon
/// thread counts, effective worker counts, and valid `scratch_bytes` budgets.
/// Each pivot runs in canonical CSR/BFS order inside a worker's private scratch
/// and is merged into the output sequentially in the exact input order of
/// `sources`, so floating-point addition order does not depend on worker count
/// or Rayon scheduling.
///
/// # Scratch budget accounting
///
/// `scratch_bytes` bounds the logical element-byte capacity of the per-worker
/// Brandes traversal buffers allocated across all active workers:
/// `worker_count * 24 * n <= scratch_bytes`, where each worker holds exact
/// pre-sized buffers for `distance` (`u32`), `order` (`u32`), `sigma` (`f64`),
/// and `dependency` (`f64`) that are reused across batches without
/// reallocation. The effective worker count is bounded by
/// `min(rayon::current_num_threads(), active_sources, scratch_bytes / (24 * n))`.
///
/// The minimum single-worker budget (`24 * n` bytes) is checked immediately
/// after source validation and **before** cheap early-exit paths (edgeless
/// graphs, `n <= 2`, the `O(n)` forest shortcut, and all-isolated pivots), so
/// malformed budgets always fail early with [`Error::InvalidParameter`]
/// regardless of graph topology.
///
/// The following are intentionally **excluded** from `scratch_bytes`:
/// - Shared read-only and output structures: the input [`Network`], the output
///   `Vec<f64>` (`8 * n` bytes), and the shared source membership mask
///   (`Vec<bool>`, `n` bytes).
/// - Small `O(worker_count)` control metadata (worker headers, the reusable
///   batch ID slice, and Rayon pool/task overhead).
/// - Temporary `O(n)` tree arrays inside the linear-time forest shortcut when
///   `g` is a forest.
/// - Allocator and OS overhead (size-class rounding, alignment, fragmentation,
///   and virtual-memory/RSS page granularity); `scratch_bytes` tracks requested
///   logical buffer bytes rather than allocator RSS.
pub fn betweenness_sampled_parallel<N: Sync, E: Sync>(
    g: &Network<N, E>,
    sources: &[u32],
    scratch_bytes: usize,
) -> Result<Vec<f64>, Error> {
    let n = g.node_count();
    let sampled = validate_sources(n, sources)?;
    let max_by_memory = max_workers_for_budget(n, scratch_bytes)?;

    if let Some(scores) = fast_path(g, &sampled, sources.len()) {
        return Ok(scores);
    }

    let active_sources = sources
        .iter()
        .filter(|&&s| g.degree_of(s) != Some(0))
        .count();
    if active_sources == 0 {
        return Ok(vec![0.0; n]);
    }

    let worker_count = plan_workers(
        active_sources,
        rayon::current_num_threads().max(1),
        max_by_memory,
    );
    let mut scores = vec![0.0; n];

    if worker_count == 1 {
        let mut scratch = TraversalScratch::new(n);
        for &s in sources {
            if g.degree_of(s) == Some(0) {
                continue;
            }
            scratch.accumulate_source(g, s, &mut scores)?;
        }
        normalize_scores(&mut scores, &sampled, sources.len())?;
        return Ok(scores);
    }

    let mut workers: Vec<TraversalScratch> = (0..worker_count)
        .map(|_| TraversalScratch::new(n))
        .collect();
    let mut batch = Vec::with_capacity(worker_count);

    let mut cursor = 0;
    while cursor < sources.len() {
        batch.clear();
        while batch.len() < worker_count && cursor < sources.len() {
            let s = sources[cursor];
            cursor += 1;
            if g.degree_of(s) != Some(0) {
                batch.push(s);
            }
        }
        if batch.is_empty() {
            break;
        }

        if batch.len() == 1 {
            workers[0].accumulate_source(g, batch[0], &mut scores)?;
            continue;
        }

        workers[..batch.len()]
            .par_iter_mut()
            .zip(batch.par_iter())
            .with_max_len(1)
            .for_each(|(worker, &s)| worker.compute_source(g, s));

        // Merge in input order so floating-point additions stay worker-count invariant.
        for worker in &mut workers[..batch.len()] {
            worker.merge_into(&mut scores)?;
        }
    }

    normalize_scores(&mut scores, &sampled, sources.len())?;
    Ok(scores)
}

fn max_workers_for_budget(n: usize, scratch_bytes: usize) -> Result<usize, Error> {
    let per_worker = n
        .checked_mul(SCRATCH_BYTES_PER_NODE)
        .ok_or(Error::InvalidParameter(
            "scratch budget cannot fit a single worker",
        ))?;
    if per_worker == 0 || scratch_bytes < per_worker {
        return Err(Error::InvalidParameter(
            "scratch budget cannot fit a single worker",
        ));
    }
    Ok(scratch_bytes / per_worker)
}

fn plan_workers(active_sources: usize, pool_threads: usize, max_by_memory: usize) -> usize {
    pool_threads.min(active_sources).min(max_by_memory).max(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn worker_budget_clamps_by_memory_pool_and_sources() {
        assert_eq!(SCRATCH_BYTES_PER_NODE, 24);
        assert!(max_workers_for_budget(10, 0).is_err());
        assert!(max_workers_for_budget(10, 239).is_err());
        assert_eq!(max_workers_for_budget(10, 240), Ok(1));
        assert_eq!(max_workers_for_budget(10, 479), Ok(1));
        assert_eq!(max_workers_for_budget(10, 480), Ok(2));
        assert!(max_workers_for_budget(usize::MAX / 2, usize::MAX).is_err());

        assert_eq!(plan_workers(10, 8, 2), 2);
        assert_eq!(plan_workers(3, 8, 16), 3);
        assert_eq!(plan_workers(10, 4, 16), 4);
        assert_eq!(plan_workers(1, 1, 1), 1);
    }
}
