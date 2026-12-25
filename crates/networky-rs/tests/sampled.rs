use networky::{Generator, Network, generate};
use networky::{Centrality, Error};
use std::rc::Rc;

fn assert_bit_identical(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "node {i}: {a:?} ({:#018x}) != {b:?} ({:#018x})",
            a.to_bits(),
            b.to_bits()
        );
    }
}

fn build_above_2_pow_53_graph(min_nodes: u32) -> (Network, Vec<u32>) {
    // 38 layers of 3 nodes -> 3^37 (~4.5e17 > 2^53) shortest paths from start to end,
    // plus asymmetric chords so sigma sums suffer non-trivial f64 rounding.
    let layers = 38u32;
    let start = 0u32;
    let end = 1 + layers * 3;
    let mut edges = Vec::new();
    for k in 0..3u32 {
        edges.push((start, 1 + k));
        edges.push((1 + (layers - 1) * 3 + k, end));
    }
    for l in 0..(layers - 1) {
        let a = 1 + l * 3;
        let b = a + 3;
        for i in 0..3u32 {
            for j in 0..3u32 {
                edges.push((a + i, b + j));
            }
        }
    }
    // Add a side branch tied in length with the main chain at layer 3 to break symmetry.
    let n_core = end + 1;
    let extra_start = n_core;
    edges.push((start, extra_start));
    edges.push((extra_start, extra_start + 1));
    edges.push((extra_start + 1, 1 + 2 * 3));
    edges.push((extra_start + 1, 1 + 2 * 3 + 1));

    let total_nodes = (extra_start + 2).max(min_nodes);
    let g = Network::from_edges(total_nodes, edges).unwrap();
    let pivots = vec![start, end, 1, 20, 60, 100, extra_start];
    (g, pivots)
}

fn build_overflow_graph(min_nodes: u32) -> (Network, Vec<u32>) {
    // 1025 layers of 2 nodes -> 2^1024 shortest paths from start to end (> f64::MAX).
    let layers = 1025u32;
    let start = 0u32;
    let end = 1 + layers * 2;
    let mut edges = Vec::with_capacity((layers as usize) * 4 + 10);
    edges.push((start, 1));
    edges.push((start, 2));
    for l in 0..(layers - 1) {
        let a = 1 + l * 2;
        let b = a + 2;
        edges.push((a, b));
        edges.push((a, b + 1));
        edges.push((a + 1, b));
        edges.push((a + 1, b + 1));
    }
    let last = 1 + (layers - 1) * 2;
    edges.push((last, end));
    edges.push((last + 1, end));

    let c = end + 1;
    for i in 0..6u32 {
        edges.push((c + i, c + (i + 1) % 6));
    }
    let total_nodes = (c + 6).max(min_nodes);
    let g = Network::from_edges(total_nodes, edges).unwrap();
    (g, vec![c, c + 1, start, end])
}

#[test]
fn serial_betweenness_sampled_matches_unit_cost_reference_across_cutoff() {
    // Below cutoff (8_191) and at/above cutoff (8_192, 8_500).
    for &(n, seed) in &[(400u32, 1u32), (8_191, 2), (8_192, 3), (8_500, 4)] {
        let g = generate(
            n,
            Generator::SparseRandom {
                mean_degree: 6,
                seed,
            },
        )
        .unwrap();
        let step = (n as usize / 8).max(1);
        let pivots: Vec<u32> = (0..n).step_by(step).take(8).collect();
        let sampled = g.betweenness_sampled(&pivots).unwrap();
        let unit_ref = g.betweenness_sampled_by_distance(&pivots, |_| 1).unwrap();
        assert_bit_identical(&sampled, &unit_ref);
    }
}

#[test]
fn serial_compact_path_supports_non_sync_rc_payloads_and_forest_shortcut() {
    // Non-Sync, non-Send Rc payloads at n >= 8_192 (compact serial path).
    let base = generate(
        8_200,
        Generator::SparseRandom {
            mean_degree: 6,
            seed: 42,
        },
    )
    .unwrap();
    let rc_graph = base.with_attributes(Rc::new, |u, v| Rc::new((u, v)));
    let pivots: Vec<u32> = (0..8_200u32).step_by(1_025).collect();
    let sampled = rc_graph.betweenness_sampled(&pivots).unwrap();
    let unit_ref = rc_graph
        .betweenness_sampled_by_distance(&pivots, |_| 1)
        .unwrap();
    assert_bit_identical(&sampled, &unit_ref);

    // Forest fast path above cutoff with Rc payloads.
    let tree = generate(8_500, Generator::BinaryTree)
        .unwrap()
        .with_attributes(Rc::new, |u, v| Rc::new(u ^ v));
    let tree_pivots: Vec<u32> = (0..8_500u32).step_by(997).collect();
    assert_bit_identical(
        &tree.betweenness_sampled(&tree_pivots).unwrap(),
        &tree
            .betweenness_sampled_by_distance(&tree_pivots, |_| 1)
            .unwrap(),
    );

    // Invalid pivots above cutoff match unit-cost reference errors.
    for bad in [&[][..], &[0][..], &[0, 0][..], &[0, 8_200][..]] {
        assert_eq!(
            rc_graph.betweenness_sampled(bad),
            rc_graph.betweenness_sampled_by_distance(bad, |_| 1)
        );
    }
}

#[test]
fn serial_compact_path_handles_disconnected_and_isolated_pivots() {
    let n = 8_250u32;
    let mut edges = Vec::new();
    // 20 small cyclic components of 20 nodes + 7_850 isolates (edge_count < n, cyclic!).
    for c in 0..20u32 {
        let base = c * 20;
        for i in 0..20u32 {
            edges.push((base + i, base + (i + 1) % 20));
            if i % 4 == 0 {
                edges.push((base + i, base + (i + 5) % 20));
            }
        }
    }
    let g = Network::from_edges(n, edges).unwrap();
    assert!(g.edge_count() < g.node_count());

    // All pivots isolated.
    let iso_pivots = [1_000, 4_000, 8_249];
    assert_bit_identical(
        &g.betweenness_sampled(&iso_pivots).unwrap(),
        &g.betweenness_sampled_by_distance(&iso_pivots, |_| 1)
            .unwrap(),
    );

    // Mixed isolated and cyclic pivots.
    let mixed = [5_000, 0, 10, 45, 7_000, 200, 399, 8_249];
    assert_bit_identical(
        &g.betweenness_sampled(&mixed).unwrap(),
        &g.betweenness_sampled_by_distance(&mixed, |_| 1).unwrap(),
    );
}

#[test]
fn unit_cost_parity_above_2_pow_53_and_on_overflow() {
    for min_nodes in [0u32, 8_200] {
        let (g, pivots) = build_above_2_pow_53_graph(min_nodes);
        let sampled = g.betweenness_sampled(&pivots).unwrap();
        let unit_ref = g.betweenness_sampled_by_distance(&pivots, |_| 1).unwrap();
        assert!(sampled.iter().any(|&v| v > 0.0));
        assert_bit_identical(&sampled, &unit_ref);

        let (overflow_g, overflow_pivots) = build_overflow_graph(min_nodes);
        assert_eq!(
            overflow_g.betweenness_sampled(&overflow_pivots),
            Err(Error::Overflow)
        );
        assert_eq!(
            overflow_g.betweenness_sampled_by_distance(&overflow_pivots, |_| 1),
            Err(Error::Overflow)
        );
    }
}
