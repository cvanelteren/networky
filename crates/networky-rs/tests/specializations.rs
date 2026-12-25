use networky::Network;
use networky::{Centrality, Error};
use std::cell::Cell;

#[test]
fn fused_reports_agree_with_separate_methods_and_read_costs_once() {
    let graphs = [
        Network::from_edges(0, []).unwrap(),
        Network::from_edges(1, []).unwrap(),
        Network::from_edges(2, [(0, 1)]).unwrap(),
        Network::from_edges(6, [(0, 1), (1, 2), (2, 3), (4, 5)]).unwrap(),
        Network::from_edges(5, [(0, 1), (0, 2), (1, 3), (2, 3), (0, 3)]).unwrap(),
    ];
    for raw in graphs {
        let g = raw.with_attributes(|_| (), |u, v| 1 + u + v);
        let scores = g.path_scores().unwrap();
        assert_eq!(scores.closeness, g.closeness());
        assert_eq!(scores.harmonic, g.harmonic_hops());
        assert_eq!(scores.betweenness, g.betweenness_hops().unwrap());
        assert_eq!(scores.edge_betweenness, g.edge_betweenness_hops().unwrap());
        let reads = Cell::new(0);
        let scores = g
            .path_scores_by_distance(|&w| {
                reads.set(reads.get() + 1);
                w
            })
            .unwrap();
        assert_eq!(reads.get(), g.edge_count());
        assert_eq!(scores.closeness, g.closeness_by_distance(|&w| w).unwrap());
        assert_eq!(scores.harmonic, g.harmonic_by_distance(|&w| w).unwrap());
        assert_eq!(
            scores.betweenness,
            g.betweenness_by_distance(|&w| w).unwrap()
        );
        assert_eq!(
            scores.edge_betweenness,
            g.edge_betweenness_by_distance(|&w| w).unwrap()
        );
    }
}

#[test]
fn every_single_edit_matches_rebuilding_and_does_not_change_the_baseline() {
    // Includes removing a bridge, joining components, adding a shortcut
    // and leaving an unrelated component unchanged.
    let g = Network::from_edges(8, [(0, 1), (1, 2), (2, 3), (3, 0), (3, 4), (5, 6)]).unwrap();
    let index = g.closeness_index();
    for a in 0..8 {
        for b in a + 1..8 {
            let mut edit = g.edit();
            let after = if g.endpoints().contains(&(a, b)) {
                assert!(index.add_edge(a, b).is_err());
                edit.remove_edge(a, b).unwrap();
                index.remove_edge(b, a).unwrap()
            } else {
                assert!(index.remove_edge(a, b).is_err());
                edit.add_edge(a, b).unwrap();
                index.add_edge(b, a).unwrap()
            };
            assert_eq!(after, edit.build().unwrap().closeness());
        }
    }
    assert!(index.remove_edge(0, 0).is_err());
    assert!(index.add_edge(0, 8).is_err());
    assert_eq!(index.scores(), g.closeness());
}

#[test]
fn sampled_betweenness_excludes_a_nodes_own_source() {
    let g = Network::from_edges(4, [(0, 1), (1, 2), (2, 3)]).unwrap();
    let sampled = g.betweenness_sampled(&[0, 1]).unwrap();
    assert_eq!(sampled, [0., 1., 0.5, 0.]);
    assert_eq!(
        g.betweenness_sampled(&[3, 1, 2, 0]).unwrap(),
        g.betweenness_hops().unwrap()
    );
    assert_eq!(
        g.betweenness_sampled_by_distance(&[0, 1], |_| 42).unwrap(),
        sampled
    );
    for ids in [&[][..], &[0], &[0, 0], &[0, 4]] {
        assert!(g.betweenness_sampled(ids).is_err());
    }
}

#[test]
fn a_long_weighted_forest_uses_exact_subtree_sizes_and_wide_sums() {
    // A sum of distances from an end exceeds u64 at this length and cost.
    let n = 100_000u32;
    let g = Network::from_edges(n, (1..n).map(|v| (v - 1, v))).unwrap();
    let cc = g.closeness_by_distance(|_| u32::MAX).unwrap();
    let end = 2.0 / (n as f64 * u32::MAX as f64);
    assert!((cc[0] - end).abs() < end * 1e-14);
    assert_eq!(cc[0], cc[n as usize - 1]);
    let b = g.betweenness_hops().unwrap();
    assert_eq!(b[0], 0.0);
    assert_eq!(b[1], 2.0 / (n - 1) as f64);
    let edges = g.edge_betweenness_hops().unwrap();
    assert_eq!(edges[0], 2.0 / n as f64);
    // Both operations must remain linear in the number of people.
    let mid = n / 2;
    let after = g.closeness_index().remove_edge(mid - 1, mid).unwrap();
    assert_eq!(
        after[0],
        2.0 / mid as f64 * ((mid - 1) as f64 / (n - 1) as f64)
    );
    let pivots: Vec<_> = (0..n).step_by(2).collect();
    let sample = g.betweenness_sampled(&pivots).unwrap();
    assert_eq!(sample[0], 0.0);
    assert_eq!(sample.len(), n as usize);
}

#[test]
fn joining_and_splitting_cyclic_components_preserves_exact_distances() {
    let g = Network::from_edges(7, [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)]).unwrap();
    let mut edit = g.edit();
    edit.add_edge(2, 3).unwrap();
    let joined = edit.build().unwrap();
    assert_eq!(
        g.closeness_index().add_edge(2, 3).unwrap(),
        joined.closeness()
    );
    assert_eq!(
        joined.closeness_index().remove_edge(3, 2).unwrap(),
        g.closeness()
    );
}

#[test]
fn dial_queue_and_heap_agree_on_ties_stale_entries_and_disconnected_nodes() {
    let g = Network::from_parts(
        vec![(); 8],
        [
            (0, 1, 7),
            (0, 2, 1),
            (0, 3, 1),
            (1, 2, 2),
            (1, 3, 2),
            (1, 4, 8),
            (3, 4, 7),
            (4, 5, 4),
            (5, 6, 6),
            (4, 6, 10),
        ],
    )
    .unwrap();
    let heap = g.betweenness_by_distance(|&w| 100 * w).unwrap();
    assert_eq!(g.betweenness_by_distance(|&w| w).unwrap(), heap);
    let buckets = g.closeness_by_distance(|&w| w).unwrap();
    let heap = g.closeness_by_distance(|&w| 100 * w).unwrap();
    for (x, y) in buckets.iter().zip(heap) {
        assert!((x - 100. * y).abs() < 1e-14);
    }
    assert_eq!(buckets[7], 0.0);
    assert_eq!(
        g.betweenness_by_distance(|_| u32::MAX).unwrap(),
        g.betweenness_hops().unwrap()
    );
    assert_eq!(g.load_by_distance(|_| 0), Err(Error::ZeroDistance(0)));
}

#[test]
fn a_cycle_with_isolates_cannot_be_mistaken_for_a_forest() {
    let g = Network::from_edges(12, [(0, 1), (1, 2), (2, 0), (2, 3), (4, 5)]).unwrap();
    let b = g.betweenness_hops().unwrap();
    assert_eq!(b[2], 4. / 110.);
    assert_eq!(b[4], 0.);
    assert_eq!(g.closeness()[0], 0.75 * (3. / 11.));
}
