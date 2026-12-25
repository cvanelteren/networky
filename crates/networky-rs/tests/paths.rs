use networky::Network;
use networky::{BetweennessOptions, Centrality, Error, Pairs};

fn close(a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() < 2e-13, "{x} vs {y}");
    }
}

#[test]
fn positive_lengths_choose_routes_independently_of_strength() {
    let g = Network::from_parts(vec![(); 4], [(0, 1, 2), (1, 2, 2), (0, 2, 8)]).unwrap();
    close(
        &g.closeness_by_distance(|&d| d).unwrap(),
        &[2. / 9., 1. / 3., 2. / 9., 0.],
    );
    close(
        &g.harmonic_by_distance(|&d| d).unwrap(),
        &[0.75, 1., 0.75, 0.],
    );
    close(
        &g.edge_betweenness_by_distance(|&d| d).unwrap(),
        &[1. / 3., 0., 1. / 3.],
    );
    close(&g.load_by_distance(|&d| d).unwrap(), &[0., 1. / 3., 0., 0.]);
    close(
        &g.percolation_by_distance(&[1., 2., 3., 4.], |&d| d)
            .unwrap(),
        &[0., 0.25, 0., 0.],
    );
    assert_eq!(g.closeness_by_distance(|_| 0), Err(Error::ZeroDistance(0)));
    assert_eq!(g.harmonic_by_distance(|_| 0), Err(Error::ZeroDistance(0)));
    close(
        &g.harmonic_by_distance(|_| u32::MAX).unwrap(),
        &[
            2. / u32::MAX as f64,
            2. / u32::MAX as f64,
            2. / u32::MAX as f64,
            0.,
        ],
    );
}

#[test]
fn endpoints_subsets_and_edge_ids_use_distinct_denominators() {
    let g = Network::from_edges(4, [(3, 2), (0, 1), (1, 2)]).unwrap();
    close(
        &g.betweenness_with(BetweennessOptions {
            normalized: false,
            endpoints: false,
        })
        .unwrap(),
        &[0., 2., 2., 0.],
    );
    close(
        &g.betweenness_with(BetweennessOptions {
            normalized: true,
            endpoints: true,
        })
        .unwrap(),
        &[0.5, 5. / 6., 5. / 6., 0.5],
    );
    close(&g.edge_betweenness_hops().unwrap(), &[0.5, 2. / 3., 0.5]);
    close(&g.edge_load().unwrap(), &[6., 8., 6.]);
    let pairs = Pairs {
        sources: &[0],
        targets: &[3],
        normalized: false,
    };
    close(&g.betweenness_subset(pairs).unwrap(), &[0., 0.5, 0.5, 0.]);
    close(&g.edge_betweenness_subset(pairs).unwrap(), &[0.5; 3]);
    for sources in [&[0, 0][..], &[4]] {
        assert!(g.betweenness_subset(Pairs { sources, ..pairs }).is_err());
    }
}

#[test]
fn percolation_state_validation_and_two_positive_sources() {
    let g = Network::from_edges(4, [(0, 1), (1, 2), (2, 3)]).unwrap();
    close(
        &g.percolation(&[1.; 4]).unwrap(),
        &g.betweenness_hops().unwrap(),
    );
    assert!(g.percolation(&[0., 0., 1., 0.]).is_err());
    assert!(g.percolation(&[0., 0., 1.]).is_err());
    assert!(g.percolation(&[0., f64::NAN, 1., 0.]).is_err());
    assert!(g.percolation(&[0., -1., 1., 0.]).is_err());
    assert!(
        g.percolation(&[0., 1e200, 1., 0.])
            .unwrap()
            .iter()
            .all(|v| v.is_finite())
    );
}

#[test]
fn group_counts_each_route_once_even_across_multiple_members() {
    let g = Network::from_edges(5, [(0, 1), (1, 2), (2, 3), (3, 4)]).unwrap();
    assert_eq!(g.group_degree(&[1, 2]).unwrap(), 2. / 3.);
    assert_eq!(g.group_closeness(&[1, 2]).unwrap(), 0.75);
    assert_eq!(g.group_betweenness(&[1, 2]).unwrap(), 2. / 3.);
    assert_eq!(
        g.group_closeness_by_distance(&[1, 2], |_| 2).unwrap(),
        0.375
    );
    assert_eq!(
        g.group_betweenness_by_distance(&[1, 2], |_| 2).unwrap(),
        2. / 3.
    );
    assert_eq!(
        g.group_betweenness(&[2]).unwrap(),
        g.betweenness_hops().unwrap()[2]
    );
    assert!(g.group_degree(&[]).is_err());
    assert!(g.group_closeness(&[0, 0]).is_err());
    assert!(g.group_betweenness(&[0, 1, 2, 3]).is_err());
    assert!(g.prominent_group(2, 9).is_err());
    let best = g.prominent_group(2, 10).unwrap();
    assert_eq!(best.nodes, [1, 3]);
    assert_eq!(best.score, 1.);
}

#[test]
fn weighted_diamond_divides_credit_over_equal_cost_paths() {
    let g = Network::from_parts(vec![(); 4], [(0, 1, 1), (0, 2, 2), (1, 3, 3), (2, 3, 2)]).unwrap();
    let pairs = Pairs {
        sources: &[0, 3],
        targets: &[0, 3],
        normalized: false,
    };
    close(
        &g.betweenness_subset_by_distance(pairs, |&d| d).unwrap(),
        &[0., 0.5, 0.5, 0.],
    );
    close(
        &g.edge_betweenness_subset_by_distance(pairs, |&d| d)
            .unwrap(),
        &[0.5; 4],
    );
}

#[test]
fn group_score_counts_paths_exactly_on_a_grid() {
    let pairs = (0..16).flat_map(|u| {
        [
            (u % 4 != 3).then_some((u, u + 1)),
            (u < 12).then_some((u, u + 4)),
        ]
        .into_iter()
        .flatten()
    });
    let g = Network::from_edges(16, pairs).unwrap();
    close(
        &[g.group_betweenness(&[0, 3, 6, 9, 12, 15]).unwrap()],
        &[97. / 135.],
    );
}

#[test]
fn fast_unweighted_paths_and_msbfs_match_weighted_constant_cost_bit_for_bit() {
    use networky::{Generator, generate};

    // Exercises MS-BFS (n >= 32), multi-component graphs with isolates + 2-node
    // components + cyclic components, and dense tie-heavy graphs.
    let mut disconnected_edges = Vec::new();
    // Component 0: 70-node small-world-like chorded ring
    for i in 0..70u32 {
        disconnected_edges.push((i, (i + 1) % 70));
        disconnected_edges.push((i, (i + 2) % 70));
        if i % 7 == 0 {
            disconnected_edges.push((i, (i + 23) % 70));
        }
    }
    // Component 1: isolated edge (2-node component)
    disconnected_edges.push((70, 71));
    // Component 2: 3-node path
    disconnected_edges.push((72, 73));
    disconnected_edges.push((73, 74));
    // Nodes 75..80 are isolates.
    let disconnected = Network::from_edges(80, disconnected_edges).unwrap();
    let sparse = generate(
        140,
        Generator::SparseRandom {
            mean_degree: 8,
            seed: 19,
        },
    )
    .unwrap();

    for g in [&disconnected, &sparse] {
        // Use cost = 2 so the weighted solver runs Dial's bucket Dijkstra (LIFO within a
        // distance layer, so scores agree to float rounding), plus unit-cost and path_scores
        // for exact bit-for-bit checks.
        let b_hops = g.betweenness_hops().unwrap();
        let b_unit = g.betweenness_by_distance(|_| 1).unwrap();
        assert_eq!(b_hops, b_unit);
        close(&b_hops, &g.betweenness_by_distance(|_| 2).unwrap());

        let b_end = g
            .betweenness_with(BetweennessOptions {
                normalized: true,
                endpoints: true,
            })
            .unwrap();
        close(
            &b_end,
            &g.betweenness_by_distance_with(
                |_| 2,
                BetweennessOptions {
                    normalized: true,
                    endpoints: true,
                },
            )
            .unwrap(),
        );

        let eb_hops = g.edge_betweenness_hops().unwrap();
        assert_eq!(eb_hops, g.edge_betweenness_by_distance(|_| 1).unwrap());
        close(&eb_hops, &g.edge_betweenness_by_distance(|_| 2).unwrap());

        let ps = g.path_scores().unwrap();
        assert_eq!(ps.betweenness, b_hops);
        assert_eq!(ps.edge_betweenness, eb_hops);
        assert_eq!(ps.closeness, g.closeness());
        // Harmonic sums in path_scores and MS-BFS both sum 1/d in BFS distance order.
        close(&ps.harmonic, &g.harmonic_hops());
        // Check closeness & harmonic against independent Dijkstra reference at cost = 2.
        let c_half: Vec<f64> = g.closeness().into_iter().map(|v| v * 0.5).collect();
        close(&c_half, &g.closeness_by_distance(|_| 2).unwrap());
        let h_half: Vec<f64> = g.harmonic_hops().into_iter().map(|v| v * 0.5).collect();
        close(&h_half, &g.harmonic_by_distance(|_| 2).unwrap());
    }
}

#[test]
fn pendant_heavy_graph_matches_unit_cost_and_weighted_reference() {
    // Nodes 0..30: pendants attached to core nodes 30..80 (IDs < parent).
    // Nodes 30..80: chorded ring core with ties.
    // Nodes 80..120: pendants attached to core nodes 30..80 (IDs > parent, multiple per parent).
    // Nodes 120..122: isolated 2-node edge; 122..130: isolates.
    let mut edges = Vec::new();
    for i in 0..50u32 {
        let u = 30 + i;
        edges.push((u, 30 + (i + 1) % 50));
        if i % 4 == 0 {
            edges.push((u, 30 + (i + 11) % 50));
        }
    }
    for p in 0..30u32 {
        edges.push((p, 30 + (p * 3) % 50));
    }
    for p in 80..120u32 {
        edges.push((p, 30 + ((p - 80) * 2) % 50));
    }
    edges.push((120, 121));
    let g = Network::from_edges(130, edges).unwrap();

    for endpoints in [false, true] {
        for normalized in [false, true] {
            let opts = BetweennessOptions {
                normalized,
                endpoints,
            };
            let fast = g.betweenness_with(opts).unwrap();
            let weighted = g.betweenness_by_distance_with(|_| 2, opts).unwrap();
            close(&fast, &weighted);
        }
    }

    let eb = g.edge_betweenness_hops().unwrap();
    close(&eb, &g.edge_betweenness_by_distance(|_| 2).unwrap());

    let ps = g.path_scores().unwrap();
    assert_eq!(ps.betweenness, g.betweenness_hops().unwrap());
    assert_eq!(ps.edge_betweenness, eb);
    assert_eq!(ps.closeness, g.closeness());
    close(&ps.harmonic, &g.harmonic_hops());
}
