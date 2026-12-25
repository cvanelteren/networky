use networky::{
    Generator, betweenness_hops, closeness, forman_ricci, forman_ricci_node, generate,
    harmonic_hops, modularity, pagerank,
};
use networky_hyper::{
    CliqueWeightMode, HyperCommunityOptions, HyperError, HyperGenerator, HyperModularityMode,
    HyperPageRankOptions, Hypergraph, NonlinearOptions, NonlinearRegime,
    augmented_hyper_forman_curvature, cec_centrality, cec_centrality_with, edge_s_betweenness,
    edge_s_closeness, edge_s_connected_components, edge_s_harmonic, edge_s_shortest_paths,
    generate_hypergraph, hec_centrality, hec_centrality_with, hyper_communities,
    hyper_forman_curvature, hyper_modularity, hyper_pagerank, hyper_pagerank_weighted,
    hyper_pagerank_with, hyper_summary, node_hyper_forman_curvature, node_s_betweenness,
    node_s_closeness, node_s_connected_components, nonlinear_centrality,
    nonlinear_centrality_weighted, zec_centrality, zec_centrality_with,
};

#[test]
fn degenerate_empty_edgeless_and_singleton_hypergraphs() {
    // 1. Completely empty hypergraph (n=0, m=0).
    let empty = Hypergraph::from_hyperedges(0, std::iter::empty::<Vec<u32>>()).unwrap();
    assert_eq!(empty.node_count(), 0);
    assert_eq!(empty.edge_count(), 0);
    assert_eq!(empty.max_edge_size(), 0);
    assert_eq!(empty.uniform_order(), None);
    assert_eq!(empty.dual().node_count(), 0);
    assert_eq!(empty.clique_expansion().node_count(), 0);
    assert_eq!(
        empty
            .weighted_clique_expansion(CliqueWeightMode::InverseOrderMinusOne)
            .node_count(),
        0
    );
    assert_eq!(empty.s_line_graph(1).node_count(), 0);
    assert_eq!(empty.bipartite_incidence_graph().node_count(), 0);
    assert_eq!(empty.antichain_reduction().edge_count(), 0);
    assert_eq!(empty.subhypergraph(&[]).unwrap().node_count(), 0);
    assert!(edge_s_connected_components(&empty, 1).is_empty());
    assert!(node_s_connected_components(&empty, 1).is_empty());
    assert!(edge_s_shortest_paths(&empty, 1, 0).is_empty());
    assert!(edge_s_betweenness(&empty, 1).is_empty());
    assert!(edge_s_closeness(&empty, 1).is_empty());
    assert!(edge_s_harmonic(&empty, 1).is_empty());
    assert!(node_s_betweenness(&empty, 1).is_empty());
    assert!(node_s_closeness(&empty, 1).is_empty());
    assert!(cec_centrality(&empty).unwrap().scores.is_empty());
    assert!(zec_centrality(&empty).unwrap().scores.is_empty());
    assert_eq!(hec_centrality(&empty).unwrap_err(), HyperError::NotUniform);
    assert!(
        nonlinear_centrality(&empty, NonlinearRegime::Linear, NonlinearOptions::default())
            .unwrap()
            .node_scores
            .is_empty()
    );
    assert!(hyper_pagerank(&empty).unwrap().is_empty());
    assert_eq!(hyper_modularity(&empty, &[], HyperModularityMode::Strict), 0.0);
    assert_eq!(
        hyper_communities(&empty, HyperCommunityOptions::default()).community_count,
        0
    );
    assert!(hyper_forman_curvature(&empty).is_empty());
    assert!(augmented_hyper_forman_curvature(&empty).is_empty());
    assert!(node_hyper_forman_curvature(&empty).is_empty());
    assert_eq!(hyper_summary(&empty).density, 0.0);

    // 2. Nodes with zero hyperedges (n=4, m=0).
    let edgeless = Hypergraph::from_hyperedges(4, std::iter::empty::<Vec<u32>>()).unwrap();
    assert_eq!(hyper_pagerank(&edgeless).unwrap(), vec![0.25; 4]);
    assert_eq!(cec_centrality(&edgeless).unwrap().scores, vec![0.25; 4]);
    assert_eq!(zec_centrality(&edgeless).unwrap().scores, vec![0.25; 4]);
    assert_eq!(node_hyper_forman_curvature(&edgeless), vec![0.0; 4]);
    assert_eq!(hyper_summary(&edgeless).isolated_nodes, 4);

    // 3. Size-1 hyperedges only.
    let singletons = Hypergraph::from_hyperedges(3, [vec![0], vec![1], vec![0]]).unwrap();
    assert_eq!(singletons.uniform_order(), Some(1));
    assert_eq!(singletons.clique_expansion().edge_count(), 0);
    assert_eq!(hec_centrality(&singletons).unwrap_err(), HyperError::NotUniform);
    // Without self-return, all nodes are dangling -> uniform 1/3.
    assert_eq!(hyper_pagerank(&singletons).unwrap(), vec![1.0 / 3.0; 3]);
    // With self-return, nodes 0 and 1 stay on themselves while node 2 is dangling.
    let pr_self = hyper_pagerank_with(
        &singletons,
        HyperPageRankOptions {
            allow_self_return: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert!((pr_self.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    assert!(pr_self[0] > pr_self[2]);
    // Size-1 hyperedges contribute 0 net modularity under any partition.
    for mode in [
        HyperModularityMode::Strict,
        HyperModularityMode::Linear,
        HyperModularityMode::Majority,
    ] {
        assert!(hyper_modularity(&singletons, &[0, 1, 2], mode).abs() < 1e-14);
    }

    // 4. s == 0 and s > max_edge_size edge cases.
    let hg = Hypergraph::from_hyperedges(4, [vec![0, 1, 2], vec![1, 2, 3]]).unwrap();
    assert!(hg.s_neighbors_edge(0, 0).is_empty());
    assert!(hg.s_neighbors_edge(0, 5).is_empty());
    assert_eq!(hg.s_line_graph(0).edge_count(), 0);
    assert!(edge_s_connected_components(&hg, 0).is_empty());
    assert!(edge_s_connected_components(&hg, 4).is_empty());
    assert!(node_s_connected_components(&hg, 0).is_empty());
    assert_eq!(edge_s_betweenness(&hg, 0), vec![0.0; 2]);
    assert_eq!(edge_s_closeness(&hg, 0), vec![0.0; 2]);
    assert_eq!(edge_s_harmonic(&hg, 0), vec![0.0; 2]);
    assert_eq!(node_s_betweenness(&hg, 0), vec![0.0; 4]);
    assert_eq!(node_s_closeness(&hg, 0), vec![0.0; 4]);
}

#[test]
fn parameter_validation_errors() {
    let hg = Hypergraph::from_hyperedges(3, [vec![0, 1, 2]]).unwrap();
    assert!(matches!(
        cec_centrality_with(&hg, 0, 1e-6),
        Err(HyperError::InvalidParameter { field: "max_iter", .. })
    ));
    assert!(matches!(
        zec_centrality_with(&hg, 100, -1.0),
        Err(HyperError::InvalidParameter { field: "tol", .. })
    ));
    assert!(matches!(
        hec_centrality_with(&hg, 100, f64::NAN),
        Err(HyperError::InvalidParameter { field: "tol", .. })
    ));
    assert!(matches!(
        hyper_pagerank_with(
            &hg,
            HyperPageRankOptions {
                alpha: 1.0,
                ..Default::default()
            }
        ),
        Err(HyperError::InvalidParameter { field: "alpha", .. })
    ));
    assert!(matches!(
        hyper_pagerank_weighted(&hg, Some(&[-1.0]), HyperPageRankOptions::default()),
        Err(HyperError::InvalidParameter {
            field: "edge_weights",
            ..
        })
    ));
    assert!(matches!(
        nonlinear_centrality(
            &hg,
            NonlinearRegime::LogExp { alpha: 0.0 },
            NonlinearOptions::default()
        ),
        Err(HyperError::InvalidParameter { field: "alpha", .. })
    ));
    assert!(matches!(
        nonlinear_centrality(
            &hg,
            NonlinearRegime::Max { p: -2.0 },
            NonlinearOptions::default()
        ),
        Err(HyperError::InvalidParameter { field: "p", .. })
    ));
    assert!(matches!(
        nonlinear_centrality_weighted(
            &hg,
            Some(&[1.0, 2.0]),
            None,
            NonlinearRegime::Linear,
            NonlinearOptions::default()
        ),
        Err(HyperError::InvalidParameter {
            field: "node_weights",
            ..
        })
    ));
    assert!(matches!(
        generate_hypergraph(HyperGenerator::ErdosRenyiUniform { n: 4, m: 5, k: 3 }, 0),
        Err(HyperError::InvalidParameter { field: "m", .. })
    ));
    assert!(matches!(
        generate_hypergraph(
            HyperGenerator::RandomSimplicial {
                n: 5,
                p_edge: 1.5,
                p_tri: 0.2
            },
            0
        ),
        Err(HyperError::InvalidParameter { field: "p_edge", .. })
    ));
}

#[test]
fn tri_partite_uniform_hypergraph_spectral_convergence() {
    // 3-partite 3-uniform hypergraph where unshifted power iteration can 2-cycle:
    // Parts A={0,1,2}, B={3,4,5}, C={6,7,8}.
    let mut edges = Vec::new();
    for a in 0..3u32 {
        for b in 3..6u32 {
            for c in 6..9u32 {
                if (a + b + c) % 2 == 0 {
                    edges.push(vec![a, b, c]);
                }
            }
        }
    }
    let hg = Hypergraph::from_hyperedges(9, edges).unwrap();
    let hec = hec_centrality(&hg).unwrap();
    assert!(hec.residual < 1e-10, "3-partite HEC residual = {}", hec.residual);
    let zec = zec_centrality(&hg).unwrap();
    assert!(zec.residual < 1e-10, "3-partite ZEC residual = {}", zec.residual);
    let cec = cec_centrality(&hg).unwrap();
    assert!(cec.residual < 1e-10, "3-partite CEC residual = {}", cec.residual);
}

#[test]
fn large_hyperedge_numerical_stability() {
    // Hyperedge of size 250 (> 171 where f64 factorial overflows!) + smaller overlapping edges.
    let big: Vec<u32> = (0..250).collect();
    let e2: Vec<u32> = (0..50).collect();
    let e3: Vec<u32> = (200..260).collect();
    let hg = Hypergraph::from_hyperedges(260, [big, e2, e3]).unwrap();

    // Modularity with d=250 must remain finite and exact (0.0 for single community).
    let ones = vec![0usize; 260];
    let halves: Vec<usize> = (0..260).map(|i| usize::from(i >= 130)).collect();
    for mode in [
        HyperModularityMode::Strict,
        HyperModularityMode::Linear,
        HyperModularityMode::Majority,
    ] {
        let q0 = hyper_modularity(&hg, &ones, mode);
        assert!(q0.abs() < 1e-12, "large-edge single-comm Q = {q0}");
        let q2 = hyper_modularity(&hg, &halves, mode);
        assert!(q2.is_finite(), "large-edge 2-comm Q not finite");
    }

    // Nonlinear LogExp and extreme Max(p=100) must stay finite with < 1e-10 residual.
    let opts = NonlinearOptions {
        max_iter: 2_000,
        tol: 1e-11,
    };
    let le = nonlinear_centrality(&hg, NonlinearRegime::LogExp { alpha: 300.0 }, opts).unwrap();
    assert!(le.residual < 1e-10 && le.node_scores.iter().all(|v| v.is_finite()));
    let mx = nonlinear_centrality(&hg, NonlinearRegime::Max { p: 100.0 }, opts).unwrap();
    assert!(mx.residual < 1e-10 && mx.node_scores.iter().all(|v| v.is_finite()));
}

#[test]
fn randomized_2uniform_parity_across_networky_generators() {
    for seed in 0..4u32 {
        let graphs = [
            generate(25, Generator::Random { mean_degree: 5, seed }).unwrap(),
            generate(30, Generator::ScaleFree { seed: seed + 100 }).unwrap(),
            generate(
                24,
                Generator::SmallWorld {
                    degree: 4,
                    rewire_pct: 25.0,
                    seed: seed + 200,
                },
            )
            .unwrap(),
            generate(16, Generator::Lattice).unwrap(),
            generate(15, Generator::BinaryTree).unwrap(),
        ];

        for net in &graphs {
            let hg = Hypergraph::from_network(net);

            // Clique expansion exact match.
            assert_eq!(hg.clique_expansion().endpoints(), net.endpoints());

            // PageRank exact parity.
            let pr_net = pagerank(net).unwrap();
            let pr_hg = hyper_pagerank(&hg).unwrap();
            for (a, b) in pr_net.iter().zip(&pr_hg) {
                assert!((a - b).abs() < 1e-12);
            }

            // Forman-Ricci exact parity.
            let f_net = forman_ricci(net);
            let f_hg = hyper_forman_curvature(&hg);
            for (a, b) in f_net.iter().zip(&f_hg) {
                assert!((a - b).abs() < 1e-12);
            }
            for (a, b) in forman_ricci_node(net)
                .iter()
                .zip(node_hyper_forman_curvature(&hg))
            {
                assert!((a - b).abs() < 1e-12);
            }

            // Modularity exact parity across all 3 modes.
            let n = net.node_count();
            let part_u32: Vec<u32> = (0..n).map(|i| (i % 4) as u32).collect();
            let part_usize: Vec<usize> = (0..n).map(|i| i % 4).collect();
            let q_net = modularity(net, &part_u32, 1.0).unwrap();
            for mode in [
                HyperModularityMode::Strict,
                HyperModularityMode::Linear,
                HyperModularityMode::Majority,
            ] {
                let q_hg = hyper_modularity(&hg, &part_usize, mode);
                assert!((q_hg - q_net).abs() < 1e-12);
            }

            // s=1 line graph centralities exact parity with networky.
            let line = hg.s_line_graph(1);
            for (a, b) in edge_s_betweenness(&hg, 1)
                .iter()
                .zip(betweenness_hops(&line).unwrap())
            {
                assert!((a - b).abs() < 1e-12);
            }
            for (a, b) in edge_s_closeness(&hg, 1).iter().zip(closeness(&line)) {
                assert!((a - b).abs() < 1e-12);
            }
            for (a, b) in edge_s_harmonic(&hg, 1).iter().zip(harmonic_hops(&line)) {
                assert!((a - b).abs() < 1e-12);
            }
        }
    }
}

#[test]
fn randomized_higher_order_invariants() {
    for seed in 0..8u64 {
        let k = if seed % 2 == 0 { 3 } else { 4 };
        let hg = generate_hypergraph(
            HyperGenerator::ErdosRenyiUniform {
                n: 20,
                m: 45,
                k,
            },
            seed + 500,
        )
        .unwrap();

        // InverseOrderMinusOne preserves node degree.
        let wce = hg.weighted_clique_expansion(CliqueWeightMode::InverseOrderMinusOne);
        for u in 0..hg.node_count() as u32 {
            let s: f64 = wce.ties(u).unwrap().map(|(_, &w)| w).sum();
            assert!((s - hg.node_degree(u) as f64).abs() < 1e-12);
        }

        // Spectral residuals < 1e-10.
        assert!(cec_centrality(&hg).unwrap().residual < 1e-10);
        assert!(zec_centrality(&hg).unwrap().residual < 1e-10);
        assert!(hec_centrality(&hg).unwrap().residual < 1e-10);

        let opts = NonlinearOptions {
            max_iter: 2_000,
            tol: 1e-11,
        };
        assert!(nonlinear_centrality(&hg, NonlinearRegime::Linear, opts).unwrap().residual < 1e-10);
        assert!(
            nonlinear_centrality(&hg, NonlinearRegime::LogExp { alpha: 8.0 }, opts)
                .unwrap()
                .residual
                < 1e-10
        );
        assert!(
            nonlinear_centrality(&hg, NonlinearRegime::Max { p: 10.0 }, opts)
                .unwrap()
                .residual
                < 1e-10
        );

        // Curvature inequality F_aug >= F.
        let f = hyper_forman_curvature(&hg);
        let fa = augmented_hyper_forman_curvature(&hg);
        for (&a, &b) in fa.iter().zip(&f) {
            assert!(a >= b - 1e-12);
        }

        // Community detection consistency + canonical relabeling.
        let part = hyper_communities(
            &hg,
            HyperCommunityOptions {
                mode: HyperModularityMode::Linear,
                max_iterations: 15,
                seed,
            },
        );
        let q_check = hyper_modularity(&hg, &part.membership, HyperModularityMode::Linear);
        assert!((part.modularity - q_check).abs() < 1e-12);
        let mut max_seen = 0usize;
        for (i, &c) in part.membership.iter().enumerate() {
            if i == 0 {
                assert_eq!(c, 0);
            } else {
                assert!(c <= max_seen + 1, "non-canonical relabeling");
                max_seen = max_seen.max(c);
            }
        }
        assert_eq!(max_seen + 1, part.community_count);
    }
}

#[test]
#[ignore = "run explicitly in --release mode to verify realistic-scale throughput"]
fn release_performance_smoke() {
    use std::time::Instant;

    let t0 = Instant::now();
    let hg = generate_hypergraph(
        HyperGenerator::PlantedPartition {
            blocks: 10,
            block_size: 200,
            edge_size: 4,
            m_in: 400,
            m_out: 200,
        },
        42,
    )
    .unwrap();
    let dt_gen = t0.elapsed();

    let t = Instant::now();
    let _dual = hg.dual();
    let dt_dual = t.elapsed();

    let t = Instant::now();
    let _ce = hg.weighted_clique_expansion(CliqueWeightMode::InverseOrderMinusOne);
    let dt_ce = t.elapsed();

    let t = Instant::now();
    let _sl2 = hg.s_line_graph(2);
    let dt_sl2 = t.elapsed();

    let t = Instant::now();
    let hec = hec_centrality(&hg).unwrap();
    let dt_hec = t.elapsed();
    assert!(hec.residual < 1e-10);

    let t = Instant::now();
    let zec = zec_centrality(&hg).unwrap();
    let dt_zec = t.elapsed();
    assert!(zec.residual < 1e-10);

    let t = Instant::now();
    let nl = nonlinear_centrality(
        &hg,
        NonlinearRegime::LogExp { alpha: 8.0 },
        NonlinearOptions::default(),
    )
    .unwrap();
    let dt_nl = t.elapsed();
    assert!(nl.residual < 1e-10);

    let t = Instant::now();
    let _pr = hyper_pagerank(&hg).unwrap();
    let dt_pr = t.elapsed();

    let t = Instant::now();
    let part = hyper_communities(
        &hg,
        HyperCommunityOptions {
            mode: HyperModularityMode::Strict,
            max_iterations: 20,
            seed: 0,
        },
    );
    let dt_comm = t.elapsed();
    assert_eq!(part.community_count, 10);
    assert!(part.modularity > 0.8);

    let t = Instant::now();
    let _fa = augmented_hyper_forman_curvature(&hg);
    let dt_curv = t.elapsed();

    // Realistic s=2 betweenness on n=400, m=800.
    let hg_sw = generate_hypergraph(
        HyperGenerator::ErdosRenyiUniform {
            n: 400,
            m: 800,
            k: 4,
        },
        7,
    )
    .unwrap();
    let t = Instant::now();
    let _eb = edge_s_betweenness(&hg_sw, 2);
    let dt_eb = t.elapsed();

    eprintln!(
        "release perf (n=2000, m=4200, k=4): gen={dt_gen:?}, dual={dt_dual:?}, wce={dt_ce:?}, \
         s2_line={dt_sl2:?}, hec={dt_hec:?} ({} it), zec={dt_zec:?} ({} it), \
         nl_logexp={dt_nl:?} ({} it), pr={dt_pr:?}, comm={dt_comm:?} (Q={:.4}), \
         aug_curv={dt_curv:?}; s2_betweenness(m=800)={dt_eb:?}",
        hec.iterations, zec.iterations, nl.iterations, part.modularity
    );
}
