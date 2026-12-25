use networky::{
    Network, betweenness_hops, closeness, forman_ricci, forman_ricci_node, harmonic_hops,
    modularity, pagerank,
};
use networky_hyper::{
    CliqueWeightMode, HyperCommunityOptions, HyperError, HyperGenerator, HyperModularityMode,
    HyperPageRankOptions, Hypergraph, NonlinearOptions, NonlinearRegime,
    augmented_hyper_forman_curvature, cec_centrality, edge_s_betweenness, edge_s_closeness,
    edge_s_connected_components, edge_s_harmonic, edge_s_harmonic_normalized,
    edge_s_shortest_paths, generate_hypergraph, hec_centrality, hyper_communities,
    hyper_forman_curvature, hyper_modularity, hyper_pagerank, hyper_pagerank_weighted,
    hyper_pagerank_with, hyper_summary, node_augmented_hyper_forman_curvature,
    node_hyper_forman_curvature, node_s_betweenness, node_s_closeness,
    node_s_connected_components, node_s_harmonic, node_s_harmonic_normalized,
    nonlinear_centrality, nonlinear_centrality_custom, nonlinear_centrality_weighted,
    sorted_intersection_len, zec_centrality,
};

fn explicit_tensor_contract<N, E>(hg: &Hypergraph<N, E>, x: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; hg.node_count()];
    for e in 0..hg.edge_count() {
        let members = hg.edge_members(e as u32);
        if members.len() < 2 {
            continue;
        }
        for &u in members {
            let mut prod = 1.0;
            for &v in members {
                if v != u {
                    prod *= x[v as usize];
                }
            }
            out[u as usize] += prod;
        }
    }
    out
}

fn assert_approx_slice(a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len(), "slice length mismatch");
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        assert!(
            (x - y).abs() <= tol,
            "mismatch at index {i}: {x} vs {y} (diff = {}, tol = {tol})",
            (x - y).abs()
        );
    }
}

#[test]
fn core_construction_builder_and_inspection() {
    let hg = Hypergraph::from_hyperedges(5, [vec![2, 0, 2, 1], vec![1, 3], vec![3, 4, 2]]).unwrap();
    assert_eq!(hg.node_count(), 5);
    assert_eq!(hg.edge_count(), 3);
    assert_eq!(hg.edge_members(0), &[0, 1, 2]);
    assert_eq!(hg.edge_members(1), &[1, 3]);
    assert_eq!(hg.edge_members(2), &[2, 3, 4]);
    assert_eq!(hg.incident_edges(0), &[0]);
    assert_eq!(hg.incident_edges(1), &[0, 1]);
    assert_eq!(hg.incident_edges(2), &[0, 2]);
    assert_eq!(hg.incident_edges(3), &[1, 2]);
    assert_eq!(hg.incident_edges(4), &[2]);
    assert_eq!(hg.node_degree(2), 2);
    assert_eq!(hg.edge_size(0), 3);
    assert_eq!(hg.max_edge_size(), 3);
    assert_eq!(hg.uniform_order(), None);
    assert_eq!(hg.neighbors(1), vec![0, 2, 3]);
    assert_eq!(hg.neighbors(4), vec![2, 3]);

    // Shared CSR topology across clone and with_attributes.
    let cloned = hg.clone();
    assert_eq!(hg.topology_id(), cloned.topology_id());
    let attributed = hg.with_attributes(|u| u * 10, |e, m| (e, m.len()));
    assert_eq!(attributed.topology_id(), cloned.topology_id());
    assert_eq!(attributed.nodes(), &[0, 10, 20, 30, 40]);
    assert_eq!(attributed.edges(), &[(0, 3), (1, 2), (2, 3)]);

    // Error checks.
    assert_eq!(
        Hypergraph::from_hyperedges(3, [vec![0, 1], vec![]]).unwrap_err(),
        HyperError::EmptyHyperedge(1)
    );
    assert_eq!(
        Hypergraph::from_hyperedges(3, [vec![0, 3]]).unwrap_err(),
        HyperError::UnknownNode(3)
    );

    // Builder + edit roundtrip.
    let mut b = Hypergraph::builder(4);
    b.add_hyperedge([2, 0, 1]).unwrap();
    b.add_hyperedges([vec![1, 2, 3], vec![0, 3]]).unwrap();
    assert_eq!(b.remove_hyperedge(2).unwrap(), ());
    assert_eq!(b.remove_hyperedge(9).unwrap_err(), HyperError::UnknownEdge(9));
    let built = b.build().unwrap();
    assert_eq!(built.uniform_order(), Some(3));
    assert_eq!(built.edge_count(), 2);

    let edited = built.edit().build().unwrap();
    assert_eq!(edited.edge_members(0), &[0, 1, 2]);
    assert_eq!(edited.edge_members(1), &[1, 2, 3]);
}

#[test]
fn from_network_and_from_triangles_canonical() {
    // Complete graph K5 has 10 edges and C(5,3) = 10 triangles.
    let mut edges = Vec::new();
    for u in 0..5u32 {
        for v in (u + 1)..5 {
            edges.push((u, v));
        }
    }
    let net = Network::from_edges(5, edges).unwrap();
    let hg2 = Hypergraph::from_network(&net);
    assert_eq!(hg2.uniform_order(), Some(2));
    assert_eq!(hg2.edge_count(), 10);

    let ce = hg2.clique_expansion();
    assert_eq!(ce.endpoints(), net.endpoints());

    let hg3 = Hypergraph::from_triangles(&net);
    assert_eq!(hg3.uniform_order(), Some(3));
    assert_eq!(hg3.edge_count(), 10);
    // Verify canonical lexicographic order.
    let tris: Vec<&[u32]> = hg3.edge_rows().collect();
    for w in tris.windows(2) {
        assert!(w[0] < w[1], "triangles must be strictly lexicographically ordered");
    }
    assert_eq!(tris[0], &[0, 1, 2]);
    assert_eq!(tris[9], &[2, 3, 4]);
}

#[test]
fn duality_exact_involution_and_isolated_node_handling() {
    let hg = Hypergraph::from_parts(
        vec!["v0", "v1", "v2", "v3", "v4"],
        [
            (vec![0, 1, 2], 100),
            (vec![1, 2, 3], 200),
            (vec![2, 4], 300),
            (vec![0, 4], 400),
        ],
    )
    .unwrap();

    let d = hg.dual();
    assert_eq!(d.node_count(), 4);
    assert_eq!(d.edge_count(), 5);
    assert_eq!(d.nodes(), &[100, 200, 300, 400]);
    assert_eq!(d.edges(), &["v0", "v1", "v2", "v3", "v4"]);
    assert_eq!(d.edge_members(2), &[0, 1, 2]); // original vertex 2 is in edges 0,1,2

    let dd = d.dual();
    assert_eq!(dd.node_count(), hg.node_count());
    assert_eq!(dd.edge_count(), hg.edge_count());
    assert_eq!(dd.nodes(), hg.nodes());
    assert_eq!(dd.edges(), hg.edges());
    for e in 0..hg.edge_count() as u32 {
        assert_eq!(dd.edge_members(e), hg.edge_members(e));
    }
    for u in 0..hg.node_count() as u32 {
        assert_eq!(dd.incident_edges(u), hg.incident_edges(u));
    }

    // With isolated nodes (vertex 2 and vertex 4 isolated): dual skips empty hyperedges cleanly.
    let hg_iso = Hypergraph::from_hyperedges(5, [vec![0, 1], vec![1, 3]]).unwrap();
    let d_iso = hg_iso.dual();
    assert_eq!(d_iso.node_count(), 2);
    assert_eq!(d_iso.edge_count(), 3); // vertices 0, 1, 3
    assert_eq!(d_iso.edge_members(0), &[0]);
    assert_eq!(d_iso.edge_members(1), &[0, 1]);
    assert_eq!(d_iso.edge_members(2), &[1]);
}

#[test]
fn projections_clique_sline_levi_antichain_subhypergraph() {
    let hg = Hypergraph::from_hyperedges(
        7,
        [
            vec![0, 1, 2],
            vec![0, 1, 2, 3],
            vec![2, 3, 4],
            vec![4, 5],
            vec![0, 1, 2, 3], // duplicate of edge 1
        ],
    )
    .unwrap();

    // InverseOrderMinusOne preserves exact node degree on edges of size >= 2.
    let wce = hg.weighted_clique_expansion(CliqueWeightMode::InverseOrderMinusOne);
    for u in 0..hg.node_count() as u32 {
        let strength: f64 = wce.ties(u).unwrap().map(|(_, &w)| w).sum();
        assert!(
            (strength - hg.node_degree(u) as f64).abs() < 1e-12,
            "node {u}: strength {strength} != degree {}",
            hg.node_degree(u)
        );
    }

    // s_neighbors_edge and s_line_graph must match brute-force pairwise intersections.
    for s in 1..=4 {
        let lg = hg.s_line_graph(s);
        for e1 in 0..hg.edge_count() as u32 {
            let mut expected = Vec::new();
            for e2 in 0..hg.edge_count() as u32 {
                if e1 != e2
                    && sorted_intersection_len(hg.edge_members(e1), hg.edge_members(e2)) >= s
                {
                    expected.push(e2);
                }
            }
            assert_eq!(hg.s_neighbors_edge(e1, s), expected, "s={s}, e1={e1}");
            let mut lg_nbrs: Vec<u32> = lg.neighbors(e1).unwrap().iter().map(|n| n.node).collect();
            lg_nbrs.sort_unstable();
            assert_eq!(lg_nbrs, expected, "s_line_graph mismatch s={s}, e1={e1}");
            for (nbr, &w) in lg.ties(e1).unwrap() {
                assert_eq!(
                    w,
                    sorted_intersection_len(hg.edge_members(e1), hg.edge_members(nbr))
                );
            }
        }
    }

    // Bipartite incidence (Levi) graph.
    let levi = hg.bipartite_incidence_graph();
    assert_eq!(levi.node_count(), hg.node_count() + hg.edge_count());
    assert!(levi.nodes()[..hg.node_count()].iter().all(|&b| b));
    assert!(levi.nodes()[hg.node_count()..].iter().all(|&b| !b));
    for u in 0..hg.node_count() as u32 {
        assert_eq!(levi.degree_of(u).unwrap(), hg.node_degree(u));
    }
    for e in 0..hg.edge_count() as u32 {
        assert_eq!(
            levi.degree_of(hg.node_count() as u32 + e).unwrap(),
            hg.edge_size(e)
        );
    }

    // Antichain reduction drops strict subset {0,1,2} and duplicate {0,1,2,3}.
    let ac = hg.antichain_reduction();
    assert_eq!(ac.edge_count(), 3);
    assert_eq!(ac.edge_members(0), &[0, 1, 2, 3]);
    assert_eq!(ac.edge_members(1), &[2, 3, 4]);
    assert_eq!(ac.edge_members(2), &[4, 5]);

    // Subhypergraph (full containment) vs restricted_subhypergraph (trace).
    let sub = hg.subhypergraph(&[0, 1, 2, 3]).unwrap();
    assert_eq!(sub.node_count(), 4);
    assert_eq!(sub.edge_count(), 3); // edges 0, 1, 4
    let restricted = hg.restricted_subhypergraph(&[0, 1, 2, 3]).unwrap();
    assert_eq!(restricted.edge_count(), 4); // also includes {2, 3} from {2, 3, 4}
    assert_eq!(hg.subhypergraph(&[99]).unwrap_err(), HyperError::UnknownNode(99));
}

#[test]
fn two_uniform_equivalences_with_networky() {
    // Disconnected graph with 2 components + 1 isolated vertex (tests dangling PageRank,
    // Wasserman-Faust closeness, modularity, and Forman-Ricci curvature simultaneously!).
    let net = Network::from_edges(
        9,
        [
            (0, 1),
            (1, 2),
            (2, 0),
            (2, 3),
            (3, 4),
            (4, 5),
            (5, 3),
            (6, 7),
        ],
    )
    .unwrap();
    let hg = Hypergraph::from_network(&net);

    // 1. Clique expansion == original graph.
    assert_eq!(hg.clique_expansion().endpoints(), net.endpoints());

    // 2. s=1 edge components match line graph components; s=1 betweenness/closeness/harmonic
    //    match networky on s_line_graph(1).
    let line = hg.s_line_graph(1);
    let comps = edge_s_connected_components(&hg, 1);
    assert_eq!(comps, vec![vec![0, 1, 2, 3, 4, 5, 6], vec![7]]);
    assert_approx_slice(&edge_s_betweenness(&hg, 1), &betweenness_hops(&line).unwrap(), 1e-13);
    assert_approx_slice(&edge_s_closeness(&hg, 1), &closeness(&line), 1e-13);
    assert_approx_slice(&edge_s_harmonic(&hg, 1), &harmonic_hops(&line), 1e-13);

    // 3. hyper_pagerank matches networky::pagerank to < 1e-12.
    let pr_nx = pagerank(&net).unwrap();
    let pr_hg = hyper_pagerank(&hg).unwrap();
    assert_approx_slice(&pr_hg, &pr_nx, 1e-12);

    // 4. hyper_modularity matches networky::modularity to < 1e-12 across all 3 modes.
    let part_u32 = [0u32, 0, 0, 1, 1, 1, 2, 2, 3];
    let part_usize = [0usize, 0, 0, 1, 1, 1, 2, 2, 3];
    let q_net = modularity(&net, &part_u32, 1.0).unwrap();
    for mode in [
        HyperModularityMode::Strict,
        HyperModularityMode::Linear,
        HyperModularityMode::Majority,
    ] {
        let q_hg = hyper_modularity(&hg, &part_usize, mode);
        assert!(
            (q_hg - q_net).abs() < 1e-12,
            "mode {mode:?}: q_hg={q_hg} vs q_net={q_net}"
        );
    }

    // 5. hyper_forman_curvature matches networky::forman_ricci (4 - d(u) - d(v)) to < 1e-12.
    let f_net = forman_ricci(&net);
    let f_hg = hyper_forman_curvature(&hg);
    assert_approx_slice(&f_hg, &f_net, 1e-12);
    assert_approx_slice(&augmented_hyper_forman_curvature(&hg), &f_net, 1e-12);
    assert_approx_slice(&node_hyper_forman_curvature(&hg), &forman_ricci_node(&net), 1e-12);
}

#[test]
fn swalks_duality_and_higher_order_connectivity() {
    // Chain of 4 hyperedges with varying overlap sizes (s=1 connected, s=2 split into 2 pieces).
    let hg = Hypergraph::from_hyperedges(
        8,
        [
            vec![0, 1, 2],    // e0
            vec![1, 2, 3],    // e1 (shares 2 with e0)
            vec![3, 4, 5],    // e2 (shares 1 with e1)
            vec![4, 5, 6, 7], // e3 (shares 2 with e2)
            vec![6],          // e4 (size 1, skipped for s >= 2)
        ],
    )
    .unwrap();

    assert_eq!(edge_s_connected_components(&hg, 1), vec![vec![0, 1, 2, 3, 4]]);
    assert_eq!(
        edge_s_connected_components(&hg, 2),
        vec![vec![0, 1], vec![2, 3]]
    );
    assert_eq!(
        edge_s_shortest_paths(&hg, 1, 0),
        vec![Some(0), Some(1), Some(2), Some(3), Some(4)]
    );
    assert_eq!(
        edge_s_shortest_paths(&hg, 2, 0),
        vec![Some(0), Some(1), None, None, None]
    );
    assert_eq!(edge_s_shortest_paths(&hg, 2, 4), vec![None; 5]);

    // Exact duality between node s-walks on H and edge s-walks on H* (when no isolated nodes).
    let dual = hg.dual();
    for s in 1..=3 {
        assert_eq!(
            node_s_connected_components(&hg, s),
            edge_s_connected_components(&dual, s)
        );
        assert_approx_slice(
            &node_s_betweenness(&hg, s),
            &edge_s_betweenness(&dual, s),
            1e-14,
        );
        assert_approx_slice(
            &node_s_closeness(&hg, s),
            &edge_s_closeness(&dual, s),
            1e-14,
        );
        assert_approx_slice(
            &node_s_harmonic(&hg, s),
            &edge_s_harmonic(&dual, s),
            1e-14,
        );
        assert_approx_slice(
            &node_s_harmonic_normalized(&hg, s),
            &edge_s_harmonic_normalized(&dual, s),
            1e-14,
        );
    }
}

#[test]
fn spectral_cec_zec_hec_analytic_and_residuals() {
    // 1. Complete 3-uniform hypergraph K_6^(3): analytic symmetry x_i = 1/6.
    let k6_3 = generate_hypergraph(
        HyperGenerator::ErdosRenyiUniform { n: 6, m: 20, k: 3 },
        42,
    )
    .unwrap();

    let hec_k6 = hec_centrality(&k6_3).unwrap();
    assert!(hec_k6.residual < 1e-10, "hec K6 residual = {}", hec_k6.residual);
    let expected_hec_lambda = 10.0; // C(5, 2) = 10
    assert!((hec_k6.eigenvalue - expected_hec_lambda).abs() < 1e-10);
    assert_approx_slice(&hec_k6.scores, &[1.0 / 6.0; 6], 1e-10);

    let zec_k6 = zec_centrality(&k6_3).unwrap();
    assert!(zec_k6.residual < 1e-10, "zec K6 residual = {}", zec_k6.residual);
    let expected_zec_lambda = 10.0 / 6.0; // C(5,2) / n
    assert!((zec_k6.eigenvalue - expected_zec_lambda).abs() < 1e-10);
    assert_approx_slice(&zec_k6.scores, &[1.0 / 6.0; 6], 1e-10);

    // 2. Asymmetric 3-uniform hypergraph (hub + spoke + tail).
    let asym3 = Hypergraph::from_hyperedges(
        8,
        [
            vec![0, 1, 2],
            vec![0, 1, 3],
            vec![0, 2, 3],
            vec![0, 3, 4],
            vec![3, 4, 5],
            vec![4, 5, 6],
            vec![5, 6, 7],
        ],
    )
    .unwrap();

    // Verify CEC fixed-point equation against materialized clique expansion.
    let cec = cec_centrality(&asym3).unwrap();
    assert!(cec.residual < 1e-10, "cec residual = {}", cec.residual);
    assert!((cec.scores.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    let wce = asym3.weighted_clique_expansion(CliqueWeightMode::Count);
    let mut wx_ref = vec![0.0; asym3.node_count()];
    for u in 0..asym3.node_count() as u32 {
        for (v, &w) in wce.ties(u).unwrap() {
            wx_ref[u as usize] += w * cec.scores[v as usize];
        }
    }
    let cec_check: f64 = wx_ref
        .iter()
        .zip(&cec.scores)
        .map(|(&y, &x)| (y - cec.eigenvalue * x).abs())
        .sum();
    assert!(cec_check < 1e-10, "explicit CEC residual = {cec_check}");

    // Verify ZEC fixed-point equation T x^2 = lambda x independently.
    let zec = zec_centrality(&asym3).unwrap();
    assert!(zec.residual < 1e-10, "zec residual = {}", zec.residual);
    let tx2_zec = explicit_tensor_contract(&asym3, &zec.scores);
    let zec_check: f64 = tx2_zec
        .iter()
        .zip(&zec.scores)
        .map(|(&y, &x)| (y - zec.eigenvalue * x).abs())
        .sum();
    assert!(zec_check < 1e-10, "explicit ZEC residual = {zec_check}");

    // Verify HEC fixed-point equation T x^2 = lambda x^[2] independently.
    let hec = hec_centrality(&asym3).unwrap();
    assert!(hec.residual < 1e-10, "hec residual = {}", hec.residual);
    let tx2_hec = explicit_tensor_contract(&asym3, &hec.scores);
    let hec_check: f64 = tx2_hec
        .iter()
        .zip(&hec.scores)
        .map(|(&y, &x)| (y - hec.eigenvalue * x * x).abs())
        .sum();
    assert!(hec_check < 1e-10, "explicit HEC residual = {hec_check}");

    // 3. Asymmetric 4-uniform hypergraph (including an isolated node!).
    let asym4 = Hypergraph::from_hyperedges(
        9,
        [
            vec![0, 1, 2, 3],
            vec![0, 1, 2, 4],
            vec![1, 2, 4, 5],
            vec![2, 4, 5, 6],
            vec![4, 5, 6, 7],
            vec![0, 3, 6, 7],
        ],
    )
    .unwrap();
    let hec4 = hec_centrality(&asym4).unwrap();
    assert!(hec4.residual < 1e-10, "hec4 residual = {}", hec4.residual);
    assert_eq!(hec4.scores[8], 0.0); // isolated node
    let tx3_hec = explicit_tensor_contract(&asym4, &hec4.scores);
    let hec4_check: f64 = tx3_hec
        .iter()
        .zip(&hec4.scores)
        .map(|(&y, &x)| (y - hec4.eigenvalue * x.powi(3)).abs())
        .sum();
    assert!(hec4_check < 1e-10, "explicit HEC4 residual = {hec4_check}");

    let zec4 = zec_centrality(&asym4).unwrap();
    assert!(zec4.residual < 1e-10, "zec4 residual = {}", zec4.residual);
    assert_eq!(zec4.scores[8], 0.0);
    let tx3_zec = explicit_tensor_contract(&asym4, &zec4.scores);
    let zec4_check: f64 = tx3_zec
        .iter()
        .zip(&zec4.scores)
        .map(|(&y, &x)| (y - zec4.eigenvalue * x).abs())
        .sum();
    assert!(zec4_check < 1e-10, "explicit ZEC4 residual = {zec4_check}");

    // 4. Non-uniform hypergraph: HEC rejects with NotUniform, ZEC succeeds.
    let mixed = Hypergraph::from_hyperedges(5, [vec![0, 1, 2], vec![2, 3], vec![1, 3, 4]]).unwrap();
    assert_eq!(hec_centrality(&mixed).unwrap_err(), HyperError::NotUniform);
    let zec_mixed = zec_centrality(&mixed).unwrap();
    assert!(zec_mixed.residual < 1e-10);
}

#[test]
fn tudisco_higham_nonlinear_regimes_and_hec_identity() {
    // Mixed-order connected hypergraph.
    let hg = Hypergraph::from_hyperedges(
        7,
        [
            vec![0, 1, 2],
            vec![0, 1, 3, 4],
            vec![2, 3, 5],
            vec![3, 4, 5, 6],
            vec![0, 5, 6],
        ],
    )
    .unwrap();
    let opts = NonlinearOptions {
        max_iter: 3_000,
        tol: 1e-12,
    };

    for regime in [
        NonlinearRegime::Linear,
        NonlinearRegime::LogExp { alpha: 10.0 },
        NonlinearRegime::Max { p: 10.0 },
        NonlinearRegime::Max { p: 25.0 },
        NonlinearRegime::Power {
            p: 0.5,
            q: 0.5,
            r: 0.5,
            s: 0.5,
        },
    ] {
        let res = nonlinear_centrality(&hg, regime, opts).unwrap();
        assert!(
            res.residual < 1e-10,
            "regime {regime:?} residual = {}",
            res.residual
        );
        assert!((res.node_scores.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!((res.edge_scores.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(res.node_scores.iter().all(|&v| v > 0.0));
        assert!(res.edge_scores.iter().all(|&v| v > 0.0));
    }

    // Custom closures match Power(0.5, 0.5, 0.5, 0.5) exactly!
    let power_res = nonlinear_centrality(
        &hg,
        NonlinearRegime::Power {
            p: 0.5,
            q: 0.5,
            r: 0.5,
            s: 0.5,
        },
        opts,
    )
    .unwrap();
    let custom_res = nonlinear_centrality_custom(
        &hg,
        None,
        None,
        f64::sqrt,
        f64::sqrt,
        f64::sqrt,
        f64::sqrt,
        opts,
    )
    .unwrap();
    assert_approx_slice(&power_res.node_scores, &custom_res.node_scores, 1e-11);
    assert_approx_slice(&power_res.edge_scores, &custom_res.edge_scores, 1e-11);

    // Weighted nonlinear centrality.
    let nw = [1.0, 2.0, 1.5, 0.5, 1.0, 2.5, 1.0];
    let ew = [1.0, 3.0, 2.0, 1.0, 0.5];
    let wres = nonlinear_centrality_weighted(
        &hg,
        Some(&nw),
        Some(&ew),
        NonlinearRegime::LogExp { alpha: 10.0 },
        opts,
    )
    .unwrap();
    assert!(wres.residual < 1e-10);

    // Theoretical identity (Tudisco & Higham 2021): on a connected k-uniform hypergraph,
    // LogExp with alpha = k - 1 equals Benson's HEC!
    let hg3 = Hypergraph::from_hyperedges(
        6,
        [
            vec![0, 1, 2],
            vec![0, 1, 3],
            vec![1, 2, 4],
            vec![2, 3, 4],
            vec![3, 4, 5],
            vec![0, 4, 5],
        ],
    )
    .unwrap();
    let hec = hec_centrality(&hg3).unwrap();
    let logexp_k = nonlinear_centrality(
        &hg3,
        NonlinearRegime::LogExp { alpha: 2.0 },
        opts,
    )
    .unwrap();
    assert!(logexp_k.residual < 1e-10);
    assert_approx_slice(&hec.scores, &logexp_k.node_scores, 1e-9);
}

#[test]
fn hyper_pagerank_stationarity_and_options() {
    let hg = Hypergraph::from_hyperedges(
        6,
        [vec![0, 1, 2], vec![1, 2, 3, 4], vec![3, 4], vec![0, 3]],
    )
    .unwrap(); // node 5 is isolated (dangling)

    for allow_self_return in [false, true] {
        let opts = HyperPageRankOptions {
            alpha: 0.85,
            max_iter: 500,
            tol: 1e-12,
            allow_self_return,
        };
        let pr = hyper_pagerank_with(&hg, opts).unwrap();
        assert!((pr.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(pr.iter().all(|&p| p > 0.0));
        // Node 5 is isolated, so it only receives teleport + dangling mass.
        assert!(pr[5] < pr[3]);
    }

    let weights = [1.0, 5.0, 2.0, 0.5];
    let pr_w = hyper_pagerank_weighted(&hg, Some(&weights), HyperPageRankOptions::default()).unwrap();
    assert!((pr_w.iter().sum::<f64>() - 1.0).abs() < 1e-12);
}

#[test]
fn hyper_communities_recovers_planted_three_block_hypergraph() {
    // 1. Dense planted 3-block 3-uniform hypergraph: exact recovery under Strict and Linear.
    let hg_dense = generate_hypergraph(
        HyperGenerator::PlantedPartition {
            blocks: 3,
            block_size: 8,
            edge_size: 3,
            m_in: 56, // complete K_8^(3) per block
            m_out: 4,
        },
        12345,
    )
    .unwrap();
    let planted_dense: Vec<usize> = (0..24).map(|u| u / 8).collect();

    // Single community always has exact 0.0 modularity across all modes.
    let ones = vec![0usize; hg_dense.node_count()];
    for mode in [
        HyperModularityMode::Strict,
        HyperModularityMode::Linear,
        HyperModularityMode::Majority,
    ] {
        assert!(hyper_modularity(&hg_dense, &ones, mode).abs() < 1e-14);
    }

    for mode in [HyperModularityMode::Strict, HyperModularityMode::Linear] {
        let part = hyper_communities(
            &hg_dense,
            HyperCommunityOptions {
                mode,
                max_iterations: 20,
                seed: 7,
            },
        );
        let q_planted = hyper_modularity(&hg_dense, &planted_dense, mode);
        assert_eq!(part.community_count, 3, "mode {mode:?} should recover 3 blocks");
        assert_eq!(part.membership, planted_dense);
        assert!((part.modularity - q_planted).abs() < 1e-12);
        if mode == HyperModularityMode::Strict {
            assert!(part.modularity > 0.8);
        } else {
            assert!(part.modularity > 0.4);
        }

        // Strict determinism check.
        let part2 = hyper_communities(
            &hg_dense,
            HyperCommunityOptions {
                mode,
                max_iterations: 20,
                seed: 7,
            },
        );
        assert_eq!(part, part2);
    }

    // 2. Sparse planted 3-block 3-uniform hypergraph: Strict recovers exact 3 blocks;
    //    Linear & Majority always find partitions with modularity >= planted modularity.
    let hg_sparse = generate_hypergraph(
        HyperGenerator::PlantedPartition {
            blocks: 3,
            block_size: 12,
            edge_size: 3,
            m_in: 45,
            m_out: 8,
        },
        12345,
    )
    .unwrap();
    let planted_sparse: Vec<usize> = (0..36).map(|u| u / 12).collect();

    let strict_part = hyper_communities(
        &hg_sparse,
        HyperCommunityOptions {
            mode: HyperModularityMode::Strict,
            max_iterations: 20,
            seed: 7,
        },
    );
    assert_eq!(strict_part.community_count, 3);
    assert_eq!(strict_part.membership, planted_sparse);
    assert!(strict_part.modularity > 0.75);

    for mode in [HyperModularityMode::Linear, HyperModularityMode::Majority] {
        let part = hyper_communities(
            &hg_sparse,
            HyperCommunityOptions {
                mode,
                max_iterations: 20,
                seed: 7,
            },
        );
        let q_planted = hyper_modularity(&hg_sparse, &planted_sparse, mode);
        assert!(
            part.modularity + 1e-12 >= q_planted,
            "mode {mode:?} modularity {} < planted {}",
            part.modularity,
            q_planted
        );
    }

    // 3. Planted 3-block 4-uniform hypergraph: exact recovery under Strict and Linear.
    let hg4 = generate_hypergraph(
        HyperGenerator::PlantedPartition {
            blocks: 3,
            block_size: 8,
            edge_size: 4,
            m_in: 60,
            m_out: 3,
        },
        999,
    )
    .unwrap();
    let planted4: Vec<usize> = (0..24).map(|u| u / 8).collect();
    for mode in [HyperModularityMode::Strict, HyperModularityMode::Linear] {
        let part = hyper_communities(
            &hg4,
            HyperCommunityOptions {
                mode,
                max_iterations: 20,
                seed: 11,
            },
        );
        assert_eq!(part.community_count, 3, "4-uniform mode {mode:?}");
        assert_eq!(part.membership, planted4, "4-uniform mode {mode:?}");
        assert!(part.modularity > 0.6);
    }
}

#[test]
fn hyper_forman_curvature_augmented_and_simplicial() {
    // Filled triangle: 2-edges {0,1}, {1,2}, {0,2} plus 3-edge {0,1,2}.
    let filled_tri = Hypergraph::from_hyperedges(
        3,
        [vec![0, 1], vec![1, 2], vec![0, 2], vec![0, 1, 2]],
    )
    .unwrap();
    // Each vertex has degree 3:
    // Basic F(2-edge) = 4 - 6 = -2; F(3-edge) = 6 - 9 = -3.
    let f = hyper_forman_curvature(&filled_tri);
    assert_approx_slice(&f, &[-2.0, -2.0, -2.0, -3.0], 1e-14);

    // Augmented F_aug(2-edge) = #faces(2) + #cofaces(1) - #parallel(2) = 1.0!
    // Augmented F_aug(3-edge) = #faces(3) + #cofaces(0) - #parallel(3) = 0.0!
    let f_aug = augmented_hyper_forman_curvature(&filled_tri);
    assert_approx_slice(&f_aug, &[1.0, 1.0, 1.0, 0.0], 1e-14);
    for (a, b) in f_aug.iter().zip(&f) {
        assert!(a >= b);
    }

    let nf_aug = node_augmented_hyper_forman_curvature(&filled_tri);
    // Each node is incident to two 2-edges (+1 each) and one 3-edge (0) -> mean 2/3.
    assert_approx_slice(&nf_aug, &[2.0 / 3.0; 3], 1e-14);
}

#[test]
fn summary_and_generators_properties() {
    let k5_3 = generate_hypergraph(
        HyperGenerator::ErdosRenyiUniform { n: 5, m: 10, k: 3 },
        0,
    )
    .unwrap();
    let s = hyper_summary(&k5_3);
    assert_eq!(s.node_count, 5);
    assert_eq!(s.edge_count, 10);
    assert_eq!(s.isolated_nodes, 0);
    assert_eq!(s.min_edge_size, 3);
    assert_eq!(s.max_edge_size, 3);
    assert!((s.mean_edge_size - 3.0).abs() < 1e-14);
    assert!((s.mean_node_degree - 6.0).abs() < 1e-14);
    assert_eq!(s.degree_histogram, vec![(6, 5)]);
    assert_eq!(s.edge_size_histogram, vec![(3, 10)]);
    assert!((s.density - 1.0).abs() < 1e-12);
    // In K_5^(3), every pair of incident 3-edges at node u shares >= 2 vertices?
    // At node u, there are 4 other vertices, so 2 edges of size 2 among 4 vertices share >= 1
    // other vertex iff they aren't disjoint: out of C(6,2) = 15 pairs, 3 pairs are disjoint,
    // so 12/15 = 0.8!
    assert!((s.clustering_coefficient - 0.8).abs() < 1e-12);

    // RandomSimplicial is a genuine downward-closed simplicial complex.
    let sc = generate_hypergraph(
        HyperGenerator::RandomSimplicial {
            n: 15,
            p_edge: 0.45,
            p_tri: 0.6,
        },
        99,
    )
    .unwrap();
    let mut pairs = std::collections::HashSet::new();
    for m in sc.edge_rows() {
        if m.len() == 2 {
            pairs.insert((m[0], m[1]));
        }
    }
    for m in sc.edge_rows() {
        if m.len() == 3 {
            assert!(pairs.contains(&(m[0], m[1])));
            assert!(pairs.contains(&(m[0], m[2])));
            assert!(pairs.contains(&(m[1], m[2])));
        }
    }
}

#[cfg(feature = "parallel")]
#[test]
fn parallel_bit_exact_1_vs_4_threads_parity() {
    let hg = generate_hypergraph(
        HyperGenerator::ErdosRenyiUniform {
            n: 45,
            m: 120,
            k: 4,
        },
        2026,
    )
    .unwrap();

    let pool1 = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let pool4 = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();

    for s in [1usize, 2] {
        let (eb1, ec1, eh1, ehn1, nb1, nc1, nh1, nhn1) = pool1.install(|| {
            (
                edge_s_betweenness(&hg, s),
                edge_s_closeness(&hg, s),
                edge_s_harmonic(&hg, s),
                edge_s_harmonic_normalized(&hg, s),
                node_s_betweenness(&hg, s),
                node_s_closeness(&hg, s),
                node_s_harmonic(&hg, s),
                node_s_harmonic_normalized(&hg, s),
            )
        });
        let (eb4, ec4, eh4, ehn4, nb4, nc4, nh4, nhn4) = pool4.install(|| {
            (
                edge_s_betweenness(&hg, s),
                edge_s_closeness(&hg, s),
                edge_s_harmonic(&hg, s),
                edge_s_harmonic_normalized(&hg, s),
                node_s_betweenness(&hg, s),
                node_s_closeness(&hg, s),
                node_s_harmonic(&hg, s),
                node_s_harmonic_normalized(&hg, s),
            )
        });

        let assert_bits = |name: &str, a: &[f64], b: &[f64]| {
            assert_eq!(a.len(), b.len());
            for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
                assert_eq!(
                    x.to_bits(),
                    y.to_bits(),
                    "{name} (s={s}) bit mismatch at {i}: {x} vs {y}"
                );
            }
        };
        assert_bits("edge_s_betweenness", &eb1, &eb4);
        assert_bits("edge_s_closeness", &ec1, &ec4);
        assert_bits("edge_s_harmonic", &eh1, &eh4);
        assert_bits("edge_s_harmonic_normalized", &ehn1, &ehn4);
        assert_bits("node_s_betweenness", &nb1, &nb4);
        assert_bits("node_s_closeness", &nc1, &nc4);
        assert_bits("node_s_harmonic", &nh1, &nh4);
        assert_bits("node_s_harmonic_normalized", &nhn1, &nhn4);
    }
}
