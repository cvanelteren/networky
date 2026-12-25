#![allow(clippy::excessive_precision)]

use networky::directed::{
    HitsScores, ancestors, condensation_dag, dag_longest_path, descendants,
    directed_betweenness_by_distance, directed_betweenness_hops, directed_closeness,
    directed_closeness_outward, directed_edge_betweenness_by_distance,
    directed_edge_betweenness_hops, directed_eigenvector, directed_eigenvector_by,
    directed_harmonic_hops, directed_harmonic_outward_hops, directed_katz, directed_katz_by,
    directed_pagerank, directed_pagerank_by, generate_directed, group_in_degree_centrality,
    group_out_degree_centrality, hits, hits_by, in_degree, in_degree_centrality, in_strength_by,
    is_dag, is_strongly_connected, is_weakly_connected, out_degree, out_degree_centrality,
    out_strength_by, strongly_connected_components, topological_sort, trophic_differences,
    trophic_differences_by, trophic_incoherence_parameter, trophic_incoherence_parameter_by,
    trophic_levels, trophic_levels_by, weakly_connected_components,
};
use networky::{
    Centrality, CentralityError, DiCentrality, DiGenerator, DiNetwork, DiNetworkBuilder, Generator,
    Network, NetworkError, TrophicError, generate,
};

fn assert_close_slice(name: &str, actual: &[f64], expected: &[f64], tol: f64) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{name}: length mismatch ({} vs {})",
        actual.len(),
        expected.len()
    );
    let mut max_err = 0.0f64;
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        let err = (a - b).abs();
        if err > max_err {
            max_err = err;
        }
        assert!(
            err <= tol,
            "{name}[{i}]: actual={a:?} expected={b:?} err={err:.3e} > tol={tol:.1e}"
        );
    }
    let _ = max_err;
}

fn assert_close(name: &str, actual: f64, expected: f64, tol: f64) {
    let err = (actual - expected).abs();
    assert!(
        err <= tol,
        "{name}: actual={actual:?} expected={expected:?} err={err:.3e} > tol={tol:.1e}"
    );
}

// ============================================================================
// 1. Core DiNetwork & DiNetworkBuilder tests
// ============================================================================

#[test]
fn core_dinetwork_dual_csr_and_conversions() {
    // Reciprocal pair (0, 1) & (1, 0) plus one-way arcs
    let g = DiNetwork::from_edges(4, [(2, 0), (1, 0), (0, 1), (0, 2), (2, 3)]).unwrap();
    assert_eq!(g.node_count(), 4);
    assert_eq!(g.edge_count(), 5);
    assert_eq!(g.endpoints(), &[(0, 1), (0, 2), (1, 0), (2, 0), (2, 3)]);

    // Dual CSR: both out_neighbors and in_neighbors are sorted by neighbour ID and share edge IDs.
    let g_attr = g.clone().with_attributes(|id| id * 10, |u, v| u * 100 + v);
    assert_eq!(g.topology_id(), g_attr.topology_id());

    for u in 0..4u32 {
        let out = g_attr.out_neighbors(u).unwrap();
        assert!(out.windows(2).all(|w| w[0].node < w[1].node));
        for nbr in out {
            assert_eq!(g_attr.edges()[nbr.edge as usize], u * 100 + nbr.node);
            assert_eq!(g_attr.edge_between(u, nbr.node), Some(nbr.edge));
        }

        let inc = g_attr.in_neighbors(u).unwrap();
        assert!(inc.windows(2).all(|w| w[0].node < w[1].node));
        for nbr in inc {
            assert_eq!(g_attr.edges()[nbr.edge as usize], nbr.node * 100 + u);
            assert_eq!(g_attr.edge_between(nbr.node, u), Some(nbr.edge));
        }
    }

    assert_eq!(g_attr.out_degree(0), Some(2));
    assert_eq!(g_attr.in_degree(0), Some(2));
    assert_eq!(g_attr.total_degree(0), Some(4));
    assert_eq!(g_attr.out_degree(3), Some(0));
    assert_eq!(g_attr.in_degree(3), Some(1));
    assert_eq!(g_attr.out_degree(4), None);
    assert_eq!(g_attr.in_degree(4), None);
    assert_eq!(g_attr.total_degree(4), None);
    assert_eq!(g_attr.edge_between(3, 2), None);
    assert_eq!(g_attr.edge_between(0, 3), None);

    // Reversed preserves node and edge payloads along reversed arcs.
    let rev = g_attr.reversed();
    assert_eq!(rev.nodes(), g_attr.nodes());
    assert_eq!(rev.edge_count(), g_attr.edge_count());
    for (&(u, v), &payload) in g_attr.endpoints().iter().zip(g_attr.edges()) {
        let rev_eid = rev.edge_between(v, u).expect("reversed arc must exist");
        assert_eq!(rev.edges()[rev_eid as usize], payload);
    }

    // to_undirected merges reciprocal pairs cleanly.
    let undir = g.to_undirected();
    assert_eq!(undir.node_count(), 4);
    assert_eq!(undir.endpoints(), &[(0, 1), (0, 2), (2, 3)]);

    // from_undirected expands every undirected edge into both directions.
    let back = DiNetwork::from_undirected(&undir);
    assert_eq!(back.node_count(), 4);
    assert_eq!(back.edge_count(), 6);
    assert_eq!(
        back.endpoints(),
        &[(0, 1), (0, 2), (1, 0), (2, 0), (2, 3), (3, 2)]
    );
}

#[test]
fn core_dinetwork_validation_and_builder() {
    assert_eq!(
        DiNetwork::from_edges(3, [(0, 3)]).unwrap_err(),
        NetworkError::UnknownNode(3)
    );
    assert_eq!(
        DiNetwork::from_edges(3, [(3, 0)]).unwrap_err(),
        NetworkError::UnknownNode(3)
    );
    assert_eq!(
        DiNetwork::from_edges(3, [(1, 1)]).unwrap_err(),
        NetworkError::Loop(1)
    );
    assert_eq!(
        DiNetwork::from_edges(3, [(0, 1), (1, 0), (0, 1)]).unwrap_err(),
        NetworkError::Duplicate(0, 1)
    );

    let mut b = DiNetwork::builder(4);
    b.add_edge(0, 1).unwrap();
    b.add_edge(1, 0).unwrap(); // reciprocal allowed
    assert_eq!(b.add_edge(0, 1), Err(NetworkError::Duplicate(0, 1)));
    assert_eq!(b.add_edge(2, 2), Err(NetworkError::Loop(2)));
    // Atomic batch rejection: valid arc (2, 3) must NOT be added if (0, 1) duplicates
    assert_eq!(
        b.add_edges([(2, 3), (0, 1)]),
        Err(NetworkError::Duplicate(0, 1))
    );
    b.add_edges([(2, 3), (3, 0)]).unwrap();
    assert_eq!(b.remove_edge(3, 2), Err(NetworkError::MissingEdge(3, 2)));
    b.remove_edge(2, 3).unwrap();
    let g = b.build().unwrap();
    assert_eq!(g.endpoints(), &[(0, 1), (1, 0), (3, 0)]);

    // Attributed builder & edit roundtrip
    let mut ab = DiNetworkBuilder::from_nodes(vec!["a", "b", "c"]).unwrap();
    ab.add_edge_with(2, 0, 3.5).unwrap();
    ab.add_edge_with(0, 1, 1.25).unwrap();
    let ag = ab.build().unwrap();
    assert_eq!(ag.nodes(), &["a", "b", "c"]);
    assert_eq!(ag.edges(), &[1.25, 3.5]);
    let mut edited = ag.edit();
    edited.add_edge_with(1, 2, 2.0).unwrap();
    let ag2 = edited.build().unwrap();
    assert_eq!(ag2.endpoints(), &[(0, 1), (1, 2), (2, 0)]);
    assert_eq!(ag2.edges(), &[1.25, 2.0, 3.5]);
}

// ============================================================================
// 2. Directed Generators
// ============================================================================

#[test]
fn directed_generators_determinism_and_invariants() {
    let er1 = generate_directed(DiGenerator::ErdosRenyi { n: 60, p: 0.1 }, 42).unwrap();
    let er2 = generate_directed(DiGenerator::ErdosRenyi { n: 60, p: 0.1 }, 42).unwrap();
    assert_eq!(er1.endpoints(), er2.endpoints());
    assert!(er1.edge_count() > 100);

    let er_full = generate_directed(DiGenerator::ErdosRenyi { n: 8, p: 1.0 }, 1).unwrap();
    assert_eq!(er_full.edge_count(), 8 * 7);
    let er_empty = generate_directed(DiGenerator::ErdosRenyi { n: 8, p: 0.0 }, 1).unwrap();
    assert_eq!(er_empty.edge_count(), 0);

    let dag = generate_directed(DiGenerator::RandomDag { n: 80, p: 0.15 }, 99).unwrap();
    assert!(dag.is_dag());
    assert!(dag.endpoints().iter().all(|&(u, v)| u < v));
    assert!(dag.edge_count() > 100);

    let ldag = generate_directed(
        DiGenerator::LayeredDag {
            layers: vec![4, 6, 5, 3],
            p: 0.5,
        },
        7,
    )
    .unwrap();
    assert_eq!(ldag.node_count(), 18);
    assert!(ldag.is_dag());
    for &(u, v) in ldag.endpoints() {
        let layer = |x: u32| {
            if x < 4 {
                0
            } else if x < 10 {
                1
            } else if x < 15 {
                2
            } else {
                3
            }
        };
        assert_eq!(layer(v), layer(u) + 1);
    }

    let ring = generate_directed(DiGenerator::DirectedRing { n: 10 }, 0).unwrap();
    assert_eq!(ring.edge_count(), 10);
    assert!(ring.is_strongly_connected());
    assert!(!ring.is_dag());
    assert!(generate_directed(DiGenerator::DirectedRing { n: 1 }, 0).is_err());

    let sf1 = generate_directed(
        DiGenerator::DirectedScaleFree {
            n: 200,
            alpha: 0.41,
            beta: 0.54,
            gamma: 0.05,
        },
        12345,
    )
    .unwrap();
    let sf2 = generate_directed(
        DiGenerator::DirectedScaleFree {
            n: 200,
            alpha: 0.41,
            beta: 0.54,
            gamma: 0.05,
        },
        12345,
    )
    .unwrap();
    assert_eq!(sf1.node_count(), 200);
    assert_eq!(sf1.endpoints(), sf2.endpoints());
    assert!(sf1.edge_count() >= 200);

    // Parameter validation
    assert!(generate_directed(DiGenerator::ErdosRenyi { n: 5, p: -0.1 }, 0).is_err());
    assert!(generate_directed(DiGenerator::RandomDag { n: 5, p: 1.5 }, 0).is_err());
    assert!(
        generate_directed(
            DiGenerator::DirectedScaleFree {
                n: 10,
                alpha: 0.0,
                beta: 1.0,
                gamma: 0.0
            },
            0
        )
        .is_err()
    );
    assert!(
        generate_directed(
            DiGenerator::DirectedScaleFree {
                n: 10,
                alpha: 0.5,
                beta: 0.5,
                gamma: 0.5
            },
            0
        )
        .is_err()
    );
}

// ============================================================================
// 3. Structural Algorithms (Tarjan SCC, Condensation, Topo, Longest Path)
// ============================================================================

#[test]
fn structure_sccs_condensation_topo_and_reachability() {
    // 3 SCCs: {0, 1, 2}, {3, 4}, {5}, plus disconnected component {6} -> {7}
    let g = DiNetwork::from_edges(
        8,
        [
            (0, 1),
            (1, 2),
            (2, 0),
            (1, 3),
            (3, 4),
            (4, 3),
            (4, 5),
            (0, 5),
            (6, 7),
        ],
    )
    .unwrap();

    let sccs = strongly_connected_components(&g);
    assert_eq!(
        sccs,
        vec![vec![0, 1, 2], vec![3, 4], vec![5], vec![6], vec![7]]
    );
    assert!(!is_strongly_connected(&g));
    assert!(!is_weakly_connected(&g));
    assert_eq!(
        weakly_connected_components(&g),
        vec![vec![0, 1, 2, 3, 4, 5], vec![6, 7]]
    );
    assert!(!is_dag(&g));
    assert_eq!(topological_sort(&g), None);
    assert_eq!(dag_longest_path(&g), None);

    let (cond, map) = condensation_dag(&g);
    assert!(cond.is_dag());
    assert_eq!(cond.node_count(), 5);
    assert_eq!(map, vec![0, 0, 0, 1, 1, 2, 3, 4]);
    assert_eq!(cond.endpoints(), &[(0, 1), (0, 2), (1, 2), (3, 4)]);
    assert_eq!(cond.nodes()[0], vec![0, 1, 2]);
    assert_eq!(cond.nodes()[1], vec![3, 4]);

    // Ancestors & descendants exclude self and are sorted ascending
    assert_eq!(ancestors(&g, 5), vec![0, 1, 2, 3, 4]);
    assert_eq!(descendants(&g, 3), vec![4, 5]);
    assert_eq!(ancestors(&g, 6), Vec::<u32>::new());
    assert_eq!(descendants(&g, 7), Vec::<u32>::new());
    assert_eq!(ancestors(&g, 99), Vec::<u32>::new());

    // Canonical lexicographic topological sort & longest path on a DAG
    let dag = DiNetwork::from_edges(6, [(5, 2), (5, 0), (4, 0), (4, 1), (2, 3), (3, 1)]).unwrap();
    assert!(dag.is_dag());
    assert_eq!(dag.topological_sort(), Some(vec![4, 5, 0, 2, 3, 1]));
    assert_eq!(dag.dag_longest_path(), Some(vec![5, 2, 3, 1]));
}

#[test]
fn iterative_tarjan_handles_deep_chain_without_stack_overflow() {
    let n = 20_000u32;
    let edges = (0..(n - 1)).map(|i| (i, i + 1)).chain(std::iter::once((n - 1, 0)));
    let cycle = DiNetwork::from_edges(n, edges).unwrap();
    assert!(cycle.is_strongly_connected());
    let sccs = cycle.strongly_connected_components();
    assert_eq!(sccs.len(), 1);
    assert_eq!(sccs[0].len(), n as usize);

    let chain = DiNetwork::from_edges(n, (0..(n - 1)).map(|i| (i, i + 1))).unwrap();
    assert!(chain.is_dag());
    assert_eq!(chain.strongly_connected_components().len(), n as usize);
    assert_eq!(chain.dag_longest_path().unwrap().len(), n as usize);
}

// ============================================================================
// 4. NetworkX 3.5 Exact Parity Suite (< 1e-10 on every metric)
// ============================================================================

#[test]
fn networkx_parity_strongly_connected_weighted_g1() {
    let raw = [
        (0, 1, 2.0_f64),
        (0, 2, 1.0),
        (1, 2, 3.0),
        (1, 3, 1.5),
        (2, 0, 1.0),
        (2, 4, 2.5),
        (3, 1, 0.5),
        (3, 4, 1.0),
        (3, 5, 2.0),
        (4, 5, 1.5),
        (5, 0, 3.0),
        (5, 2, 1.0),
    ];
    let g = DiNetwork::from_parts(vec![(); 6], raw).unwrap();

    assert_eq!(in_degree(&g), vec![2, 2, 3, 1, 2, 2]);
    assert_eq!(out_degree(&g), vec![2, 2, 2, 3, 1, 2]);
    assert_eq!(g.in_degrees(), vec![2, 2, 3, 1, 2, 2]);
    assert_eq!(g.out_degrees(), vec![2, 2, 2, 3, 1, 2]);

    assert_close_slice(
        "g1 in_degree_centrality",
        &in_degree_centrality(&g),
        &[0.4, 0.4, 0.6, 0.2, 0.4, 0.4],
        1e-12,
    );
    assert_close_slice(
        "g1 out_degree_centrality",
        &out_degree_centrality(&g),
        &[0.4, 0.4, 0.4, 0.6, 0.2, 0.4],
        1e-12,
    );
    assert_close_slice(
        "g1 in_strength_by",
        &in_strength_by(&g, |&w| w).unwrap(),
        &[4.0, 2.5, 5.0, 1.5, 3.5, 3.5],
        1e-12,
    );
    assert_close_slice(
        "g1 out_strength_by",
        &out_strength_by(&g, |&w| w).unwrap(),
        &[3.0, 4.5, 3.5, 3.5, 1.5, 4.0],
        1e-12,
    );

    assert_close(
        "g1 group_in_degree_centrality",
        group_in_degree_centrality(&g, &[0, 3]).unwrap(),
        0.75,
        1e-12,
    );
    assert_close(
        "g1 group_out_degree_centrality",
        group_out_degree_centrality(&g, &[0, 3]).unwrap(),
        1.0,
        1e-12,
    );

    // PageRank (unweighted & weighted)
    assert_close_slice(
        "g1 pagerank unweighted",
        &directed_pagerank(&g, 0.85, 1e-13, 1000).unwrap(),
        &[
            0.20513867399829325,
            0.13559519065759115,
            0.24557934489619643,
            0.08262795602951817,
            0.15278247578920612,
            0.17827635862919461,
        ],
        1e-11,
    );
    assert_close_slice(
        "g1 pagerank weighted",
        &directed_pagerank_by(&g, |&w| w, 0.85, 1e-13, 1000).unwrap(),
        &[
            0.20417573583481283,
            0.14885667643609973,
            0.20993260919158149,
            0.06717605832354159,
            0.16877326974490539,
            0.20108565046905835,
        ],
        1e-11,
    );

    // HITS (unweighted & weighted)
    let HitsScores { hubs, authorities } = hits(&g, 1e-13, 1000).unwrap();
    assert_close_slice(
        "g1 hits hubs unweighted",
        &hubs,
        &[
            0.20763677511120135,
            0.14233465722252017,
            0.15589377838885743,
            0.24493521133833696,
            0.06530211788868116,
            0.18389746005040294,
        ],
        1e-11,
    );
    assert_close_slice(
        "g1 hits authorities unweighted",
        &authorities,
        &[
            0.15589377838885743,
            0.20763677511120138,
            0.24493521133833693,
            0.06530211788868116,
            0.18389746005040306,
            0.14233465722252023,
        ],
        1e-11,
    );

    let hits_w = hits_by(&g, |&w| w, 1e-13, 1000).unwrap();
    assert_close_slice(
        "g1 hits hubs weighted",
        &hits_w.hubs,
        &[
            0.13955581642759096,
            0.34959466401037675,
            0.13524703977308331,
            0.05208952551489443,
            0.012142492138581205,
            0.3113704621354732,
        ],
        1e-11,
    );
    assert_close_slice(
        "g1 hits authorities weighted",
        &hits_w.authorities,
        &[
            0.27340810429903373,
            0.07802082968313369,
            0.38343826732246772,
            0.1340738689949178,
            0.09976616605253356,
            0.031292763647913585,
        ],
        1e-11,
    );

    // Katz (unweighted & weighted)
    assert_close_slice(
        "g1 katz unweighted",
        &directed_katz(&g, 0.1, 1.0, 1e-13, 1000).unwrap(),
        &[
            0.41204496352887554,
            0.40465748358334896,
            0.44883200749099783,
            0.36719885053526991,
            0.408336187979561,
            0.40428660602841771,
        ],
        1e-11,
    );
    assert_close_slice(
        "g1 katz weighted",
        &directed_katz_by(&g, |&w| w, 0.05, 1.0, 1e-13, 1000).unwrap(),
        &[
            0.42318238923071355,
            0.39153211181193409,
            0.44026547084762468,
            0.36934515246317912,
            0.41348068555639467,
            0.40792581074033085,
        ],
        1e-11,
    );

    // Eigenvector (unweighted & weighted)
    assert_close_slice(
        "g1 eigenvector unweighted",
        &directed_eigenvector(&g, 1e-13, 1000).unwrap(),
        &[
            0.47682920652805411,
            0.34640911234171284,
            0.59619012010503403,
            0.1821098266599388,
            0.40915802542467172,
            0.31083387306094634,
        ],
        1e-11,
    );
    assert_close_slice(
        "g1 eigenvector weighted",
        &directed_eigenvector_by(&g, |&w| w, 1e-13, 1000).unwrap(),
        &[
            0.47726777412903154,
            0.32317471072885162,
            0.55480260028751993,
            0.15201937304147942,
            0.48263212983866116,
            0.3223724403619555,
        ],
        1e-11,
    );

    // Betweenness (hops & weighted integer distances = round(w * 2))
    assert_close_slice(
        "g1 betweenness hops",
        &directed_betweenness_hops(&g).unwrap(),
        &[0.3, 0.25, 0.2, 0.1, 0.075, 0.275],
        1e-12,
    );
    assert_close_slice(
        "g1 betweenness by distance",
        &directed_betweenness_by_distance(&g, |&w| (w * 2.0).round() as u32).unwrap(),
        &[0.3, 0.2, 0.55, 0.1, 0.1, 0.3],
        1e-12,
    );

    // Edge betweenness (hops & weighted)
    assert_close_slice(
        "g1 edge betweenness hops",
        &directed_edge_betweenness_hops(&g).unwrap(),
        &[
            0.28333333333333333,
            0.08333333333333333,
            0.1,
            0.23333333333333334,
            0.13333333333333333,
            0.16666666666666666,
            0.05,
            0.05,
            0.13333333333333333,
            0.21666666666666667,
            0.23333333333333334,
            0.11666666666666667,
        ],
        1e-12,
    );
    assert_close_slice(
        "g1 edge betweenness by distance",
        &directed_edge_betweenness_by_distance(&g, |&w| (w * 2.0).round() as u32).unwrap(),
        &[
            0.26666666666666666,
            0.1,
            0.06666666666666667,
            0.23333333333333334,
            0.36666666666666664,
            0.16666666666666666,
            0.03333333333333333,
            0.06666666666666667,
            0.13333333333333333,
            0.23333333333333334,
            0.0,
            0.36666666666666664,
        ],
        1e-12,
    );

    // Closeness & Harmonic (inward default matching NX, and outward)
    assert_close_slice(
        "g1 closeness inward",
        &directed_closeness(&g),
        &[
            0.625,
            0.55555555555555558,
            0.7142857142857143,
            0.38461538461538464,
            0.625,
            0.55555555555555558,
        ],
        1e-12,
    );
    assert_close_slice(
        "g1 closeness outward",
        &directed_closeness_outward(&g),
        &[
            0.55555555555555558,
            0.625,
            0.55555555555555558,
            0.7142857142857143,
            0.41666666666666669,
            0.55555555555555558,
        ],
        1e-12,
    );
    assert_close_slice(
        "g1 harmonic inward",
        &directed_harmonic_hops(&g),
        &[
            3.5,
            3.3333333333333335,
            4.0,
            2.4166666666666665,
            3.5,
            3.333333333333333,
        ],
        1e-12,
    );
    assert_close_slice(
        "g1 harmonic outward",
        &directed_harmonic_outward_hops(&g),
        &[
            3.3333333333333335,
            3.5,
            3.333333333333333,
            4.0,
            2.583333333333333,
            3.3333333333333335,
        ],
        1e-12,
    );
}

#[test]
fn networkx_parity_disconnected_dangling_g2() {
    let g = DiNetwork::from_edges(
        8,
        [
            (0, 1),
            (1, 2),
            (2, 0),
            (1, 3),
            (3, 4),
            (4, 3),
            (4, 5),
            (0, 5),
            (6, 7),
        ],
    )
    .unwrap();

    assert_close(
        "g2 group_in",
        g.group_in_degree_centrality(&[1, 3, 7]).unwrap(),
        0.6,
        1e-12,
    );
    assert_close(
        "g2 group_out",
        g.group_out_degree_centrality(&[1, 3, 7]).unwrap(),
        0.4,
        1e-12,
    );

    assert_close_slice(
        "g2 pagerank",
        &g.directed_pagerank(0.85, 1e-13, 1000).unwrap(),
        &[
            0.12414495726587625,
            0.10028442279984612,
            0.09014369565178797,
            0.17274503708121064,
            0.19435609748072902,
            0.18288576422926883,
            0.04752281596184407,
            0.08791720952943698,
        ],
        1e-11,
    );
    assert_close_slice(
        "g2 katz",
        &g.directed_katz(0.1, 1.0, 1e-13, 1000).unwrap(),
        &[
            0.34847541140234056,
            0.34847541140234056,
            0.34847541140234056,
            0.38367494790762474,
            0.35199536505286672,
            0.38367494790762474,
            0.31362787026210681,
            0.34499065728831751,
        ],
        1e-11,
    );
    assert_close_slice(
        "g2 betweenness",
        &g.directed_betweenness_hops().unwrap(),
        &[
            0.10714285714285714,
            0.11904761904761904,
            0.03571428571428571,
            0.08333333333333333,
            0.03571428571428571,
            0.0,
            0.0,
            0.0,
        ],
        1e-12,
    );
    assert_close_slice(
        "g2 edge_betweenness",
        &g.directed_edge_betweenness_hops().unwrap(),
        &[
            0.125,
            0.04464285714285714,
            0.0625,
            0.11607142857142856,
            0.11607142857142856,
            0.09821428571428571,
            0.017857142857142856,
            0.04464285714285714,
            0.017857142857142856,
        ],
        1e-12,
    );
    assert_close_slice(
        "g2 closeness inward",
        &g.directed_closeness(),
        &[
            0.19047619047619047,
            0.19047619047619047,
            0.19047619047619047,
            0.32653061224489793,
            0.22857142857142856,
            0.39682539682539686,
            0.0,
            0.14285714285714285,
        ],
        1e-12,
    );
    assert_close_slice(
        "g2 closeness outward",
        &g.directed_closeness_outward(),
        &[
            0.39682539682539686,
            0.39682539682539686,
            0.29761904761904762,
            0.19047619047619047,
            0.2857142857142857,
            0.0,
            0.14285714285714285,
            0.0,
        ],
        1e-12,
    );
    assert_close_slice(
        "g2 harmonic inward",
        &g.directed_harmonic_hops(),
        &[
            1.5,
            1.5,
            1.5,
            2.833333333333333,
            2.083333333333333,
            3.333333333333333,
            0.0,
            1.0,
        ],
        1e-12,
    );
    assert_close_slice(
        "g2 harmonic outward",
        &g.directed_harmonic_outward_hops(),
        &[
            3.3333333333333335,
            3.3333333333333335,
            2.583333333333333,
            1.5,
            2.0,
            0.0,
            1.0,
            0.0,
        ],
        1e-12,
    );
}

#[test]
fn networkx_parity_trophic_dag_g3_and_cyclic_food_web_g4() {
    // G3: 7-node DAG food web with omnivory
    let g3 = DiNetwork::from_parts(
        vec![(); 7],
        [
            (0, 2, 1.0_f64),
            (0, 3, 2.0),
            (1, 3, 1.5),
            (1, 4, 3.0),
            (2, 4, 0.5),
            (2, 5, 2.0),
            (3, 5, 1.0),
            (4, 6, 2.5),
            (5, 6, 1.5),
            (0, 6, 0.25),
        ],
    )
    .unwrap();

    assert_close_slice(
        "g3 trophic_levels unweighted",
        &trophic_levels(&g3).unwrap(),
        &[1.0, 1.0, 2.0, 2.0, 2.5, 3.0, 3.1666666666666665],
        1e-12,
    );
    assert_close_slice(
        "g3 trophic_differences unweighted",
        &trophic_differences(&g3).unwrap(),
        &[
            1.0,
            1.0,
            2.1666666666666665,
            1.0,
            1.5,
            0.5,
            1.0,
            1.0,
            0.66666666666666652,
            0.16666666666666652,
        ],
        1e-12,
    );
    assert_close(
        "g3 trophic_incoherence unweighted",
        trophic_incoherence_parameter(&g3, false).unwrap(),
        0.51639777949432231,
        1e-12,
    );
    assert_close(
        "g3 trophic_incoherence cannibalism=true",
        trophic_incoherence_parameter(&g3, true).unwrap(),
        0.51639777949432231,
        1e-12,
    );

    assert_close_slice(
        "g3 trophic_levels weighted",
        &trophic_levels_by(&g3, |&w| w).unwrap(),
        &[
            1.0,
            1.0,
            2.0,
            2.0,
            2.1428571428571428,
            3.0,
            3.3781512605042017,
        ],
        1e-12,
    );
    assert_close_slice(
        "g3 trophic_differences weighted",
        &trophic_differences_by(&g3, |&w| w).unwrap(),
        &[
            1.0,
            1.0,
            2.3781512605042017,
            1.0,
            1.1428571428571428,
            0.14285714285714279,
            1.0,
            1.0,
            1.2352941176470589,
            0.37815126050420167,
        ],
        1e-12,
    );
    assert_close(
        "g3 trophic_incoherence weighted",
        trophic_incoherence_parameter_by(&g3, |&w| w, false).unwrap(),
        0.55576721560199893,
        1e-12,
    );

    // G4: 7-node cyclic food web with TWO non-trivial SCCs ({2, 3, 4} and {5, 6})
    let g4 = DiNetwork::from_parts(
        vec![(); 7],
        [
            (0, 2, 2.0_f64),
            (1, 3, 1.0),
            (2, 3, 3.0),
            (3, 4, 1.5),
            (4, 2, 0.5),
            (2, 5, 2.0),
            (4, 5, 1.0),
            (5, 6, 4.0),
            (6, 5, 1.0),
            (1, 6, 0.5),
        ],
    )
    .unwrap();

    assert_close_slice(
        "g4 trophic_levels unweighted",
        &g4.trophic_levels().unwrap(),
        &[
            1.0,
            1.0,
            3.6666666666666665,
            3.3333333333333335,
            4.333333333333333,
            5.0,
            4.0,
        ],
        1e-12,
    );
    assert_close_slice(
        "g4 trophic_differences unweighted",
        &g4.trophic_differences().unwrap(),
        &[
            2.6666666666666665,
            2.3333333333333335,
            3.0,
            -0.33333333333333304,
            1.3333333333333335,
            1.0,
            -0.66666666666666652,
            0.66666666666666696,
            -1.0,
            1.0,
        ],
        1e-12,
    );
    assert_close(
        "g4 trophic_incoherence unweighted",
        g4.trophic_incoherence_parameter(false).unwrap(),
        1.3165611772087666,
        1e-12,
    );

    assert_close_slice(
        "g4 trophic_levels weighted",
        &g4.trophic_levels_by(|&w| w).unwrap(),
        &[
            1.0,
            1.0,
            2.6470588235294121,
            3.2352941176470589,
            4.2352941176470589,
            4.7058823529411766,
            5.2941176470588225,
        ],
        1e-12,
    );
    assert_close_slice(
        "g4 trophic_differences weighted",
        &g4.trophic_differences_by(|&w| w).unwrap(),
        &[
            1.6470588235294121,
            2.2352941176470589,
            4.2941176470588225,
            0.58823529411764675,
            2.0588235294117645,
            1.0,
            -1.5882352941176467,
            0.47058823529411775,
            0.58823529411764586,
            -0.58823529411764586,
        ],
        1e-12,
    );
    assert_close(
        "g4 trophic_incoherence weighted",
        g4.trophic_incoherence_parameter_by(|&w| w, false).unwrap(),
        1.5397388894714794,
        1e-12,
    );
}

#[test]
fn trophic_large_cyclic_scc_uses_sparse_solver_accurately() {
    // 1 basal node (0) feeding into a 300-node strongly connected component (> 256 threshold)
    let k = 300u32;
    let n = k + 1;
    let mut edges = Vec::new();
    // Feed basal node into several nodes of the SCC
    for j in (1..n).step_by(15) {
        edges.push((0, j));
    }
    // Directed cycle + chords inside 1..n
    for i in 1..n {
        let next = if i + 1 < n { i + 1 } else { 1 };
        edges.push((i, next));
        let skip = 1 + ((i - 1 + 7) % k);
        if skip != i && skip != next {
            edges.push((i, skip));
        }
    }
    let g = DiNetwork::from_edges(n, edges).unwrap();
    let levels = trophic_levels(&g).unwrap();
    assert_eq!(levels[0], 1.0);
    // Verify exact Levine fixed-point equation on every non-basal node:
    // s_i == 1 + (1 / in_deg(i)) * sum_{j -> i} s_j
    let mut max_res = 0.0f64;
    for u in 1..n {
        let inc = g.in_neighbors(u).unwrap();
        let rhs = 1.0 + inc.iter().map(|nbr| levels[nbr.node as usize]).sum::<f64>() / inc.len() as f64;
        let res = (levels[u as usize] - rhs).abs();
        if res > max_res {
            max_res = res;
        }
    }
    assert!(
        max_res < 1e-11,
        "sparse cyclic trophic residual {max_res:.3e} exceeds 1e-11"
    );
}

// ============================================================================
// 5. Undirected <-> Directed Parity & Edge Cases
// ============================================================================

#[test]
fn symmetric_directed_matches_undirected_networky_centralities() {
    let undir = generate(25, Generator::SmallWorld {
        degree: 4,
        rewire_pct: 25.0,
        seed: 7,
    })
    .unwrap();
    let sym = DiNetwork::from_undirected(&undir);

    assert_close_slice(
        "sym in_degree_centrality",
        &sym.in_degree_centrality(),
        &undir.degree_centrality(),
        1e-14,
    );
    assert_close_slice(
        "sym out_degree_centrality",
        &sym.out_degree_centrality(),
        &undir.degree_centrality(),
        1e-14,
    );
    assert_close_slice(
        "sym pagerank",
        &sym.directed_pagerank(0.85, 1e-12, 1000).unwrap(),
        &undir.pagerank_with(0.85, 1000, 1e-12).unwrap(),
        1e-11,
    );
    assert_close_slice(
        "sym eigenvector",
        &sym.directed_eigenvector(1e-12, 1000).unwrap(),
        &undir.eigenvector_with(1000, 1e-12).unwrap(),
        1e-11,
    );
    assert_close_slice(
        "sym katz",
        &sym.directed_katz(0.1, 1.0, 1e-12, 1000).unwrap(),
        &undir.katz_by(|_| 1.0, 0.1, 1.0, 1000, 1e-12).unwrap(),
        1e-11,
    );
    assert_close_slice(
        "sym betweenness",
        &sym.directed_betweenness_hops().unwrap(),
        &undir.betweenness_hops().unwrap(),
        1e-12,
    );
    assert_close_slice(
        "sym closeness inward",
        &sym.directed_closeness(),
        &undir.closeness(),
        1e-12,
    );
    assert_close_slice(
        "sym closeness outward",
        &sym.directed_closeness_outward(),
        &undir.closeness(),
        1e-12,
    );
    assert_close_slice(
        "sym harmonic inward",
        &sym.directed_harmonic_hops(),
        &undir.harmonic_hops(),
        1e-12,
    );
    assert_close_slice(
        "sym harmonic outward",
        &sym.directed_harmonic_outward_hops(),
        &undir.harmonic_hops(),
        1e-12,
    );
}

#[test]
fn edge_cases_and_error_handling() {
    let empty = DiNetwork::from_edges(0, []).unwrap();
    assert!(in_degree(&empty).is_empty());
    assert!(in_degree_centrality(&empty).is_empty());
    assert!(directed_closeness(&empty).is_empty());
    assert!(directed_harmonic_hops(&empty).is_empty());
    assert!(directed_betweenness_hops(&empty).unwrap().is_empty());
    assert!(directed_edge_betweenness_hops(&empty).unwrap().is_empty());
    assert!(directed_pagerank(&empty, 0.85, 1e-8, 100).unwrap().is_empty());
    assert!(directed_katz(&empty, 0.1, 1.0, 1e-8, 100).unwrap().is_empty());
    assert_eq!(
        directed_eigenvector(&empty, 1e-8, 100),
        Err(CentralityError::EmptyGraph)
    );
    assert_eq!(
        hits(&empty, 1e-8, 100).unwrap(),
        HitsScores {
            hubs: vec![],
            authorities: vec![]
        }
    );
    assert_eq!(trophic_levels(&empty), Err(TrophicError::EmptyGraph));
    let conv: CentralityError = TrophicError::EmptyGraph.into();
    assert_eq!(conv, CentralityError::EmptyGraph);

    // Singleton
    let single = DiNetwork::from_edges(1, []).unwrap();
    assert_eq!(in_degree_centrality(&single), vec![1.0]);
    assert_eq!(out_degree_centrality(&single), vec![1.0]);
    assert_eq!(directed_closeness(&single), vec![0.0]);
    assert_eq!(directed_harmonic_hops(&single), vec![0.0]);
    assert_eq!(directed_betweenness_hops(&single).unwrap(), vec![0.0]);
    assert_eq!(directed_pagerank(&single, 0.85, 1e-8, 100).unwrap(), vec![1.0]);
    assert_eq!(directed_katz(&single, 0.1, 1.0, 1e-8, 100).unwrap(), vec![1.0]);
    assert_eq!(directed_eigenvector(&single, 1e-8, 100).unwrap(), vec![1.0]);
    assert_eq!(
        hits(&single, 1e-8, 100).unwrap(),
        HitsScores {
            hubs: vec![0.0],
            authorities: vec![0.0]
        }
    );
    assert_eq!(trophic_levels(&single).unwrap(), vec![1.0]);
    assert_eq!(
        trophic_incoherence_parameter(&single, false),
        Err(TrophicError::NoEdges)
    );

    // Trophic errors: no basal nodes (pure cycle) and unreachable cycle
    let ring = generate_directed(DiGenerator::DirectedRing { n: 4 }, 0).unwrap();
    assert_eq!(trophic_levels(&ring), Err(TrophicError::NoBasalNodes));
    let unreach = DiNetwork::from_edges(4, [(0, 1), (2, 3), (3, 2)]).unwrap();
    assert_eq!(
        trophic_levels(&unreach),
        Err(TrophicError::UnreachableFromBasal)
    );

    // Invalid weights & zero costs
    let weighted = DiNetwork::from_parts(vec![(); 3], [(0, 1, 0.0_f64), (1, 2, -1.0)]).unwrap();
    assert_eq!(
        trophic_levels_by(&weighted, |&w| w),
        Err(TrophicError::InvalidWeight(0))
    );
    assert_eq!(
        in_strength_by(&weighted, |&w| w),
        Err(CentralityError::InvalidStrength(1))
    );
    let zero_cost = DiNetwork::from_parts(vec![(); 3], [(0, 1, 0u32), (1, 2, 1u32)]).unwrap();
    assert_eq!(
        directed_betweenness_by_distance(&zero_cost, |&c| c),
        Err(CentralityError::ZeroDistance(0))
    );

    // Group centrality invalid inputs
    assert!(group_in_degree_centrality(&ring, &[]).is_err());
    assert!(group_in_degree_centrality(&ring, &[0, 0]).is_err());
    assert!(group_in_degree_centrality(&ring, &[0, 1, 2, 3]).is_err());
    assert!(group_out_degree_centrality(&ring, &[9]).is_err());

    // Ensure Network is usable alongside DiNetwork without name clashes
    let _u = Network::from_edges(3, [(0, 1), (1, 2)]).unwrap();
}

#[test]
fn networkx_parity_extra_edge_cases_heap_dijkstra_multibasal_and_zero_weight_dangling() {
    // 1. Large-cost (> 32) weighted Dijkstra exercising BinaryHeap frontier
    let gh = DiNetwork::from_parts(
        vec![(); 5],
        [
            (0, 1, 50u32),
            (0, 2, 100),
            (1, 2, 40),
            (1, 3, 80),
            (2, 3, 35),
            (2, 4, 60),
            (3, 4, 25),
            (3, 0, 90),
            (4, 0, 45),
            (4, 1, 70),
        ],
    )
    .unwrap();
    assert_close_slice(
        "heap betweenness_by_distance",
        &gh.directed_betweenness_by_distance(|&c| c).unwrap(),
        &[0.0, 0.5, 0.5, 0.25, 0.5],
        1e-12,
    );
    assert_close_slice(
        "heap edge_betweenness_by_distance",
        &gh.directed_edge_betweenness_by_distance(|&c| c).unwrap(),
        &[0.2, 0.0, 0.5, 0.0, 0.35, 0.15, 0.0, 0.35, 0.2, 0.3],
        1e-12,
    );

    // 2. Disconnected multi-basal food web (DAG component + cyclic component)
    let gd = DiNetwork::from_edges(6, [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (5, 4)]).unwrap();
    assert_close_slice(
        "disconnected multi-basal trophic_levels",
        &gd.trophic_levels().unwrap(),
        &[1.0, 2.0, 2.5, 1.0, 4.0, 5.0],
        1e-12,
    );
    assert_close(
        "disconnected multi-basal trophic_incoherence",
        gd.trophic_incoherence_parameter(false).unwrap(),
        1.1902380714238083,
        1e-12,
    );

    // 3. Weighted PageRank with zero-weight outgoing arc (effective dangling node)
    let gp = DiNetwork::from_parts(
        vec![(); 3],
        [(0, 1, 2.0_f64), (1, 2, 1.0), (2, 0, 0.0), (1, 0, 3.0)],
    )
    .unwrap();
    assert_close_slice(
        "zero-weight dangling pagerank",
        &gp.directed_pagerank_by(|&w| w, 0.85, 1e-13, 1000).unwrap(),
        &[0.37741284932292007, 0.42639008931148997, 0.19619706136558962],
        1e-11,
    );

    // 4. Directed cycle HITS (uniform deterministic fixed point) & zero-weight HITS
    let ring = generate_directed(DiGenerator::DirectedRing { n: 5 }, 0).unwrap();
    let ring_hits = ring.hits(1e-12, 100).unwrap();
    assert_close_slice("ring hits hubs", &ring_hits.hubs, &[0.2; 5], 1e-12);
    assert_close_slice(
        "ring hits authorities",
        &ring_hits.authorities,
        &[0.2; 5],
        1e-12,
    );
    let zero_hits = gp.hits_by(|_| 0.0, 1e-12, 100).unwrap();
    assert_eq!(zero_hits.hubs, vec![0.0; 3]);
    assert_eq!(zero_hits.authorities, vec![0.0; 3]);
}

#[test]
fn realistic_sparse_directed_graphs_invariants() {
    // 5,000-node sparse RandomDag: O(n+m) generators, topo, SCC, trophic, PageRank
    let dag = generate_directed(DiGenerator::RandomDag { n: 5_000, p: 0.0012 }, 77).unwrap();
    assert!(dag.is_dag());
    assert_eq!(dag.strongly_connected_components().len(), 5_000);
    let levels = dag.trophic_levels().unwrap();
    assert_eq!(levels.len(), 5_000);
    assert!(levels.iter().all(|&s| s.is_finite() && s >= 1.0));

    // 5,000-node DirectedScaleFree: O(n+m) generation, Tarjan SCC, condensation, PageRank, HITS
    let sf = generate_directed(
        DiGenerator::DirectedScaleFree {
            n: 5_000,
            alpha: 0.41,
            beta: 0.54,
            gamma: 0.05,
        },
        42,
    )
    .unwrap();
    assert_eq!(sf.node_count(), 5_000);
    let (cond, map) = sf.condensation_dag();
    assert!(cond.is_dag());
    assert_eq!(map.len(), 5_000);
    let pr = sf.directed_pagerank(0.85, 1e-8, 200).unwrap();
    assert_close("sf pagerank sum", pr.iter().sum::<f64>(), 1.0, 1e-6);
    let h = sf.hits(1e-8, 200).unwrap();
    assert_close("sf hits hubs sum", h.hubs.iter().sum::<f64>(), 1.0, 1e-6);
    assert_close(
        "sf hits authorities sum",
        h.authorities.iter().sum::<f64>(),
        1.0,
        1e-6,
    );

    // 400-node sparse ER: MS-BFS closeness/harmonic + Brandes betweenness
    let er = generate_directed(DiGenerator::ErdosRenyi { n: 400, p: 0.02 }, 13).unwrap();
    let bc = er.directed_betweenness_hops().unwrap();
    let ebc = er.directed_edge_betweenness_hops().unwrap();
    let ci = er.directed_closeness();
    let hi = er.directed_harmonic_hops();
    assert_eq!(bc.len(), 400);
    assert_eq!(ebc.len(), er.edge_count());
    assert_eq!(ci.len(), 400);
    assert_eq!(hi.len(), 400);
    assert!(bc.iter().all(|&x| x.is_finite() && x >= 0.0));
    assert!(ebc.iter().all(|&x| x.is_finite() && x >= 0.0));
}

// ============================================================================
// 6. Parallel Bit-Exact Parity (1-thread vs 4-thread)
// ============================================================================

#[cfg(feature = "parallel")]
mod parallel_parity {
    use super::*;
    use std::cell::Cell;
    use std::rc::Rc;

    fn assert_bit_identical(name: &str, a: &[f64], b: &[f64]) {
        assert_eq!(a.len(), b.len(), "{name}: length mismatch");
        for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "{name}[{i}]: {x:?} ({:#018x}) != {y:?} ({:#018x})",
                x.to_bits(),
                y.to_bits()
            );
        }
    }

    fn run_in_pool<T: Send>(threads: usize, f: impl FnOnce() -> T + Send) -> T {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(f)
    }

    #[test]
    fn directed_path_centralities_are_bit_exact_across_thread_counts() {
        // n = 150 > 64 exercises multi-chunk MS-BFS parallelism AND batched Brandes parallelism.
        let base = generate_directed(DiGenerator::ErdosRenyi { n: 150, p: 0.04 }, 2026).unwrap();
        let weighted = base.clone().with_attributes(
            |id| id,
            |u, v| 1 + ((u.wrapping_mul(31) ^ v.wrapping_mul(17)) % 5),
        );

        let b1 = run_in_pool(1, || weighted.directed_betweenness_hops().unwrap());
        let b4 = run_in_pool(4, || weighted.directed_betweenness_hops().unwrap());
        assert_bit_identical("betweenness_hops 1t vs 4t", &b1, &b4);

        let bw1 = run_in_pool(1, || {
            weighted.directed_betweenness_by_distance(|&c| c).unwrap()
        });
        let bw4 = run_in_pool(4, || {
            weighted.directed_betweenness_by_distance(|&c| c).unwrap()
        });
        assert_bit_identical("betweenness_by_distance 1t vs 4t", &bw1, &bw4);

        let eb1 = run_in_pool(1, || weighted.directed_edge_betweenness_hops().unwrap());
        let eb4 = run_in_pool(4, || weighted.directed_edge_betweenness_hops().unwrap());
        assert_bit_identical("edge_betweenness_hops 1t vs 4t", &eb1, &eb4);

        let ebw1 = run_in_pool(1, || {
            weighted
                .directed_edge_betweenness_by_distance(|&c| c)
                .unwrap()
        });
        let ebw4 = run_in_pool(4, || {
            weighted
                .directed_edge_betweenness_by_distance(|&c| c)
                .unwrap()
        });
        assert_bit_identical("edge_betweenness_by_distance 1t vs 4t", &ebw1, &ebw4);

        let ci1 = run_in_pool(1, || weighted.directed_closeness());
        let ci4 = run_in_pool(4, || weighted.directed_closeness());
        assert_bit_identical("closeness inward 1t vs 4t", &ci1, &ci4);

        let co1 = run_in_pool(1, || weighted.directed_closeness_outward());
        let co4 = run_in_pool(4, || weighted.directed_closeness_outward());
        assert_bit_identical("closeness outward 1t vs 4t", &co1, &co4);

        let hi1 = run_in_pool(1, || weighted.directed_harmonic_hops());
        let hi4 = run_in_pool(4, || weighted.directed_harmonic_hops());
        assert_bit_identical("harmonic inward 1t vs 4t", &hi1, &hi4);

        let ho1 = run_in_pool(1, || weighted.directed_harmonic_outward_hops());
        let ho4 = run_in_pool(4, || weighted.directed_harmonic_outward_hops());
        assert_bit_identical("harmonic outward 1t vs 4t", &ho1, &ho4);

        // Verify non-Sync payloads still work with parallel topology traversals!
        let non_sync = base.with_attributes(|id| Rc::new(Cell::new(id)), |_, _| Rc::new(1u32));
        let b_ns = non_sync.directed_betweenness_hops().unwrap();
        assert_bit_identical("non-Sync payload betweenness", &b_ns, &b1);
        let c_ns = non_sync.directed_closeness();
        assert_bit_identical("non-Sync payload closeness", &c_ns, &ci1);
    }
}

// ============================================================================
// 7. Audit Regression Tests (HIGH-1: Trophic Sparse SCC Long Cycles & Feedback)
// ============================================================================

#[test]
fn trophic_sparse_scc_long_rings_match_exact_analytic_solution() {
    // Reproduces HIGH-1: rings of length k > 256 previously drifted to ~1e50 or
    // returned spurious Err(SingularSystem) in solve_trophic_scc_sparse.
    for &k in &[257u32, 258, 300, 400, 500, 700, 1000] {
        // Forward ring: 0 -> 1 -> 2 -> ... -> k -> 1.
        // Exact Levine solution: s[0] = 1, s[i] = k + i + 1 for i = 1..=k (so s[1] = k + 2).
        let mut edges = Vec::with_capacity(k as usize + 1);
        edges.push((0u32, 1u32));
        for i in 1..k {
            edges.push((i, i + 1));
        }
        edges.push((k, 1));
        let g = DiNetwork::from_edges(k + 1, edges).unwrap();

        let levels = trophic_levels(&g).unwrap_or_else(|e| {
            panic!("forward ring k={k} returned unexpected error: {e:?}");
        });
        assert_close(&format!("ring k={k} basal"), levels[0], 1.0, 1e-12);
        for i in 1..=k {
            let expected = (k + i + 1) as f64;
            assert_close(
                &format!("ring k={k} node {i}"),
                levels[i as usize],
                expected,
                1e-9,
            );
        }

        // Verify trophic_differences & trophic_incoherence_parameter inherit accuracy.
        let diffs = trophic_differences(&g).unwrap();
        assert_eq!(diffs.len(), g.edge_count());
        let q = trophic_incoherence_parameter(&g, false).unwrap();
        assert!(q.is_finite() && q < (k as f64), "ring k={k} invalid q={q}");

        // Reverse-oriented ring: 0 -> k -> k-1 -> ... -> 1 -> k.
        let mut rev_edges = Vec::with_capacity(k as usize + 1);
        rev_edges.push((0u32, k));
        for i in (2..=k).rev() {
            rev_edges.push((i, i - 1));
        }
        rev_edges.push((1, k));
        let g_rev = DiNetwork::from_edges(k + 1, rev_edges).unwrap();
        let rev_levels = trophic_levels(&g_rev).unwrap_or_else(|e| {
            panic!("reverse ring k={k} returned unexpected error: {e:?}");
        });
        assert_close(&format!("rev ring k={k} basal"), rev_levels[0], 1.0, 1e-12);
        for step in 0..k {
            let node = (k - step) as usize;
            let expected = (k + 2 + step) as f64;
            assert_close(
                &format!("rev ring k={k} node {node}"),
                rev_levels[node],
                expected,
                1e-9,
            );
        }
    }
}

#[test]
fn trophic_sparse_scc_weak_basal_ring_exercises_gmres_precisely() {
    // Tiny basal entry weight eps = 1e-4 makes Gauss-Seidel contraction 0.9999/sweep,
    // exercising right-preconditioned restarted GMRES(40) with true residual check.
    // Exact Levine solution: s[0] = 1, s[1] = k / eps + 2, s[i] = s[1] + (i - 1).
    let k = 500u32;
    let eps = 1e-4f64;
    let mut edges = Vec::with_capacity(k as usize + 1);
    edges.push((0u32, 1u32, eps));
    for i in 1..k {
        edges.push((i, i + 1, 1.0));
    }
    edges.push((k, 1, 1.0));
    let g = DiNetwork::from_parts(vec![(); k as usize + 1], edges).unwrap();
    let levels = trophic_levels_by(&g, |&w| w).unwrap();

    let s1_exact = (k as f64) / eps + 2.0;
    assert_close("weak-basal basal", levels[0], 1.0, 1e-12);
    for i in 1..=k {
        let expected = s1_exact + (i - 1) as f64;
        let rel_err = (levels[i as usize] - expected).abs() / expected;
        assert!(
            rel_err < 1e-10,
            "weak-basal ring node {i}: got={} expected={expected} rel_err={rel_err:.3e}",
            levels[i as usize]
        );
    }
}

#[test]
fn trophic_sparse_scc_detritus_feedback_chains_satisfy_levine_system() {
    // Reproduces HIGH-1 realistic food-web case (adv_trophic4.py):
    // k-node chain with 2 basal entries, random forward skip arcs, and a detritus
    // feedback loop back to the chain base.
    let mut state: u64 = 0x5EED_F00D_1234_5678;
    let mut next_u64 = || {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    };

    for &(k, extra) in &[(400u32, 20usize), (1000, 50), (1000, 300), (2000, 100)] {
        let n = k + 2;
        let detritus = n - 1;
        let mut edge_set = std::collections::BTreeSet::new();
        edge_set.insert((0u32, 1u32));
        edge_set.insert((0, k / 2));
        edge_set.insert((1, detritus));
        for i in 1..k {
            edge_set.insert((i, i + 1));
        }
        edge_set.insert((k, detritus));
        edge_set.insert((detritus, 1));
        for _ in 0..extra {
            let a = 1 + (next_u64() % (k as u64 - 1)) as u32;
            let span = (k - a) as u64;
            let b = a + 1 + (next_u64() % span) as u32;
            edge_set.insert((a, b));
        }
        let edges: Vec<(u32, u32)> = edge_set.into_iter().collect();
        let g = DiNetwork::from_edges(n, edges).unwrap();
        let levels = trophic_levels(&g).unwrap_or_else(|e| {
            panic!("detritus chain k={k} extra={extra} failed: {e:?}");
        });

        // Verify exact Levine fixed-point equations for every node in the graph.
        let mut max_res = 0.0f64;
        assert_close("detritus basal", levels[0], 1.0, 1e-12);
        for u in 1..n as usize {
            assert!(levels[u].is_finite() && levels[u] > 1.0);
            let in_nbrs = g.in_neighbors(u as u32).unwrap();
            let avg_in =
                in_nbrs.iter().map(|l| levels[l.node as usize]).sum::<f64>() / in_nbrs.len() as f64;
            let res = (levels[u] - (1.0 + avg_in)).abs();
            if res > max_res {
                max_res = res;
            }
        }
        assert!(
            max_res < 1e-10,
            "detritus chain k={k} extra={extra}: max residual {max_res:.3e} >= 1e-10"
        );
    }
}
