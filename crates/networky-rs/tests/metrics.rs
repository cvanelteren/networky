use networky::Network;
use networky::Centrality;

#[test]
fn distance_and_strength_are_different_edge_properties() {
    let mut net = networky::NetworkBuilder::from_nodes(vec!["A", "B", "C"]).unwrap();
    net.add_edges_with([(0, 1, (0.75, 3)), (1, 2, (0.25, 2)), (0, 2, (0.5, 15))])
        .unwrap();
    let mut g = net.build().unwrap();
    assert_eq!(g.strength_by(|e| e.0).unwrap(), [1.25, 1.0, 0.75]);
    assert_eq!(g.betweenness_hops().unwrap(), [0., 0., 0.]);
    assert_eq!(g.betweenness_by_distance(|e| e.1).unwrap(), [0., 1., 0.]);
    g.edges_mut()[1].1 = 5;
    assert_eq!(g.betweenness_by_distance(|e| e.1).unwrap(), [0., 0.5, 0.]);
    g.edges_mut()[1].1 = 0;
    assert_eq!(
        g.betweenness_by_distance(|e| e.1),
        Err(Error::ZeroDistance(1))
    );
}

#[test]
fn closeness_corrects_for_unreachable_peers() {
    let g = Network::from_edges(4, [(0, 1), (1, 2)]).unwrap();
    assert_eq!(g.closeness(), [4. / 9., 2. / 3., 4. / 9., 0.]);
    assert_eq!(g.harmonic_hops()[3].to_bits(), 0);
    assert_eq!(
        g.betweenness_hops().unwrap(),
        g.betweenness_by_distance(|_| 1).unwrap()
    );
}
use networky::{
    Error, betweenness_hops, degree, degree_centrality, harmonic_hops, rank, strength_by,
};

#[test]
fn disconnected_graph_keeps_isolates_in_denominators() {
    let g = Network::from_edges(5, [(2, 1), (0, 1), (2, 3)]).unwrap();
    assert_eq!(degree(&g), [1, 2, 2, 1, 0]);
    assert_eq!(degree_centrality(&g), [0.25, 0.5, 0.5, 0.25, 0.0]);
    assert_eq!(harmonic_hops(&g), [11. / 6., 2.5, 2.5, 11. / 6., 0.]);
    let b = betweenness_hops(&g).unwrap();
    assert_eq!(b, [0., 1. / 3., 1. / 3., 0., 0.]);
    assert_eq!(rank(&b).unwrap(), [1, 2, 0, 3, 4]);
}

#[test]
fn identical_length_paths_split_credit() {
    let square = Network::from_edges(4, [(0, 1), (1, 2), (2, 3), (3, 0)]).unwrap();
    assert_eq!(betweenness_hops(&square).unwrap(), [1. / 6.; 4]);
    assert_eq!(harmonic_hops(&square), [2.5; 4]);
}

#[test]
fn edge_weights_have_an_explicit_meaning() {
    struct Tie {
        strength: f64,
        cost: u32,
    }
    let graph = Network::from_parts(
        vec![(); 3],
        [
            (
                1,
                2,
                Tie {
                    strength: 0.25,
                    cost: 4,
                },
            ),
            (
                1,
                0,
                Tie {
                    strength: 1.,
                    cost: 1,
                },
            ),
        ],
    )
    .unwrap();
    assert_eq!(
        strength_by(&graph, |e| e.strength).unwrap(),
        [1., 1.25, 0.25]
    );
    assert_eq!(
        strength_by(&graph, |e| 1. / e.cost as f64).unwrap(),
        [1., 1.25, 0.25]
    );
    assert_eq!(harmonic_hops(&graph), [1.5, 2., 1.5]);
    assert_eq!(betweenness_hops(&graph).unwrap(), [0., 1., 0.]);
    for invalid in [f64::NAN, -1., f64::INFINITY] {
        assert_eq!(
            strength_by(&graph, |_| invalid),
            Err(Error::InvalidStrength(0))
        );
    }
    for invalid in [f64::NAN, f64::NEG_INFINITY, f64::INFINITY] {
        assert_eq!(rank(&[invalid]), Err(Error::InvalidScores));
    }
    assert_eq!(strength_by(&graph, |_| f64::MAX), Err(Error::Overflow));
}

#[test]
fn trivial_graphs_never_produce_nan() {
    for n in 0..=2 {
        let g = Network::from_edges(n, []).unwrap();
        assert_eq!(
            degree_centrality(&g),
            vec![if n == 1 { 1. } else { 0. }; n as usize]
        );
        assert_eq!(harmonic_hops(&g), vec![0.; n as usize]);
        assert_eq!(betweenness_hops(&g).unwrap(), vec![0.; n as usize]);
    }
    assert_eq!(rank(&[-0., 0., 0.5]).unwrap(), [2, 0, 1]);
}
