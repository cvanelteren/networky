use networky::Network;
use networky::{Centrality, Error, MAX_FLOW_NODES, Pairs};

fn close(a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() < 2e-12, "{x} vs {y}");
    }
}

#[test]
fn three_nodes_have_hand_solvable_currents_and_hitting_times() {
    let path = Network::from_edges(3, [(0, 1), (1, 2)]).unwrap();
    let flow = path.current_flow().unwrap();
    close(&flow.closeness().unwrap(), &[1. / 3., 0.5, 1. / 3.]);
    close(&flow.betweenness().unwrap(), &[0., 1., 0.]);
    close(&flow.edge_betweenness().unwrap(), &[1., 1.]);
    close(
        &flow.second_order().unwrap(),
        &[14_f64.sqrt(), 2_f64.sqrt(), 14_f64.sqrt()],
    );
    let tri = Network::from_edges(3, [(0, 1), (0, 2), (1, 2)]).unwrap();
    close(&tri.current_flow_betweenness().unwrap(), &[1. / 3.; 3]);
    close(&tri.current_flow_closeness().unwrap(), &[0.75; 3]);
    close(&tri.second_order().unwrap(), &[2_f64.sqrt(); 3]);
}

#[test]
fn conductance_scaling_changes_only_information_units() {
    let g = Network::from_parts(vec![(); 3], [(0, 1, 1.), (1, 2, 2.), (2, 0, 0.)]).unwrap();
    let baseline = g.current_flow_by(|&w| w).unwrap();
    for factor in [1.0, 1e-200, 1e200] {
        let flow = g.current_flow_by(|&w| factor * w).unwrap();
        let info: Vec<_> = flow
            .closeness()
            .unwrap()
            .iter()
            .map(|&s| s / factor)
            .collect();
        close(&info, &[1. / 2.5, 1. / 1.5, 0.5]);
        close(&flow.betweenness().unwrap(), &[0., 1., 0.]);
        close(&flow.edge_betweenness().unwrap(), &[1., 0., 1.]);
        close(
            &flow.second_order().unwrap(),
            &baseline.second_order().unwrap(),
        );
    }
}

#[test]
fn all_pairs_recover_the_exact_result() {
    let g = Network::from_edges(5, [(0, 1), (1, 2), (2, 3), (3, 0), (3, 4)]).unwrap();
    let flow = g.current_flow().unwrap();
    let nodes = &[0, 1, 2, 3, 4];
    let all = Pairs {
        sources: nodes,
        targets: nodes,
        normalized: true,
    };
    close(
        &flow.betweenness_subset(all).unwrap(),
        &flow.betweenness().unwrap(),
    );
    close(
        &flow.edge_betweenness_subset(all).unwrap(),
        &flow.edge_betweenness().unwrap(),
    );
    let pairs: Vec<_> = (0..5)
        .flat_map(|u| (u + 1..5).map(move |v| (u, v)))
        .collect();
    close(
        &flow.sampled_betweenness(&pairs).unwrap(),
        &flow.betweenness().unwrap(),
    );
    for sample in [&[][..], &[(0, 0)], &[(0, 5)]] {
        assert!(flow.sampled_betweenness(sample).is_err());
    }
}

#[test]
fn reject_undefined_or_oversized_dense_problems() {
    let g = Network::from_edges(3, [(0, 1), (1, 2)]).unwrap();
    assert!(matches!(
        g.current_flow_by(|_| 0.),
        Err(Error::Disconnected)
    ));
    assert!(matches!(
        g.current_flow_by(|_| -1.),
        Err(Error::InvalidStrength(0))
    ));
    let empty = Network::from_edges(0, []).unwrap();
    assert_eq!(empty.current_flow_closeness(), Err(Error::EmptyGraph));
    let dyad = Network::from_edges(2, [(0, 1)]).unwrap();
    assert_eq!(dyad.second_order().unwrap(), [0., 0.]);
    assert!(dyad.current_flow_betweenness().is_err());
    let detached = Network::from_edges(4, [(0, 1), (2, 3)]).unwrap();
    assert_eq!(detached.second_order(), Err(Error::Disconnected));
    let large = Network::from_edges(MAX_FLOW_NODES as u32 + 1, []).unwrap();
    assert!(matches!(large.current_flow(), Err(Error::TooLarge { .. })));
}
