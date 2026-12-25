use networky::{
    CentralityError, Generator, Network, NetworkError, average_clustering, barabasi_albert,
    clustering, connected_components, datasets, density, erdos_renyi, generate, hop_summary,
    modularity, stochastic_block_model, transitivity, triangles, watts_strogatz,
};

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-12, "{a} != {b}");
}

/// Reference values from NetworkX 3.5.
#[test]
fn karate_club_matches_networkx() {
    let g = datasets::karate_club();
    close(average_clustering(&g), 0.5706384782076823);
    close(transitivity(&g), 0.2556818181818182);
    close(density(&g), 0.13903743315508021);
    assert_eq!(triangles(&g).iter().sum::<u64>(), 3 * 45);
    let hops = hop_summary(&g).unwrap();
    assert_eq!(hops.diameter, 5);
    close(hops.average_path_length, 2.408199643493761);
    let factions = datasets::karate_club_factions();
    assert_eq!((factions[0], factions[33]), (0, 1));
    close(modularity(&g, &factions, 1.0).unwrap(), 0.3582347140039448);
}

#[test]
fn florentine_families_match_networkx() {
    let g = datasets::florentine_families();
    assert_eq!((g.node_count(), g.edge_count()), (15, 20));
    assert_eq!(g.nodes()[1], "Medici");
    assert_eq!(g.degree_of(1), Some(6));
    close(average_clustering(&g), 0.16);
    close(transitivity(&g), 0.19148936170212766);
}

#[test]
fn small_graphs_have_defined_structure() {
    let empty = Network::from_edges(0, []).unwrap();
    assert!(connected_components(&empty).is_empty());
    assert_eq!((density(&empty), average_clustering(&empty)), (0.0, 0.0));
    assert_eq!(hop_summary(&empty), Err(CentralityError::EmptyGraph));
    let one = Network::from_edges(1, []).unwrap();
    assert_eq!(hop_summary(&one).unwrap().average_path_length, 0.0);

    let split = Network::from_edges(5, [(0, 1), (1, 2), (0, 2)]).unwrap();
    assert_eq!(clustering(&split), [1.0, 1.0, 1.0, 0.0, 0.0]);
    assert_eq!(transitivity(&split), 1.0);
    assert_eq!(
        connected_components(&split),
        [vec![0, 1, 2], vec![3], vec![4]]
    );
    assert_eq!(hop_summary(&split), Err(CentralityError::Disconnected));

    let complete = generate(6, Generator::All).unwrap();
    assert_eq!((density(&complete), transitivity(&complete)), (1.0, 1.0));
    assert_eq!(triangles(&complete), [10; 6]);
}

#[test]
fn random_generators_are_reproducible_and_depend_on_the_seed() {
    let edges = |g: Network| g.endpoints().to_vec();
    let make: [fn(u32) -> Network; 4] = [
        |s| erdos_renyi(80, 0.1, s).unwrap(),
        |s| watts_strogatz(80, 6, 0.2, s).unwrap(),
        |s| barabasi_albert(80, 3, s).unwrap(),
        |s| stochastic_block_model(&[40, 40], 0.2, 0.02, s).unwrap().0,
    ];
    for generator in make {
        assert_eq!(edges(generator(1)), edges(generator(1)));
        assert_ne!(edges(generator(1)), edges(generator(2)));
    }
}

#[test]
fn erdos_renyi_covers_its_limits_and_mean() {
    assert_eq!(erdos_renyi(30, 0.0, 1).unwrap().edge_count(), 0);
    assert_eq!(erdos_renyi(30, 1.0, 1).unwrap().edge_count(), 435);
    let mean = (0..200)
        .map(|seed| erdos_renyi(60, 0.3, seed).unwrap().edge_count() as f64)
        .sum::<f64>()
        / 200.0;
    // 1770 pairs * 0.3 = 531. The standard error of the mean is 1.4.
    assert!((mean - 531.0).abs() < 7.0, "mean edge count {mean}");
}

#[test]
fn block_model_separates_blocks_at_the_requested_rates() {
    let sizes = [30, 0, 20, 50];
    let (full, blocks) = stochastic_block_model(&sizes, 1.0, 0.0, 3).unwrap();
    assert_eq!(full.edge_count(), 435 + 190 + 1225);
    assert_eq!((blocks[29], blocks[30], blocks[99]), (0, 2, 3));
    assert!(
        full.endpoints()
            .iter()
            .all(|&(u, v)| blocks[u as usize] == blocks[v as usize])
    );
    let (cross, _) = stochastic_block_model(&sizes, 0.0, 1.0, 3).unwrap();
    assert_eq!(cross.edge_count(), 4950 - full.edge_count());

    let (mut inside, mut across) = (0, 0);
    for seed in 0..100 {
        let (g, blocks) = stochastic_block_model(&[40, 40], 0.3, 0.05, seed).unwrap();
        for &(u, v) in g.endpoints() {
            if blocks[u as usize] == blocks[v as usize] {
                inside += 1;
            } else {
                across += 1;
            }
        }
    }
    // Expected 1560 * 0.3 = 468 and 1600 * 0.05 = 80 per draw.
    assert!((f64::from(inside) / 100.0 - 468.0).abs() < 8.0);
    assert!((f64::from(across) / 100.0 - 80.0).abs() < 4.0);
}

#[test]
fn growth_and_rewiring_keep_their_edge_counts() {
    for links in [1, 2, 5] {
        let g = barabasi_albert(200, links, 9).unwrap();
        assert_eq!(g.edge_count(), (links * (200 - links)) as usize);
        assert_eq!(connected_components(&g).len(), 1);
    }
    for p in [0.0, 0.3, 1.0] {
        let g = watts_strogatz(50, 6, p, 9).unwrap();
        assert_eq!(g.edge_count(), 150);
    }
    let ring = generate(50, Generator::Ring { degree: 6 }).unwrap();
    assert_eq!(
        watts_strogatz(50, 6, 0.0, 9).unwrap().endpoints(),
        ring.endpoints()
    );
    // Dense case: nodes saturate, so rewiring must stop instead of spinning.
    assert_eq!(watts_strogatz(7, 6, 1.0, 1).unwrap().edge_count(), 21);
}

#[test]
fn generators_reject_invalid_parameters() {
    let invalid = |r: Result<Network, NetworkError>| {
        assert!(matches!(r, Err(NetworkError::InvalidParameter { .. })));
    };
    invalid(erdos_renyi(1, 0.5, 0));
    invalid(erdos_renyi(10, f64::NAN, 0));
    invalid(erdos_renyi(10, 1.5, 0));
    invalid(barabasi_albert(10, 0, 0));
    invalid(barabasi_albert(10, 10, 0));
    invalid(watts_strogatz(10, 3, 0.1, 0));
    invalid(watts_strogatz(10, 4, -0.1, 0));
    assert!(matches!(
        stochastic_block_model(&[u32::MAX, u32::MAX], 0.1, 0.1, 0),
        Err(NetworkError::LimitExceeded { .. })
    ));
}
