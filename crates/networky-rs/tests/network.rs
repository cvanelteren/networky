use networky::{Generator, Network, NetworkError, generate};

#[test]
fn check_generation_budgets_before_large_allocations() {
    use networky::{Limits, generate_with_limits};
    let tiny = Limits {
        max_nodes: 8,
        max_edges: 4,
        max_pair_checks: 15,
    };
    assert!(generate_with_limits(9, Generator::Hub, tiny).is_err());
    assert_eq!(
        generate_with_limits(6, Generator::All, tiny).unwrap_err(),
        NetworkError::LimitExceeded {
            resource: "edge",
            requested: 15,
            limit: 4
        }
    );
    assert_eq!(
        generate_with_limits(
            8,
            Generator::Random {
                mean_degree: 0,
                seed: 42
            },
            tiny
        )
        .unwrap()
        .edge_count(),
        0
    );
    assert!(
        generate_with_limits(
            8,
            Generator::Random {
                mean_degree: 1,
                seed: 0
            },
            tiny
        )
        .is_err()
    );
    assert!(
        generate_with_limits(
            5,
            Generator::Random {
                mean_degree: 4,
                seed: 0
            },
            tiny
        )
        .is_err()
    );
    assert_eq!(
        generate_with_limits(5, Generator::Hub, tiny)
            .unwrap()
            .edge_count(),
        4
    );
    assert!(generate(100_000, Generator::All).is_err());
    assert!(
        generate(
            1_000_000,
            Generator::Random {
                mean_degree: 2,
                seed: 0
            }
        )
        .is_err()
    );
    for rewire_pct in [-0.5, 100.01, f64::NAN, f64::INFINITY] {
        assert!(
            generate(
                5,
                Generator::SmallWorld {
                    degree: 2,
                    rewire_pct,
                    seed: 0
                }
            )
            .is_err()
        );
    }
}

#[test]
fn edits_are_atomic_and_a_branch_cannot_modify_its_parent() {
    let mut net = Network::builder(4);
    net.add_edge(0, 1).unwrap();
    assert_eq!(
        net.add_edges([(2, 1), (1, 0)]),
        Err(NetworkError::Duplicate(0, 1))
    );
    assert_eq!(
        net.add_edges([(1, 2), (2, 1)]),
        Err(NetworkError::Duplicate(1, 2))
    );
    assert_eq!(
        net.add_edges([(2, 3), (3, 4)]),
        Err(NetworkError::UnknownNode(4))
    );
    net.add_edges([(1, 2), (2, 3)]).unwrap();
    let baseline = net.build().unwrap();
    let mut branch = baseline.edit();
    branch.remove_edge(2, 1).unwrap();
    assert!(matches!(
        branch.remove_edge(1, 2),
        Err(NetworkError::MissingEdge(1, 2))
    ));
    branch.add_edge(3, 0).unwrap();
    let branch = branch.build().unwrap();
    assert_eq!(baseline.endpoints(), [(0, 1), (1, 2), (2, 3)]);
    assert_eq!(branch.endpoints(), [(0, 1), (0, 3), (2, 3)]);
    assert_eq!(branch.degree_of(2), Some(1));
    assert_eq!(branch.degree_of(4), None);
}

#[test]
fn building_attributed_edges_preserves_typed_data() {
    use networky::NetworkBuilder;
    let mut g = NetworkBuilder::from_nodes(vec!["A", "B", "C"]).unwrap();
    g.add_edge_with(1, 0, 0.8).unwrap();
    assert!(g.add_edge_with(0, 1, 0.3).is_err());
    g.add_edges_with([(1, 2, 0.5), (2, 0, 0.1)]).unwrap();
    let g = g.build().unwrap();
    assert_eq!(
        g.ties(0).unwrap().collect::<Vec<_>>(),
        [(1, &0.8), (2, &0.1)]
    );
    assert_eq!(g.nodes(), ["A", "B", "C"]);
}

#[test]
fn attributes_stay_with_their_undirected_edge_and_clones_are_independent() {
    #[derive(Debug, Clone, PartialEq)]
    struct Person {
        weight: f64,
        group: char,
    }
    #[derive(Debug, Clone, PartialEq)]
    struct Tie {
        weight: f64,
        label: &'static str,
    }
    let people = (0..4)
        .map(|i| Person {
            weight: f64::from(i),
            group: 'A',
        })
        .collect();
    let g = Network::from_parts(
        people,
        [
            (
                2,
                1,
                Tie {
                    weight: 0.5,
                    label: "neighbour",
                },
            ),
            (
                1,
                0,
                Tie {
                    weight: 0.9,
                    label: "friend",
                },
            ),
        ],
    )
    .unwrap();
    assert_eq!(g.endpoints(), [(0, 1), (1, 2)]);
    let a = g.neighbors(0).unwrap()[0];
    let b = g.neighbors(1).unwrap()[0];
    assert_eq!((a.node, b.node, a.edge, b.edge), (1, 0, 0, 0));
    assert_eq!(g.edges()[a.edge as usize].label, "friend");
    assert_eq!(g.edges()[1].label, "neighbour");
    assert_eq!(g.neighbors(3), Some([].as_slice()));
    assert_eq!(g.neighbors(4), None);
    let mut branch = g.clone();
    branch.edges_mut()[0].weight = 0.0;
    branch.nodes_mut()[2].group = 'B';
    assert_eq!(g.edges()[0].weight, 0.9);
    assert_eq!(
        g.nodes()[2],
        Person {
            weight: 2.0,
            group: 'A'
        }
    );
    assert!(std::ptr::eq(g.endpoints(), branch.endpoints()));
}

#[test]
fn invalid_edges_are_never_silently_discarded() {
    assert_eq!(
        Network::from_edges(3, [(2, 1), (1, 2)]).unwrap_err(),
        NetworkError::Duplicate(1, 2)
    );
    assert_eq!(
        Network::from_edges(3, [(1, 1)]).unwrap_err(),
        NetworkError::Loop(1)
    );
    assert_eq!(
        Network::from_edges(3, [(3, 0)]).unwrap_err(),
        NetworkError::UnknownNode(3)
    );
}

#[test]
fn compressed_rows_are_sorted_and_reference_both_endpoints() {
    for kind in [
        Generator::Ring { degree: 4 },
        Generator::SmallWorld {
            degree: 6,
            rewire_pct: 85.0,
            seed: 0,
        },
        Generator::Random {
            mean_degree: 3,
            seed: 27,
        },
        Generator::ScaleFree { seed: 123 },
        Generator::Lattice,
        Generator::Hub,
        Generator::All,
        Generator::BinaryTree,
    ] {
        let g = generate(31, kind)
            .unwrap()
            .with_attributes(|i| i, |a, b| (a, b));
        assert_eq!(g.node_count(), 31);
        assert!(g.endpoints().windows(2).all(|p| p[0] < p[1]));
        let mut seen = vec![0; g.edge_count()];
        for (u, row) in g.rows().enumerate() {
            assert!(row.windows(2).all(|p| p[0].node < p[1].node));
            for link in row {
                let v = link.node;
                let id = link.edge as usize;
                assert_eq!(g.edges()[id], ((u as u32).min(v), (u as u32).max(v)));
                seen[id] += 1;
            }
        }
        assert!(seen.iter().all(|&count| count == 2));
    }
}

#[test]
fn generator_parameters_are_not_rounded_or_clamped() {
    assert!(generate(1, Generator::Hub).is_err());
    for degree in [0, 1, 3, 6, 8] {
        assert!(generate(6, Generator::Ring { degree }).is_err());
    }
    assert!(
        generate(
            6,
            Generator::SmallWorld {
                degree: 2,
                rewire_pct: 101.0,
                seed: 42
            }
        )
        .is_err()
    );
    assert!(
        generate(
            6,
            Generator::Random {
                mean_degree: 6,
                seed: 42
            }
        )
        .is_err()
    );
    assert_eq!(
        generate(
            6,
            Generator::Random {
                mean_degree: 0,
                seed: 42
            }
        )
        .unwrap()
        .edge_count(),
        0
    );
    assert_eq!(
        generate(
            6,
            Generator::Random {
                mean_degree: 5,
                seed: 42
            }
        )
        .unwrap()
        .edge_count(),
        15
    );
}

#[test]
fn large_shuffled_attributed_from_parts_and_builder_preserve_payloads() {
    let base = generate(
        120,
        Generator::SparseRandom {
            mean_degree: 10,
            seed: 77,
        },
    )
    .unwrap();
    assert!(base.edge_count() > 256, "must exercise bucket-sort path");

    // Reversed & interleaved order with flipped endpoints and non-Copy String payloads.
    let mut shuffled: Vec<(u32, u32, String)> = base
        .endpoints()
        .iter()
        .enumerate()
        .map(|(i, &(u, v))| {
            let tag = format!("{u}-{v}");
            if i % 2 == 0 { (v, u, tag) } else { (u, v, tag) }
        })
        .collect();
    shuffled.reverse();
    for i in (0..shuffled.len()).step_by(3) {
        let j = (i * 17 + 5) % shuffled.len();
        shuffled.swap(i, j);
    }

    let built_parts =
        Network::from_parts((0..120u32).collect(), shuffled.iter().cloned()).unwrap();
    assert_eq!(built_parts.endpoints(), base.endpoints());
    for (&(u, v), tag) in built_parts.endpoints().iter().zip(built_parts.edges()) {
        assert_eq!(tag, &format!("{u}-{v}"));
    }

    let mut builder = networky::NetworkBuilder::from_nodes((0..120u32).collect()).unwrap();
    builder.add_edges_with(shuffled).unwrap();
    let built_builder = builder.build().unwrap();
    assert_eq!(built_builder.endpoints(), base.endpoints());
    assert_eq!(built_builder.edges(), built_parts.edges());

    // Edit round-trip with swaps must keep all remaining edge payloads intact.
    let mut edited = built_builder.edit();
    let (u0, v0) = base.endpoints()[0];
    assert_eq!(edited.remove_edge(v0, u0).unwrap(), format!("{u0}-{v0}"));
    edited
        .add_edge_with(u0, v0, format!("readded-{u0}-{v0}"))
        .unwrap();
    let rebuilt = edited.build().unwrap();
    assert_eq!(rebuilt.endpoints(), base.endpoints());
    assert_eq!(rebuilt.edges()[0], format!("readded-{u0}-{v0}"));
    for (i, (&(u, v), tag)) in rebuilt
        .endpoints()
        .iter()
        .zip(rebuilt.edges())
        .enumerate()
        .skip(1)
    {
        assert_eq!(tag, &format!("{u}-{v}"), "payload mismatch at edge {i}");
    }
}

#[test]
fn ring_and_small_world_zero_rewire_match_sorted_ring_exactly() {
    for &(n, deg) in &[(7u32, 2u32), (8, 4), (31, 6), (120, 12)] {
        let ring = generate(n, Generator::Ring { degree: deg }).unwrap();
        let sw0 = generate(
            n,
            Generator::SmallWorld {
                degree: deg,
                rewire_pct: 0.0,
                seed: 123,
            },
        )
        .unwrap();
        assert_eq!(ring.endpoints(), sw0.endpoints());
        assert_eq!(ring.edge_count(), (n as usize * deg as usize) / 2);
        assert!(ring.endpoints().windows(2).all(|w| w[0] < w[1]));

        // Full rewire exercises heavy EdgeSet removals and insertions.
        let sw100 = generate(
            n,
            Generator::SmallWorld {
                degree: deg,
                rewire_pct: 100.0,
                seed: 99,
            },
        )
        .unwrap();
        assert_eq!(sw100.edge_count(), ring.edge_count());
        assert!(sw100.endpoints().windows(2).all(|w| w[0] < w[1]));
    }
}
