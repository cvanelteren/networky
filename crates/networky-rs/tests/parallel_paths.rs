#![cfg(feature = "parallel")]

use networky::{Generator, Network, generate};
use networky::{Centrality, Error, ParallelCentrality, betweenness_sampled_parallel};
use std::cell::Cell;
use std::rc::Rc;

const BYTES_PER_NODE: usize = 24;

fn assert_bit_identical(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "node {i}: parallel {a:?} ({:#018x}) != reference {b:?} ({:#018x})",
            a.to_bits(),
            b.to_bits()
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

fn check_threads_and_budgets<N: Sync, E: Sync>(
    g: &Network<N, E>,
    sources: &[u32],
    budgets: &[usize],
) {
    let expected = g.betweenness_sampled(sources).unwrap();
    let unit_ref = g.betweenness_sampled_by_distance(sources, |_| 1).unwrap();
    assert_bit_identical(&expected, &unit_ref);

    for &threads in &[1, 2, 4] {
        for &budget in budgets {
            let via_trait =
                run_in_pool(threads, || g.betweenness_sampled_parallel(sources, budget)).unwrap();
            assert_bit_identical(&via_trait, &unit_ref);
        }
    }
    let via_free = betweenness_sampled_parallel(g, sources, budgets[0]).unwrap();
    assert_bit_identical(&via_free, &unit_ref);
}

#[test]
fn malformed_budgets_fail_early_and_exact_minimum_succeeds() {
    let cyclic = Network::from_edges(6, [(0, 1), (1, 2), (2, 3), (3, 0), (2, 4), (4, 5)]).unwrap();
    let forest = Network::from_edges(6, [(0, 1), (1, 2), (2, 3), (4, 5)]).unwrap();
    let edgeless = Network::from_edges(5, []).unwrap();
    let pair = Network::from_edges(2, [(0, 1)]).unwrap();

    for (g, sources) in [
        (&cyclic, &[0, 3, 5][..]),
        (&forest, &[0, 3, 4][..]),
        (&edgeless, &[0, 4][..]),
        (&pair, &[0, 1][..]),
    ] {
        let min_budget = g.node_count() * BYTES_PER_NODE;
        for bad in [0, 1, min_budget / 2, min_budget - 1] {
            let err = g
                .betweenness_sampled_parallel(sources, bad)
                .expect_err("budget below one worker must fail");
            assert!(
                matches!(err, Error::InvalidParameter(_)),
                "unexpected error {err:?} for budget {bad}"
            );
        }

        let expected = g.betweenness_sampled(sources).unwrap();
        let exact = g.betweenness_sampled_parallel(sources, min_budget).unwrap();
        assert_bit_identical(&exact, &expected);

        let huge = g.betweenness_sampled_parallel(sources, usize::MAX).unwrap();
        assert_bit_identical(&huge, &expected);
    }
}

#[test]
fn invalid_pivots_match_serial_errors() {
    let g = Network::from_edges(5, [(0, 1), (1, 2), (2, 3), (3, 0), (3, 4)]).unwrap();
    let budget = g.node_count() * BYTES_PER_NODE * 4;
    for bad in [
        &[][..],
        &[0][..],
        &[0, 0][..],
        &[2, 1, 2][..],
        &[0, 5][..],
        &[0, u32::MAX][..],
    ] {
        assert_eq!(
            g.betweenness_sampled_parallel(bad, budget),
            g.betweenness_sampled(bad)
        );
    }

    let empty = Network::from_edges(0, []).unwrap();
    for bad in [&[][..], &[0][..], &[0, 1][..]] {
        assert_eq!(
            empty.betweenness_sampled_parallel(bad, 1024),
            empty.betweenness_sampled(bad)
        );
    }

    let single = Network::from_edges(1, []).unwrap();
    for bad in [&[][..], &[0][..], &[0, 0][..], &[0, 1][..]] {
        assert_eq!(
            single.betweenness_sampled_parallel(bad, 1024),
            single.betweenness_sampled(bad)
        );
    }
}

#[test]
fn disconnected_components_and_isolated_pivots_match_serial_bits() {
    // Component A: 8-node cyclic component (0..8)
    // Component B: 3-node path (8..11)
    // Component C: single edge (11..13)
    // Isolates: 13, 14, 15, 16, 17
    let mut edges = vec![
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (2, 4),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (1, 6),
        (8, 9),
        (9, 10),
        (11, 12),
    ];
    edges.sort_unstable();
    let g = Network::from_edges(18, edges).unwrap();
    let n = g.node_count();
    let budgets = [
        n * BYTES_PER_NODE,
        n * BYTES_PER_NODE * 2,
        n * BYTES_PER_NODE * 4,
    ];

    // All pivots isolated.
    check_threads_and_budgets(&g, &[13, 15, 17], &budgets);
    // Mix of isolated pivots, tiny components, and cyclic component in irregular order.
    check_threads_and_budgets(&g, &[14, 0, 11, 16, 5, 8, 13, 2, 10, 7, 17], &budgets);

    // Cycle with enough isolates that edge_count() < node_count(), forcing forest check to fall back.
    let sparse_cycle_with_isolates =
        Network::from_edges(14, [(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (5, 6)]).unwrap();
    assert!(sparse_cycle_with_isolates.edge_count() < sparse_cycle_with_isolates.node_count());
    let m = sparse_cycle_with_isolates.node_count();
    check_threads_and_budgets(
        &sparse_cycle_with_isolates,
        &[10, 0, 1, 5, 12, 3, 4, 2],
        &[m * BYTES_PER_NODE, m * BYTES_PER_NODE * 4],
    );
}

#[test]
fn shortest_path_ties_and_counts_above_2_pow_53_match_unit_cost_reference() {
    // 6x6 grid: heavy shortest-path multiplicity ties.
    let side = 6u32;
    let grid_edges = (0..side * side).flat_map(|u| {
        [
            (u % side != side - 1).then_some((u, u + 1)),
            (u / side != side - 1).then_some((u, u + side)),
        ]
        .into_iter()
        .flatten()
    });
    let grid = Network::from_edges(side * side, grid_edges).unwrap();
    let gn = grid.node_count();
    check_threads_and_budgets(
        &grid,
        &[0, 35, 5, 30, 14, 21, 7, 28, 17, 18],
        &[
            gn * BYTES_PER_NODE,
            gn * BYTES_PER_NODE * 2,
            gn * BYTES_PER_NODE * 4,
        ],
    );

    // 6D hypercube (64 nodes): up to 6! = 720 shortest paths between antipodal pairs.
    let cube_edges = (0..64u32).flat_map(|u| {
        (0..6u32).filter_map(move |bit| {
            let v = u ^ (1 << bit);
            (u < v).then_some((u, v))
        })
    });
    let cube = Network::from_edges(64, cube_edges).unwrap();
    let cn = cube.node_count();
    check_threads_and_budgets(
        &cube,
        &[0, 63, 21, 42, 7, 56, 15, 48, 3, 60],
        &[cn * BYTES_PER_NODE, cn * BYTES_PER_NODE * 3],
    );

    // 38-layer K_{3,3} chain + asymmetric side branch: > 3^37 (~4.5e17 > 2^53) paths,
    // tested both below and above the 8_192 serial compact cutoff against unit-cost reference.
    for min_nodes in [0u32, 8_200] {
        let layers = 38u32;
        let start = 0u32;
        let end = 1 + layers * 3;
        let mut diamond_edges = Vec::new();
        for k in 0..3u32 {
            diamond_edges.push((start, 1 + k));
            diamond_edges.push((1 + (layers - 1) * 3 + k, end));
        }
        for l in 0..(layers - 1) {
            let base_a = 1 + l * 3;
            let base_b = 1 + (l + 1) * 3;
            for i in 0..3u32 {
                for j in 0..3u32 {
                    diamond_edges.push((base_a + i, base_b + j));
                }
            }
        }
        let side_branch = end + 1;
        diamond_edges.push((start, side_branch));
        diamond_edges.push((side_branch, side_branch + 1));
        diamond_edges.push((side_branch + 1, 1 + 2 * 3));
        diamond_edges.push((side_branch + 1, 1 + 2 * 3 + 1));
        let total = (side_branch + 2).max(min_nodes);
        let diamond = Network::from_edges(total, diamond_edges).unwrap();
        let dn = diamond.node_count();
        check_threads_and_budgets(
            &diamond,
            &[start, end, 1, 20, 60, 100, side_branch],
            &[dn * BYTES_PER_NODE, dn * BYTES_PER_NODE * 4],
        );
    }
}

#[test]
fn path_count_overflow_returns_overflow_error() {
    // Component 0: 1025 layers of 2 nodes -> 2^1024 shortest paths from start to end (> f64::MAX).
    let layers = 1025u32;
    let start = 0u32;
    let end = 1 + layers * 2;
    let mut base_edges = Vec::with_capacity((layers as usize) * 4 + 10);
    base_edges.push((start, 1));
    base_edges.push((start, 2));
    for l in 0..(layers - 1) {
        let a = 1 + l * 2;
        let b = a + 2;
        base_edges.push((a, b));
        base_edges.push((a, b + 1));
        base_edges.push((a + 1, b));
        base_edges.push((a + 1, b + 1));
    }
    let last = 1 + (layers - 1) * 2;
    base_edges.push((last, end));
    base_edges.push((last + 1, end));

    // Component 1: small safe cycle so we can also test overflow occurring in a later batch.
    let c = end + 1;
    for i in 0..6u32 {
        base_edges.push((c + i, c + (i + 1) % 6));
    }

    // Test both below and above the 8_192 serial compact cutoff.
    for total_nodes in [c + 6, 8_200] {
        let g = Network::from_edges(total_nodes, base_edges.iter().copied()).unwrap();
        let n = g.node_count();

        for sources in [
            &[start, end][..],
            &[c, c + 1, c + 2, c + 3, c + 4, start][..],
        ] {
            assert_eq!(g.betweenness_sampled(sources), Err(Error::Overflow));
            assert_eq!(
                g.betweenness_sampled_by_distance(sources, |_| 1),
                Err(Error::Overflow)
            );
            for &threads in &[1, 2, 4] {
                for &budget in &[n * BYTES_PER_NODE, n * BYTES_PER_NODE * 4] {
                    let res =
                        run_in_pool(threads, || g.betweenness_sampled_parallel(sources, budget));
                    assert_eq!(res, Err(Error::Overflow));
                }
            }
        }
    }
}

#[test]
fn forest_fast_path_matches_serial_bits_and_respects_budget() {
    let tree = generate(511, Generator::BinaryTree).unwrap();
    let hub = generate(200, Generator::Hub).unwrap();
    let path = Network::from_edges(150, (1..150u32).map(|v| (v - 1, v))).unwrap();
    let disconnected_forest = Network::from_edges(
        120,
        (1..40u32)
            .map(|v| (v - 1, v))
            .chain((41..80u32).map(|v| (40 + (v - 41) / 2, v)))
            .chain([(90, 91), (91, 92)]),
    )
    .unwrap();

    for g in [&tree, &hub, &path, &disconnected_forest] {
        let n = g.node_count();
        let pivots: Vec<u32> = (0..n as u32).step_by(7).collect();
        assert!(
            g.betweenness_sampled_parallel(&pivots, n * BYTES_PER_NODE - 1)
                .is_err()
        );
        check_threads_and_budgets(g, &pivots, &[n * BYTES_PER_NODE, n * BYTES_PER_NODE * 4]);
    }
}

#[test]
fn large_sparse_cyclic_graphs_match_serial_bits_across_threads_and_budgets() {
    // Sparse chorded cycle (n = 3000): low degree with long cycles and shortcuts.
    let cn = 3_000u32;
    let mut cycle_edges = Vec::with_capacity(cn as usize * 2);
    for u in 0..cn {
        cycle_edges.push((u, (u + 1) % cn));
        if u % 15 == 0 {
            cycle_edges.push((u, (u + 373) % cn));
        }
    }
    let chorded_cycle = Network::from_edges(cn, cycle_edges).unwrap();

    let sparse = generate(
        2_500,
        Generator::SparseRandom {
            mean_degree: 6,
            seed: 7,
        },
    )
    .unwrap();
    let small_world = generate(
        2_000,
        Generator::SmallWorld {
            degree: 6,
            rewire_pct: 15.0,
            seed: 11,
        },
    )
    .unwrap();
    let scale_free = generate(2_000, Generator::ScaleFree { seed: 19 }).unwrap();
    // Above the 8_192 serial compact cutoff to verify serial-compact, parallel, and unit-cost ref.
    let above_cutoff = generate(
        8_500,
        Generator::SparseRandom {
            mean_degree: 6,
            seed: 23,
        },
    )
    .unwrap();

    for (g, pivot_count) in [
        (&chorded_cycle, 15usize),
        (&sparse, 15),
        (&small_world, 15),
        (&scale_free, 15),
        (&above_cutoff, 8),
    ] {
        let n = g.node_count();
        let step = (n / (pivot_count + 1)).max(1);
        let pivots: Vec<u32> = (0..n as u32).step_by(step).take(pivot_count).collect();
        let budgets = [
            n * BYTES_PER_NODE,
            n * BYTES_PER_NODE + n * BYTES_PER_NODE / 2,
            n * BYTES_PER_NODE * 2,
            n * BYTES_PER_NODE * 4,
            16 * 1024 * 1024,
        ];
        check_threads_and_budgets(g, &pivots, &budgets);
    }
}

#[test]
fn exact_reproducibility_preserves_pivot_order_across_threads_and_budgets() {
    let g = generate(
        400,
        Generator::SmallWorld {
            degree: 6,
            rewire_pct: 20.0,
            seed: 99,
        },
    )
    .unwrap();
    let n = g.node_count();
    let ascending: Vec<u32> = (0..n as u32).step_by(17).collect();
    let descending: Vec<u32> = ascending.iter().copied().rev().collect();
    let interleaved: Vec<u32> = ascending
        .iter()
        .step_by(2)
        .chain(ascending.iter().skip(1).step_by(2))
        .copied()
        .collect();

    let budgets = [
        n * BYTES_PER_NODE,
        n * BYTES_PER_NODE * 2,
        n * BYTES_PER_NODE * 3,
        n * BYTES_PER_NODE * 4,
        usize::MAX,
    ];
    for pivots in [&ascending, &descending, &interleaved] {
        check_threads_and_budgets(&g, pivots, &budgets);
    }
}

#[test]
fn nontrivial_sync_payloads_work_and_non_sync_centrality_remains_usable() {
    #[derive(Debug)]
    struct NodeMeta {
        label: String,
        tags: Vec<u32>,
        weight: f64,
    }

    #[derive(Debug)]
    struct EdgeMeta {
        note: String,
        cost: f64,
    }

    let base = generate(
        120,
        Generator::SmallWorld {
            degree: 4,
            rewire_pct: 25.0,
            seed: 5,
        },
    )
    .unwrap();
    let rich = base.clone().with_attributes(
        |id| NodeMeta {
            label: format!("node-{id}"),
            tags: vec![id, id.wrapping_mul(31)],
            weight: (id as f64) * 0.5,
        },
        |u, v| EdgeMeta {
            note: format!("{u}-{v}"),
            cost: (u + v + 1) as f64,
        },
    );
    assert_eq!(rich.nodes()[0].label, "node-0");
    assert_eq!(rich.nodes()[0].tags.len(), 2);
    assert!(rich.nodes()[1].weight > 0.0);
    assert!(!rich.edges()[0].note.is_empty());
    assert!(rich.edges()[0].cost > 0.0);

    let pivots: Vec<u32> = (0..120u32).step_by(9).collect();
    let n = rich.node_count();
    let budgets = [n * BYTES_PER_NODE, n * BYTES_PER_NODE * 4];
    check_threads_and_budgets(&rich, &pivots, &budgets);

    // Ensure existing Centrality trait remains usable with non-Sync (Cell and Rc) payloads.
    let non_sync_cell = base
        .clone()
        .with_attributes(Cell::new, |u, v| Cell::new(u + v));
    let non_sync_rc = base.with_attributes(Rc::new, |u, v| Rc::new((u, v)));
    let serial_rich = rich.betweenness_sampled(&pivots).unwrap();
    assert_bit_identical(
        &non_sync_cell.betweenness_sampled(&pivots).unwrap(),
        &serial_rich,
    );
    assert_bit_identical(
        &non_sync_rc.betweenness_sampled(&pivots).unwrap(),
        &serial_rich,
    );
}

#[test]
fn parallel_all_sources_betweenness_and_msbfs_are_bit_identical_across_threads() {
    use networky::BetweennessOptions;

    let base = generate(
        320,
        Generator::SparseRandom {
            mean_degree: 8,
            seed: 55,
        },
    )
    .unwrap();
    // Non-Sync Rc payloads work directly on the calling thread even under `--features parallel`.
    let rc_graph = base.clone().with_attributes(Rc::new, |u, v| Rc::new((u, v)));

    let b1 = run_in_pool(1, || base.betweenness_hops().unwrap());
    let b2 = run_in_pool(2, || base.betweenness_hops().unwrap());
    let b4 = run_in_pool(4, || base.betweenness_hops().unwrap());
    let b_rc = rc_graph.betweenness_hops().unwrap();
    assert_bit_identical(&b2, &b1);
    assert_bit_identical(&b4, &b1);
    assert_bit_identical(&b_rc, &b1);

    let opts = BetweennessOptions {
        normalized: true,
        endpoints: true,
    };
    let e1 = run_in_pool(1, || base.betweenness_with(opts).unwrap());
    let e4 = run_in_pool(4, || base.betweenness_with(opts).unwrap());
    assert_bit_identical(&e4, &e1);

    let c1 = run_in_pool(1, || base.closeness());
    let c4 = run_in_pool(4, || base.closeness());
    let c_rc = rc_graph.closeness();
    assert_bit_identical(&c4, &c1);
    assert_bit_identical(&c_rc, &c1);

    let h1 = run_in_pool(1, || base.harmonic_hops());
    let h4 = run_in_pool(4, || base.harmonic_hops());
    let h_rc = rc_graph.harmonic_hops();
    assert_bit_identical(&h4, &h1);
    assert_bit_identical(&h_rc, &h1);

    // Parallel edge_betweenness_hops and path_scores must also be bit-identical
    // across thread counts and support non-Sync Rc payloads.
    let eb1 = run_in_pool(1, || base.edge_betweenness_hops().unwrap());
    let eb2 = run_in_pool(2, || base.edge_betweenness_hops().unwrap());
    let eb4 = run_in_pool(4, || base.edge_betweenness_hops().unwrap());
    let eb_rc = rc_graph.edge_betweenness_hops().unwrap();
    assert_bit_identical(&eb2, &eb1);
    assert_bit_identical(&eb4, &eb1);
    assert_bit_identical(&eb_rc, &eb1);

    let ps1 = run_in_pool(1, || base.path_scores().unwrap());
    let ps2 = run_in_pool(2, || base.path_scores().unwrap());
    let ps4 = run_in_pool(4, || base.path_scores().unwrap());
    let ps_rc = rc_graph.path_scores().unwrap();
    for ps in [&ps2, &ps4, &ps_rc] {
        assert_bit_identical(&ps.betweenness, &ps1.betweenness);
        assert_bit_identical(&ps.edge_betweenness, &ps1.edge_betweenness);
        assert_bit_identical(&ps.closeness, &ps1.closeness);
        assert_bit_identical(&ps.harmonic, &ps1.harmonic);
    }
    assert_bit_identical(&ps1.betweenness, &b1);
    assert_bit_identical(&ps1.edge_betweenness, &eb1);
    assert_bit_identical(&ps1.closeness, &c1);
}

#[test]
fn pendant_heavy_and_wide_msbfs_graphs_are_bit_identical_across_threads() {
    use networky::BetweennessOptions;

    // Build a 360-node graph with pendants both BEFORE (< parent) and AFTER (> parent)
    // a cyclic core, multiple pendants per parent, a 2-node component, and isolates.
    // Nodes 0..80: pendants attached to core nodes 80..200.
    // Nodes 80..200: chorded cyclic core (120 nodes).
    // Nodes 200..340: pendants attached to core nodes 80..200 (some sharing parents).
    // Nodes 340..342: isolated edge; 342..360: isolates.
    let mut edges = Vec::new();
    for i in 0..120u32 {
        let u = 80 + i;
        edges.push((u, 80 + (i + 1) % 120));
        if i % 3 == 0 {
            edges.push((u, 80 + (i + 17) % 120));
        }
        if i % 5 == 0 {
            edges.push((u, 80 + (i + 43) % 120));
        }
    }
    for p in 0..80u32 {
        edges.push((p, 80 + (p * 3) % 120));
    }
    for p in 200..340u32 {
        edges.push((p, 80 + ((p - 200) * 5) % 120));
    }
    edges.push((340, 341));
    let g = Network::from_edges(360, edges).unwrap();

    for endpoints in [false, true] {
        for normalized in [false, true] {
            let opts = BetweennessOptions {
                normalized,
                endpoints,
            };
            let s1 = run_in_pool(1, || g.betweenness_with(opts).unwrap());
            let s2 = run_in_pool(2, || g.betweenness_with(opts).unwrap());
            let s4 = run_in_pool(4, || g.betweenness_with(opts).unwrap());
            assert_bit_identical(&s2, &s1);
            assert_bit_identical(&s4, &s1);
        }
    }

    let eb1 = run_in_pool(1, || g.edge_betweenness_hops().unwrap());
    let eb4 = run_in_pool(4, || g.edge_betweenness_hops().unwrap());
    assert_bit_identical(&eb4, &eb1);

    let ps1 = run_in_pool(1, || g.path_scores().unwrap());
    let ps4 = run_in_pool(4, || g.path_scores().unwrap());
    assert_bit_identical(&ps4.betweenness, &ps1.betweenness);
    assert_bit_identical(&ps4.edge_betweenness, &ps1.edge_betweenness);
    assert_bit_identical(&ps4.closeness, &ps1.closeness);
    assert_bit_identical(&ps4.harmonic, &ps1.harmonic);

    // Exercise wide 256-bit MS-BFS (n >= 1024) parity across thread counts.
    let big = generate(
        1_100,
        Generator::SparseRandom {
            mean_degree: 6,
            seed: 31,
        },
    )
    .unwrap();
    let c1 = run_in_pool(1, || big.closeness());
    let c4 = run_in_pool(4, || big.closeness());
    assert_bit_identical(&c4, &c1);

    let h1 = run_in_pool(1, || big.harmonic_hops());
    let h4 = run_in_pool(4, || big.harmonic_hops());
    assert_bit_identical(&h4, &h1);
}
