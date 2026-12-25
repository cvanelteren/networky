use networky::{
    Centrality, Error, Generator, Network, collective_influence, collective_influence_dismantle,
    core_number, dismantling_curve, generate, onion_decomposition,
};
use std::collections::VecDeque;

fn karate_club() -> Network {
    Network::from_edges(
        34,
        [
            (0, 1),
            (0, 2),
            (0, 3),
            (0, 4),
            (0, 5),
            (0, 6),
            (0, 7),
            (0, 8),
            (0, 10),
            (0, 11),
            (0, 12),
            (0, 13),
            (0, 17),
            (0, 19),
            (0, 21),
            (0, 31),
            (1, 2),
            (1, 3),
            (1, 7),
            (1, 13),
            (1, 17),
            (1, 19),
            (1, 21),
            (1, 30),
            (2, 3),
            (2, 7),
            (2, 8),
            (2, 9),
            (2, 13),
            (2, 27),
            (2, 28),
            (2, 32),
            (3, 7),
            (3, 12),
            (3, 13),
            (4, 6),
            (4, 10),
            (5, 6),
            (5, 10),
            (5, 16),
            (6, 16),
            (8, 30),
            (8, 32),
            (8, 33),
            (9, 33),
            (13, 33),
            (14, 32),
            (14, 33),
            (15, 32),
            (15, 33),
            (18, 32),
            (18, 33),
            (19, 33),
            (20, 32),
            (20, 33),
            (22, 32),
            (22, 33),
            (23, 25),
            (23, 27),
            (23, 29),
            (23, 32),
            (23, 33),
            (24, 25),
            (24, 27),
            (24, 31),
            (25, 31),
            (26, 29),
            (26, 33),
            (27, 33),
            (28, 31),
            (28, 33),
            (29, 32),
            (29, 33),
            (30, 32),
            (30, 33),
            (31, 32),
            (31, 33),
            (32, 33),
        ],
    )
    .unwrap()
}

fn barbell(clique: u32, path_nodes: u32) -> Network {
    let mut edges = Vec::new();
    for u in 0..clique {
        for v in (u + 1)..clique {
            edges.push((u, v));
        }
    }
    let bridge_start = clique - 1;
    let right_start = clique + path_nodes;
    let mut prev = bridge_start;
    for i in 0..path_nodes {
        let cur = clique + i;
        edges.push((prev, cur));
        prev = cur;
    }
    edges.push((prev, right_start));
    for u in right_start..(right_start + clique) {
        for v in (u + 1)..(right_start + clique) {
            edges.push((u, v));
        }
    }
    Network::from_edges(right_start + clique, edges).unwrap()
}

fn ring(n: u32) -> Network {
    Network::from_edges(n, (0..n).map(|i| (i, (i + 1) % n))).unwrap()
}

fn binary_tree(n: u32) -> Network {
    let mut edges = Vec::new();
    for i in 1..n {
        edges.push(((i - 1) / 2, i));
    }
    Network::from_edges(n, edges).unwrap()
}

fn brute_force_ci(g: &Network, radius: usize, removed: &[bool]) -> Vec<u64> {
    let n = g.node_count();
    let mut deg = vec![0usize; n];
    for u in 0..n {
        if !removed[u] {
            deg[u] = g
                .neighbors(u as u32)
                .unwrap()
                .iter()
                .filter(|link| !removed[link.node as usize])
                .count();
        }
    }

    let mut out = vec![0u64; n];
    for src in 0..n {
        if removed[src] || deg[src] <= 1 {
            continue;
        }
        let mut dist = vec![usize::MAX; n];
        let mut q = VecDeque::new();
        dist[src] = 0;
        q.push_back(src);
        let mut sum = 0u64;
        while let Some(u) = q.pop_front() {
            let d = dist[u];
            if d == radius {
                sum += deg[u].saturating_sub(1) as u64;
                continue;
            }
            for link in g.neighbors(u as u32).unwrap() {
                let v = link.node as usize;
                if !removed[v] && dist[v] == usize::MAX {
                    dist[v] = d + 1;
                    q.push_back(v);
                }
            }
        }
        out[src] = (deg[src] - 1) as u64 * sum;
    }
    out
}

fn naive_ci_dismantle(g: &Network, radius: usize, limit: usize) -> Vec<u32> {
    let n = g.node_count();
    let target = limit.min(n);
    let mut removed = vec![false; n];
    let mut order = Vec::with_capacity(target);
    for _ in 0..target {
        let scores = brute_force_ci(g, radius, &removed);
        let mut best_u = None;
        let mut best_score = 0u64;
        for u in 0..n {
            if !removed[u] && (best_u.is_none() || scores[u] > best_score) {
                best_u = Some(u);
                best_score = scores[u];
            }
        }
        let u = best_u.unwrap();
        removed[u] = true;
        order.push(u as u32);
    }
    order
}

fn naive_lcc_size(g: &Network, removed: &[bool]) -> usize {
    let n = g.node_count();
    let mut seen = vec![false; n];
    let mut best = 0usize;
    let mut q = VecDeque::new();
    for start in 0..n {
        if removed[start] || seen[start] {
            continue;
        }
        seen[start] = true;
        q.push_back(start);
        let mut size = 0usize;
        while let Some(u) = q.pop_front() {
            size += 1;
            for link in g.neighbors(u as u32).unwrap() {
                let v = link.node as usize;
                if !removed[v] && !seen[v] {
                    seen[v] = true;
                    q.push_back(v);
                }
            }
        }
        best = best.max(size);
    }
    best
}

fn naive_onion(g: &Network) -> (Vec<u32>, Vec<u32>) {
    let n = g.node_count();
    let mut deg: Vec<usize> = g.rows().map(|r| r.len()).collect();
    let mut alive = vec![true; n];
    let mut core = vec![0u32; n];
    let mut layer = vec![0u32; n];
    for u in 0..n {
        if deg[u] == 0 {
            alive[u] = false;
        }
    }
    let mut current_core = 1usize;
    let mut current_layer = 1u32;
    while let Some(min_d) = (0..n).filter(|&u| alive[u]).map(|u| deg[u]).min() {
        if min_d > current_core {
            current_core = min_d;
        }
        let wave: Vec<usize> = (0..n)
            .filter(|&u| alive[u] && deg[u] <= current_core)
            .collect();
        for &u in &wave {
            alive[u] = false;
            core[u] = current_core as u32;
            layer[u] = current_layer;
        }
        for &u in &wave {
            for link in g.neighbors(u as u32).unwrap() {
                let v = link.node as usize;
                if alive[v] {
                    deg[v] -= 1;
                }
            }
        }
        current_layer += 1;
    }
    (core, layer)
}

#[test]
fn collective_influence_matches_brute_force_bfs_across_topologies() {
    let graphs = [
        binary_tree(15),
        generate(10, Generator::Hub).unwrap(),
        ring(5),
        ring(12),
        barbell(4, 3),
        karate_club(),
        generate(
            40,
            Generator::Random {
                mean_degree: 4,
                seed: 11,
            },
        )
        .unwrap(),
        generate(50, Generator::ScaleFree { seed: 23 }).unwrap(),
        generate(
            36,
            Generator::SmallWorld {
                degree: 4,
                rewire_pct: 15.0,
                seed: 7,
            },
        )
        .unwrap(),
        Network::from_edges(10, [(0, 1), (1, 2), (2, 0), (5, 6)]).unwrap(),
    ];

    for g in &graphs {
        let none_removed = vec![false; g.node_count()];
        for radius in [1, 2, 3, 4, 100] {
            let expected = brute_force_ci(g, radius, &none_removed);
            let actual = collective_influence(g, radius).unwrap();
            assert_eq!(actual, expected, "radius={radius}, n={}", g.node_count());
            assert_eq!(g.collective_influence(radius).unwrap(), expected);
        }
    }

    // Closed-form sanity checks:
    // Ring C_12: every node has deg 2, partial_ball has 2 nodes of deg 2 -> CI_l = 1 * (1 + 1) = 2.
    let c12 = ring(12);
    for radius in [1, 2, 3] {
        assert_eq!(collective_influence(&c12, radius).unwrap(), vec![2; 12]);
    }
    // Star S_10: leaves have deg 1 -> CI = 0 for all nodes at all radii >= 1.
    let star = generate(10, Generator::Hub).unwrap();
    for radius in [1, 2, 3] {
        assert_eq!(collective_influence(&star, radius).unwrap(), vec![0; 10]);
    }
}

#[test]
fn collective_influence_rejects_zero_radius_and_handles_empty() {
    let empty = Network::from_edges(0, []).unwrap();
    assert_eq!(
        collective_influence(&empty, 0),
        Err(Error::InvalidParameter("radius must be at least 1"))
    );
    assert_eq!(collective_influence(&empty, 1).unwrap(), Vec::<u64>::new());
    assert_eq!(
        collective_influence_dismantle(&empty, 0, 5),
        Err(Error::InvalidParameter("radius must be at least 1"))
    );
    assert_eq!(
        collective_influence_dismantle(&empty, 1, 5).unwrap(),
        Vec::<u32>::new()
    );

    let edgeless = Network::from_edges(6, []).unwrap();
    assert_eq!(collective_influence(&edgeless, 2).unwrap(), vec![0; 6]);
    assert_eq!(
        collective_influence_dismantle(&edgeless, 1, 4).unwrap(),
        vec![0, 1, 2, 3]
    );
}

#[test]
fn collective_influence_dismantle_matches_naive_adaptive_recomputation() {
    // Include a graph where removing a shortcut node causes a distant node to move from
    // distance 2 to distance 3, INCREASING a node's CI_3!
    let shortcut_graph = Network::from_edges(
        8,
        [
            (0, 1),
            (0, 2),
            (1, 3),
            (3, 5),
            (2, 4),
            (4, 6),
            (6, 5),
            (5, 7),
            (1, 2),
        ],
    )
    .unwrap();

    let graphs = [
        karate_club(),
        barbell(4, 2),
        ring(10),
        shortcut_graph,
        generate(
            35,
            Generator::Random {
                mean_degree: 4,
                seed: 101,
            },
        )
        .unwrap(),
    ];

    for g in &graphs {
        let n = g.node_count();
        for radius in [1, 2, 3] {
            let full = collective_influence_dismantle(g, radius, n).unwrap();
            let expected = naive_ci_dismantle(g, radius, n);
            assert_eq!(full, expected, "radius={radius}, n={n}");
            assert_eq!(
                g.collective_influence_dismantle(radius, n + 10).unwrap(),
                expected
            );
            let half = collective_influence_dismantle(g, radius, n / 2).unwrap();
            assert_eq!(half, &expected[..n / 2]);
            assert!(
                collective_influence_dismantle(g, radius, 0)
                    .unwrap()
                    .is_empty()
            );
        }
    }
}

#[test]
fn dismantling_curve_matches_naive_bfs_every_step_and_schneider_r() {
    // Empty graph
    let empty = Network::from_edges(0, []).unwrap();
    let curve_empty = dismantling_curve(&empty, &[]).unwrap();
    assert_eq!(curve_empty.lcc_sizes, vec![0]);
    assert_eq!(curve_empty.lcc_fractions, vec![0.0]);
    assert_eq!(curve_empty.robustness_r, 0.0);
    assert!(dismantling_curve(&empty, &[0]).is_err());

    // Exact analytic Schneider R for complete graph K_n: R = (n - 1) / (2 * n)
    let k8 = Network::from_edges(
        8,
        (0..8u32).flat_map(|u| ((u + 1)..8u32).map(move |v| (u, v))),
    )
    .unwrap();
    let order_k8: Vec<u32> = (0..8).collect();
    let curve_k8 = dismantling_curve(&k8, &order_k8).unwrap();
    assert_eq!(curve_k8.lcc_sizes, vec![8, 7, 6, 5, 4, 3, 2, 1, 0]);
    let expected_r_k8 = 7.0 / 16.0;
    assert!((curve_k8.robustness_r - expected_r_k8).abs() < 1e-15);

    // Exact analytic Schneider R for star S_n removing hub first: R = (n - 1) / n^2
    let star = generate(10, Generator::Hub).unwrap();
    let order_star: Vec<u32> = (0..10).collect();
    let curve_star = dismantling_curve(&star, &order_star).unwrap();
    assert_eq!(curve_star.lcc_sizes, vec![10, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0]);
    let expected_r_star = 9.0 / 100.0;
    assert!((curve_star.robustness_r - expected_r_star).abs() < 1e-15);

    // Validation errors: out of bounds and duplicate
    assert_eq!(
        dismantling_curve(&star, &[0, 10]),
        Err(Error::InvalidParameter("node ID outside network"))
    );
    assert_eq!(
        dismantling_curve(&star, &[2, 3, 2]),
        Err(Error::InvalidParameter("duplicate node ID"))
    );

    // Full step-by-step parity with naive BFS across full & partial removal orders
    let test_graphs = [
        karate_club(),
        barbell(5, 3),
        generate(
            45,
            Generator::Random {
                mean_degree: 4,
                seed: 55,
            },
        )
        .unwrap(),
        Network::from_edges(12, [(0, 1), (1, 2), (2, 0), (4, 5), (5, 6)]).unwrap(),
    ];

    for g in &test_graphs {
        let n = g.node_count();
        let ci_order = collective_influence_dismantle(g, 2, n).unwrap();
        for k in [0, 1, n / 3, n / 2, n] {
            let order = &ci_order[..k];
            let curve = g.dismantling_curve(order).unwrap();
            assert_eq!(curve.lcc_sizes.len(), k + 1);
            assert_eq!(curve.lcc_fractions.len(), k + 1);

            let mut removed = vec![false; n];
            let mut expected_sizes = Vec::with_capacity(k + 1);
            expected_sizes.push(naive_lcc_size(g, &removed));
            for &u in order {
                removed[u as usize] = true;
                expected_sizes.push(naive_lcc_size(g, &removed));
            }
            assert_eq!(curve.lcc_sizes, expected_sizes);
            for (&sz, &frac) in curve.lcc_sizes.iter().zip(&curve.lcc_fractions) {
                assert!((frac - sz as f64 / n as f64).abs() < 1e-15);
            }
            let expected_r = expected_sizes[1..]
                .iter()
                .map(|&s| s as f64 / n as f64)
                .sum::<f64>()
                / n as f64;
            assert!((curve.robustness_r - expected_r).abs() < 1e-14);
        }
    }
}

#[test]
fn collective_influence_dismantle_outperforms_random_on_hub_heavy_network() {
    let g = generate(200, Generator::ScaleFree { seed: 42 }).unwrap();
    let n = g.node_count();
    let ci_order = collective_influence_dismantle(&g, 2, n).unwrap();
    let ci_curve = dismantling_curve(&g, &ci_order).unwrap();

    // Deterministic Fisher-Yates shuffles for random-removal baseline
    let mut mean_random_r = 0.0;
    let trials = 8;
    for trial in 0..trials {
        let mut perm: Vec<u32> = (0..n as u32).collect();
        let mut state: u64 =
            0x9e37_79b9_7f4a_7c15 ^ (trial as u64 + 1).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        for i in (1..n).rev() {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let j = (state >> 33) as usize % (i + 1);
            perm.swap(i, j);
        }
        let rand_curve = dismantling_curve(&g, &perm).unwrap();
        assert!(
            ci_curve.robustness_r < rand_curve.robustness_r * 0.5,
            "CI R={} should be less than half of random R={}",
            ci_curve.robustness_r,
            rand_curve.robustness_r
        );
        mean_random_r += rand_curve.robustness_r;
    }
    mean_random_r /= trials as f64;
    assert!(ci_curve.robustness_r < mean_random_r * 0.4);
    // After removing 15% of nodes, CI should already shatter the giant component
    let step15 = n * 15 / 100;
    assert!(
        ci_curve.lcc_fractions[step15] < 0.25,
        "LCC after 15% CI removal was {}",
        ci_curve.lcc_fractions[step15]
    );
}

#[test]
fn onion_decomposition_matches_networkx_references() {
    // 1. Karate Club (exact NetworkX 3.5 core_number & onion_layers)
    let kc = karate_club();
    let kc_od = onion_decomposition(&kc);
    assert_eq!(
        kc_od.core,
        vec![
            4, 4, 4, 4, 3, 3, 3, 4, 4, 2, 3, 1, 2, 4, 2, 2, 2, 2, 2, 3, 2, 2, 2, 3, 3, 3, 2, 3, 3,
            3, 4, 3, 4, 4
        ]
    );
    assert_eq!(
        kc_od.layer,
        vec![
            7, 6, 7, 6, 3, 3, 3, 5, 6, 2, 3, 1, 2, 6, 2, 2, 2, 2, 2, 3, 2, 2, 2, 4, 3, 3, 2, 4, 3,
            3, 5, 4, 5, 5
        ]
    );
    assert_eq!(kc_od.max_core, 4);
    assert_eq!(kc_od.max_layer, 7);
    assert_eq!(core_number(&kc), kc_od.core);
    assert_eq!(kc.core_number(), kc_od.core);
    assert_eq!(kc.onion_decomposition(), kc_od);

    // 2. Barbell B(4, 3)
    let bb = barbell(4, 3);
    let bb_od = onion_decomposition(&bb);
    assert_eq!(bb_od.core, vec![3, 3, 3, 3, 2, 2, 2, 3, 3, 3, 3]);
    assert_eq!(bb_od.layer, vec![2, 2, 2, 2, 1, 1, 1, 2, 2, 2, 2]);
    assert_eq!(bb_od.max_core, 3);
    assert_eq!(bb_od.max_layer, 2);

    // 3. Path P_7
    let p7 = Network::from_edges(7, (0..6u32).map(|i| (i, i + 1))).unwrap();
    let p7_od = onion_decomposition(&p7);
    assert_eq!(p7_od.core, vec![1, 1, 1, 1, 1, 1, 1]);
    assert_eq!(p7_od.layer, vec![1, 2, 3, 4, 3, 2, 1]);
    assert_eq!(p7_od.max_core, 1);
    assert_eq!(p7_od.max_layer, 4);

    // 4. Star S_6
    let s6 = generate(6, Generator::Hub).unwrap();
    let s6_od = onion_decomposition(&s6);
    assert_eq!(s6_od.core, vec![1, 1, 1, 1, 1, 1]);
    assert_eq!(s6_od.layer, vec![2, 1, 1, 1, 1, 1]);
    assert_eq!(s6_od.max_core, 1);
    assert_eq!(s6_od.max_layer, 2);

    // 5. Clique K_5
    let k5 = Network::from_edges(
        5,
        (0..5u32).flat_map(|u| ((u + 1)..5u32).map(move |v| (u, v))),
    )
    .unwrap();
    let k5_od = onion_decomposition(&k5);
    assert_eq!(k5_od.core, vec![4, 4, 4, 4, 4]);
    assert_eq!(k5_od.layer, vec![1, 1, 1, 1, 1]);
    assert_eq!(k5_od.max_core, 4);
    assert_eq!(k5_od.max_layer, 1);

    // 6. Nested shells (K5 + 2-core cycle + 1-core tail)
    let nested = Network::from_edges(
        12,
        [
            (0, 1),
            (0, 2),
            (0, 3),
            (0, 4),
            (0, 5),
            (1, 2),
            (1, 3),
            (1, 4),
            (1, 6),
            (2, 3),
            (2, 4),
            (3, 4),
            (5, 6),
            (5, 8),
            (6, 7),
            (7, 8),
            (8, 9),
            (9, 10),
            (10, 11),
        ],
    )
    .unwrap();
    let nested_od = onion_decomposition(&nested);
    assert_eq!(nested_od.core, vec![4, 4, 4, 4, 4, 2, 2, 2, 2, 1, 1, 1]);
    assert_eq!(nested_od.layer, vec![6, 6, 6, 6, 6, 5, 5, 4, 4, 3, 2, 1]);
    assert_eq!(nested_od.max_core, 4);
    assert_eq!(nested_od.max_layer, 6);

    // 7. Havel-Hakimi graph with isolate (Hébert-Dufresne convention: isolate core=0, layer=0;
    // 1-core leaves start at layer=1)
    let hh = Network::from_edges(7, [(0, 4), (1, 2), (1, 3), (2, 5), (3, 5), (4, 5)]).unwrap();
    let hh_od = onion_decomposition(&hh);
    assert_eq!(hh_od.core, vec![1, 2, 2, 2, 1, 2, 0]);
    assert_eq!(hh_od.layer, vec![1, 3, 3, 3, 2, 3, 0]);
    assert_eq!(hh_od.max_core, 2);
    assert_eq!(hh_od.max_layer, 3);

    // 8. Empty and all-isolates graphs
    let empty = Network::from_edges(0, []).unwrap();
    let empty_od = onion_decomposition(&empty);
    assert!(empty_od.core.is_empty());
    assert!(empty_od.layer.is_empty());
    assert_eq!(empty_od.max_core, 0);
    assert_eq!(empty_od.max_layer, 0);

    let isolates = Network::from_edges(5, []).unwrap();
    let iso_od = onion_decomposition(&isolates);
    assert_eq!(iso_od.core, vec![0; 5]);
    assert_eq!(iso_od.layer, vec![0; 5]);
    assert_eq!(iso_od.max_core, 0);
    assert_eq!(iso_od.max_layer, 0);

    // 9. Parity with naive peeling across generated graphs
    for g in [
        generate(
            80,
            Generator::Random {
                mean_degree: 6,
                seed: 17,
            },
        )
        .unwrap(),
        generate(100, Generator::ScaleFree { seed: 31 }).unwrap(),
        generate(
            64,
            Generator::SmallWorld {
                degree: 6,
                rewire_pct: 20.0,
                seed: 9,
            },
        )
        .unwrap(),
    ] {
        let od = onion_decomposition(&g);
        let (exp_core, exp_layer) = naive_onion(&g);
        assert_eq!(od.core, exp_core);
        assert_eq!(od.layer, exp_layer);
        assert_eq!(od.max_core, *exp_core.iter().max().unwrap_or(&0));
        assert_eq!(od.max_layer, *exp_layer.iter().max().unwrap_or(&0));
    }
}

#[test]
fn collective_influence_large_parallel_determinism() {
    // >= 256 nodes exercises the parallel chunk path under --features parallel
    let g = generate(
        320,
        Generator::Random {
            mean_degree: 6,
            seed: 77,
        },
    )
    .unwrap();
    let none_removed = vec![false; g.node_count()];

    for radius in [1, 2, 3] {
        let expected = brute_force_ci(&g, radius, &none_removed);
        let actual = collective_influence(&g, radius).unwrap();
        assert_eq!(actual, expected);

        #[cfg(feature = "parallel")]
        {
            let pool1 = rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .unwrap();
            let pool4 = rayon::ThreadPoolBuilder::new()
                .num_threads(4)
                .build()
                .unwrap();
            let r1 = pool1.install(|| collective_influence(&g, radius).unwrap());
            let r4 = pool4.install(|| collective_influence(&g, radius).unwrap());
            assert_eq!(r1, r4);
            assert_eq!(r1, expected);
        }
    }
}
