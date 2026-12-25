use networky::{
    Centrality, Error, Network, forman_ricci, forman_ricci_augmented, forman_ricci_augmented_node,
    forman_ricci_node, ollivier_ricci, ollivier_ricci_node,
};

fn assert_close(actual: &[f64], expected: &[f64], tol: f64) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= tol,
            "index {i}: actual={a:.16e}, expected={e:.16e}, diff={:.3e} > tol={tol:.3e}",
            (a - e).abs()
        );
    }
}

fn complete_graph(n: u32) -> Network {
    let mut edges = Vec::new();
    for u in 0..n {
        for v in (u + 1)..n {
            edges.push((u, v));
        }
    }
    Network::from_edges(n, edges).unwrap()
}

fn path_graph(n: u32) -> Network {
    Network::from_edges(n, (0..n.saturating_sub(1)).map(|i| (i, i + 1))).unwrap()
}

fn cycle_graph(n: u32) -> Network {
    Network::from_edges(n, (0..n).map(|i| (i, (i + 1) % n))).unwrap()
}

fn star_graph(leaves: u32) -> Network {
    Network::from_edges(leaves + 1, (1..=leaves).map(|i| (0, i))).unwrap()
}

fn barbell_graph(k: u32) -> Network {
    let mut edges = Vec::new();
    for u in 0..k {
        for v in (u + 1)..k {
            edges.push((u, v));
        }
    }
    for u in k..(2 * k) {
        for v in (u + 1)..(2 * k) {
            edges.push((u, v));
        }
    }
    edges.push((k - 1, k));
    Network::from_edges(2 * k, edges).unwrap()
}

fn petersen_graph() -> Network {
    Network::from_edges(
        10,
        [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 4),
            (4, 0),
            (0, 5),
            (1, 6),
            (2, 7),
            (3, 8),
            (4, 9),
            (5, 7),
            (7, 9),
            (9, 6),
            (6, 8),
            (8, 5),
        ],
    )
    .unwrap()
}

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

#[test]
fn forman_and_augmented_analytic_families() {
    // Paths P_5: endpoint edges have deg 1,2 -> F = 1; interior edges deg 2,2 -> F = 0.
    let p5 = path_graph(5);
    assert_eq!(forman_ricci(&p5), vec![1.0, 0.0, 0.0, 1.0]);
    assert_eq!(forman_ricci_augmented(&p5), vec![1.0, 0.0, 0.0, 1.0]);
    assert_eq!(forman_ricci_node(&p5), vec![1.0, 0.5, 0.0, 0.5, 1.0]);
    assert_eq!(
        forman_ricci_augmented_node(&p5),
        vec![1.0, 0.5, 0.0, 0.5, 1.0]
    );

    // Cycles C_n (n >= 4): all edges deg 2,2 and 0 triangles -> 0.
    let c6 = cycle_graph(6);
    assert_eq!(forman_ricci(&c6), vec![0.0; 6]);
    assert_eq!(forman_ricci_augmented(&c6), vec![0.0; 6]);
    assert_eq!(forman_ricci_node(&c6), vec![0.0; 6]);

    // Cliques K_n (n >= 2): F = 4 - 2(n-1) = 6 - 2n; F_aug = 4 - 2(n-1) + 3(n-2) = n.
    for n in 2..=7u32 {
        let kn = complete_graph(n);
        let m = kn.edge_count();
        assert_eq!(forman_ricci(&kn), vec![6.0 - 2.0 * n as f64; m]);
        assert_eq!(forman_ricci_augmented(&kn), vec![n as f64; m]);
        assert_eq!(forman_ricci_node(&kn), vec![6.0 - 2.0 * n as f64; n as usize]);
        assert_eq!(
            forman_ricci_augmented_node(&kn),
            vec![n as f64; n as usize]
        );
    }

    // Stars K_{1, k}: F = F_aug = 4 - k - 1 = 3 - k.
    for k in 1..=6u32 {
        let s = star_graph(k);
        let expected = 3.0 - k as f64;
        assert_eq!(forman_ricci(&s), vec![expected; k as usize]);
        assert_eq!(forman_ricci_augmented(&s), vec![expected; k as usize]);
        assert_eq!(forman_ricci_node(&s), vec![expected; (k + 1) as usize]);
    }

    // Barbell (K_5 + K_5 joined by bridge (4, 5)):
    // Bridge has deg(4)=5, deg(5)=5, 0 triangles -> F = F_aug = -6.
    // Interior clique edges (not touching 4 or 5): deg=4,4, 3 triangles -> F_aug = 4 - 8 + 9 = 5.
    // Clique edges touching 4 or 5: deg=4,5, 3 triangles -> F_aug = 4 - 9 + 9 = 4.
    let bb = barbell_graph(5);
    let f_bb = bb.forman_ricci();
    let fa_bb = bb.forman_ricci_augmented();
    for (eid, &(u, v)) in bb.endpoints().iter().enumerate() {
        if (u, v) == (4, 5) {
            assert_eq!(f_bb[eid], -6.0);
            assert_eq!(fa_bb[eid], -6.0);
        } else if u == 4 || v == 4 || u == 5 || v == 5 {
            assert_eq!(f_bb[eid], -5.0);
            assert_eq!(fa_bb[eid], 4.0);
        } else {
            assert_eq!(f_bb[eid], -4.0);
            assert_eq!(fa_bb[eid], 5.0);
        }
    }
    // Bridge endpoints have strictly lower augmented node curvature than pure clique nodes.
    let fa_nodes = bb.forman_ricci_augmented_node();
    assert!(fa_nodes[4] < fa_nodes[0]);
    assert_eq!(fa_nodes[4], fa_nodes[5]);
}

#[test]
fn ollivier_analytic_cliques_paths_stars_barbell_petersen() {
    // Complete graph K_n (n >= 2): exact closed form
    // kappa(K_n, alpha) = 1 - |alpha - (1 - alpha) / (n - 1)|.
    for n in 2..=6u32 {
        let kn = complete_graph(n);
        for alpha in [0.0, 0.1, 1.0 / n as f64, 0.25, 0.5, 0.75, 1.0] {
            let expected = 1.0 - (alpha - (1.0 - alpha) / (n - 1) as f64).abs();
            let got = ollivier_ricci(&kn, alpha).unwrap();
            assert_close(&got, &vec![expected; kn.edge_count()], 1e-13);
            let got_nodes = ollivier_ricci_node(&kn, alpha).unwrap();
            assert_close(&got_nodes, &vec![expected; n as usize], 1e-13);
        }
    }

    // Path P_5 interior edges (1, 2) and (2, 3): deg=2,2, no triangles -> at alpha=0, W_1 = 1 -> kappa = 0.
    // Endpoint edges (0, 1) and (3, 4): deg=1,2 -> at alpha=0, W_1 = 1 -> kappa = 0.
    let p5 = path_graph(5);
    assert_close(&ollivier_ricci(&p5, 0.0).unwrap(), &[0.0; 4], 1e-13);
    assert_close(&ollivier_ricci(&p5, 0.5).unwrap(), &[0.5, 0.0, 0.0, 0.5], 1e-13);
    assert_close(&ollivier_ricci(&p5, 1.0).unwrap(), &[0.0; 4], 1e-15);

    // Cycle C_6 (girth 6): every edge is locally a tree edge with deg=2,2 -> kappa = 0 for all alpha.
    let c6 = cycle_graph(6);
    for alpha in [0.0, 0.25, 0.5, 0.75, 1.0] {
        assert_close(&ollivier_ricci(&c6, alpha).unwrap(), &[0.0; 6], 1e-13);
    }

    // Star K_{1, 4} verified against exact SciPy HiGHS LP reference.
    let s4 = star_graph(4);
    for (alpha, expected) in [
        (0.0, 0.0),
        (0.25, 0.375),
        (0.5, 0.25),
        (0.75, 0.125),
        (1.0, 0.0),
    ] {
        assert_close(&s4.ollivier_ricci(alpha).unwrap(), &[expected; 4], 1e-13);
    }

    // Petersen graph (3-regular, girth 5, diameter 2):
    // SciPy LP exact values: -1/3 at alpha=0.0, 0.0 at alpha=0.5.
    let pet = petersen_graph();
    assert_close(&ollivier_ricci(&pet, 0.0).unwrap(), &[-1.0 / 3.0; 15], 1e-13);
    assert_close(&ollivier_ricci(&pet, 0.5).unwrap(), &[0.0; 15], 1e-13);

    // Barbell(K_4, K_4) with bridge (3, 4):
    // Bridge has strictly negative curvature (-1.0 at alpha=0, -0.5 at alpha=0.5),
    // while clique edges are strictly positive (0.5 / 2/3 at alpha=0, 5/12 / 2/3 at alpha=0.5).
    let bb = barbell_graph(4);
    let k0 = ollivier_ricci(&bb, 0.0).unwrap();
    let k5 = ollivier_ricci(&bb, 0.5).unwrap();
    let expected_k0 = [
        2.0 / 3.0,
        2.0 / 3.0,
        0.5,
        2.0 / 3.0,
        0.5,
        0.5,
        -1.0,
        0.5,
        0.5,
        0.5,
        2.0 / 3.0,
        2.0 / 3.0,
        2.0 / 3.0,
    ];
    let expected_k5 = [
        2.0 / 3.0,
        2.0 / 3.0,
        5.0 / 12.0,
        2.0 / 3.0,
        5.0 / 12.0,
        5.0 / 12.0,
        -0.5,
        5.0 / 12.0,
        5.0 / 12.0,
        5.0 / 12.0,
        2.0 / 3.0,
        2.0 / 3.0,
        2.0 / 3.0,
    ];
    assert_close(&k0, &expected_k0, 1e-13);
    assert_close(&k5, &expected_k5, 1e-13);
    assert!(k0[6] < 0.0 && k0[0] > 0.0);
    assert!(k5[6] < 0.0 && k5[0] > 0.0);
}

#[test]
fn ollivier_karate_club_matches_scipy_lp_all_78_edges() {
    let kc = karate_club();
    // Exact reference values solved via `scipy.optimize.linprog(..., method="highs")`.
    #[rustfmt::skip]
    let expected_a0 = [
        0.1597222222222222, -0.28749999999999987, 0.02083333333333337, -0.2916666666666665,
        -0.5625, -0.5625, 0.0625, -0.3999999999999997, -0.29166666666666696, 0.0,
        -0.0625, 0.07500000000000007, 0.0625, -0.0625, 0.0625, -0.8541666666666665,
        0.0888888888888889, 0.2222222222222221, 0.2777777777777778, 0.33333333333333337,
        0.11111111111111116, 0.11111111111111094, 0.11111111111111116, -0.19444444444444442,
        0.09999999999999976, 0.1499999999999997, 0.10000000000000009, 0.0,
        0.30000000000000004, -0.3500000000000001, -0.033333333333333215, -0.4666666666666668,
        0.5, 0.16666666666666674, 0.43333333333333357, 0.25, 0.33333333333333337,
        0.5, 0.2500000000000001, 0.25, 0.25, 0.3999999999999999,
        -0.04999999999999982, -0.0117647058823529, -0.1470588235294119, -0.5764705882352943,
        0.08333333333333326, 0.05882352941176461, 0.08333333333333326, 0.05882352941176461,
        0.08333333333333326, 0.05882352941176461, -0.5098039215686274, 0.08333333333333326,
        0.05882352941176461, 0.08333333333333326, 0.05882352941176461, 0.0,
        0.20000000000000007, 0.29999999999999993, -0.1333333333333333, -0.15294117647058836,
        0.33333333333333337, 0.0, 0.0, 0.16666666666666674, 0.25, -0.20588235294117663,
        -0.2941176470588236, 0.16666666666666674, -0.1960784313725492, -0.16666666666666674,
        -0.08823529411764719, -0.08333333333333348, -0.1470588235294117, -0.33333333333333326,
        -0.2450980392156863, 0.47549019607843135,
    ];
    #[rustfmt::skip]
    let expected_a05 = [
        0.11111111111111094, -0.14375000000000004, 0.04166666666666674, -0.11458333333333326,
        -0.28125, -0.28125, 0.0625, -0.20000000000000018, -0.11458333333333326, 0.0625,
        0.0, 0.0625, 0.0625, -0.03125000000000022, 0.0625, -0.42708333333333326,
        0.044444444444444176, 0.16666666666666652, 0.19444444444444453, 0.24444444444444446,
        0.16666666666666663, 0.11111111111111094, 0.16666666666666663, -0.04166666666666652,
        0.04999999999999993, 0.12499999999999989, 0.09999999999999998, 0.09999999999999987,
        0.19999999999999996, -0.17500000000000027, 0.033333333333333104, -0.23333333333333384,
        0.41666666666666674, 0.25, 0.21666666666666656, 0.29166666666666674, 0.5,
        0.5, 0.29166666666666674, 0.375, 0.375, 0.3749999999999999,
        -0.02499999999999991, 0.0117647058823529, -0.04411764705882337, -0.2882352941176467,
        0.1250000000000001, 0.08823529411764697, 0.1250000000000001, 0.08823529411764697,
        0.1250000000000001, 0.08823529411764697, -0.25490196078431326, 0.12500000000000022,
        0.08823529411764697, 0.12500000000000022, 0.08823529411764697, 0.09999999999999987,
        0.2250000000000001, 0.19999999999999996, -0.06666666666666665, -0.07647058823529385,
        0.5, 0.125, 0.08333333333333337, 0.16666666666666663, 0.375, -0.07352941176470584,
        -0.1470588235294117, 0.16666666666666663, -0.06862745098039191, -0.04166666666666674,
        -0.014705882352941124, -0.04166666666666674, -0.044117647058823595, -0.16666666666666674,
        -0.12254901960784315, 0.2671568627450981,
    ];

    let got_a0 = ollivier_ricci(&kc, 0.0).unwrap();
    let got_a05 = ollivier_ricci(&kc, 0.5).unwrap();
    assert_close(&got_a0, &expected_a0, 1e-12);
    assert_close(&got_a05, &expected_a05, 1e-12);

    // Node curvature equals mean of incident edge curvatures.
    let node_a05 = kc.ollivier_ricci_node(0.5).unwrap();
    for (u, row) in kc.rows().enumerate() {
        let expected_mean: f64 =
            row.iter().map(|l| got_a05[l.edge as usize]).sum::<f64>() / row.len() as f64;
        assert!((node_a05[u] - expected_mean).abs() <= 1e-14);
    }
}

#[test]
fn curvature_trivial_graphs_isolates_and_validation() {
    for n in 0..=3 {
        let g = Network::from_edges(n, []).unwrap();
        assert_eq!(forman_ricci(&g), Vec::<f64>::new());
        assert_eq!(forman_ricci_augmented(&g), Vec::<f64>::new());
        assert_eq!(forman_ricci_node(&g), vec![0.0; n as usize]);
        assert_eq!(forman_ricci_augmented_node(&g), vec![0.0; n as usize]);
        assert_eq!(ollivier_ricci(&g, 0.5).unwrap(), Vec::<f64>::new());
        assert_eq!(ollivier_ricci_node(&g, 0.5).unwrap(), vec![0.0; n as usize]);
    }

    // Disconnected graph with isolates: isolates receive 0.0 (never NaN).
    let disc = Network::from_edges(5, [(0, 1), (1, 2), (0, 2)]).unwrap();
    assert_eq!(forman_ricci_node(&disc)[3], 0.0);
    assert_eq!(forman_ricci_node(&disc)[4], 0.0);
    assert_eq!(forman_ricci_augmented_node(&disc), vec![3.0, 3.0, 3.0, 0.0, 0.0]);
    let or_nodes = ollivier_ricci_node(&disc, 0.0).unwrap();
    assert_close(&or_nodes, &[0.5, 0.5, 0.5, 0.0, 0.0], 1e-13);
    assert!(or_nodes.iter().all(|v| v.is_finite()));

    // Invalid alpha values rejected even on empty graphs.
    let empty = Network::from_edges(0, []).unwrap();
    let k3 = complete_graph(3);
    for bad in [-0.01, 1.01, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            ollivier_ricci(&empty, bad),
            Err(Error::InvalidParameter(_))
        ));
        assert!(matches!(
            ollivier_ricci(&k3, bad),
            Err(Error::InvalidParameter(_))
        ));
        assert!(matches!(
            ollivier_ricci_node(&k3, bad),
            Err(Error::InvalidParameter(_))
        ));
    }

    // Non-Sync node/edge payloads still compile and work (even under `--features parallel`).
    use std::cell::Cell;
    let non_sync = Network::from_parts(
        vec![Cell::new(0u32); 3],
        [(0, 1, Cell::new(1u32)), (1, 2, Cell::new(2u32)), (0, 2, Cell::new(3u32))],
    )
    .unwrap();
    assert_close(&ollivier_ricci(&non_sync, 0.0).unwrap(), &[0.5; 3], 1e-13);
}

#[test]
fn ollivier_bounds_and_bit_exact_determinism() {
    use networky::{Generator, generate};

    let g = generate(
        60,
        Generator::SmallWorld {
            degree: 6,
            rewire_pct: 25.0,
            seed: 42,
        },
    )
    .unwrap();

    for alpha in [0.0, 0.25, 0.5] {
        let r1 = ollivier_ricci(&g, alpha).unwrap();
        let r2 = ollivier_ricci(&g, alpha).unwrap();
        let b1: Vec<u64> = r1.iter().map(|v| v.to_bits()).collect();
        let b2: Vec<u64> = r2.iter().map(|v| v.to_bits()).collect();
        assert_eq!(b1, b2);
        // Every edge has W_1 in [0, 3], so kappa = 1 - W_1 in [-2, 1].
        assert!(r1.iter().all(|&k| k.is_finite() && (-2.0 - 1e-12..=1.0 + 1e-12).contains(&k)));
    }

    #[cfg(feature = "parallel")]
    {
        let pool1 = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let pool4 = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        let k1 = pool1.install(|| ollivier_ricci(&g, 0.25).unwrap());
        let k4 = pool4.install(|| ollivier_ricci(&g, 0.25).unwrap());
        let b1: Vec<u64> = k1.iter().map(|v| v.to_bits()).collect();
        let b4: Vec<u64> = k4.iter().map(|v| v.to_bits()).collect();
        assert_eq!(b1, b4);

        let n1 = pool1.install(|| ollivier_ricci_node(&g, 0.25).unwrap());
        let n4 = pool4.install(|| ollivier_ricci_node(&g, 0.25).unwrap());
        let nb1: Vec<u64> = n1.iter().map(|v| v.to_bits()).collect();
        let nb4: Vec<u64> = n4.iter().map(|v| v.to_bits()).collect();
        assert_eq!(nb1, nb4);
    }
}
