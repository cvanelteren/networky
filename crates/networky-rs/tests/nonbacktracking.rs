use networky::{
    Centrality, Error, Generator, Network, generate, nonbacktracking, nonbacktracking_with,
};
use std::cell::Cell;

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

fn petersen_graph() -> Network {
    Network::from_edges(
        10,
        [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 4),
            (4, 0),
            (5, 7),
            (7, 9),
            (9, 6),
            (6, 8),
            (8, 5),
            (0, 5),
            (1, 6),
            (2, 7),
            (3, 8),
            (4, 9),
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
    let right_start = clique + path_nodes;
    let mut prev = clique - 1;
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

fn complete_bipartite(a: u32, b: u32) -> Network {
    let mut edges = Vec::new();
    for u in 0..a {
        for v in a..(a + b) {
            edges.push((u, v));
        }
    }
    Network::from_edges(a + b, edges).unwrap()
}

/// Explicit dense `2m x 2m` Hashimoto matrix reference solver.
/// Constructs the literal dense matrix `B[(u->v), (w->z)] = 1[v == w && z != u]`
/// and solves `B x = lambda x` to high accuracy, returning `(node_scores, lambda, eigen_residual)`.
fn dense_hashimoto_reference(g: &Network) -> (Vec<f64>, f64, f64) {
    let n = g.node_count();
    let mut dir_edges: Vec<(u32, u32)> = Vec::with_capacity(2 * g.edge_count());
    for &(u, v) in g.endpoints() {
        dir_edges.push((u, v));
        dir_edges.push((v, u));
    }
    let m2 = dir_edges.len();
    assert!(m2 > 0);

    // Explicit dense 2m x 2m Hashimoto matrix B
    let mut b_mat = vec![0.0_f64; m2 * m2];
    for (i, &(u, v)) in dir_edges.iter().enumerate() {
        for (j, &(w, z)) in dir_edges.iter().enumerate() {
            if v == w && z != u {
                b_mat[i * m2 + j] = 1.0;
            }
        }
    }

    let mut x = vec![1.0 / (m2 as f64).sqrt(); m2];
    let mut y = vec![0.0_f64; m2];
    for _ in 0..5000 {
        for i in 0..m2 {
            let row = &b_mat[i * m2..(i + 1) * m2];
            let mut sum = x[i]; // (B + I) x
            for j in 0..m2 {
                sum += row[j] * x[j];
            }
            y[i] = sum;
        }
        let norm = y.iter().map(|v| v * v).sum::<f64>().sqrt();
        let mut l1 = 0.0;
        for i in 0..m2 {
            y[i] /= norm;
            l1 += (y[i] - x[i]).abs();
        }
        std::mem::swap(&mut x, &mut y);
        if l1 < (m2 as f64) * 1e-14 {
            break;
        }
    }

    // Compute exact B x, Rayleigh quotient lambda, and eigenpair residual ||B x - lambda x||_2
    let mut bx = vec![0.0_f64; m2];
    for i in 0..m2 {
        let row = &b_mat[i * m2..(i + 1) * m2];
        let mut sum = 0.0;
        for j in 0..m2 {
            sum += row[j] * x[j];
        }
        bx[i] = sum;
    }
    let lambda: f64 = x.iter().zip(&bx).map(|(a, b)| a * b).sum();
    let residual = x
        .iter()
        .zip(&bx)
        .map(|(&xi, &bxi)| {
            let d = bxi - lambda * xi;
            d * d
        })
        .sum::<f64>()
        .sqrt();

    // Martin et al. Eq. 6: scores[u] = sum_{v in N(u)} v_{v->u} = sum_{v in N(u)} x_{u->v}
    let mut scores = vec![0.0_f64; n];
    for (&(u, _), &val) in dir_edges.iter().zip(&x) {
        scores[u as usize] += val;
    }
    let s_norm = scores.iter().map(|v| v * v).sum::<f64>().sqrt();
    if s_norm > 0.0 {
        for v in &mut scores {
            *v /= s_norm;
        }
    }

    (scores, lambda, residual)
}

#[test]
fn nonbacktracking_matches_dense_hashimoto_eigenvector() {
    let graphs: Vec<(&str, Network)> = vec![
        ("petersen", petersen_graph()),
        ("karate", karate_club()),
        ("barbell_4_2", barbell(4, 2)),
        ("k_3_4", complete_bipartite(3, 4)),
        (
            "cycle_with_tail",
            Network::from_edges(7, [(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 5), (3, 6)])
                .unwrap(),
        ),
        (
            "disjoint_k4_k3",
            Network::from_edges(
                7,
                [
                    (0, 1),
                    (0, 2),
                    (0, 3),
                    (1, 2),
                    (1, 3),
                    (2, 3),
                    (4, 5),
                    (5, 6),
                    (6, 4),
                ],
            )
            .unwrap(),
        ),
        (
            "cycle_plus_disconnected_tree",
            Network::from_edges(8, [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 6), (4, 7)])
                .unwrap(),
        ),
        (
            "random_25",
            generate(
                25,
                Generator::Random {
                    mean_degree: 4,
                    seed: 19,
                },
            )
            .unwrap(),
        ),
        ("scalefree_30", generate(30, Generator::ScaleFree { seed: 5 }).unwrap()),
    ];

    for (name, g) in &graphs {
        let (ref_scores, ref_lambda, ref_res) = dense_hashimoto_reference(g);
        assert!(
            ref_res < 1e-11,
            "{name}: dense reference eigen residual too large: {ref_res}"
        );

        let res = nonbacktracking_with(g, 2000, 1e-12).unwrap();
        assert!(res.iterations >= 1);
        assert!(res.l1_change < (2 * g.edge_count()) as f64 * 1e-12);
        assert!(
            (res.spectral_radius - ref_lambda).abs() < 1e-10,
            "{name}: spectral_radius={} vs dense={}",
            res.spectral_radius,
            ref_lambda
        );
        assert_eq!(res.scores.len(), ref_scores.len());

        let max_diff = res
            .scores
            .iter()
            .zip(&ref_scores)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_diff < 1e-10,
            "{name}: max score diff {max_diff} exceeds 1e-10"
        );

        let l2_norm = res.scores.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!((l2_norm - 1.0).abs() < 1e-12, "{name}: l2_norm={l2_norm}");
    }

    // Analytic closed-form checks:
    // Petersen is 3-regular -> spectral radius = d - 1 = 2.0, all nodes equal 1/sqrt(10).
    let pet = nonbacktracking(&petersen_graph()).unwrap();
    assert!((pet.spectral_radius - 2.0).abs() < 1e-14);
    assert_eq!(pet.iterations, 1);
    for &s in &pet.scores {
        assert!((s - (1.0 / 10.0_f64.sqrt())).abs() < 1e-14);
    }

    // Complete bipartite K_{3,4} -> spectral radius = sqrt((3 - 1) * (4 - 1)) = sqrt(6).
    let k34 = nonbacktracking_with(&complete_bipartite(3, 4), 500, 1e-12).unwrap();
    assert!((k34.spectral_radius - 6.0_f64.sqrt()).abs() < 1e-10);
}

#[test]
fn nonbacktracking_returns_zero_on_trees_forests_and_edgeless() {
    let cases = [
        Network::from_edges(1, []).unwrap(),
        Network::from_edges(6, []).unwrap(),
        Network::from_edges(6, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]).unwrap(),
        generate(12, Generator::Hub).unwrap(),
        // Binary tree of 15 nodes
        Network::from_edges(15, (1..15u32).map(|i| ((i - 1) / 2, i))).unwrap(),
        // Forest with 3 disconnected trees and 2 isolates
        Network::from_edges(
            12,
            [
                (0, 1),
                (1, 2),
                (1, 3),
                (4, 5),
                (6, 7),
                (7, 8),
                (8, 9),
            ],
        )
        .unwrap(),
    ];

    for g in &cases {
        let res = nonbacktracking(g).unwrap();
        assert_eq!(res.scores, vec![0.0; g.node_count()]);
        assert_eq!(res.spectral_radius, 0.0);
        assert_eq!(res.iterations, 0);
        assert_eq!(res.l1_change, 0.0);
    }
}

#[test]
fn nonbacktracking_does_not_localize_on_hub_attached_to_clique() {
    // Dense clique K_10 (nodes 0..10) + high-degree hub (node 10, degree 101) attached to
    // clique node 0 and 100 pendant leaves (nodes 11..111).
    let clique_size = 10u32;
    let hub = clique_size;
    let leaves = 100u32;
    let n = clique_size + 1 + leaves;
    let mut edges = Vec::new();
    for u in 0..clique_size {
        for v in (u + 1)..clique_size {
            edges.push((u, v));
        }
    }
    edges.push((0, hub));
    for leaf in (hub + 1)..n {
        edges.push((hub, leaf));
    }
    let g = Network::from_edges(n, edges).unwrap();

    // Standard eigenvector centrality localizes heavily on the hub.
    let ev = g.eigenvector_with(500, 1e-10).unwrap();
    assert!(
        ev[hub as usize] > 0.5,
        "expected eigenvector centrality to localize on hub, got {}",
        ev[hub as usize]
    );
    assert!(ev[hub as usize] > 5.0 * ev[1]);
    let ev_clique_mass: f64 = (0..clique_size as usize).map(|u| ev[u] * ev[u]).sum();
    assert!(ev_clique_mass < 0.1, "ev_clique_mass={ev_clique_mass}");

    // Non-backtracking centrality stays focused on the dense clique and ignores hub degree inflation.
    let nb = g.nonbacktracking_with(500, 1e-12).unwrap();
    assert!(
        (nb.spectral_radius - 8.0).abs() < 1e-10,
        "expected spectral radius 8.0 (K_10), got {}",
        nb.spectral_radius
    );

    let clique_score = nb.scores[1];
    // All clique nodes (including bridge node 0) receive identical top centrality.
    for (u, &score) in nb.scores.iter().enumerate().take(clique_size as usize) {
        assert!(
            (score - clique_score).abs() < 1e-10,
            "clique node {u} score {score} != {clique_score}",
        );
    }
    // Hub receives clique_score / lambda (1/8 of clique), and each leaf gets hub / lambda (1/64).
    assert!((nb.scores[hub as usize] - clique_score / 8.0).abs() < 1e-10);
    assert!((nb.scores[(hub + 1) as usize] - clique_score / 64.0).abs() < 1e-10);
    assert!(nb.scores[hub as usize] < clique_score * 0.2);

    let nb_clique_mass: f64 = (0..clique_size as usize)
        .map(|u| nb.scores[u] * nb.scores[u])
        .sum();
    assert!(
        nb_clique_mass > 0.99,
        "expected >99% L2 mass on clique, got {nb_clique_mass}"
    );
}

#[test]
fn nonbacktracking_errors_defaults_and_non_sync_payloads() {
    let empty = Network::from_edges(0, []).unwrap();
    assert_eq!(nonbacktracking(&empty), Err(Error::EmptyGraph));

    let kc = karate_club();
    assert_eq!(kc.nonbacktracking(), nonbacktracking(&kc));
    assert_eq!(kc.nonbacktracking(), kc.nonbacktracking_with(500, 1e-8));

    assert!(nonbacktracking_with(&kc, 0, 1e-8).is_err());
    for bad_tol in [0.0, -1e-6, f64::NAN, f64::INFINITY] {
        assert!(nonbacktracking_with(&kc, 100, bad_tol).is_err());
    }
    assert_eq!(
        nonbacktracking_with(&kc, 1, 1e-12),
        Err(Error::NoConvergence { iterations: 1 })
    );

    // Non-Sync payloads must compile and run under both serial and --features parallel.
    let non_sync = Network::from_parts(
        vec![Cell::new(0u32), Cell::new(1), Cell::new(2)],
        [
            (0, 1, Cell::new(10u32)),
            (1, 2, Cell::new(20)),
            (2, 0, Cell::new(30)),
        ],
    )
    .unwrap();
    let res = nonbacktracking(&non_sync).unwrap();
    assert!((res.spectral_radius - 1.0).abs() < 1e-14);
}

#[test]
fn nonbacktracking_large_parallel_bit_exact_determinism() {
    // >= 4096 nodes and >> 4096 directed half-edges so all parallel block paths run
    // under `--features parallel`.
    let g = generate(
        4_200,
        Generator::Random {
            mean_degree: 6,
            seed: 123,
        },
    )
    .unwrap();
    assert!(2 * g.edge_count() > 4 * 1024);

    let res = nonbacktracking_with(&g, 500, 1e-10).unwrap();
    assert!(res.iterations >= 1);
    assert!(res.spectral_radius > 4.0);
    let norm = res.scores.iter().map(|v| v * v).sum::<f64>().sqrt();
    assert!((norm - 1.0).abs() < 1e-12);

    // Verify consistency against a second independent call.
    let res2 = g.nonbacktracking_with(500, 1e-10).unwrap();
    assert_eq!(res, res2);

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
        let r1 = pool1.install(|| nonbacktracking_with(&g, 500, 1e-10).unwrap());
        let r4 = pool4.install(|| nonbacktracking_with(&g, 500, 1e-10).unwrap());
        assert_eq!(r1.iterations, r4.iterations);
        assert_eq!(r1.spectral_radius.to_bits(), r4.spectral_radius.to_bits());
        assert_eq!(r1.l1_change.to_bits(), r4.l1_change.to_bits());
        assert_eq!(r1.scores.len(), r4.scores.len());
        for (a, b) in r1.scores.iter().zip(&r4.scores) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
}
