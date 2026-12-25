use networky::{Generator, Network, generate};
use networky::{Centrality, Error, PowerResult};

fn compare(result: PowerResult, expected: &[f64], limit: usize, target: f64) {
    assert!((1..=limit).contains(&result.iterations));
    assert!(result.l1_change >= 0. && result.l1_change < target);
    assert_eq!(result.scores.len(), expected.len());
    for (&x, &y) in result.scores.iter().zip(expected) {
        assert!((x - y).abs() <= 2e-13, "{x:?} vs {y:?}");
    }
}

#[test]
fn compact_and_direct_iterations_agree_on_disconnected_and_irregular_graphs() {
    for g in [
        Network::from_edges(17, [(1, 2), (2, 3), (4, 1), (12, 14), (3, 5)]).unwrap(),
        Network::from_edges(12, []).unwrap(),
        generate(151, Generator::ScaleFree { seed: 872 }).unwrap(),
        generate(78, Generator::Hub).unwrap(),
        generate(
            113,
            Generator::Random {
                mean_degree: 12,
                seed: 0,
            },
        )
        .unwrap(),
    ] {
        let n = g.node_count() as f64;
        let tol = 1e-10 / n;
        let plan = g.spectral();
        for damping in [0., 0.25, 0.85] {
            compare(
                plan.pagerank(damping, 500, tol).unwrap(),
                &g.pagerank_with(damping, 500, tol).unwrap(),
                500,
                tol * n,
            );
        }
        compare(
            plan.eigenvector(2000, tol).unwrap(),
            &g.eigenvector_with(2000, tol).unwrap(),
            2000,
            tol * n,
        );
        compare(
            plan.katz(0.01, 1., 500, tol).unwrap(),
            &g.katz_by(|_| 1., 0.01, 1., 500, tol).unwrap(),
            500,
            tol * n,
        );
        assert_eq!(g.pagerank(), g.pagerank_with(0.85, 100, 1e-6));
        assert_eq!(g.eigenvector(), g.eigenvector_with(100, 1e-6));
    }
}

#[test]
fn convergence_and_parameter_errors_never_publish_partial_results() {
    let empty = Network::from_edges(0, []).unwrap().spectral();
    assert_eq!(empty.eigenvector(1, 1e-6), Err(Error::EmptyGraph));
    assert_eq!(empty.pagerank(0.85, 10, 1e-6).unwrap().iterations, 0);
    assert!(empty.katz(0.1, 1., 100, 1e-6).unwrap().scores.is_empty());
    let g = Network::from_edges(3, [(0, 1)]).unwrap().spectral();
    for tol in [0., -1., f64::NAN, f64::INFINITY] {
        assert!(g.pagerank(0.85, 100, tol).is_err());
        assert!(g.eigenvector(100, tol).is_err());
        assert!(g.katz(0.05, 0., 100, tol).is_err());
    }
    assert!(g.pagerank(1.1, 100, 1e-6).is_err());
    assert!(g.eigenvector(0, 1e-6).is_err());
    assert!(g.katz(0.1, -1., 1, 1e-6).is_err());
    let failed = Err(Error::NoConvergence { iterations: 1 });
    assert_eq!(g.pagerank(0.85, 1, 1e-8), failed);
    assert_eq!(g.eigenvector(1, 1e-8), failed);
    assert_eq!(g.katz(0.1, 1., 1, 1e-8), failed);
    assert_eq!(g.katz(f64::MAX, 2., 10, 1e-6), Err(Error::Overflow));
}

#[test]
fn compact_snapshot_ignores_attributes_and_is_independent_of_later_edits() {
    let plan = {
        let original = Network::from_parts(vec![0; 4], [(0, 1, 0.), (0, 2, 7.)]).unwrap();
        let p = original.spectral();
        let mut branch = original.edit();
        branch.add_edge_with(2, 3, 1.).unwrap();
        let changed = branch.build().unwrap();
        assert_ne!(
            p.pagerank(0.85, 500, 1e-10).unwrap().scores,
            changed.pagerank_with(0.85, 500, 1e-10).unwrap()
        );
        p
    };
    let scores = plan.pagerank(0.85, 500, 1e-10).unwrap().scores;
    assert_eq!(scores[1], scores[2]);
    assert!(scores[0] > scores[1] && scores[1] > scores[3]);
}

#[test]
fn graph_wide_tolerance_controls_pagerank_residual() {
    let g = generate(21_031, Generator::ScaleFree { seed: 42 }).unwrap();
    let n = g.node_count();
    let epsilon = 1e-9;
    let report = g
        .spectral()
        .pagerank(0.85, 500, epsilon / n as f64)
        .unwrap();
    let p = report.scores;
    assert!(report.iterations > 1 && report.l1_change < epsilon);
    assert!((p.iter().sum::<f64>() - 1.).abs() < 1e-12);
    // Evaluate the equation by edge scatter independently of the gather loop.
    let mut check = vec![0.15 / n as f64; n];
    for &(a, b) in g.endpoints() {
        for (u, v) in [(a, b), (b, a)] {
            check[v as usize] += 0.85 * p[u as usize] / g.degree_of(u).unwrap() as f64;
        }
    }
    let residual: f64 = check.iter().zip(p).map(|(x, y)| (x - y).abs()).sum();
    assert!(residual < epsilon, "{residual}");
}

#[cfg(feature = "parallel")]
#[test]
fn fixed_reductions_are_bit_identical_across_thread_counts() {
    let g = generate(17_453, Generator::ScaleFree { seed: 0 }).unwrap();
    let p = g.spectral();
    let run = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                [
                    p.pagerank(0.85, 300, 1e-12).unwrap(),
                    p.eigenvector(500, 1e-10).unwrap(),
                    p.katz(0.001, 1., 100, 1e-10).unwrap(),
                ]
            })
    };
    let one = run(1);
    assert_eq!(one, run(2));
    assert_eq!(one, run(5));
}
