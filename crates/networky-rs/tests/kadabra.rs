use networky::{
    Centrality, Error, Generator, KadabraOptions, KadabraResult, Network, betweenness_hops,
    betweenness_kadabra, betweenness_kadabra_with, generate,
};
use std::rc::Rc;

fn max_abs_error(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f64, f64::max)
}

fn assert_bit_exact(a: &KadabraResult, b: &KadabraResult) {
    assert_eq!(a.samples, b.samples);
    assert_eq!(a.converged, b.converged);
    assert_eq!(a.max_error_bound.to_bits(), b.max_error_bound.to_bits());
    assert_eq!(a.scores.len(), b.scores.len());
    for (i, (&x, &y)) in a.scores.iter().zip(&b.scores).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "score mismatch at node {i}: {x:?} ({:#018x}) != {y:?} ({:#018x})",
            x.to_bits(),
            y.to_bits()
        );
    }
}

fn fingerprint_result(res: &KadabraResult) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |v: u64| {
        h ^= v;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    };
    mix(res.samples as u64);
    mix(u64::from(res.converged));
    mix(res.max_error_bound.to_bits());
    for &s in &res.scores {
        mix(s.to_bits());
    }
    h
}

fn barbell_graph(clique_size: u32, bridge_nodes: u32) -> Network {
    let mut edges = Vec::new();
    for u in 0..clique_size {
        for v in (u + 1)..clique_size {
            edges.push((u, v));
        }
    }
    let second_start = clique_size + bridge_nodes;
    for u in second_start..(second_start + clique_size) {
        for v in (u + 1)..(second_start + clique_size) {
            edges.push((u, v));
        }
    }
    let mut prev = clique_size - 1;
    for b in 0..bridge_nodes {
        let cur = clique_size + b;
        edges.push((prev, cur));
        prev = cur;
    }
    edges.push((prev, second_start));
    Network::from_edges(second_start + clique_size, edges).unwrap()
}

fn check_accuracy_against_exact(name: &str, g: &Network, epsilon: f64, delta: f64, seed: u64) {
    let exact = betweenness_hops(g).unwrap();
    let approx = betweenness_kadabra(g, epsilon, delta, seed).unwrap();
    assert!(
        approx.converged,
        "{name}: expected convergence with unbounded max_samples"
    );
    assert!(
        approx.max_error_bound <= epsilon + 1e-12,
        "{name}: certified bound {} exceeded epsilon {epsilon}",
        approx.max_error_bound
    );
    let err = max_abs_error(&approx.scores, &exact);
    assert!(
        err <= epsilon,
        "{name}: max_abs_err = {err:.6} > epsilon = {epsilon} (samples = {}, bound = {:.6})",
        approx.samples,
        approx.max_error_bound
    );
}

#[test]
fn accuracy_on_small_world_scale_free_barbell_ring_and_disconnected() {
    let eps = 0.05;
    let delta = 0.05;

    let small_world = generate(
        300,
        Generator::SmallWorld {
            degree: 6,
            rewire_pct: 10.0,
            seed: 7,
        },
    )
    .unwrap();
    check_accuracy_against_exact("small_world_300", &small_world, eps, delta, 101);

    let scale_free = generate(300, Generator::ScaleFree { seed: 11 }).unwrap();
    check_accuracy_against_exact("scale_free_300", &scale_free, eps, delta, 202);

    let barbell = barbell_graph(15, 2);
    check_accuracy_against_exact("barbell_32", &barbell, eps, delta, 303);

    let small_barbell = barbell_graph(5, 2);
    check_accuracy_against_exact("barbell_12", &small_barbell, eps, delta, 404);

    let ring = generate(100, Generator::Ring { degree: 2 }).unwrap();
    check_accuracy_against_exact("ring_100", &ring, eps, delta, 505);

    // Disconnected graph: small-world component + path component + isolated nodes + isolated edge
    let mut disc_edges = Vec::new();
    for u in 0..20u32 {
        disc_edges.push((u, (u + 1) % 20));
        disc_edges.push((u, (u + 2) % 20));
    }
    for u in 20..35u32 {
        disc_edges.push((u, u + 1));
    }
    disc_edges.push((40, 41));
    // Nodes 36..40 and 42..50 are isolates.
    let disconnected = Network::from_edges(50, disc_edges).unwrap();
    check_accuracy_against_exact("disconnected_50", &disconnected, eps, delta, 606);

    // Small exact normalization checks: 3-node path (b_hops = [0, 1, 0]) and star graph.
    let path3 = Network::from_edges(3, [(0, 1), (1, 2)]).unwrap();
    check_accuracy_against_exact("path_3", &path3, eps, delta, 707);

    let star = generate(40, Generator::Hub).unwrap();
    check_accuracy_against_exact("star_40", &star, eps, delta, 808);
}

#[test]
fn deterministic_and_non_sync_payload_compatible() {
    let g = generate(
        150,
        Generator::SmallWorld {
            degree: 6,
            rewire_pct: 15.0,
            seed: 19,
        },
    )
    .unwrap()
    .with_attributes(Rc::new, |u, v| Rc::new((u, v)));

    let a = g.betweenness_kadabra(0.05, 0.05, 42).unwrap();
    let b = betweenness_kadabra(&g, 0.05, 0.05, 42).unwrap();
    assert_bit_exact(&a, &b);

    let opts = KadabraOptions {
        epsilon: 0.05,
        delta: 0.05,
        seed: 42,
        max_samples: None,
        batch_size: 128,
    };
    let c = g.betweenness_kadabra_with(opts).unwrap();
    let d = betweenness_kadabra_with(&g, opts).unwrap();
    assert_bit_exact(&c, &d);
}

#[cfg(feature = "parallel")]
#[test]
fn bit_exact_across_rayon_thread_counts() {
    let g = generate(
        250,
        Generator::SmallWorld {
            degree: 6,
            rewire_pct: 12.0,
            seed: 31,
        },
    )
    .unwrap();
    let opts = KadabraOptions {
        epsilon: 0.05,
        delta: 0.05,
        seed: 777,
        max_samples: None,
        batch_size: 137, // non-multiple of thread counts to stress chunk partitioning
    };

    let run_with_threads = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| betweenness_kadabra_with(&g, opts).unwrap())
    };

    let t1 = run_with_threads(1);
    let t2 = run_with_threads(2);
    let t4 = run_with_threads(4);
    assert_bit_exact(&t1, &t2);
    assert_bit_exact(&t1, &t4);
}

#[test]
fn trivial_graphs_max_samples_and_parameter_validation() {
    for g in [
        Network::from_edges(0, []).unwrap(),
        Network::from_edges(1, []).unwrap(),
        Network::from_edges(2, [(0, 1)]).unwrap(),
        Network::from_edges(15, []).unwrap(),
    ] {
        let res = betweenness_kadabra(&g, 0.05, 0.05, 0).unwrap();
        assert_eq!(res.scores, vec![0.0; g.node_count()]);
        assert_eq!(res.samples, 0);
        assert!(res.converged);
        assert_eq!(res.max_error_bound, 0.0);
    }

    let g = generate(60, Generator::ScaleFree { seed: 5 }).unwrap();
    let capped = betweenness_kadabra_with(
        &g,
        KadabraOptions {
            epsilon: 0.01,
            delta: 0.01,
            seed: 1,
            max_samples: Some(25),
            batch_size: 16,
        },
    )
    .unwrap();
    assert_eq!(capped.samples, 25);
    assert!(!capped.converged);
    assert!(capped.max_error_bound.is_finite() && capped.max_error_bound > 0.01);

    // Invalid parameters must fail even on trivial graphs.
    let tiny = Network::from_edges(2, [(0, 1)]).unwrap();
    for bad in [
        KadabraOptions {
            epsilon: 0.0,
            ..KadabraOptions::default()
        },
        KadabraOptions {
            epsilon: 1.0,
            ..KadabraOptions::default()
        },
        KadabraOptions {
            epsilon: f64::NAN,
            ..KadabraOptions::default()
        },
        KadabraOptions {
            delta: 0.0,
            ..KadabraOptions::default()
        },
        KadabraOptions {
            delta: 1.0,
            ..KadabraOptions::default()
        },
        KadabraOptions {
            delta: -0.5,
            ..KadabraOptions::default()
        },
        KadabraOptions {
            batch_size: 0,
            ..KadabraOptions::default()
        },
        KadabraOptions {
            max_samples: Some(0),
            ..KadabraOptions::default()
        },
    ] {
        assert!(
            matches!(
                betweenness_kadabra_with(&tiny, bad),
                Err(Error::InvalidParameter(_))
            ),
            "expected InvalidParameter for {bad:?}"
        );
    }
}

#[test]
fn serial_and_parallel_bit_exact_fingerprint() {
    let g = generate(
        200,
        Generator::SmallWorld {
            degree: 6,
            rewire_pct: 10.0,
            seed: 123,
        },
    )
    .unwrap();
    let opts = KadabraOptions {
        epsilon: 0.05,
        delta: 0.05,
        seed: 2026,
        max_samples: None,
        batch_size: 128,
    };
    let res = betweenness_kadabra_with(&g, opts).unwrap();
    let fp = fingerprint_result(&res);
    // Bit-exact fingerprint verified identically across both serial and `--features parallel` builds.
    assert_eq!(fp, 0x348f_93c3_1bef_98c9);
    assert_eq!(res.samples, 1024);
    assert!(res.converged);
    assert!(res.max_error_bound <= 0.05);

    // Also verify batch_size = 1 edge case converges and matches exact within epsilon.
    let small = generate(40, Generator::Ring { degree: 4 }).unwrap();
    let exact = betweenness_hops(&small).unwrap();
    let single_batch = betweenness_kadabra_with(
        &small,
        KadabraOptions {
            epsilon: 0.05,
            delta: 0.05,
            seed: 9,
            max_samples: None,
            batch_size: 1,
        },
    )
    .unwrap();
    assert!(single_batch.converged);
    assert!(single_batch.max_error_bound <= 0.05);
    assert!(max_abs_error(&single_batch.scores, &exact) <= 0.05);
}

#[test]
fn speedup_over_exact_on_3000_node_small_world() {
    let g = generate(
        3_000,
        Generator::SmallWorld {
            degree: 6,
            rewire_pct: 10.0,
            seed: 42,
        },
    )
    .unwrap();

    let t_exact_start = std::time::Instant::now();
    let exact = betweenness_hops(&g).unwrap();
    let t_exact = t_exact_start.elapsed();

    let t_kadabra_start = std::time::Instant::now();
    let approx = betweenness_kadabra(&g, 0.05, 0.05, 42).unwrap();
    let t_kadabra = t_kadabra_start.elapsed();

    let err = max_abs_error(&approx.scores, &exact);
    let speedup = t_exact.as_secs_f64() / t_kadabra.as_secs_f64().max(1e-9);
    eprintln!(
        "KADABRA N=3000: exact={:.4}s, kadabra={:.4}s, speedup={speedup:.1}x, samples={}, max_err={err:.5}, bound={:.5}",
        t_exact.as_secs_f64(),
        t_kadabra.as_secs_f64(),
        approx.samples,
        approx.max_error_bound
    );

    assert!(approx.converged);
    assert!(approx.max_error_bound <= 0.05);
    assert!(err <= 0.05, "max_abs_err = {err:.6} > 0.05");
    #[cfg(not(debug_assertions))]
    assert!(
        t_kadabra < t_exact,
        "expected KADABRA ({:.4}s) to be faster than exact ({:.4}s)",
        t_kadabra.as_secs_f64(),
        t_exact.as_secs_f64()
    );
}
