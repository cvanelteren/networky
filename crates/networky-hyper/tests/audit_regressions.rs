use networky_hyper::{
    HyperError, HyperPageRankOptions, Hypergraph, NonlinearOptions, NonlinearRegime,
    edge_s_betweenness, edge_s_harmonic, edge_s_harmonic_normalized, hyper_pagerank_weighted,
    node_s_betweenness, node_s_harmonic, node_s_harmonic_normalized, nonlinear_centrality_custom,
    nonlinear_centrality_weighted, sorted_intersection_len, zec_centrality, zec_centrality_with,
};
use std::f64::consts::SQRT_2;
use std::time::Instant;

fn assert_approx(actual: f64, expected: f64, tol: f64, label: &str) {
    assert!(
        (actual - expected).abs() <= tol,
        "{label}: actual={actual} vs expected={expected} (diff={}, tol={tol})",
        (actual - expected).abs()
    );
}

fn assert_approx_slice(actual: &[f64], expected: &[f64], tol: f64, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() <= tol,
            "{label}[{i}]: actual={a} vs expected={b} (diff={}, tol={tol})",
            (a - b).abs()
        );
    }
}

/// Audit HIGH #1: ZEC must NOT falsely converge at the uniform vector when `b^(k-1)` becomes
/// tiny or underflows for larger `k`. On two `k`-edges `0..k` and `1..=k` over `k+1` vertices,
/// the exact positive symmetric solution satisfies `b / a = sqrt(2)` for every `k >= 3`.
#[test]
fn zec_two_edge_exact_sqrt2_ratio_across_orders() {
    for k in [3usize, 8, 16, 64, 180] {
        let e0: Vec<u32> = (0..k as u32).collect();
        let e1: Vec<u32> = (1..=(k as u32)).collect();
        let hg = Hypergraph::from_hyperedges((k + 1) as u32, [e0, e1]).unwrap();

        let res = zec_centrality(&hg).expect("ZEC must converge on two-edge family");
        assert!(
            res.residual < 1e-10,
            "k={k}: relative residual {} >= 1e-10",
            res.residual
        );
        let l1: f64 = res.scores.iter().sum();
        assert_approx(l1, 1.0, 1e-12, &format!("k={k} L1 norm"));

        let a = res.scores[0];
        let b = res.scores[1];
        assert_approx(res.scores[k], a, 1e-12, &format!("k={k} private symmetry"));
        for (i, &score) in res.scores.iter().enumerate().take(k).skip(1) {
            assert_approx(score, b, 1e-12, &format!("k={k} shared symmetry[{i}]"));
        }

        let ratio = b / a;
        assert_approx(ratio, SQRT_2, 1e-10, &format!("k={k} b/a ratio"));

        // Where L1 eigenvalue does not underflow binary64, verify it matches exact `sqrt(2) * b^(k-2)`.
        if k <= 64 {
            let expected_b = SQRT_2 / (2.0 + (k - 1) as f64 * SQRT_2);
            let expected_lambda = SQRT_2 * expected_b.powi((k - 2) as i32);
            assert!(res.eigenvalue > 0.0, "k={k}: eigenvalue must be positive");
            let rel_err = (res.eigenvalue - expected_lambda).abs() / expected_lambda;
            assert!(
                rel_err < 1e-9,
                "k={k}: eigenvalue {} vs expected {} (rel_err={rel_err})",
                res.eigenvalue,
                expected_lambda
            );
        }
    }

    // With max_iter = 1 on k = 16, ZEC must return Err(NonConvergent) instead of silently
    // accepting the wrong uniform vector.
    let hg16 = Hypergraph::from_hyperedges(17, [(0..16u32).collect::<Vec<_>>(), (1..=16u32).collect()]).unwrap();
    assert_eq!(
        zec_centrality_with(&hg16, 1, 1e-11),
        Err(HyperError::NonConvergent)
    );

    // Non-uniform high-order hypergraph (exercises zec_general_l1 log-space + relative residual):
    // two k-edges `0..k` and `1..=k` plus one (k+1)-edge `0..=k` -> non-uniform, yet dominated
    // by the two k-edges so shared vertices strictly exceed private vertices (b/a ≈ sqrt(2)).
    for k in [16usize, 180] {
        let e0: Vec<u32> = (0..k as u32).collect();
        let e1: Vec<u32> = (1..=(k as u32)).collect();
        let e2: Vec<u32> = (0..=(k as u32)).collect();
        let hg_mixed = Hypergraph::from_hyperedges((k + 1) as u32, [e0, e1, e2]).unwrap();
        assert_eq!(hg_mixed.uniform_order(), None);
        let res = zec_centrality(&hg_mixed).expect("non-uniform high-order ZEC must converge");
        assert!(
            res.residual < 1e-10,
            "mixed k={k}: residual {} >= 1e-10",
            res.residual
        );
        // Must converge to the true non-uniform fixed point, not the uniform vector.
        assert!(
            res.scores[1] > res.scores[0] * 1.3,
            "mixed k={k}: expected shared > 1.3 * private, got {} vs {}",
            res.scores[1],
            res.scores[0]
        );
    }
}

/// Audit HIGH #3: 1,030-layer K_{2,2} ladder (2,060 nodes) has 2^1028 shortest paths across
/// its diameter, overflowing binary64. Brandes s-betweenness must produce 100% finite,
/// symmetric, analytically exact scores in both node and edge (dual) APIs.
#[test]
fn brandes_k22_ladder_1030_layers_exact_and_finite() {
    let layers = 1_030usize;
    let n = 2 * layers;
    let mut edges = Vec::with_capacity((layers - 1) * 4);
    for l in 0..(layers - 1) {
        let a0 = (2 * l) as u32;
        let a1 = a0 + 1;
        let b0 = (2 * (l + 1)) as u32;
        let b1 = b0 + 1;
        edges.push([a0, b0]);
        edges.push([a0, b1]);
        edges.push([a1, b0]);
        edges.push([a1, b1]);
    }
    let hg = Hypergraph::from_hyperedges(n as u32, edges).unwrap();

    let nb = node_s_betweenness(&hg, 1);
    assert_eq!(nb.len(), n);
    assert!(
        nb.iter().all(|v| v.is_finite() && *v >= 0.0),
        "all 2,060 node_s_betweenness scores must be finite and non-negative"
    );

    // Exact analytical normalized betweenness for a vertex in layer `k` of an `L`-layer K_{2,2} ladder:
    // - Cross-layer pairs: 2k * 2(L - 1 - k) unordered pairs, each giving 1/2 -> 2k(L - 1 - k).
    // - Same-layer twin pairs in adjacent layers:
    //   - k == 0 or k == L-1: 1/4 from layer 1 (or L-2).
    //   - k == 1 or k == L-2: 1/2 from boundary layer + 1/4 from interior neighbor = 3/4.
    //   - 2 <= k <= L-3: 1/4 + 1/4 = 1/2.
    // Normalized by (n - 1)(n - 2) / 2.
    let norm = ((n - 1) as f64 * (n - 2) as f64) / 2.0;
    for k in 0..layers {
        let cross = 2.0 * (k as f64) * ((layers - 1 - k) as f64);
        let twin = if k == 0 || k == layers - 1 {
            0.25
        } else if k == 1 || k == layers - 2 {
            0.75
        } else {
            0.5
        };
        let expected = (cross + twin) / norm;
        assert_approx(nb[2 * k], expected, 1e-12, &format!("layer {k} node 0"));
        assert_approx(nb[2 * k + 1], expected, 1e-12, &format!("layer {k} node 1"));
        assert_eq!(
            nb[2 * k].to_bits(),
            nb[2 * k + 1].to_bits(),
            "layer {k} twins must be bit-identical"
        );
    }

    // Dual hypergraph: edge_s_betweenness(H.dual(), 1) must match node_s_betweenness(H, 1).
    let dual = hg.dual();
    let eb = edge_s_betweenness(&dual, 1);
    assert_eq!(eb.len(), n);
    assert!(
        eb.iter().all(|v| v.is_finite() && *v >= 0.0),
        "all 2,060 dual edge_s_betweenness scores must be finite and non-negative"
    );
    assert_approx_slice(&eb, &nb, 1e-14, "dual edge_s_betweenness vs node_s_betweenness");
}

#[cfg(feature = "parallel")]
#[test]
fn brandes_k22_ladder_1030_layers_parallel_bit_exact() {
    let layers = 1_030usize;
    let n = 2 * layers;
    let mut edges = Vec::with_capacity((layers - 1) * 4);
    for l in 0..(layers - 1) {
        let a0 = (2 * l) as u32;
        let a1 = a0 + 1;
        let b0 = (2 * (l + 1)) as u32;
        let b1 = b0 + 1;
        edges.push([a0, b0]);
        edges.push([a0, b1]);
        edges.push([a1, b0]);
        edges.push([a1, b1]);
    }
    let hg = Hypergraph::from_hyperedges(n as u32, edges).unwrap();

    let pool1 = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let pool4 = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();

    let nb1 = pool1.install(|| node_s_betweenness(&hg, 1));
    let nb4 = pool4.install(|| node_s_betweenness(&hg, 1));
    assert_eq!(nb1.len(), nb4.len());
    for i in 0..nb1.len() {
        assert!(nb1[i].is_finite());
        assert_eq!(nb1[i].to_bits(), nb4[i].to_bits(), "bit mismatch at node {i}");
    }
}

/// Audit HIGH #10: Weighted PageRank must be scale-invariant across extreme positive finite
/// weights (`[1e-310 .. 1e308]`) and preserve unit probability mass.
#[test]
fn weighted_pagerank_extreme_weights_scale_invariant_and_mass_one() {
    let hg = Hypergraph::from_hyperedges(3, [[0, 1], [1, 2]]).unwrap();

    for allow_self_return in [false, true] {
        let opts = HyperPageRankOptions {
            alpha: 0.85,
            max_iter: 500,
            tol: 1e-12,
            allow_self_return,
        };
        let pr_unit = hyper_pagerank_weighted(&hg, Some(&[1.0, 1.0]), opts).unwrap();
        assert_approx(pr_unit.iter().sum(), 1.0, 1e-12, "unit mass");

        for scale in [1e308, 1e150, 1e-150, 1e-310, 1e-323] {
            let ws = [scale, scale];
            let pr = hyper_pagerank_weighted(&hg, Some(&ws), opts)
                .unwrap_or_else(|e| panic!("scale={scale:e}, self_return={allow_self_return}: {e}"));
            let mass: f64 = pr.iter().sum();
            assert_approx(
                mass,
                1.0,
                1e-12,
                &format!("mass at scale={scale:e}, self_return={allow_self_return}"),
            );
            assert_approx_slice(
                &pr,
                &pr_unit,
                1e-12,
                &format!("pr at scale={scale:e}, self_return={allow_self_return}"),
            );
        }

        // Non-uniform ratios at extreme scales: [1, 2] == [1e307, 2e307] == [1e-310, 2e-310].
        let pr_12 = hyper_pagerank_weighted(&hg, Some(&[1.0, 2.0]), opts).unwrap();
        for scale in [1e307, 1e-310] {
            let pr = hyper_pagerank_weighted(&hg, Some(&[scale, 2.0 * scale]), opts).unwrap();
            assert_approx(pr.iter().sum(), 1.0, 1e-12, "non-uniform ratio mass");
            assert_approx_slice(&pr, &pr_12, 1e-12, "non-uniform ratio scale invariance");
        }
    }

    // Disconnected components with 618 orders of magnitude weight separation!
    let hg2 = Hypergraph::from_hyperedges(6, [[0, 1], [1, 2], [3, 4], [4, 5]]).unwrap();
    let opts = HyperPageRankOptions {
        alpha: 0.85,
        max_iter: 500,
        tol: 1e-12,
        allow_self_return: false,
    };
    let pr_ref = hyper_pagerank_weighted(&hg2, Some(&[1.0, 1.0, 1.0, 1.0]), opts).unwrap();
    let pr_split =
        hyper_pagerank_weighted(&hg2, Some(&[1e308, 1e308, 1e-310, 1e-310]), opts).unwrap();
    assert_approx(pr_split.iter().sum(), 1.0, 1e-12, "split-scale mass");
    assert_approx_slice(&pr_split, &pr_ref, 1e-12, "split-scale invariance");
}

/// Audit MEDIUM #16: In Tudisco–Higham Eq. 2, node weights N enter the edge equation
/// `y ∝ psi(B^T N phi(x))` and edge weights W enter the node equation `x ∝ g(B W f(y))`;
/// output scores must NOT be artificially masked by zero weights of the opposite side.
#[test]
fn tudisco_higham_zero_weights_follow_eq2() {
    let opts = NonlinearOptions {
        max_iter: 2_000,
        tol: 1e-13,
    };

    // Single edge {0, 1} with N = [1, 0], W = [1]:
    // x ∝ g(B W f(y)) -> [0.5, 0.5]; y ∝ psi(B^T N phi(x)) -> [1.0].
    let hg1 = Hypergraph::from_hyperedges(2, [[0, 1]]).unwrap();
    let nw1 = [1.0, 0.0];
    let ew1 = [1.0];

    for regime in [
        NonlinearRegime::Linear,
        NonlinearRegime::LogExp { alpha: 2.0 },
        NonlinearRegime::Max { p: 10.0 },
        NonlinearRegime::Power {
            p: 0.5,
            q: 0.5,
            r: 0.5,
            s: 0.5,
        },
    ] {
        let res = nonlinear_centrality_weighted(&hg1, Some(&nw1), Some(&ew1), regime, opts)
            .unwrap_or_else(|e| panic!("single edge zero node weight {regime:?}: {e}"));
        assert!(
            res.residual < 1e-12,
            "{regime:?}: residual {} >= 1e-12",
            res.residual
        );
        assert_approx_slice(&res.node_scores, &[0.5, 0.5], 1e-12, &format!("{regime:?} x"));
        assert_approx_slice(&res.edge_scores, &[1.0], 1e-12, &format!("{regime:?} y"));
    }

    let custom_res = nonlinear_centrality_custom(
        &hg1,
        Some(&nw1),
        Some(&ew1),
        |y| y,
        |z| z,
        |x| x,
        |z| z,
        opts,
    )
    .unwrap();
    assert!(custom_res.residual < 1e-12);
    assert_approx_slice(&custom_res.node_scores, &[0.5, 0.5], 1e-12, "custom x");
    assert_approx_slice(&custom_res.edge_scores, &[1.0], 1e-12, "custom y");

    // Two edges {0, 1}, {1, 2} with N = [1, 1, 1], W = [1, 0]:
    // x ∝ g(B W f(y)) -> x_0 = x_1 = 0.5, x_2 = 0.0.
    // y ∝ psi(B^T N phi(x)):
    // - Linear: y_0 ∝ x_0 + x_1 = 1, y_1 ∝ x_1 + x_2 = 0.5 -> [2/3, 1/3].
    // - Max(p=10): y_0 ∝ 0.5 * 2^(1/10), y_1 ∝ 0.5 -> [2^0.1 / (2^0.1 + 1), 1 / (2^0.1 + 1)].
    // - LogExp(alpha=2): y_1 ∝ exp(ln(0.5) + ln(0)) = 0 -> y = [1, 0].
    let hg2 = Hypergraph::from_hyperedges(3, [[0, 1], [1, 2]]).unwrap();
    let nw_ones = [1.0, 1.0, 1.0];
    let ew_zero = [1.0, 0.0];

    let lin2 = nonlinear_centrality_weighted(
        &hg2,
        Some(&nw_ones),
        Some(&ew_zero),
        NonlinearRegime::Linear,
        opts,
    )
    .unwrap();
    assert!(lin2.residual < 1e-12);
    assert_approx_slice(&lin2.node_scores, &[0.5, 0.5, 0.0], 1e-12, "zero W Linear x");
    assert_approx_slice(
        &lin2.edge_scores,
        &[2.0 / 3.0, 1.0 / 3.0],
        1e-12,
        "zero W Linear y",
    );

    let max2 = nonlinear_centrality_weighted(
        &hg2,
        Some(&nw_ones),
        Some(&ew_zero),
        NonlinearRegime::Max { p: 10.0 },
        opts,
    )
    .unwrap();
    assert!(max2.residual < 1e-12);
    let r = 2.0f64.powf(0.1);
    assert_approx_slice(&max2.node_scores, &[0.5, 0.5, 0.0], 1e-12, "zero W Max x");
    assert_approx_slice(
        &max2.edge_scores,
        &[r / (r + 1.0), 1.0 / (r + 1.0)],
        1e-12,
        "zero W Max y",
    );

    let logexp2 = nonlinear_centrality_weighted(
        &hg2,
        Some(&nw_ones),
        Some(&ew_zero),
        NonlinearRegime::LogExp { alpha: 2.0 },
        opts,
    )
    .unwrap();
    assert!(logexp2.residual < 1e-12);
    assert_approx_slice(&logexp2.node_scores, &[0.5, 0.5, 0.0], 1e-12, "zero W LogExp x");
    assert_approx_slice(&logexp2.edge_scores, &[1.0, 0.0], 1e-12, "zero W LogExp y");

    // Two edges {0, 1}, {1, 2} with N = [1, 0, 0], W = [1, 1]:
    // Linear & Max: e1 has zero weighted node sum -> y = [1, 0] -> x = [0.5, 0.5, 0.0].
    let nw_one = [1.0, 0.0, 0.0];
    let ew_ones = [1.0, 1.0];
    for regime in [NonlinearRegime::Linear, NonlinearRegime::Max { p: 10.0 }] {
        let res = nonlinear_centrality_weighted(&hg2, Some(&nw_one), Some(&ew_ones), regime, opts)
            .unwrap();
        assert!(res.residual < 1e-12);
        assert_approx_slice(&res.node_scores, &[0.5, 0.5, 0.0], 1e-12, "N=[1,0,0] x");
        assert_approx_slice(&res.edge_scores, &[1.0, 0.0], 1e-12, "N=[1,0,0] y");
    }
    // LogExp: e0 has exp(ln(x_0)) = x_0, e1 has exp(0) = 1. Verify exact fixed point!
    let le_one = nonlinear_centrality_weighted(
        &hg2,
        Some(&nw_one),
        Some(&ew_ones),
        NonlinearRegime::LogExp { alpha: 2.0 },
        opts,
    )
    .unwrap();
    assert!(le_one.residual < 1e-12);
    let y_raw = [le_one.node_scores[0], 1.0];
    let y_norm: f64 = y_raw.iter().sum();
    assert_approx_slice(
        &le_one.edge_scores,
        &[y_raw[0] / y_norm, y_raw[1] / y_norm],
        1e-12,
        "N=[1,0,0] LogExp y fixed point",
    );
}

/// Audit Performance Fix: `s_line_graph(s >= 2)` on a hub-star with 16,000 spokes must run in
/// `O(m)` instead of scanning `m(m-1)/2` hub pairs, and match brute-force intersections exactly
/// on mixed-size hypergraphs.
#[test]
fn s_line_graph_hub_star_fast_and_mixed_exact() {
    let m = 16_000usize;
    let edges: Vec<[u32; 2]> = (1..=m as u32).map(|i| [0, i]).collect();
    let star = Hypergraph::from_hyperedges((m + 1) as u32, edges).unwrap();

    let t0 = Instant::now();
    let line2 = star.s_line_graph(2);
    let dt = t0.elapsed();
    assert_eq!(line2.node_count(), m);
    assert_eq!(line2.edge_count(), 0);
    assert!(
        dt.as_millis() < 200,
        "s_line_graph(2) on 16k-spoke star took {dt:?} (expected O(m) fast path)"
    );

    // 3-edge star sharing only hub 0 (take = k - s + 1 = 2 for s = 2 -> still skips hub 0!).
    let edges3: Vec<[u32; 3]> = (0..m as u32).map(|i| [0, 2 * i + 1, 2 * i + 2]).collect();
    let star3 = Hypergraph::from_hyperedges((2 * m + 1) as u32, edges3).unwrap();
    let t1 = Instant::now();
    let line3_2 = star3.s_line_graph(2);
    let dt3 = t1.elapsed();
    assert_eq!(line3_2.node_count(), m);
    assert_eq!(line3_2.edge_count(), 0);
    assert!(
        dt3.as_millis() < 250,
        "s_line_graph(2) on 16k 3-edge star took {dt3:?} (expected O(m) fast path)"
    );

    // Exactness check against brute-force pairwise intersection on a mixed-size hypergraph
    // with high-degree hubs, duplicate hyperedges, and edges of size 1..=5.
    let mixed = Hypergraph::from_hyperedges(
        10,
        [
            vec![0],
            vec![0, 1],
            vec![0, 1, 2],
            vec![0, 1, 2],
            vec![0, 1, 3, 4],
            vec![0, 2, 3, 4],
            vec![1, 2, 3, 4, 5],
            vec![0, 6],
            vec![0, 7],
            vec![0, 8],
            vec![0, 9],
            vec![3, 4, 5, 6],
        ],
    )
    .unwrap();
    for s in 0..=5 {
        let lg = mixed.s_line_graph(s);
        let mut expected = Vec::new();
        if s > 0 {
            for e1 in 0..mixed.edge_count() as u32 {
                for e2 in (e1 + 1)..mixed.edge_count() as u32 {
                    let w = sorted_intersection_len(mixed.edge_members(e1), mixed.edge_members(e2));
                    if w >= s {
                        expected.push((e1, e2, w));
                    }
                }
            }
        }
        let mut actual = Vec::new();
        for e1 in 0..mixed.edge_count() as u32 {
            for (e2, &w) in lg.ties(e1).unwrap() {
                if e1 < e2 {
                    actual.push((e1, e2, w));
                }
            }
        }
        actual.sort_unstable();
        assert_eq!(actual, expected, "s_line_graph mismatch at s={s}");
    }
}

/// Audit Convention Fix: Expose Aksoy et al. (2020) normalized `s`-harmonic centralities
/// (`edge_s_harmonic_normalized`, `node_s_harmonic_normalized`) alongside the raw unnormalized
/// sums (`edge_s_harmonic`, `node_s_harmonic`), dividing by `active_count - 1`.
#[test]
fn harmonic_s_centrality_raw_and_aksoy_normalized() {
    // 3-edge path: raw = [1.5, 2.0, 1.5], Aksoy normalized (/(3-1)) = [0.75, 1.0, 0.75].
    let path3 = Hypergraph::from_hyperedges(4, [[0, 1], [1, 2], [2, 3]]).unwrap();
    assert_approx_slice(&edge_s_harmonic(&path3, 1), &[1.5, 2.0, 1.5], 1e-14, "path3 raw");
    assert_approx_slice(
        &edge_s_harmonic_normalized(&path3, 1),
        &[0.75, 1.0, 0.75],
        1e-14,
        "path3 normalized",
    );

    // Higher-order s = 2 path with an inactive size-1 hyperedge: normalization must divide by
    // `active_count - 1 = 2` (NOT `edge_count - 1 = 3`), and inactive edge gets 0.0.
    let path3_s2 = Hypergraph::from_hyperedges(
        6,
        [vec![0, 1, 2], vec![1, 2, 3], vec![2, 3, 4], vec![5]],
    )
    .unwrap();
    assert_approx_slice(
        &edge_s_harmonic(&path3_s2, 2),
        &[1.5, 2.0, 1.5, 0.0],
        1e-14,
        "s=2 raw",
    );
    assert_approx_slice(
        &edge_s_harmonic_normalized(&path3_s2, 2),
        &[0.75, 1.0, 0.75, 0.0],
        1e-14,
        "s=2 normalized",
    );

    // Exact node/edge duality on a hypergraph with no isolated vertices.
    let hg = Hypergraph::from_hyperedges(
        6,
        [
            vec![0, 1, 2],
            vec![1, 2, 3],
            vec![2, 3, 4],
            vec![0, 3, 4, 5],
            vec![4, 5],
        ],
    )
    .unwrap();
    let dual = hg.dual();
    for s in 1..=3 {
        assert_approx_slice(
            &node_s_harmonic(&hg, s),
            &edge_s_harmonic(&dual, s),
            1e-14,
            &format!("dual raw harmonic s={s}"),
        );
        assert_approx_slice(
            &node_s_harmonic_normalized(&hg, s),
            &edge_s_harmonic_normalized(&dual, s),
            1e-14,
            &format!("dual normalized harmonic s={s}"),
        );
    }

    // Degenerate s = 0 and single active element cases.
    assert_eq!(edge_s_harmonic_normalized(&path3, 0), vec![0.0; 3]);
    assert_eq!(node_s_harmonic(&path3, 0), vec![0.0; 4]);
    assert_eq!(node_s_harmonic_normalized(&path3, 0), vec![0.0; 4]);
    assert_eq!(node_s_harmonic_normalized(&path3, 3), vec![0.0; 4]);
}
