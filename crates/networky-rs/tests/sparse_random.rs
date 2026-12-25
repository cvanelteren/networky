use networky::{Generator, Limits, Network, NetworkError, generate, generate_with_limits};

fn mulberry32_unit(state: &mut u32) -> f64 {
    *state = state.wrapping_add(0x6d2b_79f5);
    let mut bits = *state;
    bits = (bits ^ (bits >> 15)).wrapping_mul(bits | 1);
    bits ^= bits.wrapping_add((bits ^ (bits >> 7)).wrapping_mul(bits | 61));
    f64::from(bits ^ (bits >> 14)) / 4_294_967_296.0
}

/// Independent flat-pair-index geometric-skipping reference for small graphs.
fn reference_sparse_edges(nodes: u32, mean_degree: u32, seed: u32) -> Vec<(u32, u32)> {
    assert!(nodes >= 2 && mean_degree < nodes);
    if mean_degree == 0 {
        return Vec::new();
    }
    let mut all_pairs = Vec::new();
    for a in 0..nodes {
        for b in (a + 1)..nodes {
            all_pairs.push((a, b));
        }
    }
    if mean_degree == nodes - 1 {
        return all_pairs;
    }
    let denom = f64::from(nodes - 1);
    let log_q = if mean_degree <= (nodes - 1) / 2 {
        (-f64::from(mean_degree) / denom).ln_1p()
    } else {
        (f64::from(nodes - 1 - mean_degree) / denom).ln()
    };
    let mut state = seed;
    let mut out = Vec::new();
    let mut cursor: usize = 0;
    while cursor < all_pairs.len() {
        let u = mulberry32_unit(&mut state);
        let skip = ((-u).ln_1p() / log_q).floor() as usize;
        let Some(pos) = cursor.checked_add(skip) else {
            break;
        };
        if pos >= all_pairs.len() {
            break;
        }
        out.push(all_pairs[pos]);
        cursor = pos + 1;
    }
    out
}

fn assert_valid_simple_csr(g: &Network, expected_nodes: usize) {
    assert_eq!(g.node_count(), expected_nodes);
    let endpoints = g.endpoints();
    assert_eq!(endpoints.len(), g.edge_count());
    for &(a, b) in endpoints {
        assert!(a < b, "edge ({a}, {b}) must have a < b (no self-loops)");
        assert!((b as usize) < expected_nodes, "endpoint {b} out of bounds");
    }
    assert!(
        endpoints.windows(2).all(|w| w[0] < w[1]),
        "endpoints must be strictly increasing (no duplicates)"
    );
    let mut seen = vec![0u8; g.edge_count()];
    for (u, row) in g.rows().enumerate() {
        assert!(
            row.windows(2).all(|w| w[0].node < w[1].node),
            "CSR row {u} must have strictly increasing neighbors"
        );
        for link in row {
            let v = link.node;
            let id = link.edge as usize;
            assert_eq!(endpoints[id], ((u as u32).min(v), (u as u32).max(v)));
            seen[id] += 1;
        }
    }
    assert!(seen.iter().all(|&count| count == 2));
}

#[test]
fn matches_independent_flat_index_geometric_skip_reference() {
    for nodes in [2, 3, 4, 7, 12, 25] {
        for mean_degree in 0..nodes {
            for seed in [0, 1, 42, u32::MAX] {
                let g = generate(nodes, Generator::SparseRandom { mean_degree, seed }).unwrap();
                assert_valid_simple_csr(&g, nodes as usize);
                let expected = reference_sparse_edges(nodes, mean_degree, seed);
                assert_eq!(
                    g.endpoints(),
                    expected.as_slice(),
                    "mismatch for nodes={nodes}, mean_degree={mean_degree}, seed={seed}"
                );
            }
        }
    }
}

#[test]
fn deterministic_golden_edges_and_legacy_random_preserved() {
    // Legacy Generator::Random output must remain unchanged.
    let legacy = generate(
        10,
        Generator::Random {
            mean_degree: 3,
            seed: 42,
        },
    )
    .unwrap();
    assert_eq!(
        legacy.endpoints(),
        &[
            (0, 5),
            (0, 7),
            (1, 3),
            (1, 6),
            (1, 7),
            (2, 4),
            (2, 7),
            (2, 9),
            (3, 4),
            (3, 5),
            (3, 6),
            (3, 9),
            (4, 5),
            (4, 9),
            (5, 7),
            (5, 8),
            (6, 8),
            (7, 8),
            (7, 9),
        ]
    );

    let sparse_same_seed = generate(
        10,
        Generator::SparseRandom {
            mean_degree: 3,
            seed: 42,
        },
    )
    .unwrap();
    // Documented: seed mapping differs between Random and SparseRandom.
    assert_ne!(legacy.endpoints(), sparse_same_seed.endpoints());

    // Exact golden edges for SparseRandom across seeds and densities.
    let g_seed42 = generate(
        12,
        Generator::SparseRandom {
            mean_degree: 3,
            seed: 42,
        },
    )
    .unwrap();
    assert_eq!(
        g_seed42.endpoints(),
        &[
            (0, 3),
            (0, 5),
            (1, 2),
            (1, 6),
            (1, 7),
            (1, 10),
            (2, 3),
            (2, 7),
            (3, 6),
            (3, 9),
            (3, 10),
            (4, 10),
            (5, 9),
            (5, 11),
            (6, 7),
            (6, 10),
            (7, 10),
            (8, 10),
            (8, 11),
            (9, 11),
        ]
    );

    let g_seed0 = generate(
        12,
        Generator::SparseRandom {
            mean_degree: 3,
            seed: 0,
        },
    )
    .unwrap();
    assert_eq!(
        g_seed0.endpoints(),
        &[
            (0, 1),
            (0, 2),
            (0, 3),
            (0, 4),
            (0, 6),
            (0, 9),
            (1, 2),
            (1, 6),
            (1, 8),
            (1, 11),
            (2, 3),
            (2, 4),
            (3, 4),
            (3, 6),
            (3, 11),
            (4, 8),
            (5, 8),
            (6, 7),
            (6, 10),
            (6, 11),
            (7, 8),
            (8, 11),
            (9, 11),
            (10, 11),
        ]
    );

    let g_dense = generate(
        8,
        Generator::SparseRandom {
            mean_degree: 6,
            seed: 7,
        },
    )
    .unwrap();
    assert_eq!(
        g_dense.endpoints(),
        &[
            (0, 1),
            (0, 2),
            (0, 4),
            (0, 5),
            (0, 6),
            (0, 7),
            (1, 2),
            (1, 3),
            (1, 4),
            (1, 5),
            (1, 6),
            (1, 7),
            (2, 3),
            (2, 4),
            (2, 5),
            (2, 6),
            (2, 7),
            (3, 4),
            (3, 5),
            (3, 7),
            (4, 5),
            (4, 7),
            (5, 6),
            (5, 7),
            (6, 7),
        ]
    );

    let g_half = generate(
        7,
        Generator::SparseRandom {
            mean_degree: 3,
            seed: u32::MAX,
        },
    )
    .unwrap();
    assert_eq!(
        g_half.endpoints(),
        &[
            (0, 4),
            (0, 5),
            (1, 2),
            (2, 3),
            (2, 6),
            (3, 5),
            (4, 5),
            (4, 6),
            (5, 6),
        ]
    );

    // Repeatability check.
    assert_eq!(
        g_seed42.endpoints(),
        generate(
            12,
            Generator::SparseRandom {
                mean_degree: 3,
                seed: 42,
            },
        )
        .unwrap()
        .endpoints()
    );
}

#[test]
fn handles_edge_cases_and_parameter_bounds() {
    // Invalid node counts.
    for nodes in [0, 1] {
        assert_eq!(
            generate(
                nodes,
                Generator::SparseRandom {
                    mean_degree: 0,
                    seed: 0
                }
            )
            .unwrap_err(),
            NetworkError::InvalidParameter {
                field: "nodes",
                reason: "must be at least 2",
            }
        );
    }

    // Invalid mean_degree >= nodes.
    for (nodes, mean_degree) in [(2, 2), (2, u32::MAX), (10, 10), (10, 11)] {
        assert_eq!(
            generate(
                nodes,
                Generator::SparseRandom {
                    mean_degree,
                    seed: 42
                }
            )
            .unwrap_err(),
            NetworkError::InvalidParameter {
                field: "mean_degree",
                reason: "must be less than nodes",
            }
        );
    }

    // n = 2: p = 0 and p = 1.
    let n2_empty = generate(
        2,
        Generator::SparseRandom {
            mean_degree: 0,
            seed: 99,
        },
    )
    .unwrap();
    assert_valid_simple_csr(&n2_empty, 2);
    assert_eq!(n2_empty.endpoints(), &[]);

    let n2_full = generate(
        2,
        Generator::SparseRandom {
            mean_degree: 1,
            seed: 99,
        },
    )
    .unwrap();
    assert_valid_simple_csr(&n2_full, 2);
    assert_eq!(n2_full.endpoints(), &[(0, 1)]);

    // p = 0 always produces an empty graph, even with zero edge/pair budgets.
    let zero_edges = Limits {
        max_nodes: 10_000,
        max_edges: 0,
        max_pair_checks: 0,
    };
    let empty = generate_with_limits(
        10_000,
        Generator::SparseRandom {
            mean_degree: 0,
            seed: 123,
        },
        zero_edges,
    )
    .unwrap();
    assert_eq!(empty.node_count(), 10_000);
    assert_eq!(empty.edge_count(), 0);

    // p = 1 matches Generator::All exactly.
    for nodes in [2, 3, 6, 15] {
        let sparse_all = generate(
            nodes,
            Generator::SparseRandom {
                mean_degree: nodes - 1,
                seed: 7,
            },
        )
        .unwrap();
        let complete = generate(nodes, Generator::All).unwrap();
        assert_eq!(sparse_all.endpoints(), complete.endpoints());
        assert_eq!(
            sparse_all.edge_count(),
            (nodes as usize) * (nodes as usize - 1) / 2
        );
    }
}

#[test]
fn respects_limits_and_allocation_guards() {
    let tight = Limits {
        max_nodes: 8,
        max_edges: 4,
        max_pair_checks: 0,
    };

    // Node limit enforced.
    assert_eq!(
        generate_with_limits(
            9,
            Generator::SparseRandom {
                mean_degree: 1,
                seed: 0
            },
            tight
        )
        .unwrap_err(),
        NetworkError::LimitExceeded {
            resource: "node",
            requested: 9,
            limit: 8,
        }
    );

    // Edge limit enforced up front for p = 1 without attempting huge allocation.
    assert_eq!(
        generate(
            100_000,
            Generator::SparseRandom {
                mean_degree: 99_999,
                seed: 0
            }
        )
        .unwrap_err(),
        NetworkError::LimitExceeded {
            resource: "edge",
            requested: 4_999_950_000,
            limit: 5_000_000,
        }
    );

    // Edge limit enforced during sampling for 0 < p < 1.
    assert_eq!(
        generate_with_limits(
            8,
            Generator::SparseRandom {
                mean_degree: 6,
                seed: 42
            },
            tight
        )
        .unwrap_err(),
        NetworkError::LimitExceeded {
            resource: "edge",
            requested: 5,
            limit: 4,
        }
    );

    // max_pair_checks = 0 does NOT block SparseRandom, even when Random fails.
    let zero_pair_budget = Limits {
        max_nodes: 20,
        max_edges: 200,
        max_pair_checks: 0,
    };
    assert_eq!(
        generate_with_limits(
            20,
            Generator::Random {
                mean_degree: 3,
                seed: 1
            },
            zero_pair_budget
        )
        .unwrap_err(),
        NetworkError::LimitExceeded {
            resource: "pair check",
            requested: 190,
            limit: 0,
        }
    );
    let ok = generate_with_limits(
        20,
        Generator::SparseRandom {
            mean_degree: 3,
            seed: 1,
        },
        zero_pair_budget,
    )
    .unwrap();
    assert_valid_simple_csr(&ok, 20);
}

#[test]
fn distribution_sanity_sparse_and_dense_and_per_pair_uniformity() {
    // 1. Per-pair uniformity for sparse p = 3 / 11 across 2,000 seeds.
    let n = 12usize;
    let pairs = n * (n - 1) / 2;
    let p_sparse = 3.0 / 11.0;
    let trials = 2_000usize;
    let mut pair_counts = vec![0usize; pairs];
    let mut total_edges = 0usize;
    let pair_index = |a: u32, b: u32| -> usize {
        let a = a as usize;
        let b = b as usize;
        a * (2 * n - 1 - a) / 2 + (b - a - 1)
    };
    for seed in 0..trials as u32 {
        let g = generate(
            n as u32,
            Generator::SparseRandom {
                mean_degree: 3,
                seed,
            },
        )
        .unwrap();
        total_edges += g.edge_count();
        for &(a, b) in g.endpoints() {
            pair_counts[pair_index(a, b)] += 1;
        }
    }
    let expected_total = (trials * pairs) as f64 * p_sparse;
    let sigma_total = ((trials * pairs) as f64 * p_sparse * (1.0 - p_sparse)).sqrt();
    assert!(
        ((total_edges as f64) - expected_total).abs() < 5.0 * sigma_total,
        "total edges {total_edges} too far from expected {expected_total:.1} (sigma={sigma_total:.1})"
    );
    let expected_pair = trials as f64 * p_sparse;
    let sigma_pair = (trials as f64 * p_sparse * (1.0 - p_sparse)).sqrt();
    for (idx, &count) in pair_counts.iter().enumerate() {
        assert!(
            ((count as f64) - expected_pair).abs() < 5.0 * sigma_pair,
            "pair {idx} count {count} deviates from {expected_pair:.1} (sigma={sigma_pair:.1})"
        );
    }

    // 2. Per-pair uniformity for dense p = 9 / 11 (exercises q.ln() branch) across 1,000 seeds.
    let p_dense = 9.0 / 11.0;
    let dense_trials = 1_000usize;
    let mut dense_counts = vec![0usize; pairs];
    for seed in 0..dense_trials as u32 {
        let g = generate(
            n as u32,
            Generator::SparseRandom {
                mean_degree: 9,
                seed,
            },
        )
        .unwrap();
        for &(a, b) in g.endpoints() {
            dense_counts[pair_index(a, b)] += 1;
        }
    }
    let expected_dense_pair = dense_trials as f64 * p_dense;
    let sigma_dense_pair = (dense_trials as f64 * p_dense * (1.0 - p_dense)).sqrt();
    for (idx, &count) in dense_counts.iter().enumerate() {
        assert!(
            ((count as f64) - expected_dense_pair).abs() < 5.0 * sigma_dense_pair,
            "dense pair {idx} count {count} deviates from {expected_dense_pair:.1}"
        );
    }

    // 3. Medium sparse graph degree mean and variance sanity (n = 2000, mean_degree = 6).
    let g = generate(
        2_000,
        Generator::SparseRandom {
            mean_degree: 6,
            seed: 2026,
        },
    )
    .unwrap();
    assert_valid_simple_csr(&g, 2_000);
    let deg_sum: usize = (0..2_000).map(|u| g.degree_of(u).unwrap()).sum();
    let mean_deg = deg_sum as f64 / 2_000.0;
    let var_deg: f64 = (0..2_000)
        .map(|u| {
            let d = g.degree_of(u).unwrap() as f64 - mean_deg;
            d * d
        })
        .sum::<f64>()
        / 2_000.0;
    assert!(
        (mean_deg - 6.0).abs() < 0.4,
        "mean degree {mean_deg:.3} should be near 6.0"
    );
    assert!(
        (var_deg - 6.0).abs() < 1.0,
        "degree variance {var_deg:.3} should be near Poisson variance ~6.0"
    );
}

#[test]
fn sparse_100k_plus_crosses_old_pair_check_ceiling() {
    let nodes = 120_000u32;
    let mean_degree = 4u32;
    let pair_checks = u64::from(nodes) * u64::from(nodes - 1) / 2;
    assert!(pair_checks > Limits::default().max_pair_checks);

    // Legacy Random must still reject this under default Limits.
    assert_eq!(
        generate(
            nodes,
            Generator::Random {
                mean_degree,
                seed: 42
            }
        )
        .unwrap_err(),
        NetworkError::LimitExceeded {
            resource: "pair check",
            requested: pair_checks,
            limit: Limits::default().max_pair_checks,
        }
    );

    // SparseRandom succeeds cleanly with default Limits.
    let g = generate(
        nodes,
        Generator::SparseRandom {
            mean_degree,
            seed: 42,
        },
    )
    .unwrap();
    assert_valid_simple_csr(&g, nodes as usize);

    let expected_edges = f64::from(nodes) * f64::from(mean_degree) / 2.0;
    let sigma = expected_edges.sqrt();
    assert!(
        ((g.edge_count() as f64) - expected_edges).abs() < 6.0 * sigma,
        "edge count {} too far from expected {expected_edges:.0} (sigma={sigma:.1})",
        g.edge_count()
    );

    // Very tiny probability p = 1 / 199_999 (~5e-6) also exercises ln_1p stability cleanly.
    let ultra_sparse = generate(
        200_000,
        Generator::SparseRandom {
            mean_degree: 1,
            seed: 1337,
        },
    )
    .unwrap();
    assert_valid_simple_csr(&ultra_sparse, 200_000);
    let expected_ultra = 100_000.0f64;
    assert!(
        ((ultra_sparse.edge_count() as f64) - expected_ultra).abs() < 6.0 * expected_ultra.sqrt(),
        "ultra-sparse edge count {} too far from {expected_ultra:.0}",
        ultra_sparse.edge_count()
    );
}
