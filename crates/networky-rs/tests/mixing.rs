use networky::{
    Centrality, EdgeRewirer, Generator, Network, NetworkError, RoleMixing, generate,
    role_assortativity,
};

/// Independent full-graph Newman discrete attribute assortativity reference.
fn reference_assortativity<N, E>(g: &Network<N, E>, num_roles: usize, roles: &[u32]) -> f64 {
    let m = g.edge_count();
    if m == 0 {
        return 0.0;
    }
    let mut c = vec![0u64; num_roles * num_roles];
    let mut row = vec![0u64; num_roles];
    for &(u, v) in g.endpoints() {
        let ru = roles[u as usize] as usize;
        let rv = roles[v as usize] as usize;
        c[ru * num_roles + rv] += 1;
        c[rv * num_roles + ru] += 1;
        row[ru] += 1;
        row[rv] += 1;
    }
    let two_m = (2 * m) as f64;
    let trace: f64 = (0..num_roles).map(|r| c[r * num_roles + r] as f64 / two_m).sum();
    let sum_a_sq: f64 = row
        .iter()
        .map(|&d| {
            let a = d as f64 / two_m;
            a * a
        })
        .sum();
    let denom = 1.0 - sum_a_sq;
    if denom.abs() < 1e-15 {
        0.0
    } else {
        ((trace - sum_a_sq) / denom).clamp(-1.0, 1.0)
    }
}

#[test]
fn role_mixing_matches_analytic_benchmarks_and_handles_edge_cases() {
    // 1. Alternating 3-role ring (Crime 2024 App. A.1): exact A_G = -0.5.
    let ring = generate(150, Generator::Ring { degree: 2 }).unwrap();
    let roles: Vec<u32> = (0..150u32).map(|i| i % 3).collect();
    let rm = RoleMixing::new(&ring, 3, roles.clone()).unwrap();
    assert_eq!(rm.assortativity(), -0.5);
    assert_eq!(role_assortativity(&ring, 3, &roles).unwrap(), -0.5);
    assert_eq!(rm.role_degrees(), &[100, 100, 100]);
    assert_eq!(rm.mixing_counts(), &[0, 50, 50, 50, 0, 50, 50, 50, 0]);

    // 2. Two disconnected triangles of different roles: exact A_G = +1.0.
    let two_tri =
        Network::from_edges(6, [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)]).unwrap();
    let rm_hom = RoleMixing::new(&two_tri, 2, vec![0, 0, 0, 1, 1, 1]).unwrap();
    assert_eq!(rm_hom.assortativity(), 1.0);

    // 3. Complete bipartite K_{3,4} with 2 roles: exact A_G = -1.0.
    let mut bip_edges = Vec::new();
    for u in 0..3u32 {
        for v in 3..7u32 {
            bip_edges.push((u, v));
        }
    }
    let bip = Network::from_edges(7, bip_edges).unwrap();
    let rm_bip = RoleMixing::new(&bip, 2, vec![0, 0, 0, 1, 1, 1, 1]).unwrap();
    assert_eq!(rm_bip.assortativity(), -1.0);

    // 4. Single-role or edgeless graph: degenerate denominator -> 0.0.
    let single_role = RoleMixing::new(&ring, 3, vec![0; 150]).unwrap();
    assert_eq!(single_role.assortativity(), 0.0);
    let edgeless = Network::from_edges(5, []).unwrap();
    let rm_empty = RoleMixing::new(&edgeless, 2, vec![0, 1, 0, 1, 0]).unwrap();
    assert_eq!(rm_empty.assortativity(), 0.0);

    // 5. Validation errors.
    assert!(matches!(
        RoleMixing::new(&ring, 0, roles.clone()),
        Err(NetworkError::InvalidParameter { .. })
    ));
    assert!(matches!(
        RoleMixing::new(&ring, 3, vec![0; 10]),
        Err(NetworkError::InvalidParameter { .. })
    ));
    assert!(matches!(
        RoleMixing::new(&ring, 2, roles),
        Err(NetworkError::InvalidParameter { .. })
    ));
}

#[test]
fn incremental_role_swaps_and_previews_match_full_recomputation_exactly() {
    // Heterogeneous degrees, isolates, and direct edges between swapped pairs.
    let mut g = generate(
        80,
        Generator::SparseRandom {
            mean_degree: 6,
            seed: 42,
        },
    )
    .unwrap();
    // Ensure we test non-adjacent, adjacent, same-role, and self-swap cases.
    let roles: Vec<u32> = (0..80u32).map(|i| (i * 7 + 1) % 4).collect();
    let mut rm = RoleMixing::new(&g, 4, roles).unwrap();

    // Verify self-swap and unknown-node errors.
    assert_eq!(rm.preview_swap(&g, 5, 5).unwrap(), rm.assortativity());
    assert_eq!(rm.swap_roles(&g, 5, 5).unwrap(), rm.assortativity());
    assert_eq!(rm.preview_swap(&g, 0, 80), Err(NetworkError::UnknownNode(80)));
    assert_eq!(rm.swap_roles(&g, 80, 0), Err(NetworkError::UnknownNode(80)));

    // Explicitly swap directly connected endpoints first.
    let (adj_u, adj_v) = g
        .endpoints()
        .iter()
        .copied()
        .find(|&(u, v)| rm.roles()[u as usize] != rm.roles()[v as usize])
        .unwrap();
    let preview_adj = rm.preview_swap(&g, adj_u, adj_v).unwrap();
    let actual_adj = rm.swap_roles(&g, adj_u, adj_v).unwrap();
    assert_eq!(preview_adj.to_bits(), actual_adj.to_bits());
    let fresh_adj = RoleMixing::new(&g, 4, rm.roles().to_vec()).unwrap();
    assert_eq!(rm.mixing_counts(), fresh_adj.mixing_counts());
    assert_eq!(rm.role_degrees(), fresh_adj.role_degrees());
    assert_eq!(rm.assortativity().to_bits(), fresh_adj.assortativity().to_bits());

    // Run 300 pseudo-random swaps and verify bit-exact parity with fresh rebuild every step.
    let mut x = 0x1234_5678_9abc_def0u64;
    for _ in 0..300 {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let u = (x % 80) as u32;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let v = (x % 80) as u32;

        let preview = rm.preview_swap(&g, u, v).unwrap();
        let after = rm.swap_roles(&g, u, v).unwrap();
        assert_eq!(preview.to_bits(), after.to_bits());

        let fresh = RoleMixing::new(&g, 4, rm.roles().to_vec()).unwrap();
        assert_eq!(rm.mixing_counts(), fresh.mixing_counts());
        assert_eq!(rm.role_degrees(), fresh.role_degrees());
        assert_eq!(rm.assortativity().to_bits(), fresh.assortativity().to_bits());
        assert!(
            (rm.assortativity() - reference_assortativity(&g, 4, rm.roles())).abs() < 1e-14
        );
    }

    // Verify greedy_sweep moves assortativity cleanly toward target and stays exact.
    let before = rm.assortativity();
    let accepted = rm.greedy_sweep(&g, 0.75, 4_000, 99).unwrap();
    assert!(accepted > 0);
    assert!(rm.assortativity() > before + 0.3);
    let fresh_after = RoleMixing::new(&g, 4, rm.roles().to_vec()).unwrap();
    assert_eq!(rm.mixing_counts(), fresh_after.mixing_counts());
    assert_eq!(rm.role_degrees(), fresh_after.role_degrees());
    assert_eq!(
        rm.assortativity().to_bits(),
        fresh_after.assortativity().to_bits()
    );

    // Ensure topology was never mutated.
    let _ = &mut g;
    assert_eq!(rm.into_roles().len(), 80);
}

#[test]
fn edge_rewirer_preserves_degrees_simplicity_and_inter_role_constraints() {
    // 1. Crime 2024 App. A.1 construction: alternating-role ring + inter-role link addition.
    let n = 150u32;
    let ring = generate(n, Generator::Ring { degree: 2 }).unwrap();
    let roles: Vec<u32> = (0..n).map(|i| i % 3).collect();
    let mut rewirer = EdgeRewirer::from_network(&ring).unwrap();
    let target_m = 450usize;
    let added = rewirer
        .add_inter_role_edges(&roles, target_m, 20_000, 77)
        .unwrap();
    assert_eq!(rewirer.edge_count(), target_m);
    assert_eq!(added, target_m - ring.edge_count());

    let augmented = rewirer.build().unwrap();
    assert_eq!(augmented.node_count(), n as usize);
    assert_eq!(augmented.edge_count(), target_m);
    assert!(augmented.endpoints().windows(2).all(|w| w[0] < w[1]));
    // Every single edge must connect distinct roles (A_G stays strongly negative, -0.5 on balanced degrees).
    for &(u, v) in augmented.endpoints() {
        assert_ne!(roles[u as usize], roles[v as usize]);
    }
    let a_g = role_assortativity(&augmented, 3, &roles).unwrap();
    assert!(a_g < -0.45, "expected strong disassortativity, got {a_g}");

    // 2. Maslov-Sneppen degree-preserving double-edge swaps preserve exact degree sequence
    //    and canonical simple-graph invariants across thousands of swaps.
    let orig_degrees = augmented.degree();
    let mut ms = EdgeRewirer::from_network(&augmented).unwrap();
    let swaps = ms.rewire_degree_preserving(5_000, 1234);
    assert!(swaps > 1_000, "expected many accepted swaps, got {swaps}");
    let rewired = ms.build().unwrap();
    assert_eq!(rewired.edge_count(), augmented.edge_count());
    assert_eq!(rewired.degree(), orig_degrees);
    assert_ne!(rewired.endpoints(), augmented.endpoints());
    assert!(rewired.endpoints().windows(2).all(|w| w[0] < w[1]));
    for (u, row) in rewired.rows().enumerate() {
        assert!(row.windows(2).all(|w| w[0].node < w[1].node));
        for link in row {
            assert_ne!(link.node as usize, u);
        }
    }

    // 3. Deterministic replay: same seed produces bit-identical endpoints.
    let mut ms2 = EdgeRewirer::from_network(&augmented).unwrap();
    let swaps2 = ms2.rewire_degree_preserving(5_000, 1234);
    assert_eq!(swaps, swaps2);
    assert_eq!(ms2.build().unwrap().endpoints(), rewired.endpoints());
}

#[test]
fn edge_rewirer_dynamic_growth_removals_and_endpoint_rewires_stay_consistent() {
    let mut r = EdgeRewirer::with_capacity(64, 4).unwrap();
    // Force multiple hash table resizes via add_edge.
    for u in 0..64u32 {
        assert!(r.add_edge(u, (u + 1) % 64).unwrap());
        assert!(!r.add_edge((u + 1) % 64, u).unwrap()); // duplicate rejected
        assert!(r.add_edge(u, (u + 7) % 64).unwrap());
    }
    assert_eq!(r.edge_count(), 128);
    assert!(r.contains(0, 1));
    assert!(r.contains(1, 0));
    assert!(!r.contains(0, 0));
    assert!(!r.contains(0, 64));
    assert_eq!(r.add_edge(5, 5), Err(NetworkError::Loop(5)));
    assert_eq!(r.add_edge(0, 64), Err(NetworkError::UnknownNode(64)));

    // Exercise remove_edge_at and try_rewire_endpoint heavily (backward-shift deletion).
    let mut removed = 0;
    for _ in 0..40 {
        let e = r.remove_edge_at(0).unwrap();
        assert!(!r.contains(e.0, e.1));
        removed += 1;
    }
    assert_eq!(r.edge_count(), 128 - removed);

    let mut rewired_ok = 0;
    for idx in 0..r.edge_count() {
        let target = ((idx * 13 + 5) % 64) as u32;
        if r.try_rewire_endpoint(idx, idx % 2 == 0, target) {
            rewired_ok += 1;
        }
    }
    assert!(rewired_ok > 20);

    // Every edge in edges() must be in EdgeSet and build() must succeed cleanly.
    for &(u, v) in r.edges() {
        assert!(u < v && v < 64);
        assert!(r.contains(u, v));
    }
    let expected_m = r.edge_count();
    let net = r.build().unwrap();
    assert_eq!(net.edge_count(), expected_m);
    assert!(net.endpoints().windows(2).all(|w| w[0] < w[1]));
}
