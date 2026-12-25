use networky::community::{leiden_by, modularity_by};
use networky::{
    CommunityObjective, CommunityPartition, LeidenOptions, Network, NetworkError, leiden,
    leiden_with, modularity,
};
use std::collections::VecDeque;

/// Verify canonical labeling (`0..community_count` in first-appearance order) and
/// the signature Leiden invariant: every community induces a connected subgraph.
fn assert_valid_and_connected<N, E>(g: &Network<N, E>, part: &CommunityPartition) {
    assert_valid_and_connected_by(g, part, |_| 1.0);
}

fn assert_valid_and_connected_by<N, E>(
    g: &Network<N, E>,
    part: &CommunityPartition,
    strength: impl Fn(&E) -> f64,
) {
    let n = g.node_count();
    assert_eq!(part.membership.len(), n);
    if n == 0 {
        assert_eq!(part.community_count, 0);
        return;
    }

    // Canonical relabeling: first appearance of each new community ID is sequential.
    let mut next_expected = 0u32;
    let mut seen = vec![false; part.community_count];
    let mut members: Vec<Vec<u32>> = vec![Vec::new(); part.community_count];
    for (u, &c) in part.membership.iter().enumerate() {
        assert!(
            (c as usize) < part.community_count,
            "community ID {c} out of range 0..{}",
            part.community_count
        );
        if !seen[c as usize] {
            assert_eq!(
                c, next_expected,
                "membership is not canonically ordered by first appearance"
            );
            seen[c as usize] = true;
            next_expected += 1;
        }
        members[c as usize].push(u as u32);
    }
    assert_eq!(next_expected as usize, part.community_count);

    // Connected induced subgraph check for every community via positive-weight BFS.
    let mut visited = vec![false; n];
    let mut queue = VecDeque::new();
    for (comm_id, nodes) in members.iter().enumerate() {
        assert!(!nodes.is_empty(), "empty community {comm_id}");
        if nodes.len() == 1 {
            continue;
        }
        let comm_u32 = comm_id as u32;
        queue.clear();
        let start = nodes[0];
        visited[start as usize] = true;
        queue.push_back(start);
        let mut reached = 0usize;
        while let Some(u) = queue.pop_front() {
            reached += 1;
            for link in g.neighbors(u).unwrap() {
                let v = link.node as usize;
                if part.membership[v] == comm_u32
                    && !visited[v]
                    && strength(&g.edges()[link.edge as usize]) > 0.0
                {
                    visited[v] = true;
                    queue.push_back(link.node);
                }
            }
        }
        assert_eq!(
            reached,
            nodes.len(),
            "community {comm_id} is disconnected: reached {reached} of {} nodes",
            nodes.len()
        );
        for &u in nodes {
            visited[u as usize] = false;
        }
    }
}

/// Zachary's Karate Club (34 nodes, 78 undirected edges).
fn karate_club() -> Network {
    #[rustfmt::skip]
    let edges: [(u32, u32); 78] = [
        (0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6), (0, 7), (0, 8),
        (0, 10), (0, 11), (0, 12), (0, 13), (0, 17), (0, 19), (0, 21), (0, 31),
        (1, 2), (1, 3), (1, 7), (1, 13), (1, 17), (1, 19), (1, 21), (1, 30),
        (2, 3), (2, 7), (2, 8), (2, 9), (2, 13), (2, 27), (2, 28), (2, 32),
        (3, 7), (3, 12), (3, 13),
        (4, 6), (4, 10),
        (5, 6), (5, 10), (5, 16),
        (6, 16),
        (8, 30), (8, 32), (8, 33),
        (9, 33),
        (13, 33),
        (14, 32), (14, 33),
        (15, 32), (15, 33),
        (18, 32), (18, 33),
        (19, 33),
        (20, 32), (20, 33),
        (22, 32), (22, 33),
        (23, 25), (23, 27), (23, 29), (23, 32), (23, 33),
        (24, 25), (24, 27), (24, 31),
        (25, 31),
        (26, 29), (26, 33),
        (27, 33),
        (28, 31), (28, 33),
        (29, 32), (29, 33),
        (30, 32), (30, 33),
        (31, 32), (31, 33),
        (32, 33),
    ];
    Network::from_edges(34, edges).unwrap()
}

/// Classic Traag, Waltman & van Eck (2019) Fig. 1 bridge-disconnected pathology graph.
///
/// A central bridge vertex `0` joins two dense sub-cliques `A` and `B` (which otherwise
/// have no edges between them) and also connects strongly to a larger external clique `C`.
/// Under Louvain local moving, `0` can be pulled into `C` while `A` and `B` remain stuck
/// together in one disconnected community; Leiden's refinement splits `A` and `B` cleanly.
fn traag_bridge_pathology_graph() -> Network {
    let mut edges = Vec::new();
    // Bridge node = 0
    // Sub-clique A = 1..=5 (K5, 10 edges), connected to bridge 0 via nodes 1, 2
    for u in 1..=5u32 {
        for v in (u + 1)..=5 {
            edges.push((u, v));
        }
    }
    edges.push((0, 1));
    edges.push((0, 2));

    // Sub-clique B = 6..=10 (K5, 10 edges), connected to bridge 0 via nodes 6, 7
    for u in 6..=10u32 {
        for v in (u + 1)..=10 {
            edges.push((u, v));
        }
    }
    edges.push((0, 6));
    edges.push((0, 7));

    // External clique C = 11..=18 (K8, 28 edges), strongly connected to bridge 0 via 5 edges
    for u in 11..=18u32 {
        for v in (u + 1)..=18 {
            edges.push((u, v));
        }
    }
    for v in 11..=15u32 {
        edges.push((0, v));
    }

    // Add a few mirrored replicas chained together to stress multi-level aggregation.
    let base = 19u32;
    for u in base..(base + 6) {
        for v in (u + 1)..(base + 6) {
            edges.push((u, v));
        }
    }
    edges.push((5, base));
    edges.push((10, base + 1));

    Network::from_edges(base + 6, edges).unwrap()
}

fn planted_modular_graph(blocks: usize, block_size: usize, p_in: f64, p_out: f64, seed: u64) -> Network {
    let n = blocks * block_size;
    let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut next_f64 = || {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (((z ^ (z >> 31)) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    };

    let mut edges = Vec::new();
    for b in 0..blocks {
        let start = b * block_size;
        // Guarantee each planted block is internally connected via a spanning ring.
        for i in 0..block_size {
            let u = (start + i) as u32;
            let v = (start + (i + 1) % block_size) as u32;
            if u < v {
                edges.push((u, v));
            } else {
                edges.push((v, u));
            }
        }
        for i in 0..block_size {
            for j in (i + 2)..block_size {
                if i == 0 && j == block_size - 1 {
                    continue;
                }
                if next_f64() < p_in {
                    edges.push(((start + i) as u32, (start + j) as u32));
                }
            }
        }
    }

    if p_out > 0.0 {
        for b1 in 0..blocks {
            for b2 in (b1 + 1)..blocks {
                let s1 = b1 * block_size;
                let s2 = b2 * block_size;
                for i in 0..block_size {
                    for j in 0..block_size {
                        if next_f64() < p_out {
                            edges.push(((s1 + i) as u32, (s2 + j) as u32));
                        }
                    }
                }
            }
        }
    }

    Network::from_edges(n as u32, edges).unwrap()
}

#[test]
fn barbell_graph_splits_into_two_connected_communities() {
    // Two K8 cliques joined by a single bridge edge (7, 8).
    let mut edges = Vec::new();
    for u in 0..8u32 {
        for v in (u + 1)..8 {
            edges.push((u, v));
        }
    }
    for u in 8..16u32 {
        for v in (u + 1)..16 {
            edges.push((u, v));
        }
    }
    edges.push((7, 8));
    let g = Network::from_edges(16, edges).unwrap();

    let part = leiden(&g);
    assert_valid_and_connected(&g, &part);
    assert_eq!(part.community_count, 2);
    assert_eq!(part.membership[0..8], [0; 8]);
    assert_eq!(part.membership[8..16], [1; 8]);
    let q = modularity(&g, &part.membership, 1.0).unwrap();
    assert!((part.quality - q).abs() < 1e-12);
    assert!(q > 0.45, "expected high barbell modularity, got {q}");
}

#[test]
fn traag_bridge_pathology_preserves_connected_communities_across_seeds() {
    let g = traag_bridge_pathology_graph();
    for seed in 0..25u64 {
        for theta in [0.0, 0.01, 0.1] {
            let part = leiden_with(
                &g,
                LeidenOptions {
                    objective: CommunityObjective::Modularity,
                    resolution: 1.0,
                    theta,
                    max_iterations: 20,
                    seed,
                },
            )
            .unwrap();
            assert_valid_and_connected(&g, &part);
            let q = modularity(&g, &part.membership, 1.0).unwrap();
            assert!((part.quality - q).abs() < 1e-12);
            assert!(q > 0.55, "seed {seed}, theta {theta}: modularity {q}");
        }
    }
}

#[test]
fn karate_club_high_modularity_and_connected() {
    let g = karate_club();
    let part = leiden(&g);
    assert_valid_and_connected(&g, &part);
    let q = modularity(&g, &part.membership, 1.0).unwrap();
    assert!((part.quality - q).abs() < 1e-12);
    assert!(
        q > 0.35,
        "Karate Club modularity should exceed 0.35, got {q} ({} communities)",
        part.community_count
    );

    // Determinism across repeated calls with same seed.
    let part2 = leiden(&g);
    assert_eq!(part, part2);
}

#[test]
fn planted_four_block_graph_exact_recovery_and_modularity() {
    // 4 blocks of 100 nodes (N = 400): dense internal links, very sparse inter-block links.
    let g = planted_modular_graph(4, 100, 0.25, 0.001, 12345);
    let part = leiden_with(
        &g,
        LeidenOptions {
            seed: 42,
            ..LeidenOptions::default()
        },
    )
    .unwrap();
    assert_valid_and_connected(&g, &part);
    assert_eq!(part.community_count, 4);
    for b in 0..4 {
        let expected = part.membership[b * 100];
        for i in 0..100 {
            assert_eq!(
                part.membership[b * 100 + i],
                expected,
                "node {} in block {b} misclassified",
                b * 100 + i
            );
        }
    }
    let q = modularity(&g, &part.membership, 1.0).unwrap();
    assert!((part.quality - q).abs() < 1e-12);
    assert!(q > 0.70, "planted 4-block modularity should exceed 0.70, got {q}");
}

#[test]
fn disconnected_graphs_isolates_and_empty_graphs() {
    // Empty graph
    let empty = Network::from_edges(0, []).unwrap();
    let p_empty = leiden(&empty);
    assert_valid_and_connected(&empty, &p_empty);
    assert_eq!(p_empty.community_count, 0);
    assert_eq!(p_empty.quality, 0.0);
    assert_eq!(modularity(&empty, &[], 1.0).unwrap(), 0.0);

    // Edgeless graph with 5 isolates
    let edgeless = Network::from_edges(5, []).unwrap();
    let p_edgeless = leiden(&edgeless);
    assert_valid_and_connected(&edgeless, &p_edgeless);
    assert_eq!(p_edgeless.community_count, 5);
    assert_eq!(p_edgeless.membership, vec![0, 1, 2, 3, 4]);
    assert_eq!(p_edgeless.quality, 0.0);

    // Two disjoint K5 cliques plus 3 isolated vertices (nodes 5, 11, 12)
    let mut edges = Vec::new();
    for u in 0..5u32 {
        for v in (u + 1)..5 {
            edges.push((u, v));
        }
    }
    for u in 6..11u32 {
        for v in (u + 1)..11 {
            edges.push((u, v));
        }
    }
    let g = Network::from_edges(13, edges).unwrap();
    let part = leiden(&g);
    assert_valid_and_connected(&g, &part);
    assert_eq!(part.community_count, 5); // 2 cliques + 3 isolates
    assert_eq!(part.membership[0..5], [0, 0, 0, 0, 0]);
    assert_eq!(part.membership[5], 1);
    assert_eq!(part.membership[6..11], [2, 2, 2, 2, 2]);
    assert_eq!(part.membership[11], 3);
    assert_eq!(part.membership[12], 4);
    assert!((part.quality - 0.5).abs() < 1e-12);
}

#[test]
fn weighted_leiden_recovers_strong_weight_blocks() {
    // Ring of 12 nodes divided into three 4-node chains with strong intra-chain edges (10.0)
    // and weak inter-chain edges (0.05), plus a zero-weight edge that must not bridge communities.
    let mut links = Vec::new();
    for i in 0..12u32 {
        let j = (i + 1) % 12;
        let same_block = (i / 4) == (j / 4);
        let w = if same_block { 10.0 } else { 0.05 };
        links.push((i, j, w));
    }
    // Add dense strong internal chords inside each 4-node block.
    for b in 0..3u32 {
        let s = b * 4;
        links.push((s, s + 2, 10.0));
        links.push((s, s + 3, 10.0));
        links.push((s + 1, s + 3, 10.0));
    }
    let g = Network::from_parts(vec![(); 12], links).unwrap();
    let part = leiden_by(&g, |&w| w, LeidenOptions::default()).unwrap();
    assert_valid_and_connected_by(&g, &part, |&w| w);
    assert_eq!(part.community_count, 3);
    for b in 0..3 {
        for i in 0..4 {
            assert_eq!(part.membership[b * 4 + i], b as u32);
        }
    }
    let q = modularity_by(&g, |&w| w, &part.membership, 1.0).unwrap();
    assert!((part.quality - q).abs() < 1e-12);
    assert!(q > 0.65);

    // Zero-weight bridge edge between two K4 cliques must not connect them into one community.
    let mut z_links = Vec::new();
    for u in 0..4u32 {
        for v in (u + 1)..4 {
            z_links.push((u, v, 1.0));
        }
    }
    for u in 4..8u32 {
        for v in (u + 1)..8 {
            z_links.push((u, v, 1.0));
        }
    }
    z_links.push((3, 4, 0.0));
    let zg = Network::from_parts(vec![(); 8], z_links).unwrap();
    let zpart = leiden_by(
        &zg,
        |&w| w,
        LeidenOptions {
            resolution: 0.0,
            ..LeidenOptions::default()
        },
    )
    .unwrap();
    assert_valid_and_connected_by(&zg, &zpart, |&w| w);
    assert_eq!(zpart.community_count, 2);
}

#[test]
fn cpm_objective_respects_resolution_and_connected_invariant() {
    // Two K6 cliques connected by a single bridge edge.
    let mut edges = Vec::new();
    for u in 0..6u32 {
        for v in (u + 1)..6 {
            edges.push((u, v));
        }
    }
    for u in 6..12u32 {
        for v in (u + 1)..12 {
            edges.push((u, v));
        }
    }
    edges.push((5, 6));
    let g = Network::from_edges(12, edges).unwrap();

    // At resolution 0.5, each K6 has density 1.0 > 0.5 while cross-density is 1/36 << 0.5.
    let p_mid = leiden_with(
        &g,
        LeidenOptions {
            objective: CommunityObjective::Cpm,
            resolution: 0.5,
            theta: 0.0,
            max_iterations: 20,
            seed: 7,
        },
    )
    .unwrap();
    assert_valid_and_connected(&g, &p_mid);
    assert_eq!(p_mid.community_count, 2);
    // Exact CPM quality: 2 * (15 - 0.5 * 15) = 15.0
    assert!((p_mid.quality - 15.0).abs() < 1e-12);

    // At resolution 0.0, the entire connected graph merges into 1 community.
    let p_zero = leiden_with(
        &g,
        LeidenOptions {
            objective: CommunityObjective::Cpm,
            resolution: 0.0,
            theta: 0.01,
            max_iterations: 20,
            seed: 7,
        },
    )
    .unwrap();
    assert_valid_and_connected(&g, &p_zero);
    assert_eq!(p_zero.community_count, 1);
    assert!((p_zero.quality - 31.0).abs() < 1e-12);

    // At resolution 1.5 (> 1.0 max simple-graph edge density), every node stays a singleton.
    let p_high = leiden_with(
        &g,
        LeidenOptions {
            objective: CommunityObjective::Cpm,
            resolution: 1.5,
            theta: 0.01,
            max_iterations: 20,
            seed: 7,
        },
    )
    .unwrap();
    assert_valid_and_connected(&g, &p_high);
    assert_eq!(p_high.community_count, 12);
    assert!((p_high.quality - 0.0).abs() < 1e-12);
}

#[test]
fn modularity_accepts_arbitrary_noncontiguous_labels_and_validates_inputs() {
    let g = Network::from_edges(6, [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5)]).unwrap();
    let q1 = modularity(&g, &[0, 0, 0, 1, 1, 1], 1.0).unwrap();
    let q2 = modularity(&g, &[99, 99, 99, 4200, 4200, 4200], 1.0).unwrap();
    assert!((q1 - 0.5).abs() < 1e-12);
    assert!((q1 - q2).abs() < 1e-12);

    assert!(matches!(
        modularity(&g, &[0, 1], 1.0),
        Err(NetworkError::InvalidParameter { field: "membership", .. })
    ));
    assert!(matches!(
        modularity(&g, &[0; 6], -0.1),
        Err(NetworkError::InvalidParameter { field: "resolution", .. })
    ));
    assert!(matches!(
        leiden_with(
            &g,
            LeidenOptions {
                resolution: f64::NAN,
                ..LeidenOptions::default()
            }
        ),
        Err(NetworkError::InvalidParameter { field: "resolution", .. })
    ));
    assert!(matches!(
        leiden_with(
            &g,
            LeidenOptions {
                theta: -0.01,
                ..LeidenOptions::default()
            }
        ),
        Err(NetworkError::InvalidParameter { field: "theta", .. })
    ));
    assert!(matches!(
        leiden_with(
            &g,
            LeidenOptions {
                max_iterations: 0,
                ..LeidenOptions::default()
            }
        ),
        Err(NetworkError::InvalidParameter { field: "max_iterations", .. })
    ));

    let weighted = Network::from_parts(vec![(); 3], [(0, 1, -1.0), (1, 2, 1.0)]).unwrap();
    assert!(matches!(
        leiden_by(&weighted, |&w| w, LeidenOptions::default()),
        Err(NetworkError::InvalidParameter { field: "strength", .. })
    ));
}

#[test]
fn large_sparse_modular_graph_smoke_benchmark() {
    // N = 20,000 nodes: 100 modular blocks of 200 nodes with mean degree ~8 (~80k edges).
    let blocks = 100usize;
    let block_size = 200usize;
    let n = blocks * block_size;
    let mut state = 0x517c_c1b7_2722_0a95u64;
    let mut next_u64 = || {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    };

    let mut edges = Vec::with_capacity(n * 4);
    for b in 0..blocks {
        let base = b * block_size;
        // Ring backbone inside each block + 3 random intra-block edges per node.
        for i in 0..block_size {
            let u = (base + i) as u32;
            let v = (base + (i + 1) % block_size) as u32;
            edges.push((u.min(v), u.max(v)));
            for _ in 0..3 {
                let offset = (next_u64() as usize) % (block_size - 1);
                let j = if offset >= i { offset + 1 } else { offset };
                let a = (base + i) as u32;
                let c = (base + j) as u32;
                edges.push((a.min(c), a.max(c)));
            }
        }
    }
    // Sparse inter-block bridges (~0.5 per node = 10,000 cross-block edges).
    for _ in 0..(n / 2) {
        let u = (next_u64() as usize % n) as u32;
        let v = (next_u64() as usize % n) as u32;
        if u != v {
            edges.push((u.min(v), u.max(v)));
        }
    }
    edges.sort_unstable();
    edges.dedup();
    let g = Network::from_edges(n as u32, edges).unwrap();

    let start = std::time::Instant::now();
    let part = leiden_with(
        &g,
        LeidenOptions {
            seed: 99,
            ..LeidenOptions::default()
        },
    )
    .unwrap();
    let elapsed = start.elapsed();

    assert_valid_and_connected(&g, &part);
    assert!(
        part.quality > 0.75,
        "expected strong modularity on 20k modular graph, got {}",
        part.quality
    );
    #[cfg(not(debug_assertions))]
    assert!(
        elapsed.as_secs_f64() < 1.0,
        "Leiden on N=20,000 sparse graph took {:.3}s (expected < 1.0s)",
        elapsed.as_secs_f64()
    );
    eprintln!(
        "Leiden N={n} M={}: {} communities, Q={:.4}, iters={}, elapsed={:.3}s",
        g.edge_count(),
        part.community_count,
        part.quality,
        part.iterations,
        elapsed.as_secs_f64()
    );
}
