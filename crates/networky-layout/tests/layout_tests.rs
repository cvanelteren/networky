use networky::{Generator, Network, generate};
use networky_layout::barnes_hut::{exact_repulsive_force_2d, exact_repulsive_force_3d};
use networky_layout::{
    CircularOrder, CommunityLayoutOptions, ForceAtlas2Options, FruchtermanReingoldOptions,
    LayerAssignment, Layout2D, OctTree, OnionShellOptions, PivotMdsOptions, Point2, Point3,
    QuadTree, SpectralOptions, SplitMix64, StressSgdOptions, SugiyamaOptions, circular_layout,
    community_layout, force_atlas2, force_atlas2_3d, fruchterman_reingold, fruchterman_reingold_3d,
    layout_metrics, onion_shell_layout, pack_components, pivot_mds, pivot_mds_3d,
    radial_tree_layout, remove_overlaps, spectral_layout_2d, spectral_layout_3d, stress_sgd,
    stress_sgd_3d, sugiyama_layout,
};

fn assert_all_finite_2d(layout: &Layout2D, expected_n: usize) {
    assert_eq!(layout.coords.len(), expected_n);
    for (i, p) in layout.coords.iter().enumerate() {
        assert!(
            p.x.is_finite() && p.y.is_finite(),
            "non-finite 2D coord at {i}: {p:?}"
        );
    }
}

fn build_sbm(blocks: usize, block_size: usize, p_in: f64, p_out: f64, seed: u64) -> Network {
    let n = blocks * block_size;
    let mut rng = SplitMix64::new(seed);
    let mut edges = Vec::new();
    for u in 0..n {
        let bu = u / block_size;
        for v in (u + 1)..n {
            let bv = v / block_size;
            let p = if bu == bv { p_in } else { p_out };
            if rng.next_f64() < p {
                edges.push((u as u32, v as u32));
            }
        }
    }
    Network::from_edges(n as u32, edges).unwrap()
}

#[test]
fn layout2d_bounds_normalize_and_flat() {
    let mut layout = Layout2D {
        coords: vec![
            Point2::new(-10.0, 0.0),
            Point2::new(10.0, 0.0),
            Point2::new(0.0, 10.0),
        ],
        iterations: 1,
        converged: true,
    };
    assert_eq!(layout.bounds(), ([-10.0, 0.0], [10.0, 10.0]));
    layout.normalize(200.0, 200.0);
    let ([min_x, min_y], [max_x, max_y]) = layout.bounds();
    // Aspect ratio 2:1 centered inside 200x200 -> x in [0, 200], y in [50, 150].
    assert!((min_x - 0.0).abs() < 1e-12);
    assert!((max_x - 200.0).abs() < 1e-12);
    assert!((min_y - 50.0).abs() < 1e-12);
    assert!((max_y - 150.0).abs() < 1e-12);

    let flat = layout.as_flat_f64();
    assert_eq!(flat.len(), 6);
    assert!((flat[0] - 0.0).abs() < 1e-12);
    assert!((flat[2] - 200.0).abs() < 1e-12);
    assert!((flat[5] - 150.0).abs() < 1e-12);
}

#[test]
fn empty_singleton_and_disconnected_edge_cases() {
    let empty = Network::from_edges(0, []).unwrap();
    let single = Network::from_edges(1, []).unwrap();
    let isolates = Network::from_edges(12, []).unwrap();
    let disconnected = Network::from_edges(
        10,
        [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (6, 7)],
    )
    .unwrap();

    for net in [&empty, &single, &isolates, &disconnected] {
        let n = net.node_count();
        assert_all_finite_2d(&force_atlas2(net, ForceAtlas2Options::default()), n);
        assert_all_finite_2d(
            &fruchterman_reingold(net, FruchtermanReingoldOptions::default()),
            n,
        );
        assert_all_finite_2d(&pivot_mds(net, PivotMdsOptions::default()), n);
        assert_all_finite_2d(&stress_sgd(net, StressSgdOptions::default()), n);
        assert_all_finite_2d(&spectral_layout_2d(net, SpectralOptions::default()), n);
        assert_all_finite_2d(&community_layout(net, CommunityLayoutOptions::default()), n);
        assert_all_finite_2d(&circular_layout(net, CircularOrder::NodeId), n);
        assert_all_finite_2d(&circular_layout(net, CircularOrder::Bfs { start: 0 }), n);
        assert_all_finite_2d(&circular_layout(net, CircularOrder::Spectral), n);
        assert_all_finite_2d(&circular_layout(net, CircularOrder::Degree), n);
        assert_all_finite_2d(&onion_shell_layout(net, OnionShellOptions::default()), n);
        assert_all_finite_2d(&radial_tree_layout(net, 0), n);

        let l3 = force_atlas2_3d(net, ForceAtlas2Options::default());
        assert_eq!(l3.coords.len(), n);
        assert!(l3.coords.iter().all(|p| p.x.is_finite() && p.y.is_finite() && p.z.is_finite()));
        let fr3 = fruchterman_reingold_3d(net, FruchtermanReingoldOptions::default());
        assert_eq!(fr3.coords.len(), n);
        let p3 = pivot_mds_3d(net, PivotMdsOptions::default());
        assert_eq!(p3.coords.len(), n);
        let s3 = stress_sgd_3d(net, StressSgdOptions::default());
        assert_eq!(s3.coords.len(), n);
        let sp3 = spectral_layout_3d(net, SpectralOptions::default());
        assert_eq!(sp3.coords.len(), n);
    }

    // Disconnected components must stay bounded and separated (not flying to infinity).
    let p_disc = pivot_mds(&disconnected, PivotMdsOptions::default());
    let ([min_x, min_y], [max_x, max_y]) = p_disc.bounds();
    assert!((max_x - min_x) < 50.0 && (max_y - min_y) < 50.0);
    let metrics = layout_metrics(&disconnected, &p_disc);
    assert!(metrics.min_node_distance > 0.1);
}

#[test]
fn deterministic_reproducibility_across_algorithms() {
    let net = generate(
        80,
        Generator::SmallWorld {
            degree: 6,
            rewire_pct: 15.0,
            seed: 42,
        },
    )
    .unwrap();

    assert_eq!(
        force_atlas2(&net, ForceAtlas2Options::default()),
        force_atlas2(&net, ForceAtlas2Options::default())
    );
    assert_eq!(
        fruchterman_reingold(&net, FruchtermanReingoldOptions::default()),
        fruchterman_reingold(&net, FruchtermanReingoldOptions::default())
    );
    assert_eq!(
        pivot_mds(&net, PivotMdsOptions::default()),
        pivot_mds(&net, PivotMdsOptions::default())
    );
    assert_eq!(
        stress_sgd(&net, StressSgdOptions::default()),
        stress_sgd(&net, StressSgdOptions::default())
    );
    assert_eq!(
        spectral_layout_2d(&net, SpectralOptions::default()),
        spectral_layout_2d(&net, SpectralOptions::default())
    );
    assert_eq!(
        community_layout(&net, CommunityLayoutOptions::default()),
        community_layout(&net, CommunityLayoutOptions::default())
    );
}

#[test]
fn pivot_mds_and_stress_sgd_produce_low_stress_on_grid() {
    // A 10x10 2D grid embeds into 2D with very low stress and near-zero crossings.
    let grid = generate(100, Generator::Lattice).unwrap();
    let mds = pivot_mds(&grid, PivotMdsOptions::default());
    let sgd = stress_sgd(&grid, StressSgdOptions::default());

    let m_mds = layout_metrics(&grid, &mds);
    let m_sgd = layout_metrics(&grid, &sgd);

    assert!(
        m_mds.normalized_stress < 0.08,
        "PivotMDS grid stress too high: {}",
        m_mds.normalized_stress
    );
    assert!(
        m_sgd.normalized_stress < 0.05,
        "Stress SGD grid stress too high: {}",
        m_sgd.normalized_stress
    );
    assert!(
        m_sgd.normalized_stress <= m_mds.normalized_stress + 1e-4,
        "Stress SGD ({}) should match or improve PivotMDS ({})",
        m_sgd.normalized_stress,
        m_mds.normalized_stress
    );
    assert_eq!(
        m_sgd.edge_crossings, 0,
        "Expected planar zero-crossing 10x10 grid embedding from Stress SGD"
    );
}

#[test]
fn stress_sgd_sparse_landmark_mode_works() {
    let net = generate(
        150,
        Generator::SmallWorld {
            degree: 6,
            rewire_pct: 10.0,
            seed: 7,
        },
    )
    .unwrap();
    // Force sparse landmark path by lowering exact_threshold below N.
    let layout = stress_sgd(
        &net,
        StressSgdOptions {
            iterations: 25,
            exact_threshold: 50,
            sparse_pivots: 32,
            ..Default::default()
        },
    );
    assert_all_finite_2d(&layout, 150);
    let metrics = layout_metrics(&net, &layout);
    assert!(
        metrics.normalized_stress < 0.25,
        "Sparse SGD stress too high: {}",
        metrics.normalized_stress
    );
}

#[test]
fn spectral_layout_handles_ring_grid_and_bipartite() {
    // Ring graph has clean 2D cosine/sine eigenmodes.
    let ring = generate(40, Generator::Ring { degree: 2 }).unwrap();
    let l_ring = spectral_layout_2d(&ring, SpectralOptions::default());
    assert_all_finite_2d(&l_ring, 40);
    assert!(l_ring.converged);
    let m_ring = layout_metrics(&ring, &l_ring);
    assert_eq!(m_ring.edge_crossings, 0);

    // Complete bipartite graph K_{8,8}: shifted operator 2I - L_norm must not oscillate!
    let mut edges = Vec::new();
    for u in 0..8u32 {
        for v in 8..16u32 {
            edges.push((u, v));
        }
    }
    let bip = Network::from_edges(16, edges).unwrap();
    let l_bip = spectral_layout_2d(&bip, SpectralOptions::default());
    assert_all_finite_2d(&l_bip, 16);
    assert!(l_bip.converged);
}

#[test]
fn community_layout_separates_sbm_blocks() {
    let sbm = build_sbm(4, 25, 0.45, 0.01, 42);
    let layout = community_layout(&sbm, CommunityLayoutOptions::default());
    assert_all_finite_2d(&layout, 100);

    // Mean intra-block distance should be clearly smaller than mean inter-block distance.
    let mut intra_sum = 0.0;
    let mut intra_cnt = 0usize;
    let mut inter_sum = 0.0;
    let mut inter_cnt = 0usize;
    for u in 0..100 {
        for v in (u + 1)..100 {
            let d = layout.coords[u].distance(layout.coords[v]);
            if u / 25 == v / 25 {
                intra_sum += d;
                intra_cnt += 1;
            } else {
                inter_sum += d;
                inter_cnt += 1;
            }
        }
    }
    let intra_mean = intra_sum / intra_cnt as f64;
    let inter_mean = inter_sum / inter_cnt as f64;
    assert!(
        intra_mean * 1.8 < inter_mean,
        "SBM blocks not well separated: intra={intra_mean:.3}, inter={inter_mean:.3}"
    );
}

#[test]
fn onion_shell_places_high_core_inside_outer_leaves() {
    // 5-clique core (nodes 0..5) with leaf tails attached (nodes 5..15).
    let mut edges = Vec::new();
    for u in 0..5u32 {
        for v in (u + 1)..5u32 {
            edges.push((u, v));
        }
    }
    for leaf in 5..15u32 {
        edges.push((leaf % 5, leaf));
    }
    let net = Network::from_edges(15, edges).unwrap();
    let layout = onion_shell_layout(&net, OnionShellOptions::default());
    assert_all_finite_2d(&layout, 15);

    let core_r: f64 = (0..5).map(|u| layout.coords[u].norm()).sum::<f64>() / 5.0;
    let leaf_r: f64 = (5..15).map(|u| layout.coords[u].norm()).sum::<f64>() / 10.0;
    assert!(
        core_r < leaf_r,
        "Core radius ({core_r:.3}) should be strictly smaller than leaf radius ({leaf_r:.3})"
    );
}

#[test]
fn radial_tree_layout_planar_binary_tree() {
    let tree = generate(31, Generator::BinaryTree).unwrap();
    let layout = radial_tree_layout(&tree, 0);
    assert_all_finite_2d(&layout, 31);
    assert_eq!(layout.coords[0], Point2::ZERO);
    let m = layout_metrics(&tree, &layout);
    assert_eq!(
        m.edge_crossings, 0,
        "Radial layout of a tree should have 0 crossings"
    );
}

#[test]
fn sugiyama_dag_long_edges_cycles_and_coffman_graham() {
    // Diamond + long skip edge (0 -> 4) + crossed pair that should untangle to 0 crossings.
    let edges = vec![
        (0, 1),
        (0, 2),
        (1, 3),
        (2, 4),
        (0, 4), // spans > 1 layer -> dummy node inserted & cleanly removed
        (3, 5),
        (4, 5),
    ];
    let res = sugiyama_layout(6, &edges, SugiyamaOptions::default());
    assert_eq!(res.layout.coords.len(), 6);
    assert_eq!(res.layers.len(), 6);
    assert_eq!(res.edge_routes.len(), edges.len());
    assert!(res.reversed_edges.is_empty());
    assert_eq!(res.crossings, 0);

    // Every DAG edge goes strictly forward in layer and route endpoints match original coords.
    for (idx, &(u, v)) in edges.iter().enumerate() {
        assert!(res.layers[u as usize] < res.layers[v as usize]);
        let route = &res.edge_routes[idx];
        assert!(route.len() >= 2);
        assert_eq!(route[0], res.layout.coords[u as usize]);
        assert_eq!(*route.last().unwrap(), res.layout.coords[v as usize]);
    }
    // Long edge (0 -> 4) must have intermediate bend point(s) in edge_routes[4].
    assert!(res.edge_routes[4].len() > 2);

    // Cyclic directed graph: feedback-arc reversal must break cycle cleanly.
    let cyclic = vec![(0, 1), (1, 2), (2, 0), (2, 3), (3, 3)]; // includes self-loop
    let cyc_res = sugiyama_layout(4, &cyclic, SugiyamaOptions::default());
    assert_eq!(cyc_res.layout.coords.len(), 4);
    assert!(!cyc_res.reversed_edges.is_empty());
    assert_eq!(cyc_res.edge_routes.len(), cyclic.len());
    for (idx, &(u, v)) in cyclic.iter().enumerate() {
        let route = &cyc_res.edge_routes[idx];
        assert_eq!(route[0], cyc_res.layout.coords[u as usize]);
        assert_eq!(*route.last().unwrap(), cyc_res.layout.coords[v as usize]);
    }

    // Coffman–Graham bounded width: every layer has at most `max_width` original nodes.
    let wide_dag: Vec<(u32, u32)> = (1..10).map(|v| (0, v)).chain((1..10).map(|u| (u, 10))).collect();
    let cg = sugiyama_layout(
        11,
        &wide_dag,
        SugiyamaOptions {
            layer_assignment: LayerAssignment::CoffmanGraham { max_width: 3 },
            ..Default::default()
        },
    );
    let max_l = *cg.layers.iter().max().unwrap();
    let mut counts = vec![0usize; max_l + 1];
    for &l in &cg.layers {
        counts[l] += 1;
    }
    assert!(
        counts.iter().all(|&c| c <= 3),
        "Coffman–Graham exceeded max_width=3: {counts:?}"
    );
}

#[test]
fn remove_overlaps_separates_clusters_and_mass_pileups() {
    // 1. Overlapping random cloud.
    let mut rng = SplitMix64::new(31415);
    let n = 80;
    let mut coords: Vec<Point2> = (0..n)
        .map(|_| Point2::new(rng.next_signed() * 3.0, rng.next_signed() * 3.0))
        .collect();
    let radii: Vec<f64> = (0..n).map(|i| 0.4 + 0.1 * (i % 4) as f64).collect();
    let pad = 0.1;

    remove_overlaps(&mut coords, &radii, pad, 200);
    for i in 0..n {
        for j in (i + 1)..n {
            let d = coords[i].distance(coords[j]);
            let req = radii[i] + radii[j] + pad;
            assert!(
                d + 1e-2 >= req,
                "Overlap remained between {i} and {j}: dist={d:.4} < req={req:.4}"
            );
        }
    }

    // 2. Mass pileup of 100 coincident points at origin.
    let mut pileup = vec![Point2::ZERO; 100];
    let pradii = vec![0.5; 100];
    remove_overlaps(&mut pileup, &pradii, 0.05, 250);
    for p in &pileup {
        assert!(p.x.is_finite() && p.y.is_finite());
    }
    let min_d = (0..100)
        .flat_map(|i| ((i + 1)..100).map(move |j| (i, j)))
        .map(|(i, j)| pileup[i].distance(pileup[j]))
        .fold(f64::INFINITY, f64::min);
    assert!(min_d > 0.95, "Pileup did not separate cleanly: min_d={min_d:.4}");
}

#[test]
fn pack_components_separates_bounding_boxes() {
    let mut coords = vec![
        Point2::new(0.0, 0.0),
        Point2::new(2.0, 2.0),
        Point2::new(0.5, 0.5),
        Point2::new(1.5, 1.5),
        Point2::new(0.0, 0.0),
    ];
    let comps = vec![vec![0, 1], vec![2, 3], vec![4]];
    pack_components(&mut coords, &comps, 1.0);

    // Every pair of nodes from different components must be separated by at least padding.
    for ci in 0..comps.len() {
        for cj in (ci + 1)..comps.len() {
            for &u in &comps[ci] {
                for &v in &comps[cj] {
                    assert!(coords[u].distance(coords[v]) >= 0.99);
                }
            }
        }
    }
}

// =============================================================================
// Adversarial Audit Regression Tests (HIGH #9, MEDIUM #12/#13/#14/#19,
// LOW #21/#22/#24, and Performance Regressions)
// =============================================================================

fn exact_i128_orient(ax: i128, ay: i128, bx: i128, by: i128, cx: i128, cy: i128) -> i8 {
    let det = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
    det.signum() as i8
}

fn exact_i128_proper_cross(
    a: (i128, i128),
    b: (i128, i128),
    c: (i128, i128),
    d: (i128, i128),
) -> bool {
    let o1 = exact_i128_orient(a.0, a.1, b.0, b.1, c.0, c.1);
    let o2 = exact_i128_orient(a.0, a.1, b.0, b.1, d.0, d.1);
    if o1 == 0 || o2 == 0 || o1 == o2 {
        return false;
    }
    let o3 = exact_i128_orient(c.0, c.1, d.0, d.1, a.0, a.1);
    let o4 = exact_i128_orient(c.0, c.1, d.0, d.1, b.0, b.1);
    o3 != 0 && o4 != 0 && o3 != o4
}

#[test]
fn audit_high_9_spatial_grid_never_misses_integer_crossings() {
    // Exact audit reproducer: (1,16)-(24,16) vs (14,0)-(14,32) plus padding at x=0 and x=32.
    for m in [2usize, 256, 257, 400] {
        let mut coords = vec![
            Point2::new(1.0, 16.0),
            Point2::new(24.0, 16.0),
            Point2::new(14.0, 0.0),
            Point2::new(14.0, 32.0),
        ];
        while coords.len() < 2 * m {
            let x = if coords.len() == 4 { 0.0 } else { 32.0 };
            coords.extend([Point2::new(x, 0.0), Point2::new(x, 1.0)]);
        }
        let net =
            Network::from_edges(2 * m as u32, (0..m as u32).map(|i| (2 * i, 2 * i + 1))).unwrap();
        let metrics = layout_metrics(
            &net,
            &Layout2D {
                coords,
                iterations: 0,
                converged: true,
            },
        );
        assert_eq!(
            metrics.edge_crossings, 1,
            "expected 1 crossing for m={m}, got {}",
            metrics.edge_crossings
        );
    }

    // 50 seeded 257-edge integer grids checked against an independent exact i128 oracle.
    let mut total_expected = 0usize;
    for seed in 0..50u64 {
        let mut rng = SplitMix64::new(0x1234_5678_9abc_def0 ^ seed);
        let m = 257usize;
        let mut icoords = Vec::with_capacity(2 * m);
        let mut fcoords = Vec::with_capacity(2 * m);
        for _ in 0..(2 * m) {
            let x = rng.next_usize(33) as i128;
            let y = rng.next_usize(33) as i128;
            icoords.push((x, y));
            fcoords.push(Point2::new(x as f64, y as f64));
        }
        let mut expected = 0usize;
        for i in 0..m {
            let a = icoords[2 * i];
            let b = icoords[2 * i + 1];
            for j in (i + 1)..m {
                if exact_i128_proper_cross(a, b, icoords[2 * j], icoords[2 * j + 1]) {
                    expected += 1;
                }
            }
        }
        total_expected += expected;

        let net =
            Network::from_edges(2 * m as u32, (0..m as u32).map(|i| (2 * i, 2 * i + 1))).unwrap();
        let got = layout_metrics(
            &net,
            &Layout2D {
                coords: fcoords,
                iterations: 0,
                converged: true,
            },
        )
        .edge_crossings;
        assert_eq!(
            got, expected,
            "crossing mismatch on seeded 257-edge integer grid seed={seed}"
        );
    }
    assert!(total_expected > 100_000);
}

#[test]
fn audit_medium_19_scale_invariance_and_catastrophic_cancellation() {
    // Perpendicular diameters centered at zero, rescaled across 1.0, 1e-13, 1e-16.
    let net = Network::from_edges(4, [(0, 1), (2, 3)]).unwrap();
    for scale in [1.0_f64, 1e-13, 1e-16] {
        let coords = vec![
            Point2::new(-scale, 0.0),
            Point2::new(scale, 0.0),
            Point2::new(0.0, -scale),
            Point2::new(0.0, scale),
        ];
        let m = layout_metrics(
            &net,
            &Layout2D {
                coords,
                iterations: 0,
                converged: true,
            },
        );
        assert_eq!(m.edge_crossings, 1, "lost crossing at scale={scale:e}");
        assert!(
            m.normalized_stress < 1e-12,
            "stress not scale-invariant at scale={scale:e}: {}",
            m.normalized_stress
        );
        assert!(
            (m.edge_length_mean - 2.0 * scale).abs() <= 1e-12 * scale,
            "mean length wrong at scale={scale:e}: {}",
            m.edge_length_mean
        );
        assert!(
            m.edge_length_cv < 1e-12,
            "edge length CV wrong at scale={scale:e}: {}",
            m.edge_length_cv
        );
        assert!(
            (m.min_node_distance - std::f64::consts::SQRT_2 * scale).abs() <= 1e-12 * scale,
            "min_node_distance wrong at scale={scale:e}: {}",
            m.min_node_distance
        );
        assert!(
            (m.aspect_ratio - 1.0).abs() < 1e-12,
            "aspect_ratio wrong at scale={scale:e}: {}",
            m.aspect_ratio
        );
    }

    // Catastrophic cancellation reproducer: integer segments ±(10^9, 10^9-1) and ±(10^9-1, 10^9-2)
    // cross at the origin with exact half-vector determinant -1.
    let big = 1_000_000_000.0_f64;
    for m in [2usize, 257] {
        let mut coords = vec![
            Point2::new(-big, -(big - 1.0)),
            Point2::new(big, big - 1.0),
            Point2::new(-(big - 1.0), -(big - 2.0)),
            Point2::new(big - 1.0, big - 2.0),
        ];
        while coords.len() < 2 * m {
            coords.extend([Point2::new(-big, big), Point2::new(-big, big - 1.0)]);
        }
        let net =
            Network::from_edges(2 * m as u32, (0..m as u32).map(|i| (2 * i, 2 * i + 1))).unwrap();
        let metrics = layout_metrics(
            &net,
            &Layout2D {
                coords,
                iterations: 0,
                converged: true,
            },
        );
        assert_eq!(
            metrics.edge_crossings, 1,
            "catastrophic cancellation lost origin crossing for m={m}"
        );
    }
}

#[test]
fn audit_medium_12_dense_cells_do_not_scatter_separated_or_nonpositive_disks() {
    // 1. 65 already-separated points at (i, 0) with r=0.1 plus 1 outlier at (1000, 0) with r=50.
    let mut coords: Vec<Point2> = (0..65).map(|i| Point2::new(i as f64, 0.0)).collect();
    coords.push(Point2::new(1000.0, 0.0));
    let mut radii = vec![0.1; 65];
    radii.push(50.0);
    let orig = coords.clone();

    remove_overlaps(&mut coords, &radii, 0.0, 10);
    let max_move = coords
        .iter()
        .zip(&orig)
        .map(|(a, b)| a.distance(*b))
        .fold(0.0_f64, f64::max);
    assert_eq!(
        max_move, 0.0,
        "already separated disks moved by {max_move:e}"
    );

    // 2. 65 coincident points with non-positive radii and zero padding must not move.
    for r in [0.0, -1.0] {
        let mut neg_coords = vec![Point2::ZERO; 65];
        let neg_radii = vec![r; 65];
        remove_overlaps(&mut neg_coords, &neg_radii, 0.0, 10);
        for p in &neg_coords {
            assert_eq!(*p, Point2::ZERO, "non-positive radius disk moved: {p:?}");
        }
    }

    // 3. Dense cell (> 64 separated points) adjacent to an overlapping neighbor cell must
    // still check neighbor overlaps rather than skipping dense cells.
    let mut mixed: Vec<Point2> = (0..65)
        .map(|i| Point2::new((i as f64) * 0.25, 0.0))
        .collect();
    // Place one node right across a cell boundary overlapping the rightmost node (at x=16.0).
    // With max_r=10, cell_size=20, so x=16.0 is in cell 0 and x=20.5 is in cell 1.
    mixed.push(Point2::new(20.5, 0.0));
    let mut mixed_r = vec![0.1; 65];
    mixed_r[64] = 5.0; // reaches to 21.0
    mixed_r.push(10.0); // at 20.5, reaches to 10.5 -> overlaps node 64 (dist=4.5 < 15.0)
    remove_overlaps(&mut mixed, &mixed_r, 0.0, 100);
    assert!(
        mixed[64].distance(mixed[65]) + 1e-2 >= 15.0,
        "neighbor overlap next to dense cell was skipped: dist={}",
        mixed[64].distance(mixed[65])
    );
}

#[test]
fn audit_medium_13_barnes_hut_near_coincidence_and_antisymmetry() {
    // 1. Five unit masses at (5e-13, 0) and one at the origin: theta=0 and theta=0.8 must agree.
    let mut p2 = vec![Point2::new(5e-13, 0.0); 5];
    p2.push(Point2::ZERO);
    let masses = vec![1.0; 6];
    let qt = QuadTree::build(&p2, &masses);
    let exact2 = qt.repulsive_force(5, p2[5], 0.0);
    let approx2 = qt.repulsive_force(5, p2[5], 0.8);
    assert_eq!(exact2, approx2, "2D near-coincident BH mismatch");
    assert!((exact2 - exact_repulsive_force_2d(&p2, &masses, 5)).norm() < 1e-9);

    let mut p3 = vec![Point3::new(5e-13, 0.0, 0.0); 5];
    p3.push(Point3::ZERO);
    let ot = OctTree::build(&p3, &masses);
    let exact3 = ot.repulsive_force(5, p3[5], 0.0);
    let approx3 = ot.repulsive_force(5, p3[5], 0.8);
    assert_eq!(exact3, approx3, "3D near-coincident BH mismatch");
    assert!((exact3 - exact_repulsive_force_3d(&p3, &masses, 5)).norm() < 1e-9);

    // 2. Equal coincident bodies must conserve zero net resultant force in 2D and 3D.
    for count in [2usize, 10, 80] {
        let c2 = vec![Point2::new(1.5, -2.5); count];
        let c3 = vec![Point3::new(1.5, -2.5, 0.5); count];
        let m = vec![1.0; count];
        let q = QuadTree::build(&c2, &m);
        let o = OctTree::build(&c3, &m);
        for theta in [0.0, 0.8] {
            let mut sum2 = Point2::ZERO;
            let mut sum3 = Point3::ZERO;
            for i in 0..count {
                sum2 += q.repulsive_force(i, c2[i], theta);
                sum3 += o.repulsive_force(i, c3[i], theta);
            }
            assert!(
                sum2.norm() < 1e-6,
                "2D coincident net force not conserved (n={count}, theta={theta}): {sum2:?}"
            );
            assert!(
                sum3.norm() < 1e-6,
                "3D coincident net force not conserved (n={count}, theta={theta}): {sum3:?}"
            );
        }
    }

    // 3. Large exact-coincident input stays fast and finite under theta=0.8.
    let n_big = 2_000;
    let c2_big = vec![Point2::ZERO; n_big];
    let c3_big = vec![Point3::ZERO; n_big];
    let m_big = vec![1.0; n_big];
    let q_big = QuadTree::build(&c2_big, &m_big);
    let o_big = OctTree::build(&c3_big, &m_big);
    let mut sum2 = Point2::ZERO;
    let mut sum3 = Point3::ZERO;
    for i in 0..n_big {
        let f2 = q_big.repulsive_force(i, c2_big[i], 0.8);
        let f3 = o_big.repulsive_force(i, c3_big[i], 0.8);
        assert!(f2.x.is_finite() && f2.y.is_finite());
        assert!(f3.x.is_finite() && f3.y.is_finite() && f3.z.is_finite());
        sum2 += f2;
        sum3 += f3;
    }
    assert!(sum2.norm() < 1e-3, "2D large coincident net force: {sum2:?}");
    assert!(sum3.norm() < 1e-3, "3D large coincident net force: {sum3:?}");
}

#[test]
fn audit_medium_14_sparse_sgd_star_graph_linear_scaling() {
    // 4,000-node star graph in sparse SGD mode with warm start must run rapidly without O(N^2).
    let n = 4_000usize;
    let edges: Vec<(u32, u32)> = (1..n as u32).map(|i| (0, i)).collect();
    let star = Network::from_edges(n as u32, edges).unwrap();
    let init: Vec<Point2> = (0..n)
        .map(|i| Point2::new((i as f64) * 0.01, ((i % 17) as f64) * 0.01))
        .collect();
    let layout = stress_sgd(
        &star,
        StressSgdOptions {
            iterations: 1,
            exact_threshold: 0,
            sparse_pivots: 8,
            initial: Some(&init),
            ..Default::default()
        },
    );
    assert_all_finite_2d(&layout, n);
}

#[test]
fn audit_low_21_radial_secondary_component_uses_highest_degree_root() {
    // Isolated root 0 + secondary component (1,3), (2,3), (3,4) where hub 3 has degree 3.
    let net = Network::from_edges(5, [(1, 3), (2, 3), (3, 4)]).unwrap();
    let layout = radial_tree_layout(&net, 0);
    assert_all_finite_2d(&layout, 5);
    for leaf in [1usize, 2, 4] {
        let d = layout.coords[3].distance(layout.coords[leaf]);
        assert!(
            (d - 1.0).abs() < 1e-12,
            "expected hub 3 to leaf {leaf} distance 1.0, got {d}"
        );
    }

    // Tie-break by lowest node ID when two nodes share highest degree in a secondary component:
    // Isolated root 0 + path 1-2-3-4 (nodes 2 and 3 both have degree 2 -> root must be 2).
    let tie_net = Network::from_edges(5, [(1, 2), (2, 3), (3, 4)]).unwrap();
    let tie_layout = radial_tree_layout(&tie_net, 0);
    // Depth of 1 and 3 from root 2 is 1; depth of 4 from root 2 is 2.
    assert!((tie_layout.coords[2].distance(tie_layout.coords[1]) - 1.0).abs() < 1e-12);
    assert!((tie_layout.coords[2].distance(tie_layout.coords[3]) - 1.0).abs() < 1e-12);
    assert!((tie_layout.coords[2].distance(tie_layout.coords[4]) - 2.0).abs() < 1e-12);
}

#[test]
fn audit_low_22_short_coords_and_huge_finite_coords_do_not_panic() {
    // 1. Short coords vector relative to network node count must not panic.
    let net = Network::from_edges(4, [(0, 1), (2, 3)]).unwrap();
    let short = Layout2D {
        coords: vec![Point2::new(0.0, 0.0), Point2::new(2.0, 0.0)],
        iterations: 0,
        converged: true,
    };
    let m = layout_metrics(&net, &short);
    assert!(m.normalized_stress.is_finite());
    assert!((m.edge_length_mean - 2.0).abs() < 1e-12);
    assert_eq!(m.edge_crossings, 0);
    assert!((m.min_node_distance - 2.0).abs() < 1e-12);

    // 2. Huge finite coordinates (1e20) in remove_overlaps must not overflow i64 cell offsets in debug.
    let mut coords = vec![
        Point2::new(1e20, 0.0),
        Point2::new(-1e20, 0.0),
        Point2::new(0.0, 1e20),
    ];
    let radii = vec![1.0; 3];
    let iters = remove_overlaps(&mut coords, &radii, 0.0, 10);
    assert_eq!(iters, 1);
    for p in &coords {
        assert!(p.x.is_finite() && p.y.is_finite());
    }
}

#[test]
fn audit_low_24_zero_iterations_and_sugiyama_reported_iterations() {
    // Path 0-1-2 treated as undirected: iterations == 0 must run 0 iterations.
    let path = Network::from_edges(3, [(0, 1), (1, 2)]).unwrap();

    let fr2 = fruchterman_reingold(
        &path,
        FruchtermanReingoldOptions {
            iterations: 0,
            ..Default::default()
        },
    );
    assert_eq!(fr2.iterations, 0);
    assert!(!fr2.converged);
    assert_all_finite_2d(&fr2, 3);

    let fr3 = fruchterman_reingold_3d(
        &path,
        FruchtermanReingoldOptions {
            iterations: 0,
            ..Default::default()
        },
    );
    assert_eq!(fr3.iterations, 0);
    assert!(!fr3.converged);

    let sp2 = spectral_layout_2d(
        &path,
        SpectralOptions {
            max_iterations: 0,
            ..Default::default()
        },
    );
    assert_eq!(sp2.iterations, 0);
    assert!(!sp2.converged);
    assert_all_finite_2d(&sp2, 3);

    let sp3 = spectral_layout_3d(
        &path,
        SpectralOptions {
            max_iterations: 0,
            ..Default::default()
        },
    );
    assert_eq!(sp3.iterations, 0);
    assert!(!sp3.converged);

    // Sugiyama on directed path 0 -> 1 -> 2 has 0 initial crossings so 0 crossing sweeps execute;
    // reported iterations must equal executed alignment iterations (16), not 24 + 16 = 40.
    let sug = sugiyama_layout(3, &[(0, 1), (1, 2)], SugiyamaOptions::default());
    assert_eq!(sug.crossings, 0);
    assert_eq!(sug.layout.iterations, 16);

    let sug_zero = sugiyama_layout(
        3,
        &[(0, 1), (1, 2)],
        SugiyamaOptions {
            crossing_sweeps: 0,
            horizontal_iterations: 0,
            ..Default::default()
        },
    );
    assert_eq!(sug_zero.layout.iterations, 0);
}

#[test]
fn audit_perf_collinear_min_distance_and_coffman_graham_path() {
    // 1. Collinear distinct points with x = 0 must run in O(N log N) and return exact min distance.
    let n = 4_000usize;
    let empty = Network::from_edges(n as u32, []).unwrap();
    let coords: Vec<Point2> = (0..n).map(|i| Point2::new(0.0, (i as f64) * 1.25)).collect();
    let m = layout_metrics(
        &empty,
        &Layout2D {
            coords,
            iterations: 0,
            converged: true,
        },
    );
    assert!((m.min_node_distance - 1.25).abs() < 1e-12);

    // 2. Coffman–Graham on a long directed path must run in O(N log N) and assign exact layers.
    let edges: Vec<(u32, u32)> = (0..(n as u32 - 1)).map(|i| (i, i + 1)).collect();
    let res = sugiyama_layout(
        n,
        &edges,
        SugiyamaOptions {
            crossing_sweeps: 0,
            horizontal_iterations: 0,
            layer_assignment: LayerAssignment::CoffmanGraham { max_width: 2 },
            ..Default::default()
        },
    );
    assert_eq!(res.layers.len(), n);
    for (i, &l) in res.layers.iter().enumerate() {
        assert_eq!(l, i);
    }
}
