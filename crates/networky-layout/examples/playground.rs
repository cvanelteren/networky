//! Standalone zero-dependency interactive web playground for `networky-layout`.
//!
//! Run with:
//! `cargo run --release -p networky-layout --features parallel --example playground`
//! Then open http://localhost:8787 (or http://<LAN-IP>:8787).

use networky::directed::{DiGenerator, DiNetwork, generate_directed};
use networky::{
    Generator, Network, degree, generate, leiden, onion_decomposition, pagerank,
};
use networky_layout::{
    CircularOrder, CommunityLayoutOptions, CommunityRingOptions, ConcentricOptions,
    ForceAtlas2Options, FruchtermanReingoldOptions, Layout2D, MultilevelOptions,
    MultipartiteOptions, OnionShellOptions, PivotMdsOptions, Point2, SpectralOptions, SplitMix64,
    StressSgdOptions, SugiyamaOptions, arc_layout, bipartite_layout, circular_layout,
    community_layout, community_ring_layout, concentric_layout, force_atlas2,
    force_atlas2_with_callback, fruchterman_reingold, fruchterman_reingold_with_callback,
    hive_plot_layout, hyperbolic_poincare_layout, layout_metrics, multilevel_layout,
    multilevel_layout_with_callback, multipartite_layout, onion_shell_layout, pivot_mds,
    radial_tree_layout, remove_overlaps, spectral_layout_2d, spiral_layout, stress_sgd,
    stress_sgd_with_callback, sugiyama_layout_directed,
};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

const HTML: &str = include_str!("playground.html");
static REQUEST_GEN: AtomicU64 = AtomicU64::new(0);

struct GraphBundle {
    net: Network,
    directed: Option<DiNetwork>,
}

fn karate_club() -> Network {
    const EDGES: [(u32, u32); 78] = [
        (0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6), (0, 7), (0, 8), (0, 10), (0, 11),
        (0, 12), (0, 13), (0, 17), (0, 19), (0, 21), (0, 31), (1, 2), (1, 3), (1, 7), (1, 13),
        (1, 17), (1, 19), (1, 21), (1, 30), (2, 3), (2, 7), (2, 8), (2, 9), (2, 13), (2, 27),
        (2, 28), (2, 32), (3, 7), (3, 12), (3, 13), (4, 6), (4, 10), (5, 6), (5, 10), (5, 16),
        (6, 16), (8, 30), (8, 32), (8, 33), (9, 33), (13, 33), (14, 32), (14, 33), (15, 32),
        (15, 33), (18, 32), (18, 33), (19, 33), (20, 32), (20, 33), (22, 32), (22, 33), (23, 25),
        (23, 27), (23, 29), (23, 32), (23, 33), (24, 25), (24, 27), (24, 31), (25, 31), (26, 29),
        (26, 33), (27, 33), (28, 31), (28, 33), (29, 32), (29, 33), (30, 32), (30, 33), (31, 32),
        (31, 33), (32, 33),
    ];
    Network::from_edges(34, EDGES).expect("valid karate club")
}

fn generate_sbm(n: usize, blocks: usize, mean_in: f64, mean_out: f64, seed: u64) -> Network {
    let mut rng = SplitMix64::new(seed);
    let mut edges = Vec::new();
    let block_size = (n / blocks).max(1);
    let p_in = (mean_in / (block_size.saturating_sub(1).max(1) as f64)).clamp(1e-6, 0.99);
    let p_out = (mean_out / ((n - block_size).max(1) as f64)).clamp(1e-7, 0.99);

    let log_q_in = (-p_in).ln_1p();
    for b in 0..blocks {
        let start = b * block_size;
        let end = if b + 1 == blocks { n } else { (b + 1) * block_size };
        let k = end - start;
        let total = (k * k.saturating_sub(1)) / 2;
        let mut idx = 0usize;
        while idx < total {
            let u = rng.next_f64().max(1e-16);
            idx = idx.saturating_add((u.ln() / log_q_in).floor() as usize);
            if idx >= total {
                break;
            }
            let i = ((1.0 + (1.0 + 8.0 * (idx as f64)).sqrt()) * 0.5).floor() as usize;
            let j = idx - i * (i - 1) / 2;
            if i < k && j < i {
                edges.push(((start + j) as u32, (start + i) as u32));
            }
            idx += 1;
        }
    }
    let log_q_out = (-p_out).ln_1p();
    for b1 in 0..blocks {
        let s1 = b1 * block_size;
        let e1 = if b1 + 1 == blocks { n } else { (b1 + 1) * block_size };
        let k1 = e1 - s1;
        for b2 in (b1 + 1)..blocks {
            let s2 = b2 * block_size;
            let e2 = if b2 + 1 == blocks { n } else { (b2 + 1) * block_size };
            let k2 = e2 - s2;
            let total = k1 * k2;
            let mut idx = 0usize;
            while idx < total {
                let u = rng.next_f64().max(1e-16);
                idx = idx.saturating_add((u.ln() / log_q_out).floor() as usize);
                if idx >= total {
                    break;
                }
                edges.push(((s1 + idx / k2) as u32, (s2 + idx % k2) as u32));
                idx += 1;
            }
        }
    }
    Network::from_edges(n as u32, edges).expect("valid sbm")
}

fn generate_grid(n: usize) -> Network {
    let side = (n as f64).sqrt().round().max(2.0) as usize;
    let total = side * side;
    let mut edges = Vec::with_capacity(total * 2);
    for r in 0..side {
        for c in 0..side {
            let u = (r * side + c) as u32;
            if c + 1 < side {
                edges.push((u, u + 1));
            }
            if r + 1 < side {
                edges.push((u, u + side as u32));
            }
        }
    }
    Network::from_edges(total as u32, edges).expect("valid grid")
}

fn generate_barbell(n: usize) -> Network {
    let k = (n / 3).clamp(4, 30);
    let path = n.saturating_sub(2 * k).max(2);
    let total = 2 * k + path;
    let mut edges = Vec::new();
    for i in 0..k {
        for j in (i + 1)..k {
            edges.push((i as u32, j as u32));
        }
    }
    let right = k + path;
    for i in 0..k {
        for j in (i + 1)..k {
            edges.push(((right + i) as u32, (right + j) as u32));
        }
    }
    edges.push(((k - 1) as u32, k as u32));
    for i in 0..(path - 1) {
        edges.push(((k + i) as u32, (k + i + 1) as u32));
    }
    edges.push(((k + path - 1) as u32, right as u32));
    Network::from_edges(total as u32, edges).expect("valid barbell")
}

fn generate_disconnected(n: usize, seed: u64) -> Network {
    let c1 = (n / 2).max(6);
    let c2 = (n / 3).max(5);
    let c3 = n.saturating_sub(c1 + c2).max(4);
    let g1 = generate(
        c1 as u32,
        Generator::SmallWorld { degree: 4, rewire_pct: 12.0, seed: seed as u32 },
    )
    .expect("c1");
    let g2 = generate(c2 as u32, Generator::ScaleFree { seed: (seed + 1) as u32 }).expect("c2");
    let g3 = generate(c3 as u32, Generator::Ring { degree: 4 }).expect("c3");
    let mut edges = Vec::new();
    for &(u, v) in g1.endpoints() {
        edges.push((u, v));
    }
    let off2 = c1 as u32;
    for &(u, v) in g2.endpoints() {
        edges.push((u + off2, v + off2));
    }
    let off3 = (c1 + c2) as u32;
    for &(u, v) in g3.endpoints() {
        edges.push((u + off3, v + off3));
    }
    Network::from_edges((c1 + c2 + c3) as u32, edges).expect("disconnected")
}

fn generate_ba_hk(n: usize, m_attach: usize, triad_prob: f64, seed: u64) -> Network {
    let n = n.max(3);
    let m = m_attach.clamp(1, (n - 1).min(12));
    let p_tri = triad_prob.clamp(0.0, 1.0);
    let mut rng = SplitMix64::new(seed);
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); n];
    let mut edges: Vec<(u32, u32)> = Vec::with_capacity(n * m);
    let mut stubs: Vec<u32> = Vec::with_capacity(2 * n * m);

    let init = (m + 1).min(n);
    for i in 0..init {
        for j in (i + 1)..init {
            let u = i as u32;
            let v = j as u32;
            edges.push((u, v));
            adj[i].push(v);
            adj[j].push(u);
            stubs.push(u);
            stubs.push(v);
        }
    }

    let mut chosen: Vec<u32> = Vec::with_capacity(m);
    for u_idx in init..n {
        let u = u_idx as u32;
        chosen.clear();
        let mut last_pa: Option<u32> = None;
        let mut attempts = 0usize;
        while chosen.len() < m && attempts < m * 32 {
            attempts += 1;
            let cand = if let Some(prev) = last_pa.take()
                && p_tri > 0.0
                && !adj[prev as usize].is_empty()
                && rng.next_f64() < p_tri
            {
                let nbrs = &adj[prev as usize];
                let pick = nbrs[rng.next_usize(nbrs.len())];
                if pick != u && !chosen.contains(&pick) {
                    Some(pick)
                } else {
                    None
                }
            } else {
                None
            };

            let target = match cand {
                Some(t) => t,
                None => {
                    let t = if stubs.is_empty() {
                        rng.next_usize(u_idx) as u32
                    } else {
                        stubs[rng.next_usize(stubs.len())]
                    };
                    if t == u || chosen.contains(&t) {
                        continue;
                    }
                    last_pa = Some(t);
                    t
                }
            };
            chosen.push(target);
        }

        for &v in &chosen {
            edges.push((u, v));
            adj[u_idx].push(v);
            adj[v as usize].push(u);
            stubs.push(u);
            stubs.push(v);
        }
    }
    Network::from_edges(n as u32, edges).expect("valid scale-free")
}

fn generate_rgg(n: usize, mean_deg: f64, seed: u64) -> Network {
    let n = n.max(4);
    let mut rng = SplitMix64::new(seed);
    let pts: Vec<(f64, f64)> = (0..n).map(|_| (rng.next_f64(), rng.next_f64())).collect();
    let r = (mean_deg.max(1.0) / (std::f64::consts::PI * n as f64)).sqrt().min(0.5);
    let r2 = r * r;
    let cell = r.max(1e-3);
    let cols = (1.0 / cell).ceil() as usize + 1;
    let mut grid: HashMap<(usize, usize), Vec<u32>> = HashMap::new();
    for (i, &(x, y)) in pts.iter().enumerate() {
        let cx = (x / cell).floor() as usize;
        let cy = (y / cell).floor() as usize;
        grid.entry((cx.min(cols), cy.min(cols))).or_default().push(i as u32);
    }
    let mut edges = Vec::new();
    for (&(cx, cy), bucket) in &grid {
        for dx in 0..=1usize {
            for dy in 0..=2usize {
                let nx = cx + dx;
                let ny = match cy.checked_add(dy).and_then(|v| v.checked_sub(1)) {
                    Some(v) => v,
                    None => continue,
                };
                if dx == 0 && ny < cy {
                    continue;
                }
                if let Some(other) = grid.get(&(nx, ny)) {
                    for &u in bucket {
                        let (ux, uy) = pts[u as usize];
                        for &v in other {
                            if v <= u {
                                continue;
                            }
                            let (vx, vy) = pts[v as usize];
                            let d2 = (ux - vx) * (ux - vx) + (uy - vy) * (uy - vy);
                            if d2 <= r2 {
                                edges.push((u, v));
                            }
                        }
                    }
                }
            }
        }
    }
    Network::from_edges(n as u32, edges).expect("valid rgg")
}

fn generate_caveman(n: usize, cliques: usize, rewire_pct: f64, seed: u64) -> Network {
    let k_cliques = cliques.clamp(2, (n / 3).max(2));
    let sz = (n / k_cliques).max(3);
    let total = k_cliques * sz;
    let mut rng = SplitMix64::new(seed);
    let p_rewire = (rewire_pct / 100.0).clamp(0.0, 1.0);
    let mut edge_set: std::collections::HashSet<(u32, u32)> = std::collections::HashSet::new();
    for c in 0..k_cliques {
        let base = c * sz;
        for i in 0..sz {
            for j in (i + 1)..sz {
                let u = (base + i) as u32;
                let mut v = (base + j) as u32;
                if p_rewire > 0.0 && rng.next_f64() < p_rewire {
                    let alt = rng.next_usize(total) as u32;
                    if alt != u {
                        v = alt;
                    }
                }
                let (a, b) = if u < v { (u, v) } else { (v, u) };
                edge_set.insert((a, b));
            }
        }
        let next_base = ((c + 1) % k_cliques) * sz;
        let a = base as u32;
        let b = next_base as u32;
        edge_set.insert(if a < b { (a, b) } else { (b, a) });
    }
    Network::from_edges(total as u32, edge_set).expect("valid caveman")
}

fn generate_torus(n: usize) -> Network {
    let side = (n as f64).sqrt().round().max(3.0) as usize;
    let total = side * side;
    let mut edges = Vec::with_capacity(total * 2);
    for r in 0..side {
        for c in 0..side {
            let u = (r * side + c) as u32;
            let right = (r * side + (c + 1) % side) as u32;
            let down = (((r + 1) % side) * side + c) as u32;
            edges.push((u, right));
            edges.push((u, down));
        }
    }
    Network::from_edges(total as u32, edges).expect("valid torus")
}

fn generate_tree(n: usize, branching: usize) -> Network {
    let r = branching.clamp(2, 6);
    let mut edges = Vec::with_capacity(n.saturating_sub(1));
    for i in 1..n {
        let parent = (i - 1) / r;
        edges.push((parent as u32, i as u32));
    }
    Network::from_edges(n as u32, edges).expect("valid tree")
}

fn generate_bipartite(n: usize, mean_deg: f64, seed: u64) -> Network {
    let left = (n / 2).max(2);
    let right = n.saturating_sub(left).max(2);
    let total = left + right;
    let p = (mean_deg / (right as f64)).clamp(1e-4, 0.95);
    let log_q = (-p).ln_1p();
    let mut rng = SplitMix64::new(seed);
    let mut edges = Vec::new();
    let total_pairs = left * right;
    let mut idx = 0usize;
    while idx < total_pairs {
        let u = rng.next_f64().max(1e-16);
        idx = idx.saturating_add((u.ln() / log_q).floor() as usize);
        if idx >= total_pairs {
            break;
        }
        let a = (idx / right) as u32;
        let b = (left + idx % right) as u32;
        edges.push((a, b));
        idx += 1;
    }
    Network::from_edges(total as u32, edges).expect("valid bipartite")
}

fn build_graph(p: &Params) -> GraphBundle {
    let n = p.n.clamp(10, 5_000);
    let seed = p.seed;
    match p.graph.as_str() {
        "karate" => GraphBundle { net: karate_club(), directed: None },
        "small_world" => {
            let mut deg = (p.degree as u32).clamp(2, (n - 1).min(20) as u32);
            if !deg.is_multiple_of(2) {
                deg = deg.saturating_sub(1).max(2);
            }
            GraphBundle {
                net: generate(
                    n as u32,
                    Generator::SmallWorld {
                        degree: deg,
                        rewire_pct: p.rewire.clamp(0.0, 100.0),
                        seed: seed as u32,
                    },
                )
                .expect("sw"),
                directed: None,
            }
        }
        "scale_free" => GraphBundle {
            net: generate_ba_hk(n, p.m_attach, p.triad_pct / 100.0, seed),
            directed: None,
        },
        "erdos_renyi" => {
            let md = (p.mean_deg.round() as u32).clamp(1, (n - 1).min(30) as u32);
            GraphBundle {
                net: generate(n as u32, Generator::SparseRandom { mean_degree: md, seed: seed as u32 })
                    .expect("er"),
                directed: None,
            }
        }
        "rgg" => GraphBundle { net: generate_rgg(n, p.mean_deg, seed), directed: None },
        "caveman" => GraphBundle {
            net: generate_caveman(n, p.blocks, p.rewire, seed),
            directed: None,
        },
        "tree" => GraphBundle { net: generate_tree(n, p.branching), directed: None },
        "bipartite_graph" => GraphBundle {
            net: generate_bipartite(n, p.mean_deg, seed),
            directed: None,
        },
        "ring" => {
            let mut deg = (p.degree as u32).clamp(2, (n - 1).min(16) as u32);
            if !deg.is_multiple_of(2) {
                deg = deg.saturating_sub(1).max(2);
            }
            GraphBundle {
                net: generate(n as u32, Generator::Ring { degree: deg }).expect("ring"),
                directed: None,
            }
        }
        "grid" => GraphBundle { net: generate_grid(n), directed: None },
        "torus" => GraphBundle { net: generate_torus(n), directed: None },
        "barbell" => GraphBundle { net: generate_barbell(n), directed: None },
        "disconnected" => GraphBundle { net: generate_disconnected(n, seed), directed: None },
        "layered_dag" => {
            let layers_n = p.blocks.clamp(3, 16);
            let per = (n / layers_n).max(2) as u32;
            let layers = vec![per; layers_n];
            let prob = (p.mean_deg / (per as f64)).clamp(0.05, 0.75);
            let di = generate_directed(DiGenerator::LayeredDag { layers, p: prob }, seed).expect("ldag");
            let net = di.to_undirected();
            GraphBundle { net, directed: Some(di) }
        }
        "random_dag" => {
            let n_dag = n.min(600) as u32;
            let prob = (p.mean_deg / (n_dag as f64)).clamp(0.005, 0.45);
            let di = generate_directed(DiGenerator::RandomDag { n: n_dag, p: prob }, seed).expect("rdag");
            let net = di.to_undirected();
            GraphBundle { net, directed: Some(di) }
        }
        "directed_sf" => {
            let n_sf = n.min(1000) as u32;
            let beta = (0.35 + 0.06 * (p.m_attach.clamp(1, 8) as f64)).clamp(0.4, 0.85);
            let rem = 1.0 - beta;
            let di = generate_directed(
                DiGenerator::DirectedScaleFree {
                    n: n_sf,
                    alpha: rem * 0.6,
                    beta,
                    gamma: rem * 0.4,
                },
                seed,
            )
            .expect("dsf");
            let net = di.to_undirected();
            GraphBundle { net, directed: Some(di) }
        }
        _ => GraphBundle {
            net: generate_sbm(
                n,
                p.blocks.clamp(2, 16),
                p.mean_deg.clamp(1.5, 20.0),
                p.p_out_deg.clamp(0.02, 4.0),
                seed,
            ),
            directed: None,
        },
    }
}

struct Params {
    graph: String,
    n: usize,
    seed: u64,
    degree: usize,
    rewire: f64,
    m_attach: usize,
    triad_pct: f64,
    mean_deg: f64,
    blocks: usize,
    p_out_deg: f64,
    branching: usize,
    algo: String,
    iterations: usize,
    theta: f64,
    gravity: f64,
    lin_log: bool,
    warm_start: bool,
    remove_overlaps: bool,
}

fn parse_query(path: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    if let Some((_, q)) = path.split_once('?') {
        for pair in q.split('&') {
            if let Some((k, v)) = pair.split_once('=') {
                map.insert(k.to_string(), v.to_string());
            }
        }
    }
    map
}

fn params_from_query(q: &HashMap<String, String>) -> Params {
    Params {
        graph: q.get("graph").cloned().unwrap_or_else(|| "scale_free".into()),
        n: q.get("n").and_then(|v| v.parse().ok()).unwrap_or(300),
        seed: q.get("seed").and_then(|v| v.parse().ok()).unwrap_or(42),
        degree: q.get("degree").and_then(|v| v.parse().ok()).unwrap_or(6),
        rewire: q.get("rewire").and_then(|v| v.parse().ok()).unwrap_or(10.0),
        m_attach: q.get("m_attach").and_then(|v| v.parse().ok()).unwrap_or(2),
        triad_pct: q.get("triad_pct").and_then(|v| v.parse().ok()).unwrap_or(0.0),
        mean_deg: q.get("mean_deg").and_then(|v| v.parse().ok()).unwrap_or(5.5),
        blocks: q.get("blocks").and_then(|v| v.parse().ok()).unwrap_or(6),
        p_out_deg: q.get("p_out_deg").and_then(|v| v.parse().ok()).unwrap_or(0.35),
        branching: q.get("branching").and_then(|v| v.parse().ok()).unwrap_or(2),
        algo: q.get("algo").cloned().unwrap_or_else(|| "force_atlas2".into()),
        iterations: q.get("iterations").and_then(|v| v.parse().ok()).unwrap_or(120),
        theta: q.get("theta").and_then(|v| v.parse().ok()).unwrap_or(0.8),
        gravity: q.get("gravity").and_then(|v| v.parse().ok()).unwrap_or(1.0),
        lin_log: q.get("lin_log").map(|v| v == "1").unwrap_or(false),
        warm_start: q.get("warm_start").map(|v| v == "1").unwrap_or(false),
        remove_overlaps: q.get("remove_overlaps").map(|v| v == "1").unwrap_or(false),
    }
}

struct RunOutput {
    layout: Layout2D,
    compute_ms: f64,
    layers: Vec<usize>,
    routes: Vec<Vec<Point2>>,
}

fn normalize_centered(coords: &mut [Point2], routes: &mut [Vec<Point2>]) {
    if coords.is_empty() {
        return;
    }
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for p in coords.iter() {
        min_x = min_x.min(p.x);
        max_x = max_x.max(p.x);
        min_y = min_y.min(p.y);
        max_y = max_y.max(p.y);
    }
    let cx = 0.5 * (min_x + max_x);
    let cy = 0.5 * (min_y + max_y);
    let span = (max_x - min_x).max(max_y - min_y).max(1e-9);
    let inv = 2.0 / span;
    for p in coords.iter_mut() {
        p.x = (p.x - cx) * inv;
        p.y = (p.y - cy) * inv;
    }
    for poly in routes.iter_mut() {
        for p in poly.iter_mut() {
            p.x = (p.x - cx) * inv;
            p.y = (p.y - cy) * inv;
        }
    }
}

fn run_algorithm(bundle: &GraphBundle, p: &Params, algo: &str) -> RunOutput {
    let net = &bundle.net;
    let t0 = Instant::now();
    let mut layers = Vec::new();
    let mut routes = Vec::new();
    let mut layout = match algo {
        "force_atlas2" => {
            let init = if p.warm_start {
                Some(pivot_mds(net, PivotMdsOptions { seed: p.seed, ..Default::default() }).coords)
            } else {
                None
            };
            force_atlas2(
                net,
                ForceAtlas2Options {
                    iterations: p.iterations,
                    lin_log: p.lin_log,
                    gravity: p.gravity,
                    barnes_hut_theta: p.theta,
                    seed: p.seed,
                    initial: init.as_deref(),
                    ..Default::default()
                },
            )
        }
        "fruchterman_reingold" => fruchterman_reingold(
            net,
            FruchtermanReingoldOptions {
                iterations: p.iterations,
                barnes_hut_theta: p.theta,
                seed: p.seed,
                ..Default::default()
            },
        ),
        "pivot_mds" => pivot_mds(net, PivotMdsOptions { seed: p.seed, ..Default::default() }),
        "community" => community_layout(
            net,
            CommunityLayoutOptions {
                polish_iterations: p.iterations.min(120),
                seed: p.seed,
                ..Default::default()
            },
        ),
        "spectral" => spectral_layout_2d(
            net,
            SpectralOptions { seed: p.seed, ..Default::default() },
        ),
        "onion_shell" => onion_shell_layout(net, OnionShellOptions::default()),
        "circular" => circular_layout(net, CircularOrder::Spectral),
        "radial_tree" => {
            let degs = degree(net);
            let root = degs
                .iter()
                .enumerate()
                .max_by_key(|&(_, &d)| d)
                .map(|(i, _)| i as u32)
                .unwrap_or(0);
            radial_tree_layout(net, root)
        }
        "multilevel" => multilevel_layout(
            net,
            MultilevelOptions {
                refine_iterations: p.iterations.clamp(15, 120),
                barnes_hut_theta: p.theta,
                gravity: p.gravity * 0.4,
                seed: p.seed,
                ..Default::default()
            },
        ),
        "community_ring" => community_ring_layout(net, CommunityRingOptions::default()),
        "poincare" => {
            let degs = degree(net);
            let root = degs
                .iter()
                .enumerate()
                .max_by_key(|&(_, &d)| d)
                .map(|(i, _)| i as u32)
                .unwrap_or(0);
            hyperbolic_poincare_layout(net, root)
        }
        "concentric" => {
            let pr = pagerank(net)
                .unwrap_or_else(|_| degree(net).into_iter().map(f64::from).collect());
            concentric_layout(net, &pr, ConcentricOptions::default())
        }
        "bipartite" => bipartite_layout(net, MultipartiteOptions::default()),
        "multipartite" => {
            let part = leiden(net);
            let groups: Vec<usize> = part.membership.into_iter().map(|c| c as usize).collect();
            multipartite_layout(net, &groups, MultipartiteOptions::default())
        }
        "hive" => {
            let pr = pagerank(net)
                .unwrap_or_else(|_| degree(net).into_iter().map(f64::from).collect());
            hive_plot_layout(net, None, &pr)
        }
        "spiral" => spiral_layout(net, CircularOrder::Spectral),
        "arc" => arc_layout(net, CircularOrder::Spectral),
        "sugiyama" => {
            let sug = if let Some(di) = &bundle.directed {
                sugiyama_layout_directed(di, SugiyamaOptions::default())
            } else {
                let edges: Vec<(u32, u32)> = net.endpoints().to_vec();
                networky_layout::sugiyama_layout(net.node_count(), &edges, SugiyamaOptions::default())
            };
            layers = sug.layers;
            routes = sug.edge_routes;
            sug.layout
        }
        _ => {
            let init = if !p.warm_start {
                let mut rng = SplitMix64::new(p.seed ^ 0x517c_c1b7_2722_0a95);
                let scale = (net.node_count() as f64).sqrt().max(1.0);
                Some(
                    (0..net.node_count())
                        .map(|_| {
                            Point2::new(
                                (rng.next_f64() - 0.5) * scale,
                                (rng.next_f64() - 0.5) * scale,
                            )
                        })
                        .collect::<Vec<_>>(),
                )
            } else {
                None
            };
            stress_sgd(
                net,
                StressSgdOptions {
                    iterations: p.iterations.clamp(10, 80),
                    seed: p.seed,
                    initial: init.as_deref(),
                    ..Default::default()
                },
            )
        }
    };

    if p.remove_overlaps && !layout.coords.is_empty() {
        normalize_centered(&mut layout.coords, &mut routes);
        let r = (0.9 / (layout.coords.len() as f64).sqrt()).clamp(0.012, 0.08);
        let radii = vec![r; layout.coords.len()];
        remove_overlaps(&mut layout.coords, &radii, r * 0.25, 80);
        routes.clear();
    }
    let compute_ms = t0.elapsed().as_secs_f64() * 1e3;
    normalize_centered(&mut layout.coords, &mut routes);
    RunOutput { layout, compute_ms, layers, routes }
}

fn fast_metrics(net: &Network, layout: &Layout2D) -> (f64, usize, f64, f64) {
    // Skip O(crossings) exact segment intersection when edge count is huge so UI stays snappy.
    if net.edge_count() <= 2_500 {
        let m = layout_metrics(net, layout);
        (
            m.normalized_stress,
            m.edge_crossings,
            m.edge_length_cv,
            m.min_node_distance,
        )
    } else {
        let coords = &layout.coords;
        let mut sum = 0.0;
        let mut sum_sq = 0.0;
        let mut cnt = 0usize;
        for &(u, v) in net.endpoints() {
            let a = coords[u as usize];
            let b = coords[v as usize];
            let d = ((a.x - b.x).powi(2) + (a.y - b.y).powi(2)).sqrt();
            sum += d;
            sum_sq += d * d;
            cnt += 1;
        }
        let mean = if cnt > 0 { sum / cnt as f64 } else { 0.0 };
        let var = if cnt > 0 {
            (sum_sq / cnt as f64 - mean * mean).max(0.0)
        } else {
            0.0
        };
        let cv = if mean > 1e-12 { var.sqrt() / mean } else { 0.0 };
        (f64::NAN, usize::MAX, cv, f64::NAN)
    }
}

fn fmt_opt_f64(v: f64, prec: usize) -> String {
    if v.is_finite() {
        format!("{v:.prec$}")
    } else {
        "null".into()
    }
}

fn handle_layout(q: &HashMap<String, String>) -> String {
    let p = params_from_query(q);
    let bundle = build_graph(&p);
    let out = run_algorithm(&bundle, &p, &p.algo);
    let (stress, crossings, cv, min_d) = fast_metrics(&bundle.net, &out.layout);
    let comm = leiden(&bundle.net);
    let onion = onion_decomposition(&bundle.net);
    let degs = degree(&bundle.net);
    let max_deg = degs.iter().copied().max().unwrap_or(1);

    let mut s = String::with_capacity(bundle.net.node_count() * 28 + bundle.net.edge_count() * 12);
    let cross_str = if crossings == usize::MAX {
        "null".into()
    } else {
        crossings.to_string()
    };
    let _ = write!(
        s,
        "{{\"graph\":\"{}\",\"algo\":\"{}\",\"seed\":{},\"n\":{},\"m\":{},\"compute_ms\":{:.4},\"iterations\":{},\"max_onion\":{},\"max_degree\":{},\"metrics\":{{\"normalized_stress\":{},\"edge_crossings\":{},\"edge_length_cv\":{:.6},\"min_node_distance\":{}}},\"coords\":[",
        p.graph,
        p.algo,
        p.seed,
        bundle.net.node_count(),
        bundle.net.edge_count(),
        out.compute_ms,
        out.layout.iterations,
        onion.max_layer,
        max_deg,
        fmt_opt_f64(stress, 6),
        cross_str,
        cv,
        fmt_opt_f64(min_d, 6)
    );
    for (i, pt) in out.layout.coords.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        let _ = write!(s, "{:.5},{:.5}", pt.x, pt.y);
    }
    s.push_str("],\"edges\":[");
    for (i, &(u, v)) in bundle.net.endpoints().iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        let _ = write!(s, "{u},{v}");
    }
    s.push_str("],\"communities\":[");
    for (i, &c) in comm.membership.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        let _ = write!(s, "{c}");
    }
    s.push_str("],\"onion\":[");
    for (i, &l) in onion.layer.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        let _ = write!(s, "{l}");
    }
    s.push_str("],\"degrees\":[");
    for (i, &d) in degs.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        let _ = write!(s, "{d}");
    }
    s.push_str("],\"layers\":[");
    for (i, &l) in out.layers.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        let _ = write!(s, "{l}");
    }
    s.push_str("],\"routes\":[");
    for (i, poly) in out.routes.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push('[');
        for (j, pt) in poly.iter().enumerate() {
            if j > 0 {
                s.push(',');
            }
            let _ = write!(s, "{:.5},{:.5}", pt.x, pt.y);
        }
        s.push(']');
    }
    s.push_str("]}");
    s
}

fn handle_compare(q: &HashMap<String, String>) -> String {
    let p = params_from_query(q);
    let bundle = build_graph(&p);
    let algos = [
        ("pivot_mds", "PivotMDS"),
        ("stress_sgd", "Stress SGD"),
        ("multilevel", "Multilevel (sfdp)"),
        ("force_atlas2", "ForceAtlas2"),
        ("fruchterman_reingold", "Fruchterman-Reingold"),
        ("community", "Leiden Community"),
        ("community_ring", "Community Chord"),
        ("spectral", "Spectral"),
        ("concentric", "Concentric PR"),
        ("onion_shell", "Onion Shell"),
        ("poincare", "Poincaré Disk"),
        ("hive", "Hive Plot"),
        ("sugiyama", "Sugiyama DAG"),
    ];
    let mut s = String::from("[");
    for (idx, (key, label)) in algos.iter().enumerate() {
        let out = run_algorithm(&bundle, &p, key);
        let (stress, crossings, _, _) = fast_metrics(&bundle.net, &out.layout);
        let cross_str = if crossings == usize::MAX {
            "null".into()
        } else {
            crossings.to_string()
        };
        if idx > 0 {
            s.push(',');
        }
        let _ = write!(
            s,
            "{{\"algo\":\"{key}\",\"label\":\"{label}\",\"compute_ms\":{:.3},\"stress\":{},\"crossings\":{}}}",
            out.compute_ms,
            fmt_opt_f64(stress, 5),
            cross_str
        );
    }
    s.push(']');
    s
}

fn send_response(mut stream: TcpStream, status: &str, content_type: &str, body: &[u8]) {
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(header.as_bytes());
    let _ = stream.write_all(body);
    let _ = stream.flush();
}

fn write_sse(stream: &mut TcpStream, event: &str, data: &str) -> bool {
    let chunk = format!("event: {event}\ndata: {data}\n\n");
    stream.write_all(chunk.as_bytes()).is_ok() && stream.flush().is_ok()
}

fn format_coords_normalized(raw: &[Point2]) -> String {
    let mut pts = raw.to_vec();
    let mut empty_routes = Vec::new();
    normalize_centered(&mut pts, &mut empty_routes);
    let mut s = String::with_capacity(pts.len() * 16);
    s.push('[');
    for (i, pt) in pts.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        let _ = write!(s, "{:.5},{:.5}", pt.x, pt.y);
    }
    s.push(']');
    s
}

fn handle_stream(mut stream: TcpStream, q: &HashMap<String, String>) {
    let my_gen = REQUEST_GEN.fetch_add(1, Ordering::SeqCst) + 1;
    let header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
    if stream.write_all(header.as_bytes()).is_err() || stream.flush().is_err() {
        return;
    }

    let p = params_from_query(q);
    let bundle = build_graph(&p);
    let net = &bundle.net;
    let comm = leiden(net);
    let onion = onion_decomposition(net);
    let degs = degree(net);
    let max_deg = degs.iter().copied().max().unwrap_or(1);

    let mut init_json = String::with_capacity(net.node_count() * 12 + net.edge_count() * 10);
    let _ = write!(
        init_json,
        "{{\"graph\":\"{}\",\"algo\":\"{}\",\"seed\":{},\"n\":{},\"m\":{},\"max_onion\":{},\"max_degree\":{},\"edges\":[",
        p.graph,
        p.algo,
        p.seed,
        net.node_count(),
        net.edge_count(),
        onion.max_layer,
        max_deg
    );
    for (i, &(u, v)) in net.endpoints().iter().enumerate() {
        if i > 0 {
            init_json.push(',');
        }
        let _ = write!(init_json, "{u},{v}");
    }
    init_json.push_str("],\"communities\":[");
    for (i, &c) in comm.membership.iter().enumerate() {
        if i > 0 {
            init_json.push(',');
        }
        let _ = write!(init_json, "{c}");
    }
    init_json.push_str("],\"onion\":[");
    for (i, &l) in onion.layer.iter().enumerate() {
        if i > 0 {
            init_json.push(',');
        }
        let _ = write!(init_json, "{l}");
    }
    init_json.push_str("],\"degrees\":[");
    for (i, &d) in degs.iter().enumerate() {
        if i > 0 {
            init_json.push(',');
        }
        let _ = write!(init_json, "{d}");
    }
    init_json.push_str("]}");
    if !write_sse(&mut stream, "init", &init_json) {
        return;
    }

    let stride = (p.iterations / 72).max(1);
    let t0 = Instant::now();
    let mut alive = true;
    let mut last_sent_iter = usize::MAX;
    let mut emit_frame = |iter: usize, coords: &[Point2]| {
        if !alive || REQUEST_GEN.load(Ordering::Relaxed) != my_gen {
            alive = false;
            return;
        }
        let should_send = iter == 0 || iter.is_multiple_of(stride);
        if !should_send {
            return;
        }
        last_sent_iter = iter;
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        let cstr = format_coords_normalized(coords);
        let payload = format!("{{\"iter\":{iter},\"elapsed_ms\":{ms:.3},\"coords\":{cstr}}}");
        if !write_sse(&mut stream, "frame", &payload) {
            alive = false;
        }
    };

    let mut layers = Vec::new();
    let mut routes = Vec::new();
    let mut layout = match p.algo.as_str() {
        "force_atlas2" => {
            let init = if p.warm_start {
                Some(pivot_mds(net, PivotMdsOptions { seed: p.seed, ..Default::default() }).coords)
            } else {
                None
            };
            force_atlas2_with_callback(
                net,
                ForceAtlas2Options {
                    iterations: p.iterations,
                    lin_log: p.lin_log,
                    gravity: p.gravity,
                    barnes_hut_theta: p.theta,
                    seed: p.seed,
                    initial: init.as_deref(),
                    ..Default::default()
                },
                &mut emit_frame,
            )
        }
        "fruchterman_reingold" => fruchterman_reingold_with_callback(
            net,
            FruchtermanReingoldOptions {
                iterations: p.iterations,
                barnes_hut_theta: p.theta,
                seed: p.seed,
                ..Default::default()
            },
            &mut emit_frame,
        ),
        "stress_sgd" => {
            let init = if !p.warm_start {
                let mut rng = SplitMix64::new(p.seed ^ 0x517c_c1b7_2722_0a95);
                let scale = (net.node_count() as f64).sqrt().max(1.0);
                Some(
                    (0..net.node_count())
                        .map(|_| {
                            Point2::new(
                                (rng.next_f64() - 0.5) * scale,
                                (rng.next_f64() - 0.5) * scale,
                            )
                        })
                        .collect::<Vec<_>>(),
                )
            } else {
                None
            };
            stress_sgd_with_callback(
                net,
                StressSgdOptions {
                    iterations: p.iterations.clamp(10, 80),
                    seed: p.seed,
                    initial: init.as_deref(),
                    ..Default::default()
                },
                &mut emit_frame,
            )
        }
        "multilevel" => multilevel_layout_with_callback(
            net,
            MultilevelOptions {
                refine_iterations: p.iterations.clamp(15, 120),
                barnes_hut_theta: p.theta,
                gravity: p.gravity * 0.4,
                seed: p.seed,
                ..Default::default()
            },
            &mut emit_frame,
        ),
        other => {
            let out = run_algorithm(&bundle, &p, other);
            layers = out.layers;
            routes = out.routes;
            out.layout
        }
    };

    if p.remove_overlaps && !layout.coords.is_empty() {
        normalize_centered(&mut layout.coords, &mut routes);
        let r = (0.9 / (layout.coords.len() as f64).sqrt()).clamp(0.012, 0.08);
        let radii = vec![r; layout.coords.len()];
        remove_overlaps(&mut layout.coords, &radii, r * 0.25, 80);
        routes.clear();
    }
    let compute_ms = t0.elapsed().as_secs_f64() * 1e3;
    normalize_centered(&mut layout.coords, &mut routes);
    if last_sent_iter != layout.iterations && alive {
        let cstr = format_coords_normalized(&layout.coords);
        let payload = format!(
            "{{\"iter\":{},\"elapsed_ms\":{compute_ms:.3},\"coords\":{cstr}}}",
            layout.iterations
        );
        let _ = write_sse(&mut stream, "frame", &payload);
    }

    if !alive || REQUEST_GEN.load(Ordering::Relaxed) != my_gen {
        return;
    }
    let (stress, crossings, cv, min_d) = fast_metrics(net, &layout);
    let cross_str = if crossings == usize::MAX {
        "null".into()
    } else {
        crossings.to_string()
    };
    let mut done = String::new();
    let _ = write!(
        done,
        "{{\"compute_ms\":{compute_ms:.4},\"iterations\":{},\"metrics\":{{\"normalized_stress\":{},\"edge_crossings\":{},\"edge_length_cv\":{:.6},\"min_node_distance\":{}}},\"layers\":[",
        layout.iterations,
        fmt_opt_f64(stress, 6),
        cross_str,
        cv,
        fmt_opt_f64(min_d, 6)
    );
    for (i, &l) in layers.iter().enumerate() {
        if i > 0 {
            done.push(',');
        }
        let _ = write!(done, "{l}");
    }
    done.push_str("],\"routes\":[");
    for (i, poly) in routes.iter().enumerate() {
        if i > 0 {
            done.push(',');
        }
        done.push('[');
        for (j, pt) in poly.iter().enumerate() {
            if j > 0 {
                done.push(',');
            }
            let _ = write!(done, "{:.5},{:.5}", pt.x, pt.y);
        }
        done.push(']');
    }
    done.push_str("]}");
    let _ = write_sse(&mut stream, "done", &done);
}

fn handle_client(stream: TcpStream) {
    let mut reader = BufReader::new(&stream);
    let mut req_line = String::new();
    if reader.read_line(&mut req_line).is_err() {
        return;
    }
    let path = req_line.split_whitespace().nth(1).unwrap_or("/");
    if path == "/" || path.starts_with("/?") {
        send_response(stream, "200 OK", "text/html; charset=utf-8", HTML.as_bytes());
    } else if path.starts_with("/api/stream") {
        let q = parse_query(path);
        drop(reader);
        handle_stream(stream, &q);
    } else if path.starts_with("/api/layout") {
        let body = handle_layout(&parse_query(path));
        send_response(stream, "200 OK", "application/json", body.as_bytes());
    } else if path.starts_with("/api/compare") {
        let body = handle_compare(&parse_query(path));
        send_response(stream, "200 OK", "application/json", body.as_bytes());
    } else {
        send_response(stream, "404 Not Found", "text/plain", b"not found");
    }
}

fn main() {
    let port: u16 = std::env::var("PORT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8787);
    let bind = format!("0.0.0.0:{port}");
    let listener = TcpListener::bind(&bind).expect("bind playground listener");
    println!("networky-layout playground listening on http://127.0.0.1:{port} (bound to {bind})");
    for stream in listener.incoming().flatten() {
        std::thread::spawn(move || handle_client(stream));
    }
}
