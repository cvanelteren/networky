//! Zero-dependency release benchmark comparing layout algorithms across
//! SmallWorld, ScaleFree, and planted Stochastic Block Model (SBM) graphs
//! for N = 200, 1_000, 5_000, and 20_000.

use networky::{Generator, Network, generate};
use networky_layout::{
    CommunityLayoutOptions, ForceAtlas2Options, FruchtermanReingoldOptions, OnionShellOptions,
    PivotMdsOptions, SplitMix64, StressSgdOptions, community_layout, force_atlas2,
    fruchterman_reingold, layout_metrics, onion_shell_layout, pivot_mds, stress_sgd,
};
use std::time::Instant;

/// Generate a deterministic planted Stochastic Block Model in O(N + M) via geometric skipping.
fn generate_sbm(n: usize, blocks: usize, mean_in: f64, mean_out: f64, seed: u64) -> Network {
    let mut rng = SplitMix64::new(seed);
    let mut edges = Vec::with_capacity(n * ((mean_in + mean_out) as usize) / 2);
    let block_size = (n / blocks).max(1);

    let p_in = (mean_in / (block_size.saturating_sub(1).max(1) as f64)).clamp(1e-6, 0.99);
    let p_out = (mean_out / ((n - block_size).max(1) as f64)).clamp(1e-7, 0.99);

    // Intra-block edges via geometric skipping.
    let log_q_in = (-p_in).ln_1p();
    for b in 0..blocks {
        let start = b * block_size;
        let end = if b + 1 == blocks { n } else { (b + 1) * block_size };
        let k = end - start;
        let total_pairs = (k * k.saturating_sub(1)) / 2;
        let mut idx = 0usize;
        while idx < total_pairs {
            let u = rng.next_f64().max(1e-16);
            let skip = (u.ln() / log_q_in).floor() as usize;
            idx = idx.saturating_add(skip);
            if idx >= total_pairs {
                break;
            }
            // Invert upper-triangular pair index.
            let i = ((1.0 + (1.0 + 8.0 * (idx as f64)).sqrt()) * 0.5).floor() as usize;
            let base = i * (i - 1) / 2;
            let j = idx - base;
            if i < k && j < i {
                edges.push(((start + j) as u32, (start + i) as u32));
            }
            idx += 1;
        }
    }

    // Inter-block edges via geometric skipping over block pairs.
    let log_q_out = (-p_out).ln_1p();
    for b1 in 0..blocks {
        let s1 = b1 * block_size;
        let e1 = if b1 + 1 == blocks { n } else { (b1 + 1) * block_size };
        let k1 = e1 - s1;
        for b2 in (b1 + 1)..blocks {
            let s2 = b2 * block_size;
            let e2 = if b2 + 1 == blocks { n } else { (b2 + 1) * block_size };
            let k2 = e2 - s2;
            let total_pairs = k1 * k2;
            let mut idx = 0usize;
            while idx < total_pairs {
                let u = rng.next_f64().max(1e-16);
                let skip = (u.ln() / log_q_out).floor() as usize;
                idx = idx.saturating_add(skip);
                if idx >= total_pairs {
                    break;
                }
                let i = idx / k2;
                let j = idx % k2;
                edges.push(((s1 + i) as u32, (s2 + j) as u32));
                idx += 1;
            }
        }
    }

    Network::from_edges(n as u32, edges).expect("valid SBM graph")
}

fn bench_graph(label: &str, net: &Network) {
    let n = net.node_count();
    let m = net.edge_count();
    println!("\n=== {label} (N = {n}, M = {m}) ===");
    println!(
        "{:<22} {:>10} {:>10} {:>12} {:>10}",
        "Algorithm", "Time (ms)", "Stress", "Crossings", "Iters"
    );
    println!("{}", "-".repeat(68));

    let run_one = |name: &str, f: &dyn Fn() -> networky_layout::Layout2D| {
        let t0 = Instant::now();
        let layout = f();
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        let metrics = layout_metrics(net, &layout);
        println!(
            "{:<22} {:>10.2} {:>10.4} {:>12} {:>10}",
            name, ms, metrics.normalized_stress, metrics.edge_crossings, layout.iterations
        );
    };

    let fa2_iters = if n >= 20_000 { 60 } else if n >= 5_000 { 100 } else { 150 };
    let fr_iters = if n >= 20_000 { 50 } else if n >= 5_000 { 75 } else { 100 };
    let sgd_iters = if n >= 5_000 { 20 } else { 30 };

    run_one("PivotMDS", &|| pivot_mds(net, PivotMdsOptions::default()));
    run_one("Stress SGD", &|| {
        stress_sgd(
            net,
            StressSgdOptions {
                iterations: sgd_iters,
                ..Default::default()
            },
        )
    });
    run_one("ForceAtlas2 (BH)", &|| {
        force_atlas2(
            net,
            ForceAtlas2Options {
                iterations: fa2_iters,
                ..Default::default()
            },
        )
    });
    run_one("Fruchterman-Reingold", &|| {
        fruchterman_reingold(
            net,
            FruchtermanReingoldOptions {
                iterations: fr_iters,
                ..Default::default()
            },
        )
    });
    run_one("Community (Leiden)", &|| {
        community_layout(
            net,
            CommunityLayoutOptions {
                polish_iterations: if n >= 20_000 { 20 } else { 35 },
                ..Default::default()
            },
        )
    });
    run_one("Onion-Shell", &|| {
        onion_shell_layout(net, OnionShellOptions::default())
    });
}

fn main() {
    #[cfg(feature = "parallel")]
    println!("networky-layout benchmark (parallel feature: ENABLED)");
    #[cfg(not(feature = "parallel"))]
    println!("networky-layout benchmark (parallel feature: DISABLED)");

    for &n in &[200usize, 1_000, 5_000, 20_000] {
        let sw = generate(
            n as u32,
            Generator::SmallWorld {
                degree: 6,
                rewire_pct: 10.0,
                seed: 42,
            },
        )
        .unwrap();
        bench_graph("SmallWorld", &sw);

        let sf = generate(n as u32, Generator::ScaleFree { seed: 42 }).unwrap();
        bench_graph("ScaleFree", &sf);

        let blocks = if n <= 200 { 4 } else if n <= 1_000 { 5 } else { 8 };
        let sbm = generate_sbm(n, blocks, 5.0, 0.4, 42);
        bench_graph("SBM", &sbm);
    }
}
