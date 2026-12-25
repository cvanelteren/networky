//! Reproducible micro- and scaling-benchmark suite for `networky`.
//!
//! Zero external dependencies beyond `std` and `networky`.
//! Measures generators, CSR construction (`from_edges` / `from_parts`),
//! `NetworkBuilder` (bulk, incremental, and `edit` + rewiring swaps),
//! path/betweenness centralities (`betweenness_hops`, `edge_betweenness_hops`,
//! `path_scores`, `betweenness_sampled`, `closeness`, `harmonic_hops`),
//! and sparse adjacency products / iterative centralities across
//! `N = 300, 1000, 3000, 10000` and `<k> = 4, 12, 30`.
//!
//! Usage:
//!   cargo run --release -p networky-rs --example bench_networky
//!   cargo run --release -p networky-rs --example bench_networky -- --filter betweenness
//!   cargo run --release -p networky-rs --example bench_networky -- --full-10k
//!   cargo run --release -p networky-rs --features parallel --example bench_networky -- --filter parallel

use networky::{Centrality, EdgeRewirer, Generator, Network, RoleMixing, generate};
#[cfg(feature = "parallel")]
use networky::ParallelCentrality;
use std::env;
use std::hint::black_box;
use std::time::{Duration, Instant};

const SIZES: [u32; 4] = [300, 1_000, 3_000, 10_000];
const DEGREES: [u32; 3] = [4, 12, 30];

struct Config {
    filter: Option<String>,
    full_10k: bool,
    repeats: usize,
    min_sample_ms: u64,
}

impl Config {
    fn from_args() -> Self {
        let mut filter = None;
        let mut full_10k = false;
        let mut repeats = 5usize;
        let mut min_sample_ms = 40u64;
        let mut args = env::args().skip(1);
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--filter" => filter = args.next(),
                "--full-10k" => full_10k = true,
                "--repeats" => {
                    if let Some(v) = args.next().and_then(|s| s.parse().ok()) {
                        repeats = v;
                    }
                }
                "--min-ms" => {
                    if let Some(v) = args.next().and_then(|s| s.parse().ok()) {
                        min_sample_ms = v;
                    }
                }
                _ => {}
            }
        }
        Self {
            filter,
            full_10k,
            repeats: repeats.max(1),
            min_sample_ms,
        }
    }

    fn matches(&self, name: &str) -> bool {
        match &self.filter {
            Some(pat) => name.contains(pat.as_str()),
            None => true,
        }
    }
}

fn fnv_u64(mut hash: u64, value: u64) -> u64 {
    hash ^= value;
    hash.wrapping_mul(0x1000_0000_01b3)
}

fn hash_f64_slice(values: &[f64]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &v in values {
        h = fnv_u64(h, v.to_bits());
    }
    h
}

fn hash_f64_vec(values: &impl AsRef<[f64]>) -> u64 {
    hash_f64_slice(values.as_ref())
}

fn hash_network<N, E>(g: &Network<N, E>) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    h = fnv_u64(h, g.node_count() as u64);
    h = fnv_u64(h, g.edge_count() as u64);
    for &(u, v) in g.endpoints() {
        h = fnv_u64(h, (u64::from(u) << 32) | u64::from(v));
    }
    h
}

struct XorShift64(u64);

impl XorShift64 {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

fn shuffle_pairs(pairs: &[(u32, u32)], seed: u64) -> Vec<(u32, u32)> {
    let mut out = pairs.to_vec();
    let mut rng = XorShift64(seed.max(1));
    for i in (1..out.len()).rev() {
        let j = (rng.next() as usize) % (i + 1);
        out.swap(i, j);
    }
    // Flip half the endpoints so canonicalization (min, max) is also exercised.
    for (idx, pair) in out.iter_mut().enumerate() {
        if idx % 2 == 1 {
            *pair = (pair.1, pair.0);
        }
    }
    out
}

fn bench<T>(
    cfg: &Config,
    name: &str,
    n: u32,
    m: usize,
    checksum: impl Fn(&T) -> u64,
    mut f: impl FnMut() -> T,
) {
    if !cfg.matches(name) {
        return;
    }
    // Warmup + checksum capture.
    let warmup_start = Instant::now();
    let first = black_box(f());
    let warmup = warmup_start.elapsed();
    let hash = checksum(&first);
    drop(first);

    // Choose iterations per sample to exceed min_sample_ms without making slow cases take minutes.
    let min_dur = Duration::from_millis(cfg.min_sample_ms);
    let iters = if warmup >= min_dur {
        1usize
    } else {
        let w_ns = warmup.as_nanos().max(1);
        ((min_dur.as_nanos() / w_ns) as usize).clamp(1, 500)
    };
    let repeats = if warmup > Duration::from_millis(500) {
        cfg.repeats.min(3)
    } else {
        cfg.repeats
    };

    let mut samples_us = Vec::with_capacity(repeats);
    for _ in 0..repeats {
        let start = Instant::now();
        for _ in 0..iters {
            black_box(f());
        }
        let elapsed_us = start.elapsed().as_secs_f64() * 1e6 / iters as f64;
        samples_us.push(elapsed_us);
    }
    samples_us.sort_by(f64::total_cmp);
    let median_us = samples_us[samples_us.len() / 2];
    let min_us = samples_us[0];
    let max_us = samples_us[samples_us.len() - 1];

    println!(
        "{name:<40} | {n:>6} | {m:>7} | {median_us:>10.1} us | {min_us:>10.1} us | {max_us:>10.1} us | {hash:016x}"
    );
}

fn main() {
    let cfg = Config::from_args();
    println!(
        "{:<40} | {:>6} | {:>7} | {:>13} | {:>13} | {:>13} | {:<16}",
        "benchmark", "N", "M", "median", "min", "max", "checksum"
    );
    println!("{}", "-".repeat(122));

    // 1. Generators across N and <k>
    for &n in &SIZES {
        for &k in &DEGREES {
            let name = format!("gen/ring_k{k}");
            let expected_m = (n as usize * k as usize) / 2;
            bench(&cfg, &name, n, expected_m, hash_network, || {
                generate(n, Generator::Ring { degree: k }).unwrap()
            });

            let name = format!("gen/small_world_15pct_k{k}");
            bench(&cfg, &name, n, expected_m, hash_network, || {
                generate(
                    n,
                    Generator::SmallWorld {
                        degree: k,
                        rewire_pct: 15.0,
                        seed: 42,
                    },
                )
                .unwrap()
            });

            let sample_sr = generate(
                n,
                Generator::SparseRandom {
                    mean_degree: k,
                    seed: 42,
                },
            )
            .unwrap();
            let name = format!("gen/sparse_random_k{k}");
            bench(
                &cfg,
                &name,
                n,
                sample_sr.edge_count(),
                hash_network,
                || {
                    generate(
                        n,
                        Generator::SparseRandom {
                            mean_degree: k,
                            seed: 42,
                        },
                    )
                    .unwrap()
                },
            );
        }

        let sf = generate(n, Generator::ScaleFree { seed: 42 }).unwrap();
        bench(&cfg, "gen/scale_free", n, sf.edge_count(), hash_network, || {
            generate(n, Generator::ScaleFree { seed: 42 }).unwrap()
        });

        if n <= 3_000 {
            let r = generate(
                n,
                Generator::Random {
                    mean_degree: 12,
                    seed: 42,
                },
            )
            .unwrap();
            bench(
                &cfg,
                "gen/random_k12",
                n,
                r.edge_count(),
                hash_network,
                || {
                    generate(
                        n,
                        Generator::Random {
                            mean_degree: 12,
                            seed: 42,
                        },
                    )
                    .unwrap()
                },
            );
        }
    }

    // 2. CSR construction & NetworkBuilder across N and <k>
    for &n in &SIZES {
        for &k in &DEGREES {
            let g = generate(
                n,
                Generator::SparseRandom {
                    mean_degree: k,
                    seed: 101,
                },
            )
            .unwrap();
            let m = g.edge_count();
            let sorted_edges: Vec<(u32, u32)> = g.endpoints().to_vec();
            let shuffled_edges = shuffle_pairs(&sorted_edges, 999);
            let attributed_shuffled: Vec<(u32, u32, f64)> = shuffled_edges
                .iter()
                .enumerate()
                .map(|(i, &(u, v))| (u, v, (i % 97) as f64 * 0.1 + 1.0))
                .collect();

            let name = format!("csr/from_edges_sorted_k{k}");
            bench(&cfg, &name, n, m, hash_network, || {
                Network::from_edges(n, sorted_edges.iter().copied()).unwrap()
            });

            let name = format!("csr/from_edges_shuffled_k{k}");
            bench(&cfg, &name, n, m, hash_network, || {
                Network::from_edges(n, shuffled_edges.iter().copied()).unwrap()
            });

            let name = format!("csr/from_parts_f64_shuffled_k{k}");
            bench(&cfg, &name, n, m, hash_network, || {
                Network::from_parts(vec![0u32; n as usize], attributed_shuffled.iter().copied())
                    .unwrap()
            });

            let name = format!("builder/add_edges_bulk_k{k}");
            bench(&cfg, &name, n, m, hash_network, || {
                let mut b = Network::builder(n);
                b.add_edges(shuffled_edges.iter().copied()).unwrap();
                b.build().unwrap()
            });

            let name = format!("builder/edit_100swaps_build_k{k}");
            bench(&cfg, &name, n, m, hash_network, || {
                let mut b = g.edit();
                let mut rng = XorShift64(12345);
                let mut swaps = 0usize;
                let mut idx = 0usize;
                while swaps < 100 && idx < sorted_edges.len() {
                    let (u, v) = sorted_edges[idx];
                    idx += 7;
                    let w = (rng.next() as u32) % n;
                    if w != u && w != v && b.add_edge(u, w).is_ok() {
                        b.remove_edge(u, v).unwrap();
                        swaps += 1;
                    }
                }
                b.build().unwrap()
            });
        }
    }

    // 3. Centrality & Path algorithms across N and <k>
    for &n in &SIZES {
        for &k in &DEGREES {
            let g = generate(
                n,
                Generator::SparseRandom {
                    mean_degree: k,
                    seed: 7,
                },
            )
            .unwrap();
            let m = g.edge_count();

            // Exact all-sources betweenness_hops (used by top_betweenness / bridge_nodes)
            if n <= 3_000 || (cfg.full_10k && k <= 12) {
                let name = format!("centrality/betweenness_hops_k{k}");
                bench(&cfg, &name, n, m, hash_f64_vec, || {
                    g.betweenness_hops().unwrap()
                });
            }

            // Exact edge_betweenness_hops
            if n <= 1_000 || (n == 3_000 && k <= 12) {
                let name = format!("centrality/edge_betweenness_k{k}");
                bench(&cfg, &name, n, m, hash_f64_vec, || {
                    g.edge_betweenness_hops().unwrap()
                });
            }

            // Fused path_scores
            if n <= 1_000 {
                let name = format!("centrality/path_scores_k{k}");
                bench(
                    &cfg,
                    &name,
                    n,
                    m,
                    |p: &networky::PathScores| {
                        fnv_u64(
                            fnv_u64(
                                hash_f64_slice(&p.closeness),
                                hash_f64_slice(&p.betweenness),
                            ),
                            hash_f64_slice(&p.edge_betweenness),
                        )
                    },
                    || g.path_scores().unwrap(),
                );
            }

            // Sampled betweenness (64 pivots) across ALL sizes including N = 10_000
            let step = (n as usize / 64).max(1);
            let pivots: Vec<u32> = (0..n).step_by(step).take(64).collect();
            let name = format!("centrality/betweenness_sampled64_k{k}");
            bench(&cfg, &name, n, m, hash_f64_vec, || {
                g.betweenness_sampled(&pivots).unwrap()
            });

            #[cfg(feature = "parallel")]
            if n >= 1_000 {
                let budget = n as usize * 24 * 8;
                let name = format!("parallel/betweenness_sampled64_k{k}");
                bench(&cfg, &name, n, m, hash_f64_vec, || {
                    g.betweenness_sampled_parallel(&pivots, budget).unwrap()
                });
            }

            // Closeness & harmonic_hops
            if n <= 3_000 || cfg.full_10k {
                let name = format!("centrality/closeness_k{k}");
                bench(&cfg, &name, n, m, hash_f64_vec, || g.closeness());

                let name = format!("centrality/harmonic_hops_k{k}");
                bench(&cfg, &name, n, m, hash_f64_vec, || {
                    g.harmonic_hops()
                });
            }

            // SpMM and PageRank at N >= 1000
            if n >= 1_000 {
                let x1: Vec<[f64; 1]> = (0..n).map(|i| [(i as f64 + 1.0) * 1e-3]).collect();
                let mut y1 = vec![[0.0; 1]; n as usize];
                let name = format!("spmm/adjacency_mul_k1_deg{k}");
                bench(
                    &cfg,
                    &name,
                    n,
                    m,
                    |v: &f64| v.to_bits(),
                    || {
                        g.adjacency_mul_into(&x1, &mut y1).unwrap();
                        y1[0][0] + y1[y1.len() - 1][0]
                    },
                );

                let x4: Vec<[f64; 4]> = (0..n)
                    .map(|i| {
                        let f = (i as f64 + 1.0) * 1e-3;
                        [f, f * 2.0, f * 3.0, f * 4.0]
                    })
                    .collect();
                let mut y4 = vec![[0.0; 4]; n as usize];
                let name = format!("spmm/adjacency_mul_k4_deg{k}");
                bench(
                    &cfg,
                    &name,
                    n,
                    m,
                    |v: &f64| v.to_bits(),
                    || {
                        g.adjacency_mul_into(&x4, &mut y4).unwrap();
                        y4[0][0] + y4[y4.len() - 1][3]
                    },
                );

                let name = format!("centrality/pagerank_k{k}");
                bench(&cfg, &name, n, m, hash_f64_vec, || {
                    g.pagerank().unwrap()
                });
            }
        }
    }

    // 4. Incremental role-mixing swaps & EdgeSet degree-preserving rewiring
    for &n in &[300u32, 1_000, 3_000, 10_000] {
        let g = generate(
            n,
            Generator::SparseRandom {
                mean_degree: 12,
                seed: 2026,
            },
        )
        .unwrap();
        let m = g.edge_count();
        let roles: Vec<u32> = (0..n).map(|i| i % 3).collect();

        bench(
            &cfg,
            "mixing/role_greedy_1000_k12",
            n,
            m,
            |v: &f64| v.to_bits(),
            || {
                let mut rm = RoleMixing::new(&g, 3, roles.clone()).unwrap();
                rm.greedy_sweep(&g, 0.5, 1_000, 42).unwrap();
                rm.assortativity()
            },
        );

        bench(
            &cfg,
            "rewire/double_edge_1000_k12",
            n,
            m,
            hash_network,
            || {
                let mut rw = EdgeRewirer::from_network(&g).unwrap();
                rw.rewire_degree_preserving(1_000, 42);
                rw.build().unwrap()
            },
        );
    }
}
