//! Exact LP dual-optimality checks for the weighted Blossom solver.

use super::*;

struct SplitMix64(u64);
impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)
    }
    fn gen_range(&mut self, lo: usize, hi: usize) -> usize {
        lo + (self.next_u64() as usize % (hi - lo))
    }
}

/// Verify exact Edmonds LP dual feasibility, complementary slackness, and strong duality
/// directly on `WeightedBlossomSolver`'s final primal and dual variables.
fn assert_blossom_dual_optimality(
    n: usize,
    edges: &[(u32, u32, f64)],
    max_cardinality: bool,
    tol: f64,
) {
    let mut solver = WeightedBlossomSolver::new(n, edges, max_cardinality);
    solver.solve_internal();

    // Collect leaf sets of every active non-trivial blossom (including nested ones).
    let mut active_blossoms: Vec<(usize, Vec<bool>, usize)> = Vec::new();
    for b in n..2 * n {
        if solver.blossombase[b] != NONE_USIZE {
            let mut leaves = Vec::new();
            solver.collect_blossom_leaves(b, &mut leaves);
            assert!(leaves.len() >= 3 && leaves.len() % 2 == 1);
            assert!(
                solver.dualvar[b] >= -tol,
                "negative blossom dual {} on blossom {b}",
                solver.dualvar[b]
            );
            let mut mem = vec![false; n];
            for &v in &leaves {
                mem[v] = true;
            }
            active_blossoms.push((b, mem, leaves.len()));
        }
    }

    // 1. Vertex dual constraints.
    if !max_cardinality {
        for v in 0..n {
            assert!(
                solver.dualvar[v] >= -tol,
                "negative vertex dual {} at {v}",
                solver.dualvar[v]
            );
            if solver.mate[v] == NONE_USIZE {
                assert!(
                    solver.dualvar[v].abs() <= tol,
                    "unmatched vertex {v} has nonzero dual {}",
                    solver.dualvar[v]
                );
            }
        }
    }

    // 2. Edge dual feasibility & complementary slackness for matched edges.
    let mut primal_weight = 0.0;
    for (k, &(u_u32, v_u32, w)) in edges.iter().enumerate() {
        let u = u_u32 as usize;
        let v = v_u32 as usize;
        let mut lhs = solver.dualvar[u] + solver.dualvar[v];
        for (b, mem, _) in &active_blossoms {
            if mem[u] && mem[v] {
                lhs += solver.dualvar[*b];
            }
        }
        let rhs = 2.0 * w;
        assert!(
            lhs + tol >= rhs,
            "dual infeasibility on edge ({u},{v}) w={w}: lhs={lhs} < 2w={rhs}"
        );
        let is_matched = solver.mate[u] == 2 * k + 1;
        if is_matched {
            assert_eq!(solver.mate[v], 2 * k);
            assert!(
                (lhs - rhs).abs() <= tol,
                "complementary slackness violated on matched ({u},{v}): lhs={lhs} != 2w={rhs}"
            );
            primal_weight += w;
        }
    }

    // 3. Blossom complementary slackness: positive-dual blossoms are full (have (|B|-1)/2 internal matched edges).
    for (b, mem, size) in &active_blossoms {
        if solver.dualvar[*b] > tol {
            let mut internal_matched = 0usize;
            for v in 0..n {
                if mem[v] && solver.mate[v] != NONE_USIZE {
                    let partner = solver.endpoint[solver.mate[v]];
                    if mem[partner] && v < partner {
                        internal_matched += 1;
                    }
                }
            }
            assert_eq!(
                internal_matched,
                (size - 1) / 2,
                "positive-dual blossom {b} is not full"
            );
        }
    }

    // 4. Strong duality (when !max_cardinality): 0.5 * (sum y + sum floor(|B|/2) * z) == primal_weight.
    if !max_cardinality {
        let mut dual_sum: f64 = solver.dualvar[..n].iter().sum();
        for (b, _, size) in &active_blossoms {
            dual_sum += solver.dualvar[*b] * ((size - 1) / 2) as f64;
        }
        assert!(
            (0.5 * dual_sum - primal_weight).abs() <= tol * (n as f64 + 1.0),
            "strong duality gap: dual={} vs primal={}",
            0.5 * dual_sum,
            primal_weight
        );
    }
}

#[test]
fn weighted_blossom_exact_dual_optimality_and_complementary_slackness() {
    let mut rng = SplitMix64(0x1357_9BDF_2468_ACE0);
    for trial in 0..100 {
        let n = rng.gen_range(5, 28);
        let p = 0.18 + 0.45 * rng.next_f64();
        let mut edges = Vec::new();
        for u in 0..n {
            for v in (u + 1)..n {
                if rng.next_f64() < p {
                    let w = match trial % 4 {
                        0 => rng.gen_range(1, 25) as f64,
                        1 => ((rng.next_f64() * 25.0 - 8.0) * 1000.0).round() / 1000.0,
                        2 => rng.gen_range(0, 6) as f64 - 2.0,
                        _ => -(rng.gen_range(1, 20) as f64),
                    };
                    edges.push((u as u32, v as u32, w));
                }
            }
        }
        let pos_edges: Vec<_> = edges.iter().copied().filter(|e| e.2 > 0.0).collect();
        if !pos_edges.is_empty() {
            assert_blossom_dual_optimality(n, &pos_edges, false, 1e-8);
        }
        if !edges.is_empty() {
            assert_blossom_dual_optimality(n, &edges, true, 1e-8);
        }
    }
}

#[test]
fn weighted_blossom_i128_exact_zero_tolerance_dual_optimality() {
    let mut rng = SplitMix64(0x2468_ACE0_1357_9BDF);
    for &base in &[1i128 << 52, 1i128 << 53, 1i128 << 60] {
        for _trial in 0..40 {
            let n = rng.gen_range(5, 22);
            let mut edges = Vec::new();
            for u in 0..n {
                for v in (u + 1)..n {
                    if rng.next_f64() < 0.45 {
                        let w = base + (rng.next_u64() % 8) as i128;
                        edges.push((u as u32, v as u32, w));
                    }
                }
            }
            if edges.is_empty() {
                continue;
            }
            for max_cardinality in [false, true] {
                let mut solver = WeightedBlossomSolver::new(n, &edges, max_cardinality);
                solver.solve_internal();

                let mut active_blossoms: Vec<(usize, Vec<bool>, usize)> = Vec::new();
                for b in n..2 * n {
                    if solver.blossombase[b] != NONE_USIZE {
                        let mut leaves = Vec::new();
                        solver.collect_blossom_leaves(b, &mut leaves);
                        assert!(leaves.len() >= 3 && leaves.len() % 2 == 1);
                        assert!(solver.dualvar[b] >= 0);
                        assert_eq!(solver.dualvar[b] & 1, 0);
                        let mut mem = vec![false; n];
                        for &v in &leaves {
                            mem[v] = true;
                        }
                        active_blossoms.push((b, mem, leaves.len()));
                    }
                }

                if !max_cardinality {
                    for v in 0..n {
                        assert!(solver.dualvar[v] >= 0);
                        if solver.mate[v] == NONE_USIZE {
                            assert_eq!(solver.dualvar[v], 0);
                        }
                    }
                }

                let mut primal_weight: i128 = 0;
                for (k, &(u_u32, v_u32, w)) in edges.iter().enumerate() {
                    let u = u_u32 as usize;
                    let v = v_u32 as usize;
                    let mut lhs = solver.dualvar[u] + solver.dualvar[v];
                    for (b, mem, _) in &active_blossoms {
                        if mem[u] && mem[v] {
                            lhs += solver.dualvar[*b];
                        }
                    }
                    let rhs = 2 * w;
                    assert!(lhs >= rhs, "dual infeasibility: {lhs} < {rhs}");
                    if solver.mate[u] == 2 * k + 1 {
                        assert_eq!(solver.mate[v], 2 * k);
                        assert_eq!(lhs, rhs, "complementary slackness violated");
                        primal_weight += w;
                    }
                }

                if !max_cardinality {
                    let mut dual_sum: i128 = solver.dualvar[..n].iter().sum();
                    for (b, _, size) in &active_blossoms {
                        dual_sum += solver.dualvar[*b] * ((size - 1) / 2) as i128;
                    }
                    assert_eq!(dual_sum, 2 * primal_weight, "exact strong duality failed");
                }
            }
        }
    }
}
