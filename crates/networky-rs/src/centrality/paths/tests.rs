use super::edge_brandes::{edge_betweenness_unweighted, path_scores_unweighted};
use super::generic::accumulate_into;
use super::node_betweenness::betweenness_nodes_unweighted;
use super::{BetweennessOptions, Measure, PathScores};
use crate::{Generator, Network, generate};

fn assert_bits_eq(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "index {i}: {a} vs {b}");
    }
}

#[test]
fn fast_unweighted_brandes_matches_generic_accumulate_bit_for_bit() {
    let sparse = generate(
        180,
        Generator::SparseRandom {
            mean_degree: 8,
            seed: 23,
        },
    )
    .unwrap();
    let dense = generate(
        80,
        Generator::SmallWorld {
            degree: 12,
            rewire_pct: 25.0,
            seed: 7,
        },
    )
    .unwrap();
    // Multi-component graph with cyclic component, 2-node component, 3-node path, isolates.
    let mut edges = Vec::new();
    for i in 0..40u32 {
        edges.push((i, (i + 1) % 40));
        if i % 4 == 0 {
            edges.push((i, (i + 13) % 40));
        }
    }
    edges.push((40, 41));
    edges.push((42, 43));
    edges.push((43, 44));
    let disconnected = Network::from_edges(50, edges).unwrap();

    // Pendant-heavy graph (>= 256 nodes so parallel path is also exercised under --features parallel)
    // with pendants ordered both before and after their parent nodes, plus multiple pendants per parent.
    let mut p_edges = Vec::new();
    for i in 0..100u32 {
        let u = 60 + i;
        p_edges.push((u, 60 + (i + 1) % 100));
        if i % 3 == 0 {
            p_edges.push((u, 60 + (i + 19) % 100));
        }
    }
    for p in 0..60u32 {
        p_edges.push((p, 60 + (p * 3) % 100));
    }
    for p in 160..270u32 {
        p_edges.push((p, 60 + ((p - 160) * 2) % 100));
    }
    p_edges.push((270, 271));
    let pendant_heavy = Network::from_edges(280, p_edges).unwrap();

    for g in [&sparse, &dense, &disconnected, &pendant_heavy] {
        for endpoints in [false, true] {
            for normalized in [false, true] {
                let opts = BetweennessOptions {
                    normalized,
                    endpoints,
                };
                let fast = betweenness_nodes_unweighted(g, opts, None).unwrap();
                let generic = accumulate_into(g, None, Measure::Nodes(opts), None).unwrap();
                assert_bits_eq(&fast, &generic);
            }
        }
        let fast_eb = edge_betweenness_unweighted(g).unwrap();
        let generic_eb = accumulate_into(g, None, Measure::Edges, None).unwrap();
        assert_bits_eq(&fast_eb, &generic_eb);

        let fast_ps = path_scores_unweighted(g).unwrap();
        let n = g.node_count();
        let mut generic_ps = PathScores {
            closeness: vec![0.0; n],
            harmonic: vec![0.0; n],
            betweenness: Vec::new(),
            edge_betweenness: vec![0.0; g.edge_count()],
        };
        generic_ps.betweenness = accumulate_into(
            g,
            None,
            Measure::Nodes(BetweennessOptions::default()),
            Some(&mut generic_ps),
        )
        .unwrap();
        for v in &mut generic_ps.edge_betweenness {
            *v /= n as f64 * (n - 1) as f64;
        }
        assert_bits_eq(&fast_ps.betweenness, &generic_ps.betweenness);
        assert_bits_eq(&fast_ps.edge_betweenness, &generic_ps.edge_betweenness);
        assert_bits_eq(&fast_ps.closeness, &generic_ps.closeness);
        assert_bits_eq(&fast_ps.harmonic, &generic_ps.harmonic);
    }
}
