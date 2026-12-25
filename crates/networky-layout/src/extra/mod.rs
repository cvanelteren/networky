//! Additional structured, multilevel, and geometric 2D graph layouts:
//! - [`multilevel_layout`] / [`multilevel_layout_with_callback`] (Yifan Hu / `sfdp`-style
//!   heavy-edge coarsening + coarse Stress SGD + level-by-level Barnes–Hut refinement)
//! - [`community_ring_layout`] (Circos / chord-style Leiden community arc ring)
//! - [`hyperbolic_poincare_layout`] (hyperbolic $\mathbb{H}^2$ tree embedding in the Poincaré disk)
//! - [`concentric_layout`] (score-ranked concentric rings with inner-neighbor angular ordering)
//! - [`multipartite_layout`] / [`bipartite_layout`] (parallel tracks with barycenter sweeps)
//! - [`hive_plot_layout`] (3-axis Krzywinski Hive Plot)
//! - [`spiral_layout`] (Archimedean / Fermat spiral) and [`arc_layout`] (1D linear axis)

mod community_layouts;
mod geometric;
mod multilevel;

pub use community_layouts::{
    CommunityRingOptions, MultipartiteOptions, bipartite_layout, community_ring_layout,
    multipartite_layout,
};
pub use geometric::{
    ConcentricOptions, arc_layout, concentric_layout, hive_plot_layout, hyperbolic_poincare_layout,
    spiral_layout,
};
pub use multilevel::{MultilevelOptions, multilevel_layout, multilevel_layout_with_callback};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::Layout2D;
    use crate::structured::CircularOrder;
    use networky::{Generator, Network, generate, pagerank};

    fn assert_all_finite(layout: &Layout2D, expected_n: usize) {
        assert_eq!(layout.coords.len(), expected_n);
        for p in &layout.coords {
            assert!(
                p.x.is_finite() && p.y.is_finite(),
                "non-finite coord: {p:?}"
            );
        }
    }

    #[test]
    fn extra_layouts_empty_and_singleton() {
        let empty = Network::from_edges(0, []).unwrap();
        let single = Network::from_edges(1, []).unwrap();
        for (net, n) in [(&empty, 0usize), (&single, 1usize)] {
            assert_all_finite(&multilevel_layout(net, MultilevelOptions::default()), n);
            assert_all_finite(
                &community_ring_layout(net, CommunityRingOptions::default()),
                n,
            );
            assert_all_finite(&hyperbolic_poincare_layout(net, 0), n);
            assert_all_finite(
                &concentric_layout(net, &[1.0][..n], ConcentricOptions::default()),
                n,
            );
            assert_all_finite(&bipartite_layout(net, MultipartiteOptions::default()), n);
            assert_all_finite(
                &multipartite_layout(net, &[0][..n], MultipartiteOptions::default()),
                n,
            );
            assert_all_finite(&hive_plot_layout(net, None, &[1.0][..n]), n);
            assert_all_finite(&spiral_layout(net, CircularOrder::Spectral), n);
            assert_all_finite(&arc_layout(net, CircularOrder::Degree), n);
        }
    }

    #[test]
    fn extra_layouts_deterministic_and_valid_on_small_world() {
        let net = generate(
            80,
            Generator::SmallWorld {
                degree: 4,
                rewire_pct: 15.0,
                seed: 7,
            },
        )
        .unwrap();
        let pr = pagerank(&net).unwrap();

        let ml1 = multilevel_layout(&net, MultilevelOptions::default());
        let mut steps = 0usize;
        let ml2 = multilevel_layout_with_callback(&net, MultilevelOptions::default(), |_, pts| {
            assert_eq!(pts.len(), 80);
            steps += 1;
        });
        assert!(steps >= 2);
        assert_eq!(ml1.coords, ml2.coords);
        assert_all_finite(&ml1, 80);

        let cr = community_ring_layout(&net, CommunityRingOptions::default());
        assert_all_finite(&cr, 80);

        let poincare = hyperbolic_poincare_layout(&net, 0);
        assert_all_finite(&poincare, 80);
        for p in &poincare.coords {
            assert!(p.x * p.x + p.y * p.y < 1.0, "outside Poincaré disk: {p:?}");
        }

        let conc = concentric_layout(&net, &pr, ConcentricOptions::default());
        assert_all_finite(&conc, 80);

        let bip = bipartite_layout(&net, MultipartiteOptions::default());
        assert_all_finite(&bip, 80);

        let hive = hive_plot_layout(&net, None, &pr);
        assert_all_finite(&hive, 80);

        let sp = spiral_layout(&net, CircularOrder::Spectral);
        assert_all_finite(&sp, 80);

        let arc = arc_layout(&net, CircularOrder::Bfs { start: 0 });
        assert_all_finite(&arc, 80);
        assert!(arc.coords.iter().all(|p| p.y == 0.0));
    }
}
