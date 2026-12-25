use networky::{leiden, Centrality, Network};
use networky_layout::*;
use serde_json::{json, Value};
fn main() {
    let mut graphs: Vec<Value> = serde_json::from_reader(std::io::stdin()).unwrap();
    for graph in &mut graphs {
        let edges: Vec<(u32, u32)> = serde_json::from_value(graph["edges"].clone()).unwrap();
        let g =
            Network::from_edges(graph["labels"].as_array().unwrap().len() as u32, edges).unwrap();
        let part = leiden(&g);
        let degree: Vec<f64> = g.degree().iter().map(|&x| x as f64).collect();
        let groups: Vec<usize> = part.membership.iter().map(|&x| x as usize).collect();
        graph["groups"] = json!(groups);
        graph["scores"] = json!([
            degree,
            g.betweenness_hops().unwrap(),
            g.closeness(),
            g.eigenvector_with(5000, 1e-12).unwrap(),
            g.pagerank_with(0.85, 5000, 1e-12).unwrap()
        ]);
        let mut positions = json!({});
        macro_rules! layout { ($($f:ident),*)=>{$(
 let l=$f(&g,Default::default());
 positions[stringify!($f)]=points(l);
 )*}}
        layout!(
            force_atlas2,
            fruchterman_reingold,
            stress_sgd,
            pivot_mds,
            spectral_layout_2d,
            multilevel_layout,
            community_layout,
            community_ring_layout,
            circular_layout,
            onion_shell_layout,
            spiral_layout,
            arc_layout,
            bipartite_layout
        );
        positions["radial_tree_layout"] = points(radial_tree_layout(&g, 0));
        positions["hyperbolic_poincare_layout"] = points(hyperbolic_poincare_layout(&g, 0));
        positions["concentric_layout"] = points(concentric_layout(&g, &degree, Default::default()));
        positions["hive_plot_layout"] = points(hive_plot_layout(&g, None, &degree));
        positions["multipartite_layout"] =
            points(multipartite_layout(&g, &groups, Default::default()));
        positions["sugiyama_layout"] =
            points(sugiyama_layout(g.node_count(), g.endpoints(), Default::default()).layout);
        macro_rules! spatial { ($($f:ident),*)=>{$(
 let l=$f(&g,Default::default());
 positions[stringify!($f)]=json!(l.coords.iter().map(|p| [p.x,p.y,p.z]).collect::<Vec<_>>());
 )*}}
        spatial!(
            force_atlas2_3d,
            fruchterman_reingold_3d,
            stress_sgd_3d,
            pivot_mds_3d,
            spectral_layout_3d
        );
        if graph["id"] == "karate" {
            positions["seed7"] = points(force_atlas2(
                &g,
                ForceAtlas2Options {
                    seed: 7,
                    ..Default::default()
                },
            ));
        }
        graph["positions"] = positions;
    }
    println!("{}", json!(graphs));
}
fn points(l: Layout2D) -> Value {
    json!(l.coords.iter().map(|p| [p.x, p.y]).collect::<Vec<_>>())
}
