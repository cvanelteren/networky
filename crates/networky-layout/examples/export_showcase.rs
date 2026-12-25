//! Compute every `networky-layout` algorithm, centralities, communities and quality
//! metrics on canonical networks, and write them as JSON for the website.
//!
//! ```text
//! cargo run --release -p networky-layout --example export_showcase [output.json]
//! ```
//!
//! Everything except the `runtime_ms` fields is reproducible byte for byte. The output
//! format is documented in `data/SCHEMA.md`.

use networky::{
    Centrality, DiCentrality, DiGenerator, Generator, Network, average_clustering, barabasi_albert,
    clustering, connected_components, datasets, density, erdos_renyi, generate, generators,
    hop_summary, leiden, modularity, rank, stochastic_block_model, transitivity, watts_strogatz,
};
use networky_hyper::{
    HyperCommunityOptions, HyperGenerator, HyperModularityMode, Hypergraph, NonlinearOptions,
    NonlinearRegime, cec_centrality, edge_s_betweenness, generate_hypergraph, hec_centrality,
    hyper_communities, hyper_forman_curvature, hyper_pagerank, hyper_summary, node_s_betweenness,
    nonlinear_centrality, zec_centrality,
};
use networky_layout::{
    CircularOrder, CommunityLayoutOptions, CommunityRingOptions, ConcentricOptions,
    ForceAtlas2Options, FruchtermanReingoldOptions, Layout2D, Layout3D, MultilevelOptions,
    MultipartiteOptions, OnionShellOptions, PivotMdsOptions, SpectralOptions, StressSgdOptions,
    SugiyamaOptions, arc_layout, bipartite_layout, circular_layout, community_layout,
    community_ring_layout, concentric_layout, force_atlas2, force_atlas2_3d, fruchterman_reingold,
    fruchterman_reingold_3d, hive_plot_layout, hyperbolic_poincare_layout, layout_metrics,
    multilevel_layout, multipartite_layout, onion_shell_layout, pivot_mds, pivot_mds_3d,
    radial_tree_layout, spectral_layout_2d, spectral_layout_3d, spiral_layout, stress_sgd,
    stress_sgd_3d, sugiyama_layout,
};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fmt::Debug;
use std::hint::black_box;
use std::path::PathBuf;
use std::time::Instant;

type Failure = Box<dyn std::error::Error>;

const REPEATS: usize = 7;
const LEIDEN_SEED: u64 = 0;

/// Identifier, display name, family, dimensions, and source of every algorithm.
const ALGORITHMS: [(&str, &str, &str, u8, &str); 24] = [
    (
        "force_atlas2",
        "ForceAtlas2",
        "force",
        2,
        "Jacomy et al. 2014",
    ),
    (
        "fruchterman_reingold",
        "Fruchterman-Reingold",
        "force",
        2,
        "Fruchterman and Reingold 1991",
    ),
    ("multilevel", "Multilevel", "multilevel", 2, "after Hu 2005"),
    (
        "stress_sgd",
        "Stress SGD",
        "stress",
        2,
        "Zheng, Pawar and Goodman 2019",
    ),
    (
        "pivot_mds",
        "PivotMDS",
        "stress",
        2,
        "Brandes and Pich 2007",
    ),
    (
        "spectral",
        "Spectral",
        "spectral",
        2,
        "normalized Laplacian eigenvectors",
    ),
    (
        "community",
        "Community",
        "community",
        2,
        "Leiden backbone, Traag et al. 2019",
    ),
    (
        "community_ring",
        "Community ring",
        "community",
        2,
        "Leiden communities on arcs",
    ),
    ("circular", "Circular", "geometric", 2, "nodes on a circle"),
    ("spiral", "Spiral", "geometric", 2, "nodes on a spiral"),
    ("arc", "Arc", "geometric", 2, "nodes on a line"),
    (
        "concentric",
        "Concentric",
        "geometric",
        2,
        "score-ranked rings",
    ),
    (
        "onion_shell",
        "Onion shell",
        "geometric",
        2,
        "k-core and onion layers",
    ),
    (
        "hive_plot",
        "Hive plot",
        "geometric",
        2,
        "Krzywinski et al. 2012",
    ),
    (
        "radial_tree",
        "Radial tree",
        "tree",
        2,
        "breadth-first tree",
    ),
    (
        "hyperbolic_poincare",
        "Hyperbolic",
        "tree",
        2,
        "tree in the Poincare disk",
    ),
    (
        "bipartite",
        "Bipartite",
        "layered",
        2,
        "two columns, barycenter sweeps",
    ),
    (
        "multipartite",
        "Multipartite",
        "layered",
        2,
        "one column per group, barycenter sweeps",
    ),
    (
        "sugiyama",
        "Sugiyama",
        "layered",
        2,
        "Sugiyama, Tagawa and Toda 1981",
    ),
    (
        "force_atlas2_3d",
        "ForceAtlas2 3D",
        "force",
        3,
        "Jacomy et al. 2014",
    ),
    (
        "fruchterman_reingold_3d",
        "Fruchterman-Reingold 3D",
        "force",
        3,
        "Fruchterman and Reingold 1991",
    ),
    (
        "stress_sgd_3d",
        "Stress SGD 3D",
        "stress",
        3,
        "Zheng, Pawar and Goodman 2019",
    ),
    (
        "pivot_mds_3d",
        "PivotMDS 3D",
        "stress",
        3,
        "Brandes and Pich 2007",
    ),
    (
        "spectral_3d",
        "Spectral 3D",
        "spectral",
        3,
        "normalized Laplacian eigenvectors",
    ),
];

/// Round for a compact file, mapping `-0.0` to `0.0`.
fn round(x: f64, digits: i32) -> f64 {
    let scale = 10_f64.powi(digits);
    (x * scale).round() / scale + 0.0
}

fn scores(values: impl IntoIterator<Item = f64>) -> Value {
    json!(values.into_iter().map(|x| round(x, 9)).collect::<Vec<_>>())
}

/// A score vector, or `null` when the measure is undefined on this network.
fn optional<E>(values: Result<Vec<f64>, E>) -> Value {
    values.map_or(Value::Null, scores)
}

/// Median wall time of repeated runs, with the result of the last one.
fn timed<T>(run: impl Fn() -> T) -> (T, f64) {
    let mut result = run();
    let mut samples: Vec<f64> = (0..REPEATS)
        .map(|_| {
            let start = Instant::now();
            result = black_box(run());
            start.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    samples.sort_by(f64::total_cmp);
    (result, round(samples[REPEATS / 2], 4))
}

fn distance(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).powi(2))
        .sum::<f64>()
        .sqrt()
}

fn hops_from(g: &Network, source: u32) -> Vec<Option<u32>> {
    let mut hops = vec![None; g.node_count()];
    hops[source as usize] = Some(0);
    let mut queue = vec![source];
    let mut head = 0;
    while head < queue.len() {
        let u = queue[head];
        head += 1;
        for link in g.neighbors(u).unwrap_or_default() {
            if hops[link.node as usize].is_none() {
                hops[link.node as usize] = hops[u as usize].map(|d| d + 1);
                queue.push(link.node);
            }
        }
    }
    hops
}

/// Metrics defined in any dimension: normalized stress, mean and coefficient of variation
/// of edge length, and minimum node distance.
fn spatial_metrics(g: &Network, points: &[Vec<f64>]) -> [f64; 4] {
    let (mut a, mut b, mut pairs) = (0.0, 0.0, 0.0);
    let mut nearest = f64::INFINITY;
    for s in 0..points.len() {
        let hops = hops_from(g, s as u32);
        for t in s + 1..points.len() {
            let r = distance(&points[s], &points[t]);
            nearest = nearest.min(r);
            if let Some(d) = hops[t] {
                let ratio = r / f64::from(d);
                a += ratio * ratio;
                b += ratio;
                pairs += 1.0;
            }
        }
    }
    let stress = (1.0 - b * b / (a * pairs)).clamp(0.0, 1.0);
    let lengths: Vec<f64> = g
        .endpoints()
        .iter()
        .map(|&(u, v)| distance(&points[u as usize], &points[v as usize]))
        .collect();
    let m = lengths.len() as f64;
    let mean = lengths.iter().sum::<f64>() / m;
    let variance = lengths.iter().map(|l| (l - mean).powi(2)).sum::<f64>() / m;
    [stress, mean, variance.sqrt() / mean, nearest]
}

/// Center the bounding box on the origin and scale its longest side to `[-1, 1]`.
fn normalize(points: &[Vec<f64>]) -> (Vec<Vec<f64>>, Vec<f64>, f64) {
    let dims = points[0].len();
    let (mut center, mut scale) = (vec![0.0; dims], 0.0_f64);
    for (axis, middle) in center.iter_mut().enumerate() {
        let values = points.iter().map(|p| p[axis]);
        let low = values.clone().fold(f64::INFINITY, f64::min);
        let high = values.fold(f64::NEG_INFINITY, f64::max);
        *middle = f64::midpoint(low, high);
        scale = scale.max((high - low) / 2.0);
    }
    if scale == 0.0 {
        scale = 1.0;
    }
    let unit = points.iter().map(|p| place(p, &center, scale)).collect();
    (unit, center, scale)
}

fn place(point: &[f64], center: &[f64], scale: f64) -> Vec<f64> {
    point
        .iter()
        .zip(center)
        .map(|(x, c)| round((x - c) / scale, 5))
        .collect()
}

fn points_2d(layout: &Layout2D) -> Vec<Vec<f64>> {
    layout.coords.iter().map(|p| vec![p.x, p.y]).collect()
}

fn points_3d(layout: &Layout3D) -> Vec<Vec<f64>> {
    layout.coords.iter().map(|p| vec![p.x, p.y, p.z]).collect()
}

struct Run<'a> {
    net: &'a Network,
    layouts: BTreeMap<&'static str, Value>,
}

impl Run<'_> {
    fn entry(
        &self,
        points: &[Vec<f64>],
        options: &dyn Debug,
        (iterations, converged): (usize, bool),
        runtime_ms: f64,
    ) -> Value {
        assert!(points.iter().flatten().all(|x| x.is_finite()));
        let (positions, center, scale) = normalize(points);
        let [stress, mean, cv, nearest] = spatial_metrics(self.net, points);
        json!({
            "options": format!("{options:?}"),
            "iterations": iterations,
            "converged": converged,
            "runtime_ms": runtime_ms,
            "positions": positions,
            "transform": { "center": scores(center), "scale": round(scale, 9) },
            "metrics": {
                "stress": round(stress, 6),
                "edge_crossings": null,
                "edge_length_mean": round(mean, 6),
                "edge_length_cv": round(cv, 6),
                "min_node_distance": round(nearest, 6),
                "aspect_ratio": null,
            },
        })
    }

    fn add_2d(&mut self, id: &'static str, options: &dyn Debug, layout: impl Fn() -> Layout2D) {
        let (result, ms) = timed(layout);
        let points = points_2d(&result);
        let mut entry = self.entry(&points, options, (result.iterations, result.converged), ms);
        let metrics = layout_metrics(self.net, &result);
        // The exporter's dimension-free metrics must agree with the library in 2D.
        let own = spatial_metrics(self.net, &points);
        let library = [
            metrics.normalized_stress,
            metrics.edge_length_mean,
            metrics.edge_length_cv,
            metrics.min_node_distance,
        ];
        for (x, y) in own.iter().zip(library) {
            assert!(
                (x - y).abs() <= 1e-9 * (1.0 + y.abs()),
                "{id}: {own:?} {library:?}"
            );
        }
        entry["metrics"]["edge_crossings"] = json!(metrics.edge_crossings);
        // A layout on a line has no finite aspect ratio.
        entry["metrics"]["aspect_ratio"] = json!(round(metrics.aspect_ratio, 6));
        self.layouts.insert(id, entry);
    }

    fn add_3d(&mut self, id: &'static str, options: &dyn Debug, layout: impl Fn() -> Layout3D) {
        let (result, ms) = timed(layout);
        let state = (result.iterations, result.converged);
        let entry = self.entry(&points_3d(&result), options, state, ms);
        self.layouts.insert(id, entry);
    }
}

/// Run all 24 algorithms. `groups` feeds the multipartite columns.
fn layouts(net: &Network, groups: &[usize], root: u32) -> BTreeMap<&'static str, Value> {
    let degree: Vec<f64> = net.degree().into_iter().map(f64::from).collect();
    let mut run = Run {
        net,
        layouts: BTreeMap::new(),
    };

    let o = ForceAtlas2Options::default();
    run.add_2d("force_atlas2", &o, || force_atlas2(net, o));
    run.add_3d("force_atlas2_3d", &o, || force_atlas2_3d(net, o));
    let o = FruchtermanReingoldOptions::default();
    run.add_2d("fruchterman_reingold", &o, || fruchterman_reingold(net, o));
    run.add_3d("fruchterman_reingold_3d", &o, || {
        fruchterman_reingold_3d(net, o)
    });
    let o = MultilevelOptions::default();
    run.add_2d("multilevel", &o, || multilevel_layout(net, o));
    let o = StressSgdOptions::default();
    run.add_2d("stress_sgd", &o, || stress_sgd(net, o));
    run.add_3d("stress_sgd_3d", &o, || stress_sgd_3d(net, o));
    let o = PivotMdsOptions::default();
    run.add_2d("pivot_mds", &o, || pivot_mds(net, o));
    run.add_3d("pivot_mds_3d", &o, || pivot_mds_3d(net, o));
    let o = SpectralOptions::default();
    run.add_2d("spectral", &o, || spectral_layout_2d(net, o));
    run.add_3d("spectral_3d", &o, || spectral_layout_3d(net, o));
    let o = CommunityLayoutOptions::default();
    run.add_2d("community", &o, || community_layout(net, o));
    let o = CommunityRingOptions::default();
    run.add_2d("community_ring", &o, || community_ring_layout(net, o));
    let o = CircularOrder::Spectral;
    run.add_2d("circular", &o, || circular_layout(net, o));
    run.add_2d("arc", &o, || arc_layout(net, o));
    let o = CircularOrder::Degree;
    run.add_2d("spiral", &o, || spiral_layout(net, o));
    let o = ConcentricOptions::default();
    run.add_2d("concentric", &("scores: degree", o), || {
        concentric_layout(net, &degree, o)
    });
    let o = OnionShellOptions::default();
    run.add_2d("onion_shell", &o, || onion_shell_layout(net, o));
    run.add_2d("hive_plot", &("axes: automatic", "scores: degree"), || {
        hive_plot_layout(net, None, &degree)
    });
    run.add_2d("radial_tree", &("root", root), || {
        radial_tree_layout(net, root)
    });
    run.add_2d("hyperbolic_poincare", &("root", root), || {
        hyperbolic_poincare_layout(net, root)
    });
    let o = MultipartiteOptions::default();
    run.add_2d("bipartite", &o, || bipartite_layout(net, o));
    run.add_2d("multipartite", &o, || multipartite_layout(net, groups, o));

    let o = SugiyamaOptions::default();
    let layered = || sugiyama_layout(net.node_count(), net.endpoints(), o);
    run.add_2d("sugiyama", &o, || layered().layout);
    let detail = layered();
    let entry = run.layouts.get_mut("sugiyama").expect("inserted above");
    let (_, center, scale) = normalize(&points_2d(&detail.layout));
    entry["layers"] = json!(detail.layers);
    entry["layered_crossings"] = json!(detail.crossings);
    entry["edge_routes"] = detail
        .edge_routes
        .iter()
        .map(|route| {
            let points = route.iter().map(|p| place(&[p.x, p.y], &center, scale));
            json!(points.collect::<Vec<_>>())
        })
        .collect();

    assert_eq!(run.layouts.len(), ALGORITHMS.len());
    assert!(ALGORITHMS.iter().all(|a| run.layouts.contains_key(a.0)));
    run.layouts
}

struct Case {
    id: &'static str,
    name: &'static str,
    description: &'static str,
    source: &'static str,
    net: Network,
    labels: Option<Vec<&'static str>>,
    /// Known or planted groups with their meaning.
    groups: Option<(&'static str, Vec<u32>)>,
    /// Trophic levels. Present only when edges are arcs from first to second endpoint.
    trophic: Option<Vec<f64>>,
}

impl Case {
    fn new(
        id: &'static str,
        name: &'static str,
        description: &'static str,
        source: &'static str,
        net: Network,
    ) -> Self {
        Self {
            id,
            name,
            description,
            source,
            net,
            labels: None,
            groups: None,
            trophic: None,
        }
    }

    fn export(&self) -> Result<Value, Failure> {
        let g = &self.net;
        let partition = leiden(g);
        let degree = g.degree();
        let max_degree = f64::from(degree.iter().copied().max().unwrap_or(1).max(1));
        // The largest eigenvalue never exceeds the largest degree, so Katz converges.
        let katz_alpha = round(0.8 / max_degree, 6);
        let onion = g.onion_decomposition();
        let closeness = g.closeness();
        let root = rank(&closeness)?[0];
        let groups: Vec<usize> = match (&self.trophic, &self.groups) {
            (Some(_), Some((_, layers))) => layers.iter().map(|&x| x as usize).collect(),
            _ => partition.membership.iter().map(|&x| x as usize).collect(),
        };
        let hops = hop_summary(g).ok();
        let mut entry = json!({
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "source": self.source,
            "directed": self.trophic.is_some(),
            "node_count": g.node_count(),
            "edge_count": g.edge_count(),
            "labels": self.labels,
            "edges": g.endpoints(),
            "metrics": {
                "density": round(density(g), 9),
                "average_clustering": round(average_clustering(g), 9),
                "transitivity": round(transitivity(g), 9),
                "components": connected_components(g).len(),
                "diameter": hops.map(|h| h.diameter),
                "average_path_length": hops.map(|h| round(h.average_path_length, 9)),
                "max_core": onion.max_core,
            },
            "node_scores": {
                "degree": degree,
                "degree_centrality": scores(g.degree_centrality()),
                "closeness": scores(closeness),
                "harmonic": scores(g.harmonic_hops()),
                "betweenness": optional(g.betweenness_hops()),
                "eigenvector": optional(g.eigenvector_with(20_000, 1e-10)),
                "pagerank": optional(g.pagerank_with(0.85, 1_000, 1e-10)),
                "katz": optional(g.katz_by(|()| 1.0, katz_alpha, 1.0, 1_000, 1e-10)),
                "current_flow_closeness": optional(g.current_flow_closeness()),
                "current_flow_betweenness": optional(g.current_flow_betweenness()),
                "clustering": scores(clustering(g)),
                "core_number": onion.core,
                "onion_layer": onion.layer,
            },
            "score_parameters": {
                "pagerank_alpha": 0.85,
                "katz_alpha": katz_alpha,
                "ollivier_ricci_alpha": 0.5,
            },
            "edge_scores": {
                "betweenness": optional(g.edge_betweenness_hops()),
                "forman_ricci": scores(g.forman_ricci()),
                "ollivier_ricci": optional(g.ollivier_ricci(0.5)),
            },
            "communities": {
                "algorithm": "leiden",
                "resolution": 1.0,
                "seed": LEIDEN_SEED,
                "count": partition.community_count,
                "modularity": round(modularity(g, &partition.membership, 1.0)?, 9),
                "membership": partition.membership,
            },
            "known_groups": null,
            "layout_root": root,
            "layouts": layouts(g, &groups, root),
        });
        if let Some((meaning, membership)) = &self.groups {
            entry["known_groups"] = json!({
                "meaning": meaning,
                "membership": membership,
                "modularity": round(modularity(g, membership, 1.0)?, 9),
            });
        }
        if let Some(levels) = &self.trophic {
            entry["node_scores"]["trophic_level"] = scores(levels.iter().copied());
        }
        Ok(entry)
    }
}

fn cases() -> Result<Vec<Case>, Failure> {
    let mut karate = Case::new(
        "karate_club",
        "Zachary's karate club",
        "Ties outside the club among 34 members, recorded before the club split in two.",
        "W. W. Zachary (1977), Journal of Anthropological Research 33, 452-473",
        datasets::karate_club(),
    );
    karate.groups = Some((
        "faction joined after the split",
        datasets::karate_club_factions(),
    ));

    let families = datasets::florentine_families();
    let mut florentine = Case::new(
        "florentine_families",
        "Florentine families",
        "Marriage ties among 15 Renaissance Florentine families.",
        "R. L. Breiger and P. E. Pattison (1986), Social Networks 8, 215-256",
        Network::from_edges(15, families.endpoints().iter().copied())?,
    );
    florentine.labels = Some(families.nodes().to_vec());

    let (net, blocks) = stochastic_block_model(&[24; 4], 0.3, 0.015, 42)?;
    let mut modular = Case::new(
        "modular_sbm",
        "Modular block model",
        "Four planted blocks of 24 nodes with dense ties inside and sparse ties between.",
        "stochastic_block_model(sizes=[24, 24, 24, 24], p_in=0.3, p_out=0.015, seed=42)",
        net,
    );
    modular.groups = Some(("planted block", blocks));

    let layers = [5_u32, 9, 12, 9, 5];
    let model = DiGenerator::LayeredDag {
        layers: layers.to_vec(),
        p: 0.24,
    };
    let dag = networky::directed::generate_directed(model, 2)?;
    let membership = layers
        .iter()
        .enumerate()
        .flat_map(|(layer, &size)| vec![layer as u32; size as usize])
        .collect();
    let mut layered = Case::new(
        "layered_dag",
        "Layered DAG",
        "A directed acyclic network whose arcs run between consecutive layers.",
        "generate_directed(LayeredDag(layers=[5, 9, 12, 9, 5], p=0.24), seed=2)",
        dag.to_undirected(),
    );
    // Arcs ascend, so the undirected projection keeps their order and orientation.
    assert_eq!(layered.net.endpoints(), dag.endpoints());
    layered.groups = Some(("generator layer", membership));
    layered.trophic = Some(dag.trophic_levels()?);

    Ok(vec![
        karate,
        florentine,
        modular,
        Case::new(
            "watts_strogatz",
            "Watts-Strogatz small world",
            "A ring lattice with a few rewired shortcuts.",
            "watts_strogatz(nodes=100, degree=6, p=0.08, seed=42)",
            watts_strogatz(100, 6, 0.08, 42)?,
        ),
        Case::new(
            "barabasi_albert",
            "Barabasi-Albert scale free",
            "Growth by preferential attachment, which produces hubs.",
            "barabasi_albert(nodes=100, links=2, seed=42)",
            barabasi_albert(100, 2, 42)?,
        ),
        Case::new(
            "erdos_renyi",
            "Erdos-Renyi random graph",
            "Every pair is linked independently with the same probability.",
            "erdos_renyi(nodes=100, p=0.045, seed=42)",
            erdos_renyi(100, 0.045, 42)?,
        ),
        Case::new(
            "lattice",
            "Square lattice",
            "A 10 by 10 grid with links between orthogonal neighbours.",
            "generate(100, Lattice)",
            generate(100, Generator::Lattice)?,
        ),
        Case::new(
            "binary_tree",
            "Binary tree",
            "A complete binary tree with six levels.",
            "generate(63, BinaryTree)",
            generators::generate(63, Generator::BinaryTree)?,
        ),
        layered,
    ])
}

fn hypergraph<N, E>(
    (id, name, description, source): (&str, &str, &str, &str),
    hg: &Hypergraph<N, E>,
    labels: Value,
    edge_labels: Value,
) -> Result<Value, Failure> {
    let summary = hyper_summary(hg);
    // The strict objective counts only hyperedges that stay whole. It recovers the
    // planted groups, while the linear default prefers finer splits.
    let options = HyperCommunityOptions {
        mode: HyperModularityMode::Strict,
        ..Default::default()
    };
    let partition = hyper_communities(hg, options);
    let coupled = nonlinear_centrality(
        hg,
        NonlinearRegime::LogExp { alpha: 0.5 },
        NonlinearOptions::default(),
    )?;
    // Laying out nodes and hyperedges together keeps each hull near its own members.
    let incidence = hg.bipartite_incidence_graph();
    let (layout, runtime_ms) = timed(|| stress_sgd(&incidence, StressSgdOptions::default()));
    let (positions, center, scale) = normalize(&points_2d(&layout));
    let (node_positions, edge_positions) = positions.split_at(hg.node_count());
    let clique = hg.weighted_clique_expansion(networky_hyper::CliqueWeightMode::Count);
    let line_graph = |s: usize| {
        let graph = hg.s_line_graph(s);
        json!({ "s": s, "edges": graph.endpoints(), "overlap": graph.edges() })
    };
    // The H-eigenvector measure needs a uniform hypergraph and is null otherwise.
    let tensor = |result: Result<networky_hyper::EigenCentrality, _>| {
        optional(result.map(|centrality| centrality.scores))
    };
    Ok(json!({
        "id": id,
        "name": name,
        "description": description,
        "source": source,
        "node_count": hg.node_count(),
        "hyperedge_count": hg.edge_count(),
        "labels": labels,
        "hyperedge_labels": edge_labels,
        "hyperedges": hg.edge_rows().collect::<Vec<_>>(),
        "metrics": {
            "uniform_order": hg.uniform_order(),
            "mean_edge_size": round(summary.mean_edge_size, 9),
            "max_edge_size": summary.max_edge_size,
            "mean_node_degree": round(summary.mean_node_degree, 9),
            "clustering": round(summary.clustering_coefficient, 9),
            "density": round(summary.density, 9),
        },
        "node_scores": {
            "degree": hg.node_rows().map(<[u32]>::len).collect::<Vec<_>>(),
            "pagerank": optional(hyper_pagerank(hg)),
            "s1_betweenness": scores(node_s_betweenness(hg, 1)),
            "nonlinear": scores(coupled.node_scores),
            "clique_eigenvector": tensor(cec_centrality(hg)),
            "z_eigenvector": tensor(zec_centrality(hg)),
            "h_eigenvector": tensor(hec_centrality(hg)),
        },
        "hyperedge_scores": {
            "size": hg.edge_rows().map(<[u32]>::len).collect::<Vec<_>>(),
            "s1_betweenness": scores(edge_s_betweenness(hg, 1)),
            "nonlinear": scores(coupled.edge_scores),
            "forman_curvature": scores(hyper_forman_curvature(hg)),
        },
        "communities": {
            "algorithm": "hyper_communities",
            "objective": "strict",
            "count": partition.community_count,
            "modularity": round(partition.modularity, 9),
            "membership": partition.membership,
        },
        "clique_expansion": { "edges": clique.endpoints(), "weights": clique.edges() },
        "line_graphs": [line_graph(1), line_graph(2), line_graph(3)],
        "layout": {
            "algorithm": "stress_sgd",
            "graph": "bipartite incidence graph",
            "runtime_ms": runtime_ms,
            "node_positions": node_positions,
            "hyperedge_positions": edge_positions,
            "transform": { "center": scores(center), "scale": round(scale, 9) },
        },
    }))
}

fn main() -> Result<(), Failure> {
    let output = std::env::args().nth(1).map_or_else(
        || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/showcase_graphs.json"),
        PathBuf::from,
    );
    let networks = cases()?
        .iter()
        .map(Case::export)
        .collect::<Result<Vec<_>, _>>()?;

    let women = networky_hyper::datasets::davis_southern_women();
    let planted = generate_hypergraph(
        HyperGenerator::PlantedPartition {
            blocks: 3,
            block_size: 8,
            edge_size: 3,
            m_in: 11,
            m_out: 4,
        },
        42,
    )?;
    let hypergraphs = vec![
        hypergraph(
            (
                "davis_southern_women",
                "Davis Southern Women",
                "Attendance of 18 women at 14 social events. Each event is one hyperedge.",
                "A. Davis, B. B. Gardner and M. R. Gardner (1941), Deep South",
            ),
            &women,
            json!(women.nodes()),
            json!(women.edges()),
        )?,
        hypergraph(
            (
                "planted_triples",
                "Planted triples",
                "A 3-uniform hypergraph with three planted groups of eight nodes.",
                "PlantedPartition(blocks=3, block_size=8, edge_size=3, m_in=11, m_out=4), seed=42",
            ),
            &planted,
            Value::Null,
            Value::Null,
        )?,
    ];

    let algorithms: Vec<Value> = ALGORITHMS
        .iter()
        .map(|(id, name, family, dimensions, basis)| {
            json!({
                "id": id,
                "name": name,
                "family": family,
                "dimensions": dimensions,
                "basis": basis,
            })
        })
        .collect();
    let document = json!({
        "schema_version": "1.0",
        "networky_version": env!("CARGO_PKG_VERSION"),
        "command": "cargo run --release -p networky-layout --example export_showcase",
        "parallel": cfg!(feature = "parallel"),
        "runtime_repeats": REPEATS,
        "algorithms": algorithms,
        "networks": networks,
        "hypergraphs": hypergraphs,
    });
    std::fs::write(&output, serde_json::to_string(&document)? + "\n")?;
    println!("wrote {}", output.display());
    Ok(())
}
