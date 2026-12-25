//! Graph layouts. Each function returns an `(n, 2)` or `(n, 3)` coordinate array.

use crate::convert::{
    Points, check_length, check_node, coordinates, floats, integers, matrix, value_error,
};
use crate::directed::DiNetwork;
use crate::network::Network;
use networky::LeidenOptions;
use networky_layout::{self as nl, Layout2D, Layout3D, Point2};
use pyo3::prelude::*;

type Args<'a, 'py> = &'a Bound<'py, PyAny>;

fn plane(py: Python<'_>, layout: Layout2D) -> PyResult<Points<'_>> {
    matrix(py, layout.as_flat_f64(), 2)
}

fn space(py: Python<'_>, layout: Layout3D) -> PyResult<Points<'_>> {
    matrix(py, layout.as_flat_f64(), 3)
}

fn to_points(values: &[f64]) -> Vec<Point2> {
    let (points, _) = values.as_chunks::<2>();
    points.iter().map(|&[x, y]| Point2::new(x, y)).collect()
}

fn starting_points(initial: Option<Args<'_, '_>>, nodes: usize) -> PyResult<Option<Vec<Point2>>> {
    initial
        .map(|values| coordinates(values, nodes, "initial").map(|v| to_points(&v)))
        .transpose()
}

fn circular_order(order: &str, start: u32, nodes: usize) -> PyResult<nl::CircularOrder> {
    match order {
        "node_id" => Ok(nl::CircularOrder::NodeId),
        "degree" => Ok(nl::CircularOrder::Degree),
        "spectral" => Ok(nl::CircularOrder::Spectral),
        "bfs" => {
            check_root(start, nodes)?;
            Ok(nl::CircularOrder::Bfs { start })
        }
        other => Err(value_error(format!(
            "unknown order {other:?}, expected node_id, degree, spectral or bfs"
        ))),
    }
}

fn check_root(root: u32, nodes: usize) -> PyResult<()> {
    if nodes == 0 {
        Ok(())
    } else {
        check_node(root, nodes)
    }
}

/// ForceAtlas2 in 2D (Jacomy et al. 2014) with Barnes-Hut repulsion.
#[pyfunction]
#[pyo3(signature = (network, *, iterations=200, gravity=1.0, scaling_ratio=2.0, lin_log=false, strong_gravity=false, barnes_hut_theta=0.8, seed=42, initial=None))]
#[allow(clippy::too_many_arguments)]
pub fn force_atlas2<'py>(
    py: Python<'py>,
    network: &Network,
    iterations: usize,
    gravity: f64,
    scaling_ratio: f64,
    lin_log: bool,
    strong_gravity: bool,
    barnes_hut_theta: f64,
    seed: u64,
    initial: Option<Args<'_, 'py>>,
) -> PyResult<Points<'py>> {
    let initial = starting_points(initial, network.net.node_count())?;
    let options = nl::ForceAtlas2Options {
        iterations,
        gravity,
        scaling_ratio,
        lin_log,
        strong_gravity,
        barnes_hut_theta,
        seed,
        initial: initial.as_deref(),
        ..Default::default()
    };
    plane(py, py.detach(|| nl::force_atlas2(&network.net, options)))
}

/// ForceAtlas2 in 3D.
#[pyfunction]
#[pyo3(signature = (network, *, iterations=200, gravity=1.0, scaling_ratio=2.0, lin_log=false, strong_gravity=false, barnes_hut_theta=0.8, seed=42))]
#[allow(clippy::too_many_arguments)]
pub fn force_atlas2_3d<'py>(
    py: Python<'py>,
    network: &Network,
    iterations: usize,
    gravity: f64,
    scaling_ratio: f64,
    lin_log: bool,
    strong_gravity: bool,
    barnes_hut_theta: f64,
    seed: u64,
) -> PyResult<Points<'py>> {
    let options = nl::ForceAtlas2Options {
        iterations,
        gravity,
        scaling_ratio,
        lin_log,
        strong_gravity,
        barnes_hut_theta,
        seed,
        ..Default::default()
    };
    space(py, py.detach(|| nl::force_atlas2_3d(&network.net, options)))
}

/// Fruchterman-Reingold spring layout in 2D.
#[pyfunction]
#[pyo3(signature = (network, *, iterations=100, optimal_distance_scale=1.0, barnes_hut_theta=0.8, component_padding=0.25, seed=42))]
pub fn fruchterman_reingold<'py>(
    py: Python<'py>,
    network: &Network,
    iterations: usize,
    optimal_distance_scale: f64,
    barnes_hut_theta: f64,
    component_padding: f64,
    seed: u64,
) -> PyResult<Points<'py>> {
    let options = nl::FruchtermanReingoldOptions {
        iterations,
        optimal_distance_scale,
        barnes_hut_theta,
        component_padding,
        seed,
        ..Default::default()
    };
    plane(
        py,
        py.detach(|| nl::fruchterman_reingold(&network.net, options)),
    )
}

/// Fruchterman-Reingold spring layout in 3D.
#[pyfunction]
#[pyo3(signature = (network, *, iterations=100, optimal_distance_scale=1.0, barnes_hut_theta=0.8, component_padding=0.25, seed=42))]
pub fn fruchterman_reingold_3d<'py>(
    py: Python<'py>,
    network: &Network,
    iterations: usize,
    optimal_distance_scale: f64,
    barnes_hut_theta: f64,
    component_padding: f64,
    seed: u64,
) -> PyResult<Points<'py>> {
    let options = nl::FruchtermanReingoldOptions {
        iterations,
        optimal_distance_scale,
        barnes_hut_theta,
        component_padding,
        seed,
        ..Default::default()
    };
    space(
        py,
        py.detach(|| nl::fruchterman_reingold_3d(&network.net, options)),
    )
}

/// Coarsen, lay out the coarse network by stress, then refine level by level.
#[pyfunction]
#[pyo3(signature = (network, *, min_coarse_nodes=48, max_levels=14, refine_iterations=45, gravity=0.4, seed=42))]
pub fn multilevel<'py>(
    py: Python<'py>,
    network: &Network,
    min_coarse_nodes: usize,
    max_levels: usize,
    refine_iterations: usize,
    gravity: f64,
    seed: u64,
) -> PyResult<Points<'py>> {
    let options = nl::MultilevelOptions {
        min_coarse_nodes,
        max_levels,
        refine_iterations,
        gravity,
        seed,
        ..Default::default()
    };
    plane(
        py,
        py.detach(|| nl::multilevel_layout(&network.net, options)),
    )
}

/// Stress minimization by stochastic gradient descent in 2D (Zheng et al. 2019).
///
/// Components above `exact_threshold` nodes use `sparse_pivots` landmarks.
#[pyfunction]
#[pyo3(signature = (network, *, iterations=30, eps=0.1, exact_threshold=2000, sparse_pivots=50, component_padding=1.5, seed=42, initial=None))]
#[allow(clippy::too_many_arguments)]
pub fn stress_sgd<'py>(
    py: Python<'py>,
    network: &Network,
    iterations: usize,
    eps: f64,
    exact_threshold: usize,
    sparse_pivots: usize,
    component_padding: f64,
    seed: u64,
    initial: Option<Args<'_, 'py>>,
) -> PyResult<Points<'py>> {
    let initial = starting_points(initial, network.net.node_count())?;
    let options = nl::StressSgdOptions {
        iterations,
        eps,
        exact_threshold,
        sparse_pivots,
        component_padding,
        seed,
        initial: initial.as_deref(),
    };
    plane(py, py.detach(|| nl::stress_sgd(&network.net, options)))
}

/// Stress minimization by stochastic gradient descent in 3D.
#[pyfunction]
#[pyo3(signature = (network, *, iterations=30, eps=0.1, exact_threshold=2000, sparse_pivots=50, component_padding=1.5, seed=42))]
#[allow(clippy::too_many_arguments)]
pub fn stress_sgd_3d<'py>(
    py: Python<'py>,
    network: &Network,
    iterations: usize,
    eps: f64,
    exact_threshold: usize,
    sparse_pivots: usize,
    component_padding: f64,
    seed: u64,
) -> PyResult<Points<'py>> {
    let options = nl::StressSgdOptions {
        iterations,
        eps,
        exact_threshold,
        sparse_pivots,
        component_padding,
        seed,
        initial: None,
    };
    space(py, py.detach(|| nl::stress_sgd_3d(&network.net, options)))
}

/// PivotMDS in 2D (Brandes and Pich 2007).
#[pyfunction]
#[pyo3(signature = (network, *, pivots=50, component_padding=1.5, seed=42))]
pub fn pivot_mds<'py>(
    py: Python<'py>,
    network: &Network,
    pivots: usize,
    component_padding: f64,
    seed: u64,
) -> PyResult<Points<'py>> {
    let options = nl::PivotMdsOptions {
        pivots,
        seed,
        component_padding,
    };
    plane(py, py.detach(|| nl::pivot_mds(&network.net, options)))
}

/// PivotMDS in 3D.
#[pyfunction]
#[pyo3(signature = (network, *, pivots=50, component_padding=1.5, seed=42))]
pub fn pivot_mds_3d<'py>(
    py: Python<'py>,
    network: &Network,
    pivots: usize,
    component_padding: f64,
    seed: u64,
) -> PyResult<Points<'py>> {
    let options = nl::PivotMdsOptions {
        pivots,
        seed,
        component_padding,
    };
    space(py, py.detach(|| nl::pivot_mds_3d(&network.net, options)))
}

/// Normalized Laplacian eigenvector layout in 2D.
#[pyfunction]
#[pyo3(signature = (network, *, max_iterations=400, component_padding=0.5, seed=42))]
pub fn spectral<'py>(
    py: Python<'py>,
    network: &Network,
    max_iterations: usize,
    component_padding: f64,
    seed: u64,
) -> PyResult<Points<'py>> {
    let options = nl::SpectralOptions {
        max_iterations,
        component_padding,
        seed,
        ..Default::default()
    };
    plane(
        py,
        py.detach(|| nl::spectral_layout_2d(&network.net, options)),
    )
}

/// Normalized Laplacian eigenvector layout in 3D.
#[pyfunction]
#[pyo3(signature = (network, *, max_iterations=400, component_padding=0.5, seed=42))]
pub fn spectral_3d<'py>(
    py: Python<'py>,
    network: &Network,
    max_iterations: usize,
    component_padding: f64,
    seed: u64,
) -> PyResult<Points<'py>> {
    let options = nl::SpectralOptions {
        max_iterations,
        component_padding,
        seed,
        ..Default::default()
    };
    space(
        py,
        py.detach(|| nl::spectral_layout_3d(&network.net, options)),
    )
}

/// Place Leiden communities first, then the nodes inside them.
#[pyfunction]
#[pyo3(signature = (network, *, resolution=1.0, polish_iterations=40, community_padding=1.5, seed=42))]
pub fn community<'py>(
    py: Python<'py>,
    network: &Network,
    resolution: f64,
    polish_iterations: usize,
    community_padding: f64,
    seed: u64,
) -> PyResult<Points<'py>> {
    if !(resolution.is_finite() && resolution >= 0.0) {
        return Err(value_error("resolution must be finite and not negative"));
    }
    let options = nl::CommunityLayoutOptions {
        leiden: LeidenOptions {
            resolution,
            ..Default::default()
        },
        polish_iterations,
        community_padding,
        seed,
    };
    plane(
        py,
        py.detach(|| nl::community_layout(&network.net, options)),
    )
}

/// Leiden communities as arcs of one circle.
#[pyfunction]
#[pyo3(signature = (network, *, total_gap_fraction=0.14, radius=1.0))]
pub fn community_ring<'py>(
    py: Python<'py>,
    network: &Network,
    total_gap_fraction: f64,
    radius: f64,
) -> PyResult<Points<'py>> {
    let options = nl::CommunityRingOptions {
        total_gap_fraction,
        radius,
    };
    plane(
        py,
        py.detach(|| nl::community_ring_layout(&network.net, options)),
    )
}

/// Nodes on a circle, ordered by `"node_id"`, `"degree"`, `"spectral"` or `"bfs"`.
/// `start` is the first node of a `"bfs"` order.
#[pyfunction]
#[pyo3(signature = (network, *, order="node_id", start=0))]
pub fn circular<'py>(
    py: Python<'py>,
    network: &Network,
    order: &str,
    start: u32,
) -> PyResult<Points<'py>> {
    let order = circular_order(order, start, network.net.node_count())?;
    plane(py, py.detach(|| nl::circular_layout(&network.net, order)))
}

/// Nodes on a spiral. See `circular` for `order` and `start`.
#[pyfunction]
#[pyo3(signature = (network, *, order="node_id", start=0))]
pub fn spiral<'py>(
    py: Python<'py>,
    network: &Network,
    order: &str,
    start: u32,
) -> PyResult<Points<'py>> {
    let order = circular_order(order, start, network.net.node_count())?;
    plane(py, py.detach(|| nl::spiral_layout(&network.net, order)))
}

/// Nodes on a line, for arc diagrams. See `circular` for `order` and `start`.
#[pyfunction]
#[pyo3(signature = (network, *, order="node_id", start=0))]
pub fn arc<'py>(
    py: Python<'py>,
    network: &Network,
    order: &str,
    start: u32,
) -> PyResult<Points<'py>> {
    let order = circular_order(order, start, network.net.node_count())?;
    plane(py, py.detach(|| nl::arc_layout(&network.net, order)))
}

/// Concentric rings with the highest scores in the middle.
#[pyfunction]
#[pyo3(signature = (network, scores, *, rings=6, inner_radius=0.45, ring_spacing=0.55))]
pub fn concentric<'py>(
    py: Python<'py>,
    network: &Network,
    scores: Args<'_, 'py>,
    rings: usize,
    inner_radius: f64,
    ring_spacing: f64,
) -> PyResult<Points<'py>> {
    let scores = floats(scores, network.net.node_count(), "scores")?;
    let options = nl::ConcentricOptions {
        rings,
        inner_radius,
        ring_spacing,
    };
    plane(
        py,
        py.detach(|| nl::concentric_layout(&network.net, &scores, options)),
    )
}

/// Rings of k-core and onion layers with the densest core in the middle.
#[pyfunction]
#[pyo3(signature = (network, *, inner_radius=0.8, ring_spacing=1.0, order_by_inner_neighbors=true))]
pub fn onion_shell<'py>(
    py: Python<'py>,
    network: &Network,
    inner_radius: f64,
    ring_spacing: f64,
    order_by_inner_neighbors: bool,
) -> PyResult<Points<'py>> {
    let options = nl::OnionShellOptions {
        inner_radius,
        ring_spacing,
        order_by_inner_neighbors,
    };
    plane(
        py,
        py.detach(|| nl::onion_shell_layout(&network.net, options)),
    )
}

/// Three-axis hive plot. `scores` order the nodes along an axis. `axes` assigns each node
/// to axis 0, 1 or 2 and is chosen automatically if omitted.
#[pyfunction]
#[pyo3(signature = (network, scores, *, axes=None))]
pub fn hive_plot<'py>(
    py: Python<'py>,
    network: &Network,
    scores: Args<'_, 'py>,
    axes: Option<Args<'_, 'py>>,
) -> PyResult<Points<'py>> {
    let nodes = network.net.node_count();
    let scores = floats(scores, nodes, "scores")?;
    let axes = axes
        .map(|values| groups(values, nodes, "axes"))
        .transpose()?;
    if axes.iter().flatten().any(|&axis| axis > 2) {
        return Err(value_error("axes must be 0, 1 or 2"));
    }
    plane(
        py,
        py.detach(|| nl::hive_plot_layout(&network.net, axes.as_deref(), &scores)),
    )
}

/// Breadth-first tree in concentric levels around `root`.
#[pyfunction]
#[pyo3(signature = (network, root=0))]
pub fn radial_tree<'py>(py: Python<'py>, network: &Network, root: u32) -> PyResult<Points<'py>> {
    check_root(root, network.net.node_count())?;
    plane(py, py.detach(|| nl::radial_tree_layout(&network.net, root)))
}

/// Breadth-first tree around `root` embedded in the Poincare disk.
#[pyfunction]
#[pyo3(signature = (network, root=0))]
pub fn hyperbolic_poincare<'py>(
    py: Python<'py>,
    network: &Network,
    root: u32,
) -> PyResult<Points<'py>> {
    check_root(root, network.net.node_count())?;
    plane(
        py,
        py.detach(|| nl::hyperbolic_poincare_layout(&network.net, root)),
    )
}

/// The two sides of a bipartite network in two columns. Other networks are split by
/// Leiden community parity.
#[pyfunction]
#[pyo3(signature = (network, *, column_spacing=2.2, node_spacing=1.0, sweeps=14))]
pub fn bipartite<'py>(
    py: Python<'py>,
    network: &Network,
    column_spacing: f64,
    node_spacing: f64,
    sweeps: usize,
) -> PyResult<Points<'py>> {
    let options = nl::MultipartiteOptions {
        column_spacing,
        node_spacing,
        sweeps,
    };
    plane(
        py,
        py.detach(|| nl::bipartite_layout(&network.net, options)),
    )
}

fn groups(values: Args<'_, '_>, nodes: usize, name: &str) -> PyResult<Vec<usize>> {
    let values = integers(values, name)?;
    check_length(values.len(), nodes, name)?;
    Ok(values.into_iter().map(|x| x as usize).collect())
}

/// One column per group, with barycenter sweeps to reduce crossings.
#[pyfunction]
#[pyo3(signature = (network, membership, *, column_spacing=2.2, node_spacing=1.0, sweeps=14))]
pub fn multipartite<'py>(
    py: Python<'py>,
    network: &Network,
    membership: Args<'_, 'py>,
    column_spacing: f64,
    node_spacing: f64,
    sweeps: usize,
) -> PyResult<Points<'py>> {
    let nodes = network.net.node_count();
    let membership = groups(membership, nodes, "membership")?;
    // Columns are allocated up to the largest group number.
    if membership.iter().any(|&group| group >= nodes) {
        return Err(value_error("membership must be below node_count"));
    }
    let options = nl::MultipartiteOptions {
        column_spacing,
        node_spacing,
        sweeps,
    };
    plane(
        py,
        py.detach(|| nl::multipartite_layout(&network.net, &membership, options)),
    )
}

/// Layered drawing of a directed network.
#[pyclass(frozen, module = "networky.layout")]
pub struct SugiyamaLayout {
    inner: nl::SugiyamaLayout,
}

#[pymethods]
impl SugiyamaLayout {
    /// Node coordinates as an `(n, 2)` array.
    #[getter]
    fn positions<'py>(&self, py: Python<'py>) -> PyResult<Points<'py>> {
        matrix(py, self.inner.layout.as_flat_f64(), 2)
    }

    /// Layer of each node.
    #[getter]
    fn layers(&self) -> Vec<usize> {
        self.inner.layers.clone()
    }

    /// Polyline of each edge as a `(k, 2)` array, in edge order.
    #[getter]
    fn edge_routes<'py>(&self, py: Python<'py>) -> PyResult<Vec<Points<'py>>> {
        self.inner
            .edge_routes
            .iter()
            .map(|route| matrix(py, route.iter().flat_map(|p| [p.x, p.y]).collect(), 2))
            .collect()
    }

    /// Indices of edges reversed to break cycles.
    #[getter]
    fn reversed_edges(&self) -> Vec<usize> {
        self.inner.reversed_edges.clone()
    }

    /// Crossings between adjacent layers.
    #[getter]
    fn crossings(&self) -> usize {
        self.inner.crossings
    }

    fn __repr__(&self) -> String {
        let layers = self.inner.layers.iter().max().map_or(0, |last| last + 1);
        format!(
            "SugiyamaLayout(layers={layers}, crossings={})",
            self.inner.crossings
        )
    }
}

/// Sugiyama layered layout. `max_width` bounds the nodes per layer (Coffman-Graham).
#[pyfunction]
#[pyo3(signature = (network, *, layer_spacing=1.5, node_spacing=1.0, crossing_sweeps=24, max_width=None, top_to_bottom=true))]
pub fn sugiyama(
    py: Python<'_>,
    network: &DiNetwork,
    layer_spacing: f64,
    node_spacing: f64,
    crossing_sweeps: usize,
    max_width: Option<usize>,
    top_to_bottom: bool,
) -> PyResult<SugiyamaLayout> {
    let layer_assignment = match max_width {
        None => nl::LayerAssignment::LongestPath,
        Some(0) => return Err(value_error("max_width must be positive")),
        Some(max_width) => nl::LayerAssignment::CoffmanGraham { max_width },
    };
    let options = nl::SugiyamaOptions {
        layer_spacing,
        node_spacing,
        crossing_sweeps,
        layer_assignment,
        top_to_bottom,
        ..Default::default()
    };
    let inner = py.detach(|| nl::sugiyama_layout_directed(&network.net, options));
    Ok(SugiyamaLayout { inner })
}

/// Quality of a 2D layout.
#[pyclass(frozen, get_all, module = "networky.layout")]
pub struct LayoutMetrics {
    /// Normalized stress in `[0, 1]`. Lower is better.
    normalized_stress: f64,
    edge_length_mean: f64,
    /// Standard deviation of edge length divided by its mean.
    edge_length_cv: f64,
    /// Proper crossings between edges without a shared node.
    edge_crossings: usize,
    min_node_distance: f64,
    /// Longer side of the bounding box divided by the shorter.
    aspect_ratio: f64,
}

#[pymethods]
impl LayoutMetrics {
    fn __repr__(&self) -> String {
        format!(
            "LayoutMetrics(normalized_stress={:.6}, edge_crossings={}, edge_length_cv={:.6})",
            self.normalized_stress, self.edge_crossings, self.edge_length_cv
        )
    }
}

/// Measure the quality of an `(n, 2)` layout.
#[pyfunction]
pub fn layout_metrics(
    py: Python<'_>,
    network: &Network,
    positions: Args<'_, '_>,
) -> PyResult<LayoutMetrics> {
    let layout = Layout2D {
        coords: to_points(&coordinates(
            positions,
            network.net.node_count(),
            "positions",
        )?),
        iterations: 0,
        converged: true,
    };
    let found = py.detach(|| nl::layout_metrics(&network.net, &layout));
    Ok(LayoutMetrics {
        normalized_stress: found.normalized_stress,
        edge_length_mean: found.edge_length_mean,
        edge_length_cv: found.edge_length_cv,
        edge_crossings: found.edge_crossings,
        min_node_distance: found.min_node_distance,
        aspect_ratio: found.aspect_ratio,
    })
}

/// Copy of an `(n, 2)` layout with overlapping discs pushed apart.
#[pyfunction]
#[pyo3(signature = (positions, radii, *, padding=0.0, max_iter=100))]
pub fn remove_overlaps<'py>(
    py: Python<'py>,
    positions: Args<'_, 'py>,
    radii: Args<'_, 'py>,
    padding: f64,
    max_iter: usize,
) -> PyResult<Points<'py>> {
    let nodes = positions.len()?;
    let mut points = to_points(&coordinates(positions, nodes, "positions")?);
    let radii = floats(radii, nodes, "radii")?;
    if radii.iter().any(|&r| r < 0.0) {
        return Err(value_error("radii must not be negative"));
    }
    py.detach(|| nl::remove_overlaps(&mut points, &radii, padding, max_iter));
    matrix(py, points.iter().flat_map(|p| [p.x, p.y]).collect(), 2)
}
