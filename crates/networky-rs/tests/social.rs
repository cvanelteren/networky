use networky::{
    Centrality, Error, Network, bonacich_power, constraint, constraint_by, effective_size,
    effective_size_by,
};

fn assert_close(actual: &[f64], expected: &[f64], tol: f64) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= tol,
            "node {i}: actual={a:.16e}, expected={e:.16e}, diff={:.3e} > tol={tol:.3e}",
            (a - e).abs()
        );
    }
}

fn star_graph(leaves: u32) -> Network {
    Network::from_edges(leaves + 1, (1..=leaves).map(|i| (0, i))).unwrap()
}

fn path_graph(n: u32) -> Network {
    Network::from_edges(n, (0..n.saturating_sub(1)).map(|i| (i, i + 1))).unwrap()
}

fn complete_graph(n: u32) -> Network {
    let mut edges = Vec::new();
    for u in 0..n {
        for v in (u + 1)..n {
            edges.push((u, v));
        }
    }
    Network::from_edges(n, edges).unwrap()
}

fn barbell_graph(k: u32) -> Network {
    let mut edges = Vec::new();
    for u in 0..k {
        for v in (u + 1)..k {
            edges.push((u, v));
        }
    }
    for u in k..(2 * k) {
        for v in (u + 1)..(2 * k) {
            edges.push((u, v));
        }
    }
    edges.push((k - 1, k));
    Network::from_edges(2 * k, edges).unwrap()
}

fn karate_club() -> Network {
    Network::from_edges(
        34,
        [
            (0, 1),
            (0, 2),
            (0, 3),
            (0, 4),
            (0, 5),
            (0, 6),
            (0, 7),
            (0, 8),
            (0, 10),
            (0, 11),
            (0, 12),
            (0, 13),
            (0, 17),
            (0, 19),
            (0, 21),
            (0, 31),
            (1, 2),
            (1, 3),
            (1, 7),
            (1, 13),
            (1, 17),
            (1, 19),
            (1, 21),
            (1, 30),
            (2, 3),
            (2, 7),
            (2, 8),
            (2, 9),
            (2, 13),
            (2, 27),
            (2, 28),
            (2, 32),
            (3, 7),
            (3, 12),
            (3, 13),
            (4, 6),
            (4, 10),
            (5, 6),
            (5, 10),
            (5, 16),
            (6, 16),
            (8, 30),
            (8, 32),
            (8, 33),
            (9, 33),
            (13, 33),
            (14, 32),
            (14, 33),
            (15, 32),
            (15, 33),
            (18, 32),
            (18, 33),
            (19, 33),
            (20, 32),
            (20, 33),
            (22, 32),
            (22, 33),
            (23, 25),
            (23, 27),
            (23, 29),
            (23, 32),
            (23, 33),
            (24, 25),
            (24, 27),
            (24, 31),
            (25, 31),
            (26, 29),
            (26, 33),
            (27, 33),
            (28, 31),
            (28, 33),
            (29, 32),
            (29, 33),
            (30, 32),
            (30, 33),
            (31, 32),
            (31, 33),
            (32, 33),
        ],
    )
    .unwrap()
}

fn karate_club_weighted() -> Network<(), f64> {
    Network::from_parts(
        vec![(); 34],
        [
            (0, 1, 4.0),
            (0, 2, 5.0),
            (0, 3, 3.0),
            (0, 4, 3.0),
            (0, 5, 3.0),
            (0, 6, 3.0),
            (0, 7, 2.0),
            (0, 8, 2.0),
            (0, 10, 2.0),
            (0, 11, 3.0),
            (0, 12, 1.0),
            (0, 13, 3.0),
            (0, 17, 2.0),
            (0, 19, 2.0),
            (0, 21, 2.0),
            (0, 31, 2.0),
            (1, 2, 6.0),
            (1, 3, 3.0),
            (1, 7, 4.0),
            (1, 13, 5.0),
            (1, 17, 1.0),
            (1, 19, 2.0),
            (1, 21, 2.0),
            (1, 30, 2.0),
            (2, 3, 3.0),
            (2, 7, 4.0),
            (2, 8, 5.0),
            (2, 9, 1.0),
            (2, 13, 3.0),
            (2, 27, 2.0),
            (2, 28, 2.0),
            (2, 32, 2.0),
            (3, 7, 3.0),
            (3, 12, 3.0),
            (3, 13, 3.0),
            (4, 6, 2.0),
            (4, 10, 3.0),
            (5, 6, 5.0),
            (5, 10, 3.0),
            (5, 16, 3.0),
            (6, 16, 3.0),
            (8, 30, 3.0),
            (8, 32, 3.0),
            (8, 33, 4.0),
            (9, 33, 2.0),
            (13, 33, 3.0),
            (14, 32, 3.0),
            (14, 33, 2.0),
            (15, 32, 3.0),
            (15, 33, 4.0),
            (18, 32, 1.0),
            (18, 33, 2.0),
            (19, 33, 1.0),
            (20, 32, 3.0),
            (20, 33, 1.0),
            (22, 32, 2.0),
            (22, 33, 3.0),
            (23, 25, 5.0),
            (23, 27, 4.0),
            (23, 29, 3.0),
            (23, 32, 5.0),
            (23, 33, 4.0),
            (24, 25, 2.0),
            (24, 27, 3.0),
            (24, 31, 2.0),
            (25, 31, 7.0),
            (26, 29, 4.0),
            (26, 33, 2.0),
            (27, 33, 4.0),
            (28, 31, 2.0),
            (28, 33, 2.0),
            (29, 32, 4.0),
            (29, 33, 2.0),
            (30, 32, 3.0),
            (30, 33, 3.0),
            (31, 32, 4.0),
            (31, 33, 4.0),
            (32, 33, 5.0),
        ],
    )
    .unwrap()
}

/// Verify that `c` satisfies `(I - beta * A) c = alpha * (A * 1)` and `sum(c_i^2) == n`.
fn assert_bonacich_linear_system<N, E>(g: &Network<N, E>, beta: f64, c: &[f64], tol: f64) {
    let n = g.node_count();
    assert_eq!(c.len(), n);
    let norm_sq: f64 = c.iter().map(|v| v * v).sum();
    assert!(
        (norm_sq - n as f64).abs() <= tol,
        "sum(c_i^2) = {norm_sq:.16e}, expected {n}"
    );

    // Compute lhs = (I - beta * A) c and rhs = A * 1 (degrees).
    let mut lhs = vec![0.0; n];
    let mut deg = vec![0.0; n];
    for (u, row) in g.rows().enumerate() {
        deg[u] = row.len() as f64;
        let ac: f64 = row.iter().map(|l| c[l.node as usize]).sum();
        lhs[u] = c[u] - beta * ac;
    }

    // Estimate positive scaling factor alpha = (lhs . deg) / (deg . deg).
    let dot_ld: f64 = lhs.iter().zip(&deg).map(|(a, b)| a * b).sum();
    let dot_dd: f64 = deg.iter().map(|d| d * d).sum();
    let alpha = dot_ld / dot_dd;
    assert!(alpha > 0.0, "expected positive alpha, got {alpha}");

    for u in 0..n {
        let resid = (lhs[u] - alpha * deg[u]).abs();
        assert!(
            resid <= tol,
            "node {u}: residual {resid:.3e} > tol {tol:.3e} (lhs={}, alpha*deg={})",
            lhs[u],
            alpha * deg[u]
        );
    }
}

#[test]
fn bonacich_power_positive_and_negative_beta_linear_system_and_reversals() {
    let star = star_graph(4);
    let p5 = path_graph(5);
    let bb = barbell_graph(4);

    for (name, g) in [("star", &star), ("p5", &p5), ("barbell", &bb)] {
        for beta in [0.1, -0.1, 0.0] {
            let c = g.bonacich_power(beta, 1_000, 1e-13).unwrap_or_else(|e| {
                panic!("{name} beta={beta} failed: {e}");
            });
            assert_bonacich_linear_system(g, beta, &c, 1e-11);
        }
    }

    // Star K_{1, 4}: negative beta increases hub power relative to positive beta.
    let star_pos = bonacich_power(&star, 0.1, 1_000, 1e-13).unwrap();
    let star_neg = bonacich_power(&star, -0.1, 1_000, 1e-13).unwrap();
    assert!(star_neg[0] > star_pos[0]);
    assert!(star_neg[1] < star_pos[1]);
    assert_close(
        &star_pos,
        &[
            1.886484436567597,
            0.600245047998781,
            0.600245047998781,
            0.600245047998781,
            0.600245047998781,
        ],
        1e-12,
    );
    assert_close(
        &star_neg,
        &[
            2.121320343559643,
            0.353553390593274,
            0.353553390593274,
            0.353553390593274,
            0.353553390593274,
        ],
        1e-12,
    );

    // 5-node path 0-1-2-3-4:
    // Positive beta: central node 2 beats nodes 1 and 3.
    // Negative beta: nodes 1 and 3 (connected to dependent leaves 0 and 4) beat node 2!
    let p5_pos = bonacich_power(&p5, 0.1, 1_000, 1e-13).unwrap();
    let p5_neg = bonacich_power(&p5, -0.1, 1_000, 1e-13).unwrap();
    assert!(p5_pos[2] > p5_pos[1]);
    assert!(p5_neg[1] > p5_neg[2] && p5_neg[3] > p5_neg[2]);
    assert_close(
        &p5_pos,
        &[
            0.612053740677751,
            1.173103002965689,
            1.224107481355502,
            1.173103002965689,
            0.612053740677751,
        ],
        1e-12,
    );
    assert_close(
        &p5_neg,
        &[
            0.576749800728472,
            1.225593326548004,
            1.153499601456945,
            1.225593326548004,
            0.576749800728472,
        ],
        1e-12,
    );

    // Karate Club with |beta| = 0.1 < 1 / lambda_1 (~0.1487).
    let kc = karate_club();
    for beta in [0.1, -0.1] {
        let c = bonacich_power(&kc, beta, 2_000, 1e-13).unwrap();
        assert_bonacich_linear_system(&kc, beta, &c, 1e-11);
    }
}

#[test]
fn bonacich_power_edge_cases_and_errors() {
    let empty = Network::from_edges(0, []).unwrap();
    assert_eq!(bonacich_power(&empty, 0.1, 100, 1e-6).unwrap(), Vec::<f64>::new());

    let edgeless = Network::from_edges(4, []).unwrap();
    assert_eq!(bonacich_power(&edgeless, 0.1, 100, 1e-6).unwrap(), vec![0.0; 4]);
    assert_eq!(bonacich_power(&edgeless, 0.0, 100, 1e-6).unwrap(), vec![0.0; 4]);

    let p4 = path_graph(4);
    for bad_beta in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            bonacich_power(&p4, bad_beta, 100, 1e-6),
            Err(Error::InvalidParameter(_))
        ));
    }
    assert!(matches!(
        bonacich_power(&p4, 0.1, 0, 1e-6),
        Err(Error::InvalidParameter(_))
    ));
    assert!(matches!(
        bonacich_power(&p4, 0.1, 100, 0.0),
        Err(Error::InvalidParameter(_))
    ));
    assert!(matches!(
        bonacich_power(&p4, 0.1, 100, -1e-6),
        Err(Error::InvalidParameter(_))
    ));

    // Insufficient iteration budget -> NoConvergence.
    assert_eq!(
        bonacich_power(&p4, 0.4, 2, 1e-12),
        Err(Error::NoConvergence { iterations: 2 })
    );

    // Divergent |beta| > 1 / lambda_1 on K_4 (lambda_1 = 3):
    // Singular beta = 1/3 fails to converge; large beta = 10.0 overflows -> IllConditioned.
    let k4 = complete_graph(4);
    assert!(matches!(
        bonacich_power(&k4, 1.0 / 3.0, 200, 1e-12),
        Err(Error::NoConvergence { .. } | Error::IllConditioned)
    ));
    assert_eq!(
        bonacich_power(&k4, 10.0, 1_000, 1e-6),
        Err(Error::IllConditioned)
    );
    assert_eq!(
        bonacich_power(&k4, -10.0, 1_000, 1e-6),
        Err(Error::IllConditioned)
    );
}

#[test]
fn burt_structural_holes_unweighted_match_networkx_3_5() {
    // Star K_{1, 4}
    let star = star_graph(4);
    assert_close(&star.effective_size(), &[4.0, 1.0, 1.0, 1.0, 1.0], 1e-15);
    assert_close(&star.constraint(), &[0.25, 1.0, 1.0, 1.0, 1.0], 1e-15);

    // Complete graph K_4
    let k4 = complete_graph(4);
    assert_close(&effective_size(&k4), &[1.0; 4], 1e-15);
    assert_close(&constraint(&k4), &[25.0 / 27.0; 4], 1e-15);

    // Barbell(K_4, K_4)
    let bb = barbell_graph(4);
    assert_close(
        &effective_size(&bb),
        &[1.0, 1.0, 1.0, 2.5, 2.5, 1.0, 1.0, 1.0],
        1e-15,
    );
    assert_close(
        &constraint(&bb),
        &[
            0.8657407407407407,
            0.8657407407407407,
            0.8657407407407407,
            0.5833333333333334,
            0.5833333333333334,
            0.8657407407407407,
            0.8657407407407407,
            0.8657407407407407,
        ],
        1e-12,
    );

    // House + tail
    let house =
        Network::from_edges(6, [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (3, 4), (4, 5)]).unwrap();
    assert_close(
        &effective_size(&house),
        &[5.0 / 3.0, 1.0, 5.0 / 3.0, 7.0 / 3.0, 2.0, 1.0],
        1e-14,
    );
    assert_close(
        &constraint(&house),
        &[
            0.7685185185185186,
            0.8888888888888888,
            0.7685185185185186,
            0.5061728395061729,
            0.5,
            1.0,
        ],
        1e-12,
    );

    // Unweighted wrappers match `*_by` with unit weights.
    assert_close(
        &effective_size(&house),
        &effective_size_by(&house, |_| 1.0).unwrap(),
        1e-15,
    );
    assert_close(
        &constraint(&house),
        &constraint_by(&house, |_| 1.0).unwrap(),
        1e-15,
    );

    // Full 34-node Zachary Karate Club exact NetworkX 3.5 reference.
    let kc = karate_club();
    #[rustfmt::skip]
    let kc_eff = [
        13.75, 6.333333333333334, 7.800000000000001, 2.666666666666667,
        1.6666666666666667, 2.5, 2.5, 1.0, 3.0, 2.0, 1.6666666666666667, 1.0,
        1.0, 2.5999999999999996, 1.0, 1.0, 1.0, 1.0, 1.0, 2.3333333333333335,
        1.0, 1.0, 1.0, 3.4, 2.3333333333333335, 2.3333333333333335, 1.0, 3.5,
        2.3333333333333335, 2.0, 2.5, 5.000000000000001, 9.833333333333332,
        15.235294117647062,
    ];
    #[rustfmt::skip]
    let kc_con = [
        0.15542329764660495, 0.27953510802469134, 0.18517663966049383, 0.3966596472050754,
        0.5294174382716048, 0.4774848090277778, 0.4774848090277778, 0.44271158854166665,
        0.3036007136678201, 0.5, 0.5294174382716048, 1.0, 0.6225043402777779,
        0.32333541666666676, 0.5736795943867743, 0.5736795943867743, 0.78125,
        0.590868537808642, 0.5736795943867743, 0.37371935013717417, 0.5736795943867743,
        0.590868537808642, 0.5736795943867743, 0.30582372164552096, 0.4598765432098765,
        0.4598765432098765, 0.6709018166089966, 0.2850692041522491, 0.3869131530607885,
        0.44940900134563627, 0.3460064638600538, 0.24457540369088815, 0.24922336227519323,
        0.15641868512110724,
    ];
    assert_close(&effective_size(&kc), &kc_eff, 1e-12);
    assert_close(&constraint(&kc), &kc_con, 1e-12);
}

#[test]
fn burt_structural_holes_weighted_match_networkx_3_5() {
    // Weighted graph including a zero-weight edge (4, 5): node 5 gets 0.0 (no NaN).
    // Reference values match Burt (1992) and NetworkX 3.5 `nx.effective_size(G, nodes=list(G), weight="weight")`
    // (exact row-max marginal strength m_{jq} = w_{jq} / max_{k in N(j)} w_{jk}; note NetworkX 3.5's
    // `nodes=None` SciPy `csr_array` fast path has a 1D broadcasting bug on `max(axis=1)`).
    let w = Network::from_parts(
        vec![(); 6],
        [
            (0, 1, 2.0),
            (1, 2, 0.5),
            (0, 2, 1.5),
            (2, 3, 0.25),
            (3, 4, 3.0),
            (0, 3, 1.0),
            (4, 5, 0.0),
        ],
    )
    .unwrap();
    assert_close(
        &w.effective_size_by(|&s| s).unwrap(),
        &[
            2.7037037037037037,
            1.0499999999999998,
            1.8333333333333335,
            2.7205882352941178,
            1.0,
            0.0,
        ],
        1e-12,
    );
    assert_close(
        &w.constraint_by(|&s| s).unwrap(),
        &[
            0.5255577864164305,
            1.088888888888889,
            1.094000692990825,
            0.5924644367550942,
            1.0,
            0.0,
        ],
        1e-12,
    );

    // Weighted Karate Club (Zachary edge weights) — all 34 nodes vs Burt (1992) / NetworkX 3.5.
    let kcw = karate_club_weighted();
    #[rustfmt::skip]
    let kcw_eff = [
        13.775, 6.4672413793103445, 7.946969696969697, 3.6333333333333333,
        2.225, 2.942857142857143, 2.7846153846153845, 1.4615384615384615,
        3.396078431372549, 2.0, 2.15, 1.0, 1.3, 2.9235294117647057,
        1.0, 1.0, 1.0, 1.288888888888889, 1.0, 2.413333333333333,
        1.0, 1.2666666666666666, 1.0, 3.723809523809524,
        2.428571428571429, 2.6258503401360542, 1.5666666666666669, 3.5076923076923077,
        2.5428571428571427, 2.4923076923076923, 2.690909090909091, 5.141043083900227,
        10.089285714285715, 15.22891865079365,
    ];
    #[rustfmt::skip]
    let kcw_con = [
        0.19062348905638038, 0.340901983128556, 0.25565383909645606, 0.4122226156115593,
        0.508088569654933, 0.4911292277749162, 0.5314047216519745, 0.527081950416345,
        0.33441475635875206, 0.5555555555555556, 0.5304976482780612, 1.0,
        0.7302295918367347, 0.38274862431566065, 0.6411266928285628, 0.6323943473973153,
        0.9397491245018718, 0.6653314075883578, 0.6670775837009678, 0.4391093639199636,
        0.7238213470731378, 0.6236083811249431, 0.6398342278393352, 0.3127739611655626,
        0.5124716553287981, 0.4563144985885511, 0.65316243881949, 0.3222101463859707,
        0.398982741244646, 0.4389251973538791, 0.3944911707240065, 0.2754988351267919,
        0.25825614048375367, 0.18628728563229374,
    ];
    assert_close(&effective_size_by(&kcw, |&s| s).unwrap(), &kcw_eff, 1e-12);
    assert_close(&constraint_by(&kcw, |&s| s).unwrap(), &kcw_con, 1e-12);

    // Scale invariance across extreme positive weight magnitudes (no overflow/underflow).
    let base_eff = effective_size_by(&w, |&s| s).unwrap();
    let base_con = constraint_by(&w, |&s| s).unwrap();
    for scale in [1e-300, 1e-150, 1e150, 1e300] {
        assert_close(
            &effective_size_by(&w, |&s| s * scale).unwrap(),
            &base_eff,
            1e-12,
        );
        assert_close(
            &constraint_by(&w, |&s| s * scale).unwrap(),
            &base_con,
            1e-12,
        );
    }
}

#[test]
fn burt_structural_holes_isolates_trivial_and_invalid_strengths() {
    for n in 0..=3 {
        let g = Network::from_edges(n, []).unwrap();
        assert_eq!(effective_size(&g), vec![0.0; n as usize]);
        assert_eq!(constraint(&g), vec![0.0; n as usize]);
        assert_eq!(effective_size_by(&g, |_| 1.0).unwrap(), vec![0.0; n as usize]);
        assert_eq!(constraint_by(&g, |_| 1.0).unwrap(), vec![0.0; n as usize]);
    }

    let g = Network::from_parts(vec![(); 3], [(0, 1, 1.0), (1, 2, 2.0)]).unwrap();
    for bad in [f64::NAN, -0.5, f64::INFINITY, f64::NEG_INFINITY] {
        let strength = |&w: &f64| if w == 2.0 { bad } else { w };
        assert_eq!(
            effective_size_by(&g, strength),
            Err(Error::InvalidStrength(1))
        );
        assert_eq!(constraint_by(&g, strength), Err(Error::InvalidStrength(1)));
    }
}
