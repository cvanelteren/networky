use networky::{Generator, Network, generate};
use networky::{Error, communicability_betweenness, estrada_index, subgraph};

fn assert_rel_close(actual: &[f64], expected: &[f64], rel_tol: f64, abs_tol: f64) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        let diff = (a - e).abs();
        let bound = abs_tol + rel_tol * e.abs();
        assert!(
            diff <= bound,
            "node {i}: actual={a:.16e}, expected={e:.16e}, diff={diff:.3e} > bound={bound:.3e}"
        );
    }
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

#[test]
fn analytic_complete_and_star_graphs() {
    for n in [5u32, 10] {
        let kn = generate(n, Generator::All).unwrap();
        let nf = f64::from(n);
        let expected_diag = ((nf - 1.0).exp() + (nf - 1.0) * (-1.0_f64).exp()) / nf;
        let expected_ee = (nf - 1.0).exp() + (nf - 1.0) * (-1.0_f64).exp();
        assert_rel_close(
            &subgraph(&kn).unwrap(),
            &vec![expected_diag; n as usize],
            1e-12,
            1e-12,
        );
        assert!((estrada_index(&kn).unwrap() - expected_ee).abs() <= 1e-11 * expected_ee);

        let cbc = communicability_betweenness(&kn).unwrap();
        for &v in &cbc {
            assert!((v - cbc[0]).abs() < 1e-12);
            assert!(v > 0.0 && v < 1.0);
        }
    }

    for leaves in [4u32, 8] {
        let n = leaves + 1;
        let star = generate(n, Generator::Hub).unwrap();
        let m = f64::from(leaves);
        let center = m.sqrt().cosh();
        let leaf = 1.0 + (center - 1.0) / m;
        let mut expected = vec![leaf; n as usize];
        expected[0] = center;
        assert_rel_close(&subgraph(&star).unwrap(), &expected, 1e-12, 1e-12);

        let cbc = communicability_betweenness(&star).unwrap();
        assert!((cbc[0] - 1.0).abs() < 1e-12);
        for &v in &cbc[1..] {
            assert!((v - cbc[1]).abs() < 1e-12);
        }
    }
}

#[test]
fn networkx_3_5_reference_graphs_and_karate_club() {
    let p4 = Network::from_edges(4, [(0, 1), (1, 2), (2, 3)]).unwrap();
    assert_rel_close(
        &subgraph(&p4).unwrap(),
        &[
            1.5906097564064616,
            2.2272571623738306,
            2.2272571623738306,
            1.5906097564064616,
        ],
        1e-12,
        1e-12,
    );
    assert!((estrada_index(&p4).unwrap() - 7.635733837560579).abs() < 1e-12);
    assert_rel_close(
        &communicability_betweenness(&p4).unwrap(),
        &[
            0.07017447951484626,
            0.7156559870110799,
            0.7156559870110799,
            0.0701744795148463,
        ],
        1e-11,
        1e-11,
    );

    // NetworkX communicability_betweenness_centrality docstring graph.
    let doc_ex = Network::from_edges(
        7,
        [
            (0, 1),
            (1, 2),
            (1, 5),
            (5, 4),
            (2, 4),
            (2, 3),
            (4, 3),
            (3, 6),
        ],
    )
    .unwrap();
    assert_rel_close(
        &subgraph(&doc_ex).unwrap(),
        &[
            1.6474130416248927,
            3.2461998962253995,
            3.9043895619139524,
            3.6875182434267035,
            3.8513779878316834,
            2.5473836212376275,
            1.6660603217348846,
        ],
        1e-12,
        1e-12,
    );
    assert!((estrada_index(&doc_ex).unwrap() - 20.55034267399487).abs() < 1e-11);
    assert_rel_close(
        &communicability_betweenness(&doc_ex).unwrap(),
        &[
            0.029393787957134945,
            0.4511703905114506,
            0.5054148017891799,
            0.44616792260821897,
            0.3969768620732632,
            0.19338004099575176,
            0.027355528985570806,
        ],
        1e-11,
        1e-11,
    );

    let k = karate_club();
    assert_rel_close(
        &subgraph(&k).unwrap()[..6],
        &[
            128.09501352291767,
            71.43099736778873,
            88.7045945479808,
            48.18063828174573,
            10.24674022325985,
            12.347606276020507,
        ],
        1e-11,
        1e-10,
    );
    assert!((estrada_index(&k).unwrap() - 1041.247033419547).abs() < 1e-8);
    assert_rel_close(
        &communicability_betweenness(&k).unwrap()[..6],
        &[
            0.6030311066298724,
            0.2875432661223976,
            0.4033425727135756,
            0.18057342174777608,
            0.04814541819008157,
            0.07931089995498747,
        ],
        1e-11,
        1e-11,
    );
}

#[test]
fn long_weak_path_remains_finite_symmetric_and_accurate() {
    let n = 50usize;
    let p50 = Network::from_edges(n as u32, (0..(n as u32 - 1)).map(|i| (i, i + 1))).unwrap();
    let cbc = communicability_betweenness(&p50).unwrap();
    assert_eq!(cbc.len(), n);
    assert!(cbc.iter().all(|v| v.is_finite() && *v > 0.0 && *v < 1.0));
    for i in 0..(n / 2) {
        assert!((cbc[i] - cbc[n - 1 - i]).abs() < 1e-12);
    }
    // Verified against exact 220-term non-negative Taylor series on P_50
    // (scipy.linalg.expm Padé loses ~12 digits on exp(A)[1, 49] and inflates cbc[0] to 0.000539).
    assert_rel_close(
        &[cbc[0], cbc[1], cbc[24], cbc[25]],
        &[
            0.000365777180901,
            0.041190287571154,
            0.510920339782250,
            0.510920339782250,
        ],
        1e-11,
        1e-12,
    );
}

#[test]
fn trivial_disconnected_and_size_limit_errors() {
    let empty = Network::from_edges(0, []).unwrap();
    assert_eq!(subgraph(&empty).unwrap(), Vec::<f64>::new());
    assert_eq!(estrada_index(&empty).unwrap(), 0.0);
    assert_eq!(
        communicability_betweenness(&empty).unwrap(),
        Vec::<f64>::new()
    );

    let one = Network::from_edges(1, []).unwrap();
    assert_eq!(subgraph(&one).unwrap(), vec![1.0]);
    assert_eq!(estrada_index(&one).unwrap(), 1.0);
    assert_eq!(communicability_betweenness(&one).unwrap(), vec![0.0]);

    let k2 = Network::from_edges(2, [(0, 1)]).unwrap();
    assert_rel_close(&subgraph(&k2).unwrap(), &[1.0_f64.cosh(); 2], 1e-14, 1e-14);
    assert_eq!(communicability_betweenness(&k2).unwrap(), vec![0.0, 0.0]);

    let edgeless2 = Network::from_edges(2, []).unwrap();
    assert_eq!(subgraph(&edgeless2).unwrap(), vec![1.0, 1.0]);
    assert_eq!(
        communicability_betweenness(&edgeless2),
        Err(Error::Disconnected)
    );

    let disc = Network::from_edges(6, [(0, 1), (1, 2), (0, 2), (3, 4)]).unwrap();
    assert_rel_close(
        &subgraph(&disc).unwrap(),
        &[
            2.7082716604245123,
            2.7082716604245123,
            2.7082716604245123,
            1.543080634815244,
            1.543080634815244,
            1.0,
        ],
        1e-12,
        1e-12,
    );
    assert!((estrada_index(&disc).unwrap() - 12.21097625090402).abs() < 1e-11);
    assert_eq!(communicability_betweenness(&disc), Err(Error::Disconnected));

    let too_big_sub = Network::from_edges(513, []).unwrap();
    assert_eq!(
        subgraph(&too_big_sub),
        Err(Error::TooLarge {
            nodes: 513,
            limit: 512
        })
    );
    assert_eq!(
        estrada_index(&too_big_sub),
        Err(Error::TooLarge {
            nodes: 513,
            limit: 512
        })
    );

    let too_big_cbc = Network::from_edges(129, (0..128).map(|i| (i, i + 1))).unwrap();
    assert_eq!(
        communicability_betweenness(&too_big_cbc),
        Err(Error::TooLarge {
            nodes: 129,
            limit: 128
        })
    );
}

#[test]
fn large_analytic_complete_star_cycle_and_path_up_to_caps() {
    // Complete graphs across tile boundaries and up to SUBGRAPH_LIMIT = 512.
    for n in [23u32, 24, 25, 63, 64, 127, 128, 255, 256, 511, 512] {
        if cfg!(debug_assertions) && n > 128 {
            continue;
        }
        let kn = generate(n, Generator::All).unwrap();
        let nf = f64::from(n);
        let expected_diag = ((nf - 1.0).exp() + (nf - 1.0) * (-1.0_f64).exp()) / nf;
        let actual = subgraph(&kn).unwrap();
        let actual2 = subgraph(&kn).unwrap();
        assert_eq!(actual, actual2, "non-deterministic subgraph on K_{n}");
        assert_rel_close(&actual, &vec![expected_diag; n as usize], 1e-11, 1e-12);
    }

    // Star graphs (high max degree, low average degree -> sparse row Horner + many squarings).
    for leaves in [63u32, 127, 255, 511] {
        if cfg!(debug_assertions) && leaves > 128 {
            continue;
        }
        let n = leaves + 1;
        let star = generate(n, Generator::Hub).unwrap();
        let m = f64::from(leaves);
        let center = m.sqrt().cosh();
        let leaf = 1.0 + (center - 1.0) / m;
        let mut expected = vec![leaf; n as usize];
        expected[0] = center;
        assert_rel_close(&subgraph(&star).unwrap(), &expected, 1e-11, 1e-12);
    }

    // Vertex-transitive cycles for communicability_betweenness up to COMMUNICABILITY_LIMIT = 128.
    for n in [23u32, 24, 64, 128] {
        let edges = (0..n).map(|i| (i, (i + 1) % n));
        let cn = Network::from_edges(n, edges).unwrap();
        let cbc = communicability_betweenness(&cn).unwrap();
        assert_eq!(cbc.len(), n as usize);
        for &v in &cbc {
            assert!(v.is_finite() && v > 0.0 && v < 1.0);
            assert!((v - cbc[0]).abs() < 1e-12, "asymmetry on C_{n}");
        }
    }

    // Long weak path at COMMUNICABILITY_LIMIT = 128 remains finite and mirror-symmetric.
    let p128 = Network::from_edges(128, (0..127).map(|i| (i, i + 1))).unwrap();
    let cbc = communicability_betweenness(&p128).unwrap();
    assert_eq!(cbc.len(), 128);
    assert!(cbc.iter().all(|v| v.is_finite() && *v > 0.0 && *v < 1.0));
    for i in 0..64 {
        assert!((cbc[i] - cbc[127 - i]).abs() < 1e-12);
    }
}
