use networky::Network;
use networky::{Error, dispersion, dispersions, laplacian, laplacian_by, voterank};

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
fn laplacian_unweighted_and_weighted_match_networkx_3_5() {
    let house =
        Network::from_edges(6, [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (3, 4), (4, 5)]).unwrap();
    assert_close(
        &laplacian(&house).unwrap(),
        &[0.56, 0.36, 0.56, 0.56, 0.28, 0.12],
        1e-12,
    );
    assert_close(
        &laplacian(&house).unwrap(),
        &laplacian_by(&house, |_| 1.0).unwrap(),
        1e-15,
    );

    let disc = Network::from_edges(6, [(0, 1), (1, 2), (0, 2), (3, 4)]).unwrap();
    assert_close(
        &laplacian(&disc).unwrap(),
        &[
            7.0 / 11.0,
            7.0 / 11.0,
            7.0 / 11.0,
            2.0 / 11.0,
            2.0 / 11.0,
            0.0,
        ],
        1e-12,
    );

    let weighted = Network::from_parts(
        vec![(); 5],
        [
            (0, 1, 2.0),
            (1, 2, 0.5),
            (0, 2, 1.5),
            (2, 3, 0.25),
            (3, 4, 0.0),
        ],
    )
    .unwrap();
    assert_close(
        &laplacian_by(&weighted, |&w| w).unwrap(),
        &[
            0.9591836734693877,
            0.7278911564625851,
            0.564625850340136,
            0.034013605442176874,
            0.0,
        ],
        1e-12,
    );

    let k = karate_club();
    assert_close(
        &laplacian(&k).unwrap()[..6],
        &[
            0.2997076023391813,
            0.14181286549707603,
            0.17690058479532164,
            0.097953216374269,
            0.04239766081871345,
            0.05116959064327485,
        ],
        1e-12,
    );

    // Tiny positive weights that underflow when squared still normalize cleanly.
    let tiny = Network::from_parts(vec![(); 3], [(0, 1, 1e-200), (1, 2, 1e-200)]).unwrap();
    assert_close(
        &laplacian_by(&tiny, |&w| w).unwrap(),
        &laplacian(&tiny).unwrap(),
        1e-12,
    );
}

#[test]
fn laplacian_handles_empty_zero_energy_invalid_strength_and_overflow() {
    let empty = Network::from_edges(0, []).unwrap();
    assert_eq!(laplacian(&empty), Err(Error::EmptyGraph));
    assert_eq!(laplacian_by(&empty, |_| 1.0), Err(Error::EmptyGraph));

    for n in [1, 3] {
        let edgeless = Network::from_edges(n, []).unwrap();
        assert!(matches!(
            laplacian(&edgeless),
            Err(Error::InvalidParameter(_))
        ));
    }

    let zero_w = Network::from_parts(vec![(); 3], [(0, 1, 0.0), (1, 2, 0.0)]).unwrap();
    assert!(matches!(
        laplacian_by(&zero_w, |&w| w),
        Err(Error::InvalidParameter(_))
    ));

    let g = Network::from_parts(vec![(); 3], [(0, 1, 1.0), (1, 2, 2.0)]).unwrap();
    for bad in [f64::NAN, -0.5, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            laplacian_by(&g, |&w| if w == 2.0 { bad } else { w }),
            Err(Error::InvalidStrength(1))
        );
    }
    for scale in [f64::from_bits(1), 1e-200, 1e-160, 1e160, 1e200, f64::MAX] {
        assert_close(
            &laplacian_by(&g, |_| scale).unwrap(),
            &laplacian(&g).unwrap(),
            1e-15,
        );
    }
}

#[test]
fn voterank_matches_networkx_3_5_selection_order_and_ties() {
    let empty = Network::from_edges(0, []).unwrap();
    assert_eq!(voterank(&empty, 10), Vec::<u32>::new());

    let edgeless = Network::from_edges(4, []).unwrap();
    assert_eq!(voterank(&edgeless, 4), Vec::<u32>::new());

    let house =
        Network::from_edges(6, [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (3, 4), (4, 5)]).unwrap();
    assert_eq!(voterank(&house, 0), Vec::<u32>::new());
    assert_eq!(voterank(&house, 2), vec![0, 3]);
    assert_eq!(voterank(&house, 100), vec![0, 3, 4, 2]);

    let disc = Network::from_edges(6, [(0, 1), (1, 2), (0, 2), (3, 4)]).unwrap();
    assert_eq!(voterank(&disc, 6), vec![0, 3, 1]);

    let k = karate_club();
    assert_eq!(voterank(&k, 10), vec![33, 0, 32, 2, 1, 5, 31, 23, 6, 3]);
    assert_eq!(
        voterank(&k, 34),
        vec![33, 0, 32, 2, 1, 5, 31, 23, 6, 3, 24, 29, 4, 8]
    );
}

#[test]
fn dispersion_and_dispersions_match_networkx_3_5_asymmetry_and_edges() {
    let asym = Network::from_edges(
        6,
        [
            (0, 1),
            (0, 2),
            (0, 3),
            (1, 2),
            (1, 3),
            (0, 5),
            (2, 5),
            (3, 5),
        ],
    )
    .unwrap();
    assert_eq!(dispersion(&asym, 0, 1).unwrap(), 0.0);
    assert_eq!(dispersion(&asym, 1, 0).unwrap(), 0.5);

    let all = dispersions(&asym);
    assert_eq!(all.len(), asym.edge_count());
    let expected = [
        [0.0, 0.5], // (0, 1)
        [0.0, 0.5], // (0, 2)
        [0.0, 0.5], // (0, 3)
        [0.0, 0.5], // (0, 5)
        [0.0, 0.0], // (1, 2)
        [0.0, 0.0], // (1, 3)
        [0.0, 0.0], // (2, 5)
        [0.0, 0.0], // (3, 5)
    ];
    for (i, (&got, &exp)) in all.iter().zip(&expected).enumerate() {
        assert_close(&got, &exp, 1e-15);
        let (u, v) = asym.endpoints()[i];
        assert_eq!(got[0], dispersion(&asym, u, v).unwrap());
        assert_eq!(got[1], dispersion(&asym, v, u).unwrap());
    }

    let k = karate_club();
    assert_close(
        &[
            dispersion(&k, 0, 1).unwrap(),
            dispersion(&k, 1, 0).unwrap(),
            dispersion(&k, 0, 33).unwrap(),
            dispersion(&k, 33, 0).unwrap(),
        ],
        &[15.0 / 7.0, 15.0 / 7.0, 1.0, 1.25],
        1e-12,
    );
    let k_all = dispersions(&k);
    for (edge_id, &(u, v)) in k.endpoints().iter().enumerate() {
        assert_close(
            &k_all[edge_id],
            &[dispersion(&k, u, v).unwrap(), dispersion(&k, v, u).unwrap()],
            1e-15,
        );
    }

    // Self-pair on star K_{1,3}: matches NetworkX 3.5 dispersion(star, 0, 0) == 1.0.
    let star = Network::from_edges(4, [(0, 1), (0, 2), (0, 3)]).unwrap();
    assert_eq!(dispersion(&star, 0, 0).unwrap(), 1.0);
    assert_eq!(dispersions(&star), vec![[0.0, 0.0]; 3]);

    // Out-of-bounds node IDs and empty graph.
    assert!(matches!(
        dispersion(&star, 4, 0),
        Err(Error::InvalidParameter(_))
    ));
    assert!(matches!(
        dispersion(&star, 0, 4),
        Err(Error::InvalidParameter(_))
    ));
    let empty = Network::from_edges(0, []).unwrap();
    assert_eq!(dispersions(&empty), Vec::<[f64; 2]>::new());
}

#[test]
fn laplacian_is_invariant_to_the_strength_unit() {
    let g = Network::from_parts(
        vec![(); 4],
        [(0, 1, 1.), (1, 2, 2.), (2, 3, 3.), (1, 3, 4.)],
    )
    .unwrap();
    let base = laplacian_by(&g, |&w| w).unwrap();
    for scale in [1e-300, 1e-200, 1e-160, 1.0, 1e160, 1e200, 1e300] {
        assert_close(&laplacian_by(&g, |&w| scale * w).unwrap(), &base, 1e-15);
    }
}
