use networky::Network;
use networky::{
    Error, global_reaching, global_reaching_by, local_reaching, local_reaching_by,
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
fn unweighted_local_and_global_reaching_match_networkx_3_5() {
    let p4 = Network::from_edges(4, [(0, 1), (1, 2), (2, 3)]).unwrap();
    assert_close(
        &local_reaching(&p4).unwrap(),
        &[11.0 / 18.0, 5.0 / 6.0, 5.0 / 6.0, 11.0 / 18.0],
        1e-12,
    );
    assert!((global_reaching(&p4).unwrap() - 4.0 / 27.0).abs() < 1e-12);

    let star = Network::from_edges(5, [(0, 1), (0, 2), (0, 3), (0, 4)]).unwrap();
    assert_close(
        &local_reaching(&star).unwrap(),
        &[1.0, 0.625, 0.625, 0.625, 0.625],
        1e-12,
    );
    assert!((global_reaching(&star).unwrap() - 0.375).abs() < 1e-12);

    let disc = Network::from_edges(6, [(0, 1), (1, 2), (0, 2), (3, 4)]).unwrap();
    assert_close(
        &local_reaching(&disc).unwrap(),
        &[0.4, 0.4, 0.4, 0.2, 0.2, 0.0],
        1e-12,
    );
    assert!((global_reaching(&disc).unwrap() - 0.16).abs() < 1e-12);

    let k = karate_club();
    assert_close(
        &local_reaching(&k).unwrap()[..6],
        &[
            0.7020202020202021,
            0.5808080808080809,
            0.6363636363636364,
            0.5353535353535354,
            0.4444444444444444,
            0.45959595959595956,
        ],
        1e-12,
    );
    assert!((global_reaching(&k).unwrap() - 0.21897765534129174).abs() < 1e-12);
}

#[test]
fn weighted_reaching_tie_breaking_and_disconnected_match_networkx_3_5() {
    let w = Network::from_parts(
        vec![(); 5],
        [
            (0, 1, 2.0),
            (1, 2, 0.5),
            (0, 2, 1.5),
            (2, 3, 0.25),
            (3, 4, 4.0),
        ],
    )
    .unwrap();
    assert_close(
        &local_reaching_by(&w, |&s| s).unwrap(),
        &[
            0.9532828282828284,
            1.0511363636363638,
            0.8522727272727273,
            0.9659090909090909,
            1.5119949494949494,
        ],
        1e-12,
    );
    assert!((global_reaching_by(&w, |&s| s).unwrap() - 0.5563446969696968).abs() < 1e-12);

    // Equal-length shortest-path tie: 0-3 (length T, 1 hop, strength 1.0) is discovered
    // before 0-1-3 (length T/2 + T/2 = T, 2 hops, mean strength 2.0), matching NetworkX 3.5.
    let tie = Network::from_parts(
        vec![(); 4],
        [
            (0, 1, 2.0),
            (1, 3, 2.0),
            (0, 3, 1.0),
            (0, 2, 1.0),
            (2, 3, 1.0),
        ],
    )
    .unwrap();
    assert_close(
        &local_reaching_by(&tie, |&s| s).unwrap(),
        &[
            0.9523809523809524,
            1.3095238095238095,
            0.8333333333333334,
            0.9523809523809524,
        ],
        1e-12,
    );
    assert!((global_reaching_by(&tie, |&s| s).unwrap() - 0.39682539682539675).abs() < 1e-12);

    // Disconnected weighted graph with isolate.
    let dw = Network::from_parts(
        vec![(); 6],
        [(0, 1, 1.0), (1, 2, 3.0), (0, 2, 2.0), (3, 4, 4.0)],
    )
    .unwrap();
    assert_close(
        &local_reaching_by(&dw, |&s| s).unwrap(),
        &[0.36, 0.44, 0.4, 0.32, 0.32, 0.0],
        1e-12,
    );
    assert!((global_reaching_by(&dw, |&s| s).unwrap() - 0.16).abs() < 1e-12);

    // Scale invariance: multiplying all positive strengths by a constant leaves reaching unchanged.
    assert_close(
        &local_reaching_by(&w, |&s| s * 37.5).unwrap(),
        &local_reaching_by(&w, |&s| s).unwrap(),
        1e-12,
    );
}

#[test]
fn empty_edgeless_zero_strength_and_overflow_errors() {
    let empty = Network::from_edges(0, []).unwrap();
    assert_eq!(local_reaching(&empty), Err(Error::EmptyGraph));
    assert_eq!(global_reaching(&empty), Err(Error::EmptyGraph));
    assert_eq!(local_reaching_by(&empty, |_| 1.0), Err(Error::EmptyGraph));
    assert_eq!(global_reaching_by(&empty, |_| 1.0), Err(Error::EmptyGraph));

    for n in [1, 3] {
        let edgeless = Network::from_edges(n, []).unwrap();
        assert!(matches!(
            local_reaching(&edgeless),
            Err(Error::InvalidParameter(_))
        ));
        assert!(matches!(
            global_reaching(&edgeless),
            Err(Error::InvalidParameter(_))
        ));
        assert!(matches!(
            local_reaching_by(&edgeless, |_| 1.0),
            Err(Error::InvalidParameter(_))
        ));
        assert!(matches!(
            global_reaching_by(&edgeless, |_| 1.0),
            Err(Error::InvalidParameter(_))
        ));
    }

    let g = Network::from_parts(vec![(); 3], [(0, 1, 1.0), (1, 2, 2.0)]).unwrap();
    for bad in [0.0, -0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let strength = |&w: &f64| if w == 2.0 { bad } else { w };
        assert_eq!(
            local_reaching_by(&g, strength),
            Err(Error::InvalidStrength(1))
        );
        assert_eq!(
            global_reaching_by(&g, strength),
            Err(Error::InvalidStrength(1))
        );
    }

    assert_eq!(local_reaching_by(&g, |_| f64::MAX), Err(Error::Overflow));
    // Extreme strength ratio causing total_strength / w to overflow f64.
    let extreme = Network::from_parts(vec![(); 3], [(0, 1, 1.0), (1, 2, 1e-320)]).unwrap();
    assert_eq!(local_reaching_by(&extreme, |&w| w), Err(Error::Overflow));
}
