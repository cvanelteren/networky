use networky::Network;
use networky::{
    Error, eigenvector, eigenvector_by, katz, katz_by, pagerank, pagerank_by,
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

fn l2_norm(xs: &[f64]) -> f64 {
    xs.iter().map(|v| v * v).sum::<f64>().sqrt()
}

#[test]
fn path_and_star_match_networkx_3_5() {
    let p4 = Network::from_edges(4, [(0, 1), (1, 2), (2, 3)]).unwrap();
    let ev = eigenvector(&p4).unwrap();
    let kz = katz(&p4).unwrap();
    let pr = pagerank(&p4).unwrap();
    assert_close(
        &ev,
        &[
            0.37174823427120085,
            0.6015008315175003,
            0.6015008315175004,
            0.3717482342712008,
        ],
        1e-12,
    );
    assert_close(
        &kz,
        &[
            0.47565150131853784,
            0.5232166370571764,
            0.5232166370571764,
            0.47565150131853784,
        ],
        1e-12,
    );
    assert_close(
        &pr,
        &[
            0.17543839772251532,
            0.32456160227748454,
            0.32456160227748454,
            0.17543839772251532,
        ],
        1e-12,
    );
    assert!((l2_norm(&ev) - 1.0).abs() < 1e-12);
    assert!((l2_norm(&kz) - 1.0).abs() < 1e-12);
    assert!((pr.iter().sum::<f64>() - 1.0).abs() < 1e-12);

    let star = Network::from_edges(5, [(0, 1), (0, 2), (0, 3), (0, 4)]).unwrap();
    assert_close(
        &eigenvector(&star).unwrap(),
        &[
            0.7071069290249942,
            0.353553316674035,
            0.353553316674035,
            0.353553316674035,
            0.353553316674035,
        ],
        1e-12,
    );
    assert_close(
        &katz(&star).unwrap(),
        &[
            0.5368754921931593,
            0.4218307438660538,
            0.4218307438660538,
            0.4218307438660538,
            0.4218307438660538,
        ],
        1e-12,
    );
    assert_close(
        &pagerank(&star).unwrap(),
        &[
            0.47567668878363595,
            0.13108082780409108,
            0.13108082780409108,
            0.13108082780409108,
            0.13108082780409108,
        ],
        1e-12,
    );
}

#[test]
fn house_tail_and_disconnected_with_isolate_match_networkx_3_5() {
    let house =
        Network::from_edges(6, [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (3, 4), (4, 5)]).unwrap();
    assert_close(
        &eigenvector(&house).unwrap(),
        &[
            0.5299719499101773,
            0.39915848301808887,
            0.5299719499101774,
            0.47818048045123035,
            0.20983546432528058,
            0.07902199743319212,
        ],
        1e-12,
    );
    assert_close(
        &katz(&house).unwrap(),
        &[
            0.43642678670461355,
            0.39682510631541784,
            0.43642678670461355,
            0.4356185947744733,
            0.38793495164925385,
            0.34833327126005814,
        ],
        1e-12,
    );
    assert_close(
        &pagerank(&house).unwrap(),
        &[
            0.19821164671873776,
            0.13731962715079526,
            0.19821164671873776,
            0.2071427420375133,
            0.1642912224874974,
            0.09482311488671802,
        ],
        1e-12,
    );

    let disc = Network::from_edges(6, [(0, 1), (1, 2), (0, 2), (3, 4)]).unwrap();
    assert_close(
        &eigenvector(&disc).unwrap(),
        &[
            0.577350269177849,
            0.577350269177849,
            0.577350269177849,
            4.516404797091495e-6,
            4.516404797091495e-6,
            8.412459487265898e-15,
        ],
        1e-12,
    );
    assert_close(
        &katz(&disc).unwrap(),
        &[
            0.43767773920945835,
            0.43767773920945835,
            0.43767773920945835,
            0.3890469190967961,
            0.3890469190967961,
            0.35014222722213073,
        ],
        1e-12,
    );
    assert_close(
        &pagerank(&disc).unwrap(),
        &[
            0.1941747257798401,
            0.1941747257798401,
            0.1941747257798401,
            0.1941747257798401,
            0.1941747257798401,
            0.029126371100799138,
        ],
        1e-12,
    );

    // Unweighted wrappers match *_by with unit strengths.
    assert_close(
        &eigenvector(&house).unwrap(),
        &eigenvector_by(&house, |_| 1.0, 100, 1e-6).unwrap(),
        1e-15,
    );
    assert_close(
        &katz(&house).unwrap(),
        &katz_by(&house, |_| 1.0, 0.1, 1.0, 1000, 1e-6).unwrap(),
        1e-15,
    );
    assert_close(
        &pagerank(&house).unwrap(),
        &pagerank_by(&house, |_| 1.0, 0.85, 100, 1e-6).unwrap(),
        1e-15,
    );
}

#[test]
fn weighted_graph_and_zero_weight_dangling_edge_match_networkx_3_5() {
    let w = Network::from_parts(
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
        &eigenvector_by(&w, |&s| s, 100, 1e-6).unwrap(),
        &[
            0.6703409091473218,
            0.5712411690822006,
            0.47169992230926483,
            0.042729095035714815,
            7.135839725819447e-8,
        ],
        1e-12,
    );
    assert_close(
        &katz_by(&w, |&s| s, 0.1, 1.0, 1000, 1e-6).unwrap(),
        &[
            0.5259923579958832,
            0.4867808026237388,
            0.47053877188317356,
            0.3698189272735085,
            0.35805546317835363,
        ],
        1e-12,
    );
    assert_close(
        &pagerank_by(&w, |&s| s, 0.85, 100, 1e-6).unwrap(),
        &[
            0.3687062031401174,
            0.2658284693407182,
            0.26787661090438797,
            0.061444138301523524,
            0.03614457831325302,
        ],
        1e-12,
    );

    assert_close(
        &eigenvector_by(&w, |&s| s, 500, 1e-12).unwrap(),
        &[
            0.670341077928613,
            0.5712410794343812,
            0.47169980319391425,
            0.042728960611870384,
            8.941644239676845e-15,
        ],
        1e-12,
    );
    assert_close(
        &katz_by(&w, |&s| s, 0.2, 0.5, 500, 1e-12).unwrap(),
        &[
            0.5975354215410521,
            0.528128995357004,
            0.4858449832886166,
            0.26482257757645217,
            0.24053032841204558,
        ],
        1e-12,
    );
    assert_close(
        &pagerank_by(&w, |&s| s, 0.7, 500, 1e-12).unwrap(),
        &[
            0.33024592286334425,
            0.24327975113015843,
            0.2662324722237914,
            0.09047441192224069,
            0.06976744186046513,
        ],
        1e-12,
    );
}

#[test]
fn empty_singleton_isolates_and_degenerate_parameters() {
    let empty = Network::from_edges(0, []).unwrap();
    assert_eq!(eigenvector(&empty), Err(Error::EmptyGraph));
    assert_eq!(
        eigenvector_by(&empty, |_| 1.0, 100, 1e-6),
        Err(Error::EmptyGraph)
    );
    assert_eq!(katz(&empty).unwrap(), Vec::<f64>::new());
    assert_eq!(pagerank(&empty).unwrap(), Vec::<f64>::new());

    let one = Network::from_edges(1, []).unwrap();
    assert_close(&eigenvector(&one).unwrap(), &[1.0], 1e-15);
    assert_close(&katz(&one).unwrap(), &[1.0], 1e-15);
    assert_close(&pagerank(&one).unwrap(), &[1.0], 1e-15);

    let iso = Network::from_edges(4, []).unwrap();
    assert_close(&eigenvector(&iso).unwrap(), &[0.5; 4], 1e-15);
    assert_close(&katz(&iso).unwrap(), &[0.5; 4], 1e-15);
    assert_close(&pagerank(&iso).unwrap(), &[0.25; 4], 1e-15);

    let p4 = Network::from_edges(4, [(0, 1), (1, 2), (2, 3)]).unwrap();
    assert_close(
        &katz_by(&p4, |_| 1.0, 0.0, 1.0, 10, 1e-6).unwrap(),
        &[0.5; 4],
        1e-15,
    );
    assert_close(
        &katz_by(&p4, |_| 1.0, 0.1, 0.0, 10, 1e-6).unwrap(),
        &[0.0; 4],
        1e-15,
    );
    assert_close(
        &pagerank_by(&p4, |_| 1.0, 0.0, 10, 1e-6).unwrap(),
        &[0.25; 4],
        1e-15,
    );

    // Subnormal positive weights must not yield NaN from 1.0 / s overflow in PageRank.
    let tiny = Network::from_parts(vec![(); 3], [(0, 1, 1e-320), (1, 2, 1e-320)]).unwrap();
    let pr_tiny = pagerank_by(&tiny, |&w| w, 0.85, 100, 1e-6).unwrap();
    let pr_unit = pagerank(&tiny).unwrap();
    assert_close(&pr_tiny, &pr_unit, 1e-12);
}

#[test]
fn invalid_strength_parameters_non_convergence_and_overflow() {
    let g = Network::from_parts(vec![(); 3], [(0, 1, 1.0), (1, 2, 2.0)]).unwrap();

    for bad in [f64::NAN, -0.1, f64::INFINITY, f64::NEG_INFINITY] {
        let strength = |&w: &f64| if w == 2.0 { bad } else { w };
        assert_eq!(
            eigenvector_by(&g, strength, 100, 1e-6),
            Err(Error::InvalidStrength(1))
        );
        assert_eq!(
            katz_by(&g, strength, 0.1, 1.0, 100, 1e-6),
            Err(Error::InvalidStrength(1))
        );
        assert_eq!(
            pagerank_by(&g, strength, 0.85, 100, 1e-6),
            Err(Error::InvalidStrength(1))
        );
    }

    assert!(matches!(
        eigenvector_by(&g, |&w| w, 0, 1e-6),
        Err(Error::InvalidParameter(_))
    ));
    assert!(matches!(
        eigenvector_by(&g, |&w| w, 10, 0.0),
        Err(Error::InvalidParameter(_))
    ));
    assert!(matches!(
        katz_by(&g, |&w| w, -0.1, 1.0, 10, 1e-6),
        Err(Error::InvalidParameter(_))
    ));
    assert!(matches!(
        katz_by(&g, |&w| w, 0.1, f64::NAN, 10, 1e-6),
        Err(Error::InvalidParameter(_))
    ));
    assert!(matches!(
        pagerank_by(&g, |&w| w, 1.01, 10, 1e-6),
        Err(Error::InvalidParameter(_))
    ));
    assert!(matches!(
        pagerank_by(&g, |&w| w, -0.01, 10, 1e-6),
        Err(Error::InvalidParameter(_))
    ));

    let star = Network::from_edges(4, [(0, 1), (0, 2), (0, 3)]).unwrap();
    assert_eq!(
        eigenvector_by(&star, |_| 1.0, 1, 1e-12),
        Err(Error::NoConvergence { iterations: 1 })
    );
    assert_eq!(
        katz_by(&star, |_| 1.0, 0.1, 1.0, 1, 1e-12),
        Err(Error::NoConvergence { iterations: 1 })
    );
    assert_eq!(
        pagerank_by(&star, |_| 1.0, 1.0, 50, 1e-12),
        Err(Error::NoConvergence { iterations: 50 })
    );

    let k4 = Network::from_edges(4, [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]).unwrap();
    assert_eq!(
        katz_by(&k4, |_| 1.0, 10.0, 1.0, 1000, 1e-6),
        Err(Error::Overflow)
    );
    assert_eq!(
        eigenvector_by(&k4, |_| f64::MAX, 10, 1e-6),
        Err(Error::Overflow)
    );
    assert_eq!(
        pagerank_by(&k4, |_| f64::MAX, 0.85, 10, 1e-6),
        Err(Error::Overflow)
    );
}
