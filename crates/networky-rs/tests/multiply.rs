use networky::{Network, NetworkError};
use std::cell::Cell;
use std::rc::Rc;

fn compare_columns<const K: usize>() {
    // Includes an isolate, two components, tied paths, signed weights,
    // a zero edge and a row where reassociating the sum changes the answer.
    let pairs = [
        (4, 0, 1.0),
        (1, 0, 1.0),
        (0, 3, 1.0),
        (2, 0, 1.0),
        (2, 4, -0.5),
        (3, 1, 0.0),
        (4, 3, -1.25),
        (6, 5, 3.125),
    ];
    let mut g =
        Network::from_parts(vec![(); 8], pairs.map(|(u, v, w)| (u, v, Rc::new(w)))).unwrap();
    let x = [0.1, 1e20, 1.0, -1e20, 0.75, 2.5, 0.33, -0.4]
        .map(|v| std::array::from_fn::<_, K, _>(|j| v * (j + 1) as f64));
    let mut plain = [[f64::NAN; K]; 8];
    let mut weighted = plain;
    g.adjacency_mul_into(&x, &mut plain).unwrap();
    let calls = Cell::new(0);
    g.adjacency_mul_by_into(&x, &mut weighted, |w| {
        calls.set(calls.get() + 1);
        **w
    })
    .unwrap();
    assert_eq!(calls.get(), 2 * pairs.len());
    // Build an independent, dense reference directly from the input pairs.
    let mut a = [[None; 8]; 8];
    for (u, v, w) in pairs {
        a[u as usize][v as usize] = Some(w);
        a[v as usize][u as usize] = Some(w);
    }
    for i in 0..8 {
        for j in 0..K {
            let mut s = 0.0_f64;
            let mut t = 0.0_f64;
            for (w, row) in a[i].iter().zip(&x) {
                if let Some(w) = w {
                    s += row[j];
                    t += w * row[j];
                }
            }
            assert_eq!(plain[i][j].to_bits(), s.to_bits());
            assert_eq!(weighted[i][j].to_bits(), t.to_bits());
        }
    }
    assert_eq!(plain[0][0], 0.75);
    // Reusing the output overwrites isolates and sees current edge payloads.
    g.edges_mut().fill(Rc::new(1.0));
    g.adjacency_mul_by_into(&x, &mut weighted, |w| **w).unwrap();
    assert_eq!(weighted, plain);
}

#[test]
fn columns_match_independent_scalar_products() {
    compare_columns::<1>();
    compare_columns::<3>();
    compare_columns::<4>();
    compare_columns::<8>();
    compare_columns::<16>();
    compare_columns::<32>();
}

#[test]
fn invalid_shapes_are_atomic() {
    let g = Network::from_edges(3, [(0, 2)]).unwrap();
    for (ni, no) in [(2, 3), (3, 2), (4, 3), (3, 4), (0, 0)] {
        let input = vec![[1., 2.]; ni];
        let mut output = vec![[-9., 7.]; no];
        let err = g
            .adjacency_mul_by_into(&input, &mut output, |_| unreachable!())
            .unwrap_err();
        assert!(matches!(
            err,
            NetworkError::InvalidParameter { field: "rows", .. }
        ));
        assert_eq!(output, vec![[-9., 7.]; no]);
    }
    assert!(matches!(
        g.adjacency_mul_into(&[[]; 3], &mut [[]; 3]),
        Err(NetworkError::InvalidParameter {
            field: "columns",
            ..
        })
    ));
}

#[test]
fn empty_graph_and_isolated_non_finite_values() {
    Network::from_edges(0, [])
        .unwrap()
        .adjacency_mul_into::<2>(&[], &mut [])
        .unwrap();
    let g = Network::from_edges(3, [(0, 1)]).unwrap();
    let mut out = [[f64::NAN]; 3];
    g.adjacency_mul_into(&[[f64::INFINITY], [3.], [f64::NAN]], &mut out)
        .unwrap();
    assert_eq!(out, [[3.], [f64::INFINITY], [0.]]);
}

#[test]
fn partitions_are_independent_and_share_the_input() {
    let g = Network::from_edges(7, [(2, 4), (0, 2), (1, 5), (1, 2)]).unwrap();
    let x = [[1e16], [1.], [3.], [4.], [-1e16], [6.], [7.]];
    let expected: Vec<_> = g
        .rows()
        .map(|row| row.len())
        .zip(g.neighbor_sums(&x).unwrap())
        .collect();
    for cut in 0..=7 {
        let left = g.neighbor_sums_with_degree(&x, 0..cut).unwrap();
        let right = g.neighbor_sums_with_degree(&x, cut..7).unwrap();
        assert_eq!(left.len(), cut);
        assert!(left.chain(right).eq(expected.iter().copied()));
    }
    let end = g.node_count();
    for bad in [0..8, 8..8, 1..usize::MAX, end..end - 1] {
        assert!(g.neighbor_sums_with_degree(&x, bad).is_err());
    }
    assert!(g.neighbor_sums_with_degree(&x[..6], 0..1).is_err());
    assert!(g.neighbor_sums_with_degree(&[[]; 7], 0..1).is_err());
}
