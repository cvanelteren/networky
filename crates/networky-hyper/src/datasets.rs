//! Canonical higher-order dataset.

use crate::Hypergraph;

const WOMEN: [&str; 18] = [
    "Evelyn Jefferson",
    "Laura Mandeville",
    "Theresa Anderson",
    "Brenda Rogers",
    "Charlotte McDowd",
    "Frances Anderson",
    "Eleanor Nye",
    "Pearl Oglethorpe",
    "Ruth DeSand",
    "Verne Sanderson",
    "Myra Liddel",
    "Katherina Rogers",
    "Sylvia Avondale",
    "Nora Fayette",
    "Helen Lloyd",
    "Dorothy Murchison",
    "Olivia Carleton",
    "Flora Price",
];

const EVENTS: [(&str, &[u32]); 14] = [
    ("E1", &[0, 1, 3]),
    ("E2", &[0, 1, 2]),
    ("E3", &[0, 1, 2, 3, 4, 5]),
    ("E4", &[0, 2, 3, 4]),
    ("E5", &[0, 1, 2, 3, 4, 5, 6, 8]),
    ("E6", &[0, 1, 2, 3, 5, 6, 7, 13]),
    ("E7", &[1, 2, 3, 4, 6, 8, 9, 12, 13, 14]),
    ("E8", &[0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15]),
    ("E9", &[0, 2, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17]),
    ("E10", &[10, 11, 12, 13, 14]),
    ("E11", &[13, 14, 16, 17]),
    ("E12", &[9, 10, 11, 12, 13, 14]),
    ("E13", &[11, 12, 13]),
    ("E14", &[11, 12, 13]),
];

/// Attendance of 18 women at 14 social events in Natchez, Mississippi. Each event is one
/// hyperedge. Node payloads hold names and hyperedge payloads hold event labels.
///
/// A. Davis, B. B. Gardner and M. R. Gardner (1941), *Deep South*, University of Chicago
/// Press. Node order and names match the NetworkX dataset.
///
/// ```
/// let events = networky_hyper::datasets::davis_southern_women();
/// assert_eq!((events.node_count(), events.edge_count()), (18, 14));
/// assert_eq!(events.edge_rows().map(<[u32]>::len).sum::<usize>(), 89);
/// ```
pub fn davis_southern_women() -> Hypergraph<&'static str, &'static str> {
    Hypergraph::from_parts(
        WOMEN.to_vec(),
        EVENTS
            .iter()
            .map(|&(label, members)| (members.iter().copied(), label)),
    )
    .expect("static incidence list is valid")
}
