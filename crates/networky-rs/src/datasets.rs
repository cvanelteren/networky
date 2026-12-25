//! Small canonical social networks used throughout the literature.
//!
//! Node order and edges match the NetworkX datasets of the same name, so scores can be
//! compared index by index.
//!
//! ```
//! use networky::datasets;
//! let karate = datasets::karate_club();
//! assert_eq!((karate.node_count(), karate.edge_count()), (34, 78));
//! let florence = datasets::florentine_families();
//! assert_eq!(florence.nodes()[1], "Medici");
//! ```

use crate::Network;

#[rustfmt::skip]
const KARATE_EDGES: [(u32, u32); 78] = [
    (0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6), (0, 7), (0, 8),
    (0, 10), (0, 11), (0, 12), (0, 13), (0, 17), (0, 19), (0, 21), (0, 31),
    (1, 2), (1, 3), (1, 7), (1, 13), (1, 17), (1, 19), (1, 21), (1, 30),
    (2, 3), (2, 7), (2, 8), (2, 9), (2, 13), (2, 27), (2, 28), (2, 32),
    (3, 7), (3, 12), (3, 13), (4, 6), (4, 10), (5, 6), (5, 10), (5, 16),
    (6, 16), (8, 30), (8, 32), (8, 33), (9, 33), (13, 33), (14, 32), (14, 33),
    (15, 32), (15, 33), (18, 32), (18, 33), (19, 33), (20, 32), (20, 33), (22, 32),
    (22, 33), (23, 25), (23, 27), (23, 29), (23, 32), (23, 33), (24, 25), (24, 27),
    (24, 31), (25, 31), (26, 29), (26, 33), (27, 33), (28, 31), (28, 33), (29, 32),
    (29, 33), (30, 32), (30, 33), (31, 32), (31, 33), (32, 33),
];

/// Node IDs of the members who sided with the officer (node 33) after the split.
const KARATE_OFFICER: [u32; 17] = [
    9, 14, 15, 18, 20, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33,
];

const FLORENTINE_FAMILIES: [&str; 15] = [
    "Acciaiuoli",
    "Medici",
    "Castellani",
    "Peruzzi",
    "Strozzi",
    "Barbadori",
    "Ridolfi",
    "Tornabuoni",
    "Albizzi",
    "Salviati",
    "Pazzi",
    "Bischeri",
    "Guadagni",
    "Ginori",
    "Lamberteschi",
];

#[rustfmt::skip]
const FLORENTINE_EDGES: [(u32, u32); 20] = [
    (0, 1), (1, 5), (1, 6), (1, 7), (1, 8), (1, 9), (2, 3), (2, 4), (2, 5), (3, 4),
    (3, 11), (4, 6), (4, 11), (6, 7), (7, 12), (8, 13), (8, 12), (9, 10), (11, 12), (12, 14),
];

/// Zachary's karate club (34 members, 78 ties), unweighted.
///
/// W. W. Zachary (1977), "An information flow model for conflict and fission in small
/// groups", *Journal of Anthropological Research* 33, 452-473.
pub fn karate_club() -> Network {
    Network::from_edges(34, KARATE_EDGES).expect("static edge list is valid")
}

/// Faction joined by each karate club member after the split: `0` for the instructor
/// (node 0) and `1` for the officer (node 33).
pub fn karate_club_factions() -> Vec<u32> {
    let mut factions = vec![0; 34];
    for id in KARATE_OFFICER {
        factions[id as usize] = 1;
    }
    factions
}

/// Marriage ties among 15 Renaissance Florentine families (20 ties). Node payloads
/// hold the family names. The isolated Pucci family is omitted, as in NetworkX.
///
/// R. L. Breiger and P. E. Pattison (1986), "Cumulated social roles: The duality of
/// persons and their algebras", *Social Networks* 8, 215-256.
pub fn florentine_families() -> Network<&'static str> {
    Network::from_edges(15, FLORENTINE_EDGES)
        .expect("static edge list is valid")
        .with_attributes(|id| FLORENTINE_FAMILIES[id as usize], |_, _| ())
}
