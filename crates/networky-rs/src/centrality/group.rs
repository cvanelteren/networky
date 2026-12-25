//! Joint measures for a set of nodes. Every member ID must occur exactly once.
use crate::centrality::{
    Error,
    distance::{Search, costs, membership},
};
use crate::Network;

fn group_members(n: usize, group: &[u32], outside: usize) -> Result<Vec<bool>, Error> {
    if group.is_empty() || group.len() > n.saturating_sub(outside) {
        return Err(Error::InvalidParameter(
            "empty group or too few nodes outside it",
        ));
    }
    membership(n, group)
}

/// Fraction of non-members with a direct neighbour in the group.
pub fn group_degree<N, E>(g: &Network<N, E>, group: &[u32]) -> Result<f64, Error> {
    let n = g.node_count();
    let mut reached = group_members(n, group, 1)?;
    let mut count = 0;
    for &u in group {
        for link in g.neighbors(u).unwrap() {
            if !reached[link.node as usize] {
                reached[link.node as usize] = true;
                count += 1;
            }
        }
    }
    Ok(count as f64 / (n - group.len()) as f64)
}

/// Group closeness using minimum hop distance to any member. NetworkX 3.5
/// counts all outsiders in the numerator but sums only finite distances in
/// the denominator. This may exceed one in disconnected graphs.
pub fn group_closeness<N, E>(g: &Network<N, E>, group: &[u32]) -> Result<f64, Error> {
    closeness(g, group, None)
}

/// Group closeness with positive integer path lengths.
pub fn group_closeness_by_distance<N, E>(
    g: &Network<N, E>,
    group: &[u32],
    cost: impl Fn(&E) -> u32,
) -> Result<f64, Error> {
    closeness(g, group, Some(&costs(g.edges(), cost)?))
}

fn closeness<N, E>(
    g: &Network<N, E>,
    group: &[u32],
    lengths: Option<&[u32]>,
) -> Result<f64, Error> {
    let n = g.node_count();
    group_members(n, group, 0)?;
    let mut search = Search::new(n, false, lengths);
    search.run::<false, _, _>(g, group);
    let sum: u128 = search
        .order
        .iter()
        .map(|&v| u128::from(search.distance[v]))
        .sum();
    Ok(if sum == 0 {
        0.0
    } else {
        (n - group.len()) as f64 / sum as f64
    })
}

/// Average fraction of shortest paths between non-members visiting the group.
/// A path crossing several members contributes only once. Unreachable pairs
/// contribute zero. At least two nodes must be outside the group.
pub fn group_betweenness<N, E>(g: &Network<N, E>, group: &[u32]) -> Result<f64, Error> {
    betweenness(g, group, None)
}

/// Group betweenness on paths of minimum total positive integer length.
pub fn group_betweenness_by_distance<N, E>(
    g: &Network<N, E>,
    group: &[u32],
    cost: impl Fn(&E) -> u32,
) -> Result<f64, Error> {
    betweenness(g, group, Some(&costs(g.edges(), cost)?))
}

fn betweenness<N, E>(
    g: &Network<N, E>,
    group: &[u32],
    lengths: Option<&[u32]>,
) -> Result<f64, Error> {
    let n = g.node_count();
    let members = group_members(n, group, 2)?;
    let mut search = Search::new(n, true, lengths);
    // Count paths that enter the group, rather than subtracting two almost
    // equal path counts when very few routes hit a member.
    let mut hit = vec![0.0; n];
    let mut score = 0.0;
    for s in 0..n {
        if members[s] {
            continue;
        }
        search.run::<true, _, _>(g, &[s as u32]);
        hit[s] = 0.0;
        for &v in &search.order[1..] {
            if !search.paths[v].is_finite() {
                return Err(Error::Overflow);
            }
            if members[v] {
                hit[v] = search.paths[v];
            } else {
                let mut count = 0.0;
                for link in g.neighbors(v as u32).unwrap() {
                    let u = link.node as usize;
                    let len = lengths.map_or(1, |c| u64::from(c[link.edge as usize]));
                    if search.distance[u] + len == search.distance[v] {
                        count += hit[u];
                    }
                }
                if !count.is_finite() {
                    return Err(Error::Overflow);
                }
                hit[v] = count;
                if v > s {
                    score += count / search.paths[v];
                }
            }
        }
    }
    let outsiders = (n - group.len()) as f64;
    Ok(score / (outsiders * (outsiders - 1.0) * 0.5))
}

/// A group maximizing normalized group betweenness. Ties use lexicographic
/// order. The score is returned at full precision.
#[derive(Debug, Clone, PartialEq)]
pub struct ProminentGroup {
    pub nodes: Vec<u32>,
    pub score: f64,
}

/// Exact search for the best group of `size` nodes. This is combinatorial.
/// Supply an explicit budget for the number of candidate groups. An
/// insufficient budget returns an error before any searches are performed.
pub fn prominent_group<N, E>(
    g: &Network<N, E>,
    size: usize,
    max_candidates: usize,
) -> Result<ProminentGroup, Error> {
    let n = g.node_count();
    if size == 0 || size > n.saturating_sub(2) {
        return Err(Error::InvalidParameter("invalid group size"));
    }
    let mut choices = 1u128;
    for i in 0..size.min(n - size) {
        choices = choices * (n - i) as u128 / (i + 1) as u128;
        if choices > max_candidates as u128 {
            return Err(Error::InvalidParameter(
                "group search exceeds candidate budget",
            ));
        }
    }
    let mut group: Vec<_> = (0..size as u32).collect();
    let mut best = ProminentGroup {
        nodes: group.clone(),
        score: 0.0,
    };
    loop {
        let score = group_betweenness(g, &group)?;
        if score > best.score {
            best.nodes.clone_from(&group);
            best.score = score;
        }
        let Some(i) = (0..size)
            .rev()
            .find(|&i| (group[i] as usize) < n - size + i)
        else {
            break;
        };
        let next = group[i] + 1;
        for (j, id) in group[i..].iter_mut().enumerate() {
            *id = next + j as u32;
        }
    }
    Ok(best)
}
