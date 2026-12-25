//! Generic shortest-path dependency accumulation covering weighted Brandes,
//! subset betweenness, percolation centrality, and Newman load.

use super::{BetweennessOptions, Measure, PathScores};
use crate::Network;
use crate::centrality::{
    Error,
    distance::{Predecessors, Search, membership},
};

// Prefix and suffix sums avoid losing all the other states to cancellation
// when a single source is much stronger than the rest.
fn other_states(states: &[f64], n: usize) -> Result<Vec<f64>, Error> {
    if n < 3 || states.len() != n || states.iter().any(|&v| !v.is_finite() || v < 0.0) {
        return Err(Error::InvalidParameter(
            "percolation needs at least three nodes and one non-negative finite state per node",
        ));
    }
    let mut before = 0.0;
    let mut sums = vec![0.0; n];
    for (s, &v) in sums.iter_mut().zip(states) {
        *s = before;
        before += v;
    }
    let mut after = 0.0;
    for (s, &v) in sums.iter_mut().zip(states).rev() {
        *s += after;
        if !s.is_finite() {
            return Err(Error::Overflow);
        }
        if *s == 0.0 {
            return Err(Error::InvalidParameter(
                "percolation needs two positive states",
            ));
        }
        after += v;
    }
    Ok(sums)
}

pub(super) fn accumulate_into<N, E>(
    g: &Network<N, E>,
    lengths: Option<&[u32]>,
    measure: Measure<'_>,
    mut extra: Option<&mut PathScores>,
) -> Result<Vec<f64>, Error> {
    let n = g.node_count();
    let sampled = if let Measure::Sample(sources) = measure {
        if sources.len() < 2 {
            return Err(Error::InvalidParameter("need at least two sampled nodes"));
        }
        Some(membership(n, sources)?)
    } else {
        None
    };
    if extra.is_none() && g.edge_count() < n {
        use crate::centrality::forest::{Score, scores};
        let kind = match measure {
            Measure::Nodes(opts) => Some(Score::Nodes {
                normalized: opts.normalized,
                endpoints: opts.endpoints,
            }),
            Measure::Load => Some(Score::Nodes {
                normalized: true,
                endpoints: false,
            }),
            Measure::EdgeLoad => Some(Score::EdgeLoad),
            Measure::Edges => Some(Score::Edges),
            Measure::Sample(ids) => sampled.as_ref().map(|sources| Score::Sampled {
                sources,
                count: ids.len(),
            }),
            _ => None,
        };
        if let Some(result) = kind.and_then(|kind| scores(g, kind)) {
            return Ok(result);
        }
    }
    let lengths = lengths.filter(|c| c.iter().any(|&x| x != 1));
    let edges = matches!(
        measure,
        Measure::Edges | Measure::Subset(_, true) | Measure::EdgeLoad
    );
    let load = matches!(measure, Measure::Load | Measure::EdgeLoad);
    let endpoints = matches!(
        measure,
        Measure::Nodes(BetweennessOptions {
            endpoints: true,
            ..
        })
    );
    let targets = if let Measure::Subset(pairs, _) = measure {
        membership(n, pairs.sources)?;
        Some(membership(n, pairs.targets)?)
    } else {
        None
    };
    let denominators = if let Measure::Percolation(states) = measure {
        other_states(states, n)?
    } else {
        Vec::new()
    };
    let mut scores = vec![0.0; if edges { g.edge_count() } else { n }];
    if matches!(measure, Measure::EdgeLoad) {
        // Each source contributes one unit to every edge, even in a different component.
        scores.fill(n as f64);
    }
    if g.edge_count() == 0 || (extra.is_none() && !edges && !endpoints && n <= 2) {
        return Ok(scores);
    }
    let mut search = Search::new(n, !load, lengths);
    let mut pred = Predecessors::new(g);
    let mut dependency = vec![0.0; n];
    let sources = match measure {
        Measure::Subset(p, _) => Some(p.sources),
        Measure::Sample(sources) => Some(sources),
        _ => None,
    };
    let source_count = sources.map_or(n, <[u32]>::len);
    for i in 0..source_count {
        let s = sources.map_or(i, |ids| ids[i] as usize);
        if g.degree_of(s as u32) == Some(0) {
            continue;
        }
        if load {
            search.traverse::<false, _, _>(g, &[s as u32], Some(&mut pred));
        } else {
            search.traverse::<true, _, _>(g, &[s as u32], Some(&mut pred));
        }
        if endpoints {
            scores[s] += (search.order.len() - 1) as f64;
        }
        if let Some(result) = extra.as_deref_mut() {
            let mut total = 0u128;
            let mut harmonic = 0.0;
            for &w in &search.order[1..] {
                let d = search.distance[w];
                total += u128::from(d);
                harmonic += 1.0 / d as f64;
            }
            let peers = (search.order.len() - 1) as f64;
            result.closeness[s] = peers / total as f64 * (peers / (n - 1) as f64);
            result.harmonic[s] = harmonic;
        }
        for &w in search.order[1..].iter().rev() {
            if !load && !search.paths[w].is_finite() {
                return Err(Error::Overflow);
            }
            let predecessors = pred.row(w);
            let is_target = targets.as_ref().is_none_or(|t| t[w]);
            let split = load || (edges && !is_target);
            let delta = dependency[w];
            dependency[w] = 0.0;
            let share = if split {
                let count = predecessors.len() as f64;
                match measure {
                    Measure::EdgeLoad => delta / count,
                    Measure::Load => (1.0 + delta) / count,
                    _ => delta / count,
                }
            } else {
                0.0
            };
            let direct_load = matches!(measure, Measure::Load)
                && lengths.is_some()
                && predecessors[0].node as usize == s;
            if !direct_load {
                for link in predecessors {
                    let v = link.node as usize;
                    let contribution = if split {
                        share
                    } else {
                        (search.paths[v] / search.paths[w]) * (f64::from(is_target) + delta)
                    };
                    if edges {
                        scores[link.edge as usize] += contribution;
                    }
                    if let Some(result) = extra.as_deref_mut() {
                        result.edge_betweenness[link.edge as usize] += contribution;
                    }
                    dependency[v] += contribution + f64::from(matches!(measure, Measure::EdgeLoad));
                }
            }
            if !edges {
                scores[w] += if let Measure::Percolation(states) = measure {
                    delta * (states[s] / denominators[w])
                } else {
                    delta + f64::from(endpoints)
                };
            }
        }
        dependency[s] = 0.0;
    }
    let normalized = match measure {
        Measure::Nodes(opts) => opts.normalized,
        Measure::Subset(p, _) => p.normalized,
        _ => true,
    };
    let divisor = match measure {
        Measure::EdgeLoad => 1.0,
        Measure::Percolation(_) => (n - 2) as f64,
        _ if !normalized => 2.0,
        _ if edges || endpoints => n as f64 * (n - 1) as f64,
        _ if n <= 2 => 1.0,
        _ => (n - 1) as f64 * (n - 2) as f64,
    };
    for (v, value) in scores.iter_mut().enumerate() {
        let denominator = sampled.as_ref().map_or(divisor, |in_sample| {
            (source_count - usize::from(in_sample[v])) as f64 * (n - 2) as f64
        });
        *value /= denominator;
        if !value.is_finite() {
            return Err(Error::Overflow);
        }
    }
    Ok(scores)
}
