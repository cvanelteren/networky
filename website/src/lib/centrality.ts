import scores from '../data/club-scores.json'
import { graphs } from './data'
import { draw, fit } from './graph'

export const club = graphs.find((g) => g.id === 'karate')!
export const measures = [
  {
    name: 'Degree',
    goal: 'Direct reach',
    question: 'Who has the most contacts?',
    formula: 'k(v) = ∑<sub>u</sub> A<sub>vu</sub>',
    terms:
      'Each entry of the adjacency matrix A is one for a tie and zero otherwise. The row sum counts direct neighbors.',
    method: 'Read the length of each adjacency row. The graph already stores its row boundaries.',
    cost: 'O(n)',
    fact: 'Member 33 has 17 contacts, one more than member 0.',
  },
  {
    name: 'Betweenness',
    goal: 'Brokerage',
    question: 'Who connects otherwise distant groups?',
    formula: 'B(v) = 2 ∑<sub>s &lt; t</sub> σ<sub>st</sub>(v) / σ<sub>st</sub> / ((n − 1)(n − 2))',
    terms:
      'Exclude pairs containing v. Of the shortest paths between s and t, count the fraction passing through v. Unreachable pairs contribute zero. For fewer than three nodes the score is zero.',
    method:
      'Run breadth-first search from each source. Count shortest paths, then distribute credit back through predecessors in reverse distance order.',
    cost: 'O(n(n + m))',
    fact: 'Member 0 carries 43.8% of shortest-path credit. Member 33 carries 30.4%.',
    rust: 'betweenness_hops',
    fallible: true,
  },
  {
    name: 'Closeness',
    goal: 'Speed',
    question: 'Who is a short trip from everyone else?',
    formula: 'C(v) = r² / ((n − 1) ∑<sub>u ∈ R</sub> d(v,u))',
    terms:
      'R contains the r other nodes reachable from v. Divide the reachable fraction by the mean hop distance to those nodes. Isolates score zero.',
    method:
      'Sum distances by breadth-first layers. The implementation can batch 64 searches using bit masks and uses a linear pass on forests.',
    cost: 'O(n(n + m))',
    fact: 'The 33 trips from member 0 take 58 hops in total. Starting at member 33 takes 60.',
  },
  {
    name: 'Eigenvector',
    goal: 'Prestige',
    question: 'Who knows other well-connected people?',
    formula: 'Ax = λ<sub>max</sub>x, ‖x‖₂ = 1, x ≥ 0',
    terms:
      'A is the adjacency matrix. At each node, the sum of neighboring scores equals the node’s score times the largest eigenvalue.',
    method:
      'Start uniformly. Multiply by A + I and normalize to unit length each round. The identity shift prevents alternation on bipartite graphs.',
    cost: 'O(t(n + m))',
    fact: 'Member 33 leads. Member 2 comes third despite having fewer ties than member 32.',
    fallible: true,
  },
  {
    name: 'PageRank',
    goal: 'Damped flow',
    question: 'Where does a wandering visitor spend time?',
    formula: 'p = 0.15 𝟙 / n + 0.85 Pᵀp',
    terms:
      'Each row of P splits probability equally among neighbors. An isolate uses a uniform row. At each step a visitor restarts uniformly with probability 0.15.',
    method:
      'Start with equal mass, send each node’s damped share along its edges and redistribute restart and dangling mass until the vector stabilizes.',
    cost: 'O(t(n + m))',
    fact: 'A visitor spends about 10.1% of the time at member 33 and 9.7% at member 0.',
    fallible: true,
  },
  {
    name: 'Harmonic',
    goal: 'Nearby reach',
    question: 'Who can reach many people in a few steps?',
    formula: 'H(v) = ∑<sub>u ≠ v</sub> 1 / d(v,u)',
    terms:
      'A neighbor contributes one, a friend of a friend contributes one half and an unreachable node contributes zero.',
    method:
      'Count newly reached nodes in each breadth-first layer and divide that count by the layer’s hop distance. Sum the contributions across layers.',
    cost: 'O(n(n + m))',
    fact: 'Member 33 edges out member 0 by 0.083. Closeness puts them in the opposite order.',
    rust: 'harmonic_hops',
  },
  {
    name: 'Katz',
    goal: 'Indirect influence',
    question: 'Who benefits from repeated introductions?',
    formula: 'y = 𝟙 + 0.1 Ay, x = y / ‖y‖₂',
    terms:
      'Every node starts with a baseline of one. Each extra step along a walk discounts its contribution by a factor of ten.',
    method:
      'Iterate the affine update and normalize after convergence. The attenuation must be below the reciprocal of the spectral radius of A.',
    cost: 'O(t(n + m))',
    fact: 'Member 33 leads with 0.331. Member 0 follows with 0.321.',
    fallible: true,
  },
  {
    name: 'Coreness',
    goal: 'Cohesion',
    question: 'Who stays in a densely connected core?',
    formula: 'c(v) = max { k ∈ ℕ₀ | v ∈ K<sub>k</sub> }',
    terms:
      'The k-core Kₖ is the largest induced subgraph in which every member has at least k neighbors inside that subgraph.',
    method:
      'Peel away the lowest-degree vertices in batches. Move affected neighbors between degree buckets as their remaining degrees fall.',
    cost: 'O(n + m)',
    fact: 'Ten members share the highest core number, four. None remain at five.',
    python: 'core_number',
    rust: 'core_number',
  },
].map((item, i) => {
  const id = item.name.toLowerCase(),
    rust = item.rust ?? id,
    python = item.python ?? id
  const values = scores[i],
    order = values.map((_, j) => j).sort((a, b) => values[b] - values[a])
  const highest = order.filter((j) => values[j] === values[order[0]])
  const ranks = values.map((v) => 1 + values.filter((x) => x > v + 1e-12).length)
  return {
    ...item,
    id,
    rust,
    python,
    values,
    order,
    highest,
    ranks,
    rustCode: `use networky::{Centrality, datasets};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let g = datasets::karate_club();
    let scores = g.${rust}()${item.fallible ? '?' : ''};
    println!("{:?}", scores);
    Ok(())
}`,
    pythonCode: `import networky as ny

g = ny.karate_club()
scores = g.${python}()
print(scores)`,
  }
})
export function diagram(m: (typeof measures)[number], large = false) {
  const [w, h] = large ? [640, 400] : [360, 240]
  return draw(club, fit(club.positions.stress_sgd, w, h, 26), {
    w,
    h,
    score: m.values.map((v) => (v / m.values[m.order[0]]) ** 2),
    colors: m.ranks.map((r) => (r === 1 ? 2 : r <= 5 ? 1 : 0)),
    labels: large ? m.order.slice(0, 5) : m.highest.slice(0, 2),
    size: large ? 1.18 : 0.91,
  })
}
