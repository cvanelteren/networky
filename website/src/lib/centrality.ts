import scores from '../data/club-scores.json'
import { graphs } from './data'
import { draw, fit } from './graph'

export const club = graphs.find((g) => g.id === 'karate')!
export const measures = [
  {
    name: 'Degree',
    goal: 'Direct reach',
    formula: 'k(v) = ∑<sub>u</sub> A<sub>vu</sub>',
    terms:
      'Each entry of the adjacency matrix A is one for a tie and zero otherwise. The row sum counts direct neighbors.',
    method: 'Read the length of each adjacency row. The graph already stores its row boundaries.',
    cost: 'O(n)',
    fact: 'Member 33 has 17 contacts, one more than member 0.',
    example: 'A message from 33 reaches 17 of the other 33 members in one step.',
    interpretation: 'Members 5 and 7 each have four contacts. Member 7 knows both 0 and 2, who also know each other. Degree counts both ties even if a message reaches the same people twice.',
  },
  {
    name: 'Betweenness',
    goal: 'Brokerage',
    formula: 'B(v) = 2 ∑<sub>s &lt; t</sub> σ<sub>st</sub>(v) / σ<sub>st</sub> / ((n − 1)(n − 2))',
    terms:
      'Exclude pairs containing v. Of the shortest paths between s and t, count the fraction passing through v. Unreachable pairs contribute zero. For fewer than three nodes the score is zero.',
    method:
      'Run breadth-first search from each source. Count shortest paths, then distribute credit back through predecessors in reverse distance order.',
    cost: 'O(n(n + m))',
    fact: 'Member 0 receives 43.8% of the shortest-path credit. Member 33 receives 30.4%.',
    example: 'Member 11 has only one contact, member 0. Every path from 11 to any other member starts with that tie.',
    interpretation: 'Several shortest paths can connect the same pair. Members 0 and 33 have four mutual contacts. Each contact receives a quarter of the credit for that pair.',
    rust: 'betweenness_hops',
    fallible: true,
  },
  {
    name: 'Closeness',
    goal: 'Mean distance',
    formula: 'C(v) = r² / ((n − 1) ∑<sub>u ∈ R</sub> d(v,u))',
    terms:
      'R contains the r other nodes reachable from v. Divide the reachable fraction by the mean hop distance to those nodes. Isolates score zero.',
    method:
      'Sum distances by breadth-first layers. Networky can run 64 searches together with bit masks. On a forest the work grows linearly with the graph.',
    cost: 'O(n(n + m))',
    fact: 'Member 0 reaches the other 33 members in 58 hops in total. Member 33 needs 60.',
    example: 'A message from 0 reaches everyone within three steps. From 33 the last delivery takes four.',
    interpretation: 'The mean distance from 0 is 58/33 hops. Its reciprocal gives a closeness of 0.569. Across disconnected groups, the reachable fraction also matters.',
  },
  {
    name: 'Eigenvector',
    goal: 'Neighbor scores',
    formula: 'Ax = λ<sub>max</sub>x, ‖x‖₂ = 1, x ≥ 0',
    terms:
      'A is the adjacency matrix. At each node, the sum of neighboring scores equals the local score times the largest eigenvalue.',
    method:
      'Start uniformly. Multiply by A + I and normalize to unit length each round. The identity shift prevents alternation on bipartite graphs.',
    cost: 'O(t(n + m))',
    fact: 'Member 2 ranks third with ten contacts, ahead of member 32 with twelve.',
    example: 'Members 33 and 0 lead the ranking. Member 2 knows 0 directly, while member 32 knows 33.',
    interpretation: 'Compare the sums of the scores of their neighbors. The ten contacts of 2 contribute more in total than the twelve contacts of 32.',
    fallible: true,
  },
  {
    name: 'PageRank',
    goal: 'Visit frequency',
    formula: 'p = 0.15 𝟙 / n + 0.85 Pᵀp',
    terms:
      'Each row of P splits probability equally among neighbors. An isolate uses a uniform row. At each step a visitor restarts uniformly with probability 0.15.',
    method:
      'Give each node the same initial probability. Pass 85% along edges and divide the rest equally among all nodes. At an isolate, redistribute the full share. Repeat until the scores settle.',
    cost: 'O(t(n + m))',
    fact: 'A random walker spends 10.1% of the time at member 33 and 9.7% at member 0.',
    example: 'Member 11 has only one contact. Whenever the walker follows an edge from 11, the next visit goes to member 0.',
    interpretation: 'A visit to 33 can lead back along the same edge. Such a return counts toward PageRank even though a shortest path would never retrace that step.',
    fallible: true,
  },
  {
    name: 'Harmonic',
    goal: 'Nearby reach',
    formula: 'H(v) = ∑<sub>u ≠ v</sub> 1 / d(v,u)',
    terms:
      'A neighbor contributes one, a friend of a friend contributes one half and an unreachable node contributes zero.',
    method:
      'Count the nodes in each layer of a breadth-first search. Divide each count by the distance in hops and add the results.',
    cost: 'O(n(n + m))',
    fact: 'Member 33 scores 23.250 and member 0 scores 23.167. Closeness reverses the order.',
    example: 'From member 33, the counts at distances one through four are 17, 6, 9 and 1. Each of the 17 direct contacts adds a full point.',
    interpretation: 'A change from two hops to one adds half a point. A change from four hops to three adds only a twelfth. Closeness treats both changes as one fewer hop.',
    rust: 'harmonic_hops',
  },
  {
    name: 'Katz',
    goal: 'Discounted walks',
    formula: 'y = 𝟙 + 0.1 Ay, x = y / ‖y‖₂',
    terms:
      'Every node starts with a baseline of one. Each extra step along a walk discounts its contribution by a factor of ten.',
    method:
      'Iterate the affine update and normalize after convergence. The attenuation must be below the reciprocal of the spectral radius of A.',
    cost: 'O(t(n + m))',
    fact: 'Member 33 leads with 0.331. Member 0 follows with 0.321.',
    example: 'Member 11 has one contact, member 0. From 11 there are 16 walks of length two through 0. One ends back at 11.',
    interpretation: 'At the default attenuation, those 16 walks add 0.16 before normalization. The single direct tie adds 0.1. Even a small weight per walk can matter when walks multiply.',
    fallible: true,
  },
  {
    name: 'Coreness',
    goal: 'Cohesion',
    formula: 'c(v) = max { k ∈ ℕ₀ | v ∈ K<sub>k</sub> }',
    terms:
      'The k-core Kₖ is the largest induced subgraph in which every member has at least k neighbors inside that subgraph.',
    method:
      'Peel away the lowest-degree vertices in batches. Move affected neighbors between degree buckets as their remaining degrees fall.',
    cost: 'O(n + m)',
    fact: 'Ten members belong to the 4-core. No member belongs to a 5-core.',
    example: 'Members 5 and 7 each start with four contacts. Only 7 remains in the 4-core.',
    interpretation: 'Member 5 loses a contact as soon as member 16 drops out. All four contacts of member 7 survive together. A tie counts only while both ends remain.',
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
