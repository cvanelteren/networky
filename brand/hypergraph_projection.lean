/-! Machine check of the claims drawn in `fig_hypergraph_vs_clique`.
Run: `lean brand/hypergraph_projection.lean` (core Lean, no Mathlib). -/

/-- Weight of the pair `(u, v)` in the clique projection: hyperedges containing both. -/
def weight (h : List (List Nat)) (u v : Nat) : Nat :=
  (h.filter fun e => e.contains u && e.contains v).length

/-- Weighted clique projections agree on all distinct vertex pairs below `n`. -/
def sameProjection (n : Nat) (a b : List (List Nat)) : Bool :=
  (List.range n).all fun u => (List.range n).all fun v =>
    u == v || weight a u v == weight b u v

def triangle : List (List Nat) := [[0, 1, 2]]
def pairs : List (List Nat) := [[0, 1], [0, 2], [1, 2]]
-- vertex k here is vertex k+1 in the figure
def octaA : List (List Nat) := [[3, 4, 5], [0, 1, 3], [1, 2, 5], [0, 2, 4]]
def octaB : List (List Nat) := [[0, 1, 2], [0, 3, 4], [1, 3, 5], [2, 4, 5]]

theorem triangle_vs_pairs : sameProjection 3 triangle pairs = true ∧ triangle ≠ pairs := by
  decide

theorem octa_three_uniform : (octaA ++ octaB).all (fun e => e.length == 3) = true := by
  decide

theorem octa_same_projection : sameProjection 6 octaA octaB = true := by decide

/-- No hyperedge is shared, so the two hypergraphs are different. -/
theorem octa_disjoint : octaA.all (fun e => !octaB.contains e) = true := by decide
