/- The four participants in the projection article are numbered A = 0 through D = 3. -/
namespace Networky.Examples

abbrev Person := Fin 4
abbrev Event := List Person
abbrev Record := List Event

def meetings : Record := [[0, 1, 2], [1, 2, 3]]
def conversations : Record := [[0, 1], [0, 2], [1, 2], [1, 3], [2, 3]]

def multiplicity (events : Record) (a b : Person) : Nat :=
  if a == b then 0 else events.countP fun e => e.contains a && e.contains b

def linked (events : Record) (a b : Person) : Bool :=
  multiplicity events a b > 0

def shareTwo (a b : Event) : Bool :=
  (a.filter fun u => b.contains u).length >= 2

theorem distinct_records : meetings ≠ conversations := by decide

theorem same_projection :
    ∀ a b : Person, linked meetings a b = linked conversations a b := by decide

theorem repeated_pair :
    multiplicity meetings 1 2 = 2 ∧ multiplicity conversations 1 2 = 1 := by decide

theorem meetings_overlap : shareTwo meetings[0] meetings[1] = true := by decide

theorem conversations_do_not_overlap :
    conversations.all (fun e => conversations.all (fun f => e == f || !shareTwo e f)) = true := by
  decide

theorem same_weighted_triangle :
    ∀ a b : Person, multiplicity [[0, 1, 2]] a b =
      multiplicity [[0, 1], [0, 2], [1, 2]] a b := by decide

end Networky.Examples
