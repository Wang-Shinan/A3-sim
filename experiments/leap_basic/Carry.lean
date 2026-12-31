import Std

/- A finite admission rule for one decoded A3 action chunk. The observer supplies
   the carry request and phase. Geometry is a conservative enclosure of the
   known source fixture. No theorem about cookie count or contact is assumed. -/
namespace Carry

inductive Load | empty | bilateral | unknown deriving DecidableEq, Repr
inductive Decision | pass | observe | reopen deriving DecidableEq, Repr

def decide (transfer sourceClose inside : Bool) (load : Load) : Decision :=
  if !transfer || !sourceClose then .pass
  else match load with
    | .bilateral => .pass
    | .empty => if inside then .reopen else .observe
    | .unknown => .observe

theorem admittedCarry (inside : Bool) (load : Load)
    (h : decide true true inside load = .pass) : load = .bilateral := by
  cases inside <;> cases load <;> simp_all [decide]

theorem reopenAtSource (transfer sourceClose inside : Bool) (load : Load)
    (h : decide transfer sourceClose inside load = .reopen) :
    transfer = true ∧ sourceClose = true ∧ inside = true ∧ load = .empty := by
  cases transfer <;> cases sourceClose <;> cases inside <;> cases load <;> simp_all [decide]

theorem otherMotions (sourceClose inside : Bool) (load : Load) :
    decide false sourceClose inside load = .pass := by simp [decide]

#print axioms admittedCarry
#print axioms reopenAtSource
#print axioms otherMotions

def code : Decision → Nat
  | .pass => 0 | .observe => 1 | .reopen => 2

end Carry

/-- Enumerate the exact checked rule once. Python consumes this finite table. -/
def main : IO Unit := do
  for transfer in [false, true] do
    for sourceClose in [false, true] do
      for inside in [false, true] do
        for load in [Carry.Load.empty, .bilateral, .unknown] do
          IO.println s!"ROW {Carry.code (Carry.decide transfer sourceClose inside load)}"
