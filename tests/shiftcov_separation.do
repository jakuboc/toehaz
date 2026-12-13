* Equal modifier slopes can diverge together across hazards.
version 16.1
clear
set obs 2200
set seed 411
generate byte grade = runiform() < .4
generate double a = 1
generate double b = 1 if !grade
generate double s = rexponential(5)
generate double t = rexponential(6)
generate byte d = runiform() < .75
generate byte e = runiform() < .75
replace d = 0 if grade & s >= a

local first failures(d e) shift1(a) shiftcov1(1: i.grade) nolog
local design `first' shift2(b) shiftcov2(1: i.grade)
local fit `design' frailty(none) vce(robust)

* For grade 1 the first post-trigger rate has exposure but no events.
* The second has no exposure, so the equality cannot pin down the slope.
constraint define 81 [post1_1_1]1.grade = [post2_1_1]1.grade
capture toehaz s t, `fit' constraints(81)
assert _rc == 459
capture toehazselect s t, `design' constraints(81) maxpoints(1)
assert _rc == 459

* An unrelated restriction leaves the same direction feasible.
constraint define 82 [hazard2]_cons = -1
capture toehaz s t, `fit' constraints(81 82)
assert _rc == 459

* Fixing the common slope supplies the missing information.
constraint define 83 [post1_1_1]1.grade = -.4
quietly toehaz s t, `fit' constraints(81 83)
assert e(converged) & abs(_b[post2_1_1:1.grade] + .4) < 1e-8

* Linking to an identified slope also suffices, even without time bands.
constraint define 84 [post1_1_1]1.grade = [hazard2]1.grade
quietly toehaz s t, `first' x2(i.grade) shift2(none) ///
        frailty(none) constraints(84)
assert e(converged) & _se[post1_1_1:1.grade] > 0
assert abs(_b[post1_1_1:1.grade] - _b[hazard2:1.grade]) < 1e-8

replace b = 1
quietly toehaz s t, `fit' constraints(81)
assert e(converged) & _se[post1_1_1:1.grade] > 0
assert abs(_b[post1_1_1:1.grade] - _b[post2_1_1:1.grade]) < 1e-8
scalar linked_ll = e(ll)
quietly toehazselect s t, `design' constraints(81) maxpoints(1)
assert e(converged) & abs(e(ll) - linked_ll) < 1e-6
constraint drop 81/84

display "Cross-hazard separation checks passed"
