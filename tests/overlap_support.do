* Check the fit and predictions when a shift combination is unsupported.
version 16.1
clear
set seed 2054
set obs 1400
generate double t1 = rexponential(8)
generate double t2 = rexponential(6)
generate byte d1 = runiform() < .9
generate byte d2 = runiform() < .7
generate double a = 1 if mod(_n, 3) == 1
generate double b = 1 if mod(_n, 3) == 2
local spec failures(d1 d2) shift1(a b) shift2(none) nolog

* Each shift occurs, but no spell is ever exposed to both.
capture toehaz t1 t2, `spec' shiftinteract1(1 2) frailty(none)
assert _rc != 0
capture toehazselect t1 t2, `spec' shiftinteract1(1 2) maxpoints(1)
assert _rc != 0
constraint define 71 [hazard2]_cons = -1
capture toehaz t1 t2, `spec' shiftinteract1(1 2) constraints(71) ///
        frailty(none)
assert _rc == 459

quietly toehaz t1 t2, `spec' frailty(none)
scalar additive = e(ll)
constraint define 72 [postjoint1]_cons = -.75
quietly toehaz t1 t2, `spec' shiftinteract1(1 2) constraints(72) ///
        frailty(none)
assert e(converged) & abs(e(ll) - additive) < 1e-8
assert abs(_b[postjoint1:_cons] + .75) < 1e-10
preserve
quietly replace a = 0
quietly replace b = 0
scalar lograte = _b[hazard1:_cons] + _b[post1_1_1:_cons] + ///
        _b[post1_2_1:_cons] - .75
quietly predict double overlap, outcome(1) horizon(1) scheduled
assert abs(overlap - (1 - exp(-exp(lograte)))) < 1e-10
quietly toehazmargins, outcome(1) horizons(1) scheduled
matrix tab = r(table)
assert abs(tab[1, 3] - overlap) < 1e-10
restore

* Old local-preview estimates did not verify overlap identification.
program define remove_check, eclass
        ereturn local shiftchecked ""
end
remove_check
capture predict double unsupported, outcome(1) horizon(1) scheduled
assert _rc == 498
capture toehazmargins, outcome(1) horizons(1) scheduled
assert _rc == 498
program drop remove_check

* Nested windows confound the joint effect with the second main effect,
* even when that main effect has several lag bands.
quietly replace a = 0 if !missing(b)
capture toehaz t1 t2, `spec' shiftinteract1(1 2) shiftcuts1(1) frailty(none)
assert _rc != 0
constraint define 73 [post1_2_1]_cons = 0
quietly toehaz t1 t2, `spec' shiftinteract1(1 2) shiftcuts1(1) ///
        constraints(73) frailty(none)
assert e(converged) & "`e(shiftchecked)'" == "yes"

* With all states exposed, zero failures in one still preclude a finite
* unrestricted maximum. Fixing gamma at zero recovers the additive fit.
quietly replace a = . if mod(_n, 6) == 2
quietly replace d1 = 0 if a <= t1 & b <= t1
capture toehaz t1 t2, `spec' shiftinteract1(1 2) frailty(none)
assert _rc != 0
quietly toehaz t1 t2, `spec' frailty(none)
scalar additive = e(ll)
constraint define 74 [postjoint1]_cons = 0
quietly toehazselect t1 t2, `spec' shiftinteract1(1 2) ///
        constraints(74) maxpoints(1)
assert e(converged) & abs(e(ll) - additive) < 1e-8
assert "`e(shiftchecked)'" == "yes"

* Four exposed states can still confound the interaction with a lag band.
quietly replace d1 = runiform() < .9
quietly replace a = cond(mod(_n, 3) == 1, 0, .)
quietly replace b = cond(mod(_n, 3) == 1, 1, ///
        cond(mod(_n, 3) == 2, 0, .))
capture toehaz t1 t2, `spec' shiftinteract1(1 2) shiftcuts1(1) frailty(none)
assert _rc != 0
constraint define 75 [post1_1_2]_cons = 0
quietly toehaz t1 t2, `spec' shiftinteract1(1 2) shiftcuts1(1) ///
        constraints(75) frailty(none)
assert e(converged)

* Here every state occurs but the baseline covariate duplicates overlap.
quietly replace a = 0 if mod(_n, 4) < 2
quietly replace a = . if mod(_n, 4) >= 2
quietly replace b = cond(mod(_n, 2), 0, .)
generate byte joint = !missing(a, b)
generate byte sector = mod(_n, 7)
local covars x1(c.joint i.sector)
capture toehaz t1 t2, `spec' shiftinteract1(1 2) `covars' frailty(none)
assert _rc != 0
capture toehaz t1 t2, `spec' shiftinteract1(1 2) `covars' ///
        constraints(71) frailty(none)
assert _rc == 459
constraint define 77 [hazard1]1.sector = 0
capture toehaz t1 t2, `spec' shiftinteract1(1 2) `covars' ///
        constraints(77) frailty(none)
assert _rc == 459
constraint define 76 [hazard1]joint = 0
quietly toehaz t1 t2, `spec' shiftinteract1(1 2) `covars' ///
        constraints(76) frailty(none)
assert e(converged)
constraint drop 71/77

display "Overlap identification checks passed"
