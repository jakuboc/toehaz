* Validate trigger positions, design rank and estimation support.
version 16.1
clear
set seed 1949
set obs 1300
generate double score = rnormal()
generate byte plan = mod(_n, 3)
generate double renewal = rexponential(6)
generate double reminder = rexponential(4)
generate byte renewed = renewal < 18
generate byte sent = reminder < 18
replace renewal = min(renewal, 18)
replace reminder = min(reminder, 18)
generate double offer = 2 if plan > 0
local base failures(renewed sent) shift2(none) frailty(none) nolog

foreach bad in "0: score" "2: score" "1:" "1 score" "1: score, 1: plan" ///
        "1: score," "1: score,, 1: plan" {
        capture toehaz renewal reminder, `base' shiftcov1(`bad')
        assert _rc == 198
}
capture toehaz renewal reminder, `base' shift1(none) shiftcov1(1: score)
assert _rc == 198

* A constant, or only a reference level, supplies no new slope.
generate byte one = 1
foreach bad in "c.one" "i.one" {
        capture toehaz renewal reminder, `base' shiftcov1(1: `bad')
        assert _rc != 0
}

* No post-offer exposure in group zero. The base is deliberately plan 1.
local shifted `base' shift1(offer) shiftcov1(1: ib1.plan)
capture toehaz renewal reminder, `shifted'
assert _rc != 0
constraint define 71 [hazard2]_cons = -1
capture toehaz renewal reminder, `shifted' constraints(71)
assert _rc == 459
constraint define 72 [post1_1_1]0.plan = 0
quietly toehaz renewal reminder, `shifted' constraints(72)
assert e(converged) & abs(_b[post1_1_1:0.plan]) < 1e-10

* This time there is exposure but no post-offer failure for plan 0.
replace offer = 2 if plan == 0
replace renewed = 0 if plan == 0 & renewal >= offer
capture toehaz renewal reminder, `shifted'
assert _rc != 0
capture toehaz renewal reminder, `shifted' constraints(71)
assert _rc == 459
quietly toehaz renewal reminder, `shifted' constraints(72)
assert e(converged)
constraint drop 71 72

* Linking two separated slopes still permits a common divergence.
constraint define 73 [post1_1_1]0.plan = [post1_1_2]0.plan
capture toehaz renewal reminder, `shifted' shiftcuts1(3) constraints(73)
assert _rc == 459
constraint define 74 [post1_1_1]0.plan = -[post1_1_2]0.plan
quietly toehaz renewal reminder, `shifted' shiftcuts1(3) constraints(74)
assert e(converged)
constraint drop 73 74

* Reversing the base cannot hide the separating direction.
capture toehaz renewal reminder, `base' shift1(offer) shiftcov1(1: i.plan)
assert _rc != 0

* A baseline slope can go to minus infinity while positive post slopes
* cancel it in every exposed band. Each shifted band alone looks valid.
replace renewed = renewal < 18 & !(plan == 0 & renewal < offer)
capture toehaz renewal reminder, `shifted' x1(ib1.plan) shiftcuts1(3)
assert _rc != 0

* Full factorial notation, defaults and independent main effects.
replace renewed = renewal < 18
replace score = . in 1/5
quietly toehaz renewal reminder, `base' shiftcov1(1: c.score##ib1.plan)
assert e(converged) & e(N) == _N - 5
assert _se[post1_1_1:2.plan#c.score] > 0
assert e(sample) == !missing(score)
capture scalar unwanted = _b[hazard1:score]
assert _rc != 0
quietly toehazmargins, horizons(1) at(plan=0 1 2 score=1)
assert r(N) == e(N)

* Omitted duplicate slopes still restrict the estimable profiles.
generate double copy = score
quietly toehaz renewal reminder, `base' shiftcov1(1: c.score c.copy)
assert e(converged)
capture toehazmargins, horizons(1) at(score=1)
assert _rc == 498
quietly toehazmargins, horizons(1) at(score=1 copy=1)
assert r(N) == e(N)
display "Shift modifier identification and syntax checks passed"
