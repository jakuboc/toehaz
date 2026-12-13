* Instantaneous hazards use the new band at a fractional lag cutoff.
version 16.1
clear
set obs 1200
set seed 203

generate double activation = runiform()
generate double renewal = runiform() * 2
generate byte renewed = runiform() < .9
generate byte activated = runiform() < .8
generate double score = rnormal()
replace score = 2 in 1
replace activation = .1 in 1
replace activated = 1 in 1
replace renewal = 2 in 1

local spec failures(renewed activated) shift1(other) shift2(none) ///
        frailty(none) nolog
quietly toehaz renewal activation, `spec' shiftcuts1(.4) ///
        shiftcov1(1: c.score)
assert e(converged)

* The forecast date .2 + .3 equals the band change .1 + .4.
scalar early = exp(_b[hazard1:_cons] + _b[post1_1_1:_cons] ///
        + 2 * _b[post1_1_1:score])
scalar late = exp(_b[hazard1:_cons] + _b[post1_1_2:_cons] ///
        + 2 * _b[post1_1_2:score])
predict double hazard in 1, statistic(hazard) horizon(.3) landmark(.2)
assert abs(hazard - late) < 1e-10 in 1

quietly toehazmargins in 1, statistic(hazard) ///
        horizons(.29999 .3 .30001) landmark(.2)
matrix table = r(table)
matrix slopes = r(J)
assert abs(table[1, 3] - early) < 1e-10
assert abs(table[2, 3] - late) < 1e-10
assert abs(table[3, 3] - late) < 1e-10
assert abs(slopes[2, 3]) < 1e-10
assert abs(slopes[2, 5] - 2 * late) < 1e-10

* Fitted keywords do not make like-named covariates history variables.
generate byte first = 1 + (runiform() < .5)
generate byte second = 3 - first
generate double other = rnormal()
generate double none = rnormal()
local modified shiftcov1(1: c.first c.none c.other)
quietly toehaz renewal activation, `spec' `modified' ties(first)
assert e(converged)
quietly toehazmargins in 1/5, horizons(1) intervene(2) ///
        at(first=(1 2) none=0 other=1)
assert rowsof(r(table)) == 6

* Actual ranking variables remain protected, including these names.
quietly toehaz renewal activation, `spec' `modified' ties(first second)
assert e(converged)
capture toehazmargins in 1/5, horizons(1) intervene(2) at(first=1)
assert _rc == 198

display "Verified fractional forecast cutoffs and covariate names"
