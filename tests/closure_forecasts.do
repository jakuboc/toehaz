* Natural-course risk when a dispatch permanently closes invitation.
version 16.1
clear
set seed 1830
set obs 1200
generate int region = ceil(_n / 20)
generate double dispatch = rexponential(8)
generate double invite = rexponential(4)
generate double cancel = rexponential(6)
replace dispatch = 1 in 1
replace invite = 1 in 1
replace cancel = 10 in 1
generate double tc = min(cancel, 12)
generate double td = min(dispatch, tc)
generate double ti = min(invite, td)
generate byte dispatched = dispatch == td
generate byte invited = invite == ti
generate byte cancelled = cancel == tc

local spec failures(dispatched cancelled invited) shift1(none) ///
        shift2(@3) shift3(none) closed1 closed3 vce(cluster region)
quietly toehaz td tc ti, `spec' frailty(none)
assert e(converged)

* Integrate over which event happens first. Once dispatched without
* an invitation, only the baseline cancellation rate applies.
local h 3
local d exp(_b[hazard2:_cons])
local a exp(_b[hazard3:_cons])
local x exp(_b[hazard1:_cons])
local r (`a' + `x' + `d')
local q (`d' * exp(_b[post2_1_1:_cons]))
local s0 exp(-`h' * `r')
local si (`a' * (exp(-`h' * `q') - `s0') / (`r' - `q'))
local sx (`x' * (exp(-`h' * `d') - `s0') / (`r' - `d'))
quietly nlcom (risk: 1 - `s0' - `si' - `sx')
matrix exact = r(b)
matrix covariance = r(V)

local natural outcome(2) closeon(3=1)
predict double risk in 2/5, `natural' horizon(`h')
assert abs(risk - exact[1, 1]) < 1e-10 in 2/5
quietly toehazmargins in 2/5, `natural' horizons(`h')
matrix reported = r(table)
assert abs(reported[1, 3] - exact[1, 1]) < 1e-10
mata: assert(mreldif(st_matrix("covariance"), st_matrix("r(V)")) < 1e-8)

* A previous dispatch and invitation on the same day already rule out
* an intervention on invitation. Row 1 requires no order in this cohort.
local policy `natural' intervene(3) landmark(2) horizons(3)
quietly toehazmargins, `policy'
matrix full = r(table)
scalar included = r(N)
quietly toehazmargins if _n > 1, `policy'
assert r(N) == included
mata: assert(mreldif(st_matrix("full"), st_matrix("r(table)")) < 1e-10)

* For an ordinary forecast that same account contributes history. Its
* invitation must precede its dispatch, as declared by the fitted order.
capture predict double ordered in 1, `natural' landmark(2) horizon(3)
assert _rc == 498
quietly toehaz td tc ti, `spec' frailty(none) ties(3 1 2)
predict double ordered in 1, `natural' landmark(2) horizon(3)
assert abs(ordered - (1 - exp(-3 * `q'))) < 1e-10 in 1
display "Natural closure and eligible-history checks passed"
