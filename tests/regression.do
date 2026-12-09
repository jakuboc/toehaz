* Run from the repository root with Stata's Python already configured.
version 16.1
clear
set seed 19041
set obs 800
generate long id = _n
generate double entry = td(10dec2019) + mod(id, 28)
generate double x = rnormal()
generate double t1 = -ln(runiform()) / 0.06
generate double t2 = -ln(runiform()) / 0.08
forvalues j = 1/2 {
        generate byte d`j' = t`j' < 50
        replace t`j' = min(t`j', 50)
}

* Without frailty or shifts both intercepts have a closed-form MLE.
toehaz t1 t2 if id <= 700, failures(d1 d2) id(id) ///
        shift1(none) shift2(none) frailty(none) vce(robust) nolog
assert e(converged) & e(N) == 700
assert e(sample) == (id <= 700)
assert e(segments1) == 700 & e(segments2) == 700
assert "`e(vce)'" == "robust"
scalar expected = 0

forvalues j = 1/2 {
        quietly summarize d`j' if e(sample), meanonly
        local D = r(sum)
        quietly summarize t`j' if e(sample), meanonly
        local H = `D' / r(sum)
        assert abs(_b[hazard`j':_cons] - ln(`H')) < 1e-7
        scalar expected = expected + `D' * (ln(`H') - 1)
        generate double score`j' = d`j' - `H' * t`j' if e(sample)
        quietly summarize score`j' if e(sample)
        local variance = r(Var) * r(N) / `D'^2
        assert abs(_se[hazard`j':_cons]^2 - `variance') < 1e-7
}
assert abs(e(ll) - expected) < 1e-7

* Earlier loss of monitoring closes the receiving risk set.
replace t2 = 4 in 1/10
replace d2 = 0 in 1/10
quietly count if !d2 & t2 < t1
local shortened = r(N)
toehaz t1 t2, failures(d1 d2) shift2(none) frailty(none) nolog
assert e(shortened1) == `shortened' & e(shortened2) == 0
toehaz t1 t2, failures(d1 d2) shift2(none) closed2 frailty(none) nolog
assert e(shortened1) == 0

* Require an order, including for a one-way endogenous shift.
replace t1 = 10 in 1/3
replace t2 = 10 in 1/3
replace d1 = 1 in 1/3
replace d2 = 1 in 1/3
capture toehaz t1 t2, failures(d1 d2) frailty(none)
assert _rc == 459
generate byte ordering = 1 + mod(id, 2)
generate double extra = cond(mod(id, 4), 2 + mod(id, 15), .)

toehaz t1 t2, failures(d1 d2) x1(x) shift1(other extra) ///
        shiftcuts1(3) shiftcuts2(5) duration1(15) calendar(month) ///
        origin(entry) ties(ordering) frailty(none) nolog
assert e(converged)
assert _se[post1_2_2:_cons] > 0
matrix initial = e(b)
scalar oldll = e(ll)
toehaz t1 t2, failures(d1 d2) x1(x) shift1(other extra) ///
        shiftcuts1(3) shiftcuts2(5) duration1(15) calendar(month) ///
        origin(entry) ties(ordering) frailty(none) from(initial) nolog
assert abs(e(ll) - oldll) < 1e-6

* The same month boundaries on the absolute daily clock reproduce the fit.
matrix month_b = e(b)
matrix month_V = e(V)
local jan = td(01jan2020)
local feb = td(01feb2020)
quietly toehaz t1 t2, failures(d1 d2) x1(x) shift1(other extra) ///
        shiftcuts1(3) shiftcuts2(5) duration1(15) calendarcuts(`jan' `feb') ///
        origin(entry) ties(ordering) frailty(none) nolog
assert e(converged) & abs(e(ll) - oldll) < 1e-7
mata: assert(mreldif(st_matrix("month_b"), st_matrix("e(b)")) < 1e-7)
mata: assert(mreldif(st_matrix("month_V"), st_matrix("e(V)")) < 1e-7)

* One order applied to all ties agrees with the same per-subject order.
replace ordering = 2
toehaz t1 t2, failures(d1 d2) ties(second) frailty(none) nolog
scalar oldll = e(ll)
toehaz t1 t2, failures(d1 d2) ties(ordering) frailty(none) nolog
assert abs(e(ll) - oldll) < 1e-8

* Stata constraints also apply to the generated time equations.
constraint free
local c = r(free)
constraint define `c' [post1_1_1]_cons = 0
toehaz t1 t2, failures(d1 d2) ties(first) constraints(`c') ///
        frailty(none) trace
assert abs(_b[post1_1_1:_cons]) < 1e-8
constraint drop `c'

* Cluster scores are sums over subjects. Check the full 2 x 2 sandwich.
generate str6 firm = string(mod(id, 32)) if mod(id, 17)
toehaz t1 t2, failures(d1 d2) id(id) shift1(none) shift2(none) ///
        frailty(none) vce(cluster firm) nolog
assert e(sample) == !missing(firm)
assert e(N_clust) == 32 & "`e(clustvar)'" == "firm"
assert "`e(vce)'" == "cluster"
matrix bread = e(V_modelbased)
matrix clustered = e(V)
preserve
        keep if e(sample)
        forvalues j = 1/2 {
                generate double u`j' = d`j' - t`j' * exp(_b[hazard`j':_cons])
        }
        collapse (sum) u1 u2, by(firm)
        matrix accum meat = u1 u2, noconstant
        matrix expected_V = (32 / 31) * bread * meat * bread'
        mata: assert(mreldif(st_matrix("expected_V"), ///
                st_matrix("clustered")) < 1e-10)
restore

* The restricted fit combines both hazards' scores within each firm.
constraint free
local equal = r(free)
constraint define `equal' [hazard1]_cons = [hazard2]_cons
quietly toehaz t1 t2, failures(d1 d2) shift1(none) shift2(none) ///
        frailty(none) constraints(`equal') vce(cluster firm)
constraint drop `equal'
matrix constrained = e(V)
preserve
        keep if e(sample)
        generate double failures = d1 + d2
        generate double days = t1 + t2
        quietly summarize failures, meanonly
        local events = r(sum)
        quietly summarize days, meanonly
        local rate = `events' / r(sum)
        assert abs(_b[hazard1:_cons] - ln(`rate')) < 1e-7
        generate double firm_score = failures - `rate' * days
        collapse (sum) firm_score, by(firm)
        generate double squared = firm_score^2
        quietly summarize squared, meanonly
        scalar variance = (_N / (_N - 1)) * r(sum) / `events'^2
        mata: assert(mreldif(st_matrix("constrained"), ///
                J(2, 2, st_numscalar("variance"))) < 1e-8)
restore

* Finite windows in both equations, one open-ended external trigger,
* and equation-specific changes in the covariate slopes.
generate double end1 = t2 + 5 if d2
generate double end2 = t1 + 9 if d1
generate double z = rnormal()
generate byte plan = mod(id, 3)
local design failures(d1 d2) id(id) ties(ordering) x1(x i.plan) x2(z) ///
        duration1(15 30) durint1(x i.plan) duration2(20) durint2(z) ///
        shift1(other extra) shiftstops1(end1 .) shiftstops2(end2) ///
        frailty(none) nolog
quietly toehaz t1 t2 if !missing(firm), `design'
matrix plain = e(b)
scalar plainll = e(ll)
toehaz t1 t2, `design' vce(cluster firm)
assert e(converged) & e(N_clust) == 32
assert _se[dur1_2:x] > 0 & _se[dur1_3:2.plan] > 0 & _se[dur2_2:z] > 0
assert abs(e(ll) - plainll) < 1e-7
mata: assert(mreldif(st_matrix("e(b)"), st_matrix("plain")) < 1e-7)

capture toehaz t1 t2, failures(d1 d2) durint1(x)
assert _rc == 198
capture toehaz t1 t2, failures(d1 d2) shift1(other extra) shiftstops1(end1)
assert _rc == 198
capture toehaz t1 t2 if firm == "2", failures(d1 d2) vce(cluster firm)
assert _rc == 459
generate double invalid_stop = extra - 1
capture toehaz t1 t2, failures(d1 d2) shift1(extra) ///
        shiftstops1(invalid_stop) shift2(none)
assert _rc == 459

display "toehaz Stata regression checks passed"
