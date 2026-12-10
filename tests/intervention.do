version 16.1
quietly findfile toehaz_intervention_example.do
quietly do "`r(fn)'"
assert e(converged)
local design failures(dispatched cancelled invited) shift1(@3) ///
        shift2(@3 @1) shift3(none) closed1 closed3 ties(3 1 2)
local margins outcome(2) intervene(3) closeon(3=1) landmark(2) ///
        horizons(3 8) per(100)
capture toehaz td tc ti, `design' shiftinteract2(1 1)
assert _rc == 198
capture toehaz td tc ti, `design' shiftinteract2(1 3)
assert _rc == 198
capture toehazmargins, outcome(2) intervene(2) horizons(3)
assert _rc == 498

quietly toehaz td tc ti, `design' frailty(none) vce(cluster region)
scalar additive = e(ll)
quietly toehazmargins, `margins'
matrix plain = r(table)
matrix plain_v = r(V)
quietly predict double p if _n <= 15, outcome(2) horizon(2)

constraint define 81 [postjoint2]_cons = 0
quietly toehaz td tc ti, `design' shiftinteract2(1 2) constraints(81) ///
        frailty(none) vce(cluster region)
assert abs(e(ll) - additive) < 1e-6
quietly predict double q if _n <= 15, outcome(2) horizon(2)
assert abs(p - q) < 1e-7 in 1/15
quietly toehazmargins, `margins'
mata: assert(mreldif(st_matrix("plain"), st_matrix("r(table)")) < 1e-6)
mata: assert(mreldif(st_matrix("plain_v"), st_matrix("r(V)")) < 1e-6)

* Invitation affects cancellation exclusively through dispatch.
quietly toehaz td tc ti, failures(dispatched cancelled invited) ///
        shift1(@3) shift2(@1) shift3(none) closed1 closed3 ///
        frailty(none) vce(cluster region)
quietly toehazmargins, `margins'
matrix tab = r(table)
matrix cov = r(V)
local a exp(_b[hazard2:_cons])
local b (`a' * exp(_b[post2_1_1:_cons]))
forvalues k = 1/2 {
        local h : word `k' of 3 8
        foreach arm in now defer {
                local x exp(_b[hazard1:_cons])
                if "`arm'" == "now" {
                        local x (`x' * exp(_b[post1_1_1:_cons]))
                }
                local g (`x' + `a' - `b')
                local `arm' (1 - exp(-`h' * (`x' + `a')) - `x' * ///
                        exp(-`h' * `b') * (1 - exp(-`h' * `g')) / `g')
        }

        quietly nlcom (now: 100 * `now') (defer: 100 * `defer') ///
                (diff: 100 * (`now' - `defer'))
        mata: idx = (3 * `k' - 2)..(3 * `k')
        mata: assert(mreldif(st_matrix("tab")[idx, 3], st_matrix("r(b)")') ///
                < 1e-8)
        mata: assert(mreldif(st_matrix("cov")[idx, idx], ///
                st_matrix("r(V)")) < 1e-5)
}

* An irrelevant intervention produces a zero paired risk difference.
quietly toehaz td tc ti, failures(dispatched cancelled invited) ///
        shift2(@1) closed1 closed3 frailty(none)
quietly toehazmargins, `margins'
matrix tab = r(table)
assert abs(tab[3, 3]) < 1e-10 & abs(tab[6, 4]) < 1e-10

* Joint UH, person-specific updates, and the selector's final estimator.
constraint define 82 [u1]_cons = -.45
constraint define 83 [u2]_cons = -.65
constraint define 84 [u3]_cons = -.75
constraint define 85 [p000]_cons = 0
quietly toehaz td tc ti, `design' shiftinteract2(1 2) support(p000 p111) ///
        constraints(82/85) vce(cluster region)
assert e(converged)
quietly toehazmargins, `margins'
matrix tab = r(table)
assert abs(tab[1, 3] - tab[2, 3] - tab[3, 3]) < 1e-10
quietly toehazselect td tc ti, `design' shiftinteract2(1 2) ///
        exclude(p100 p010 p110 p001 p101 p011) starts(2) nolog
assert e(converged) & e(full_checked) & e(points) == 2
quietly toehazmargins, `margins'
assert r(N) > 0
display "Interaction and paired intervention checks passed"
