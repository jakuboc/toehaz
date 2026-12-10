* Three distinct entry histories for the first invitation (equation 3).
version 16.1
clear
set seed 120531
set obs 1000
generate long account = _n
generate byte kind = runiform() < .5
generate double factor = cond(kind, .45, 1.8)
generate double invitation = rexponential(8) / factor
generate double dispatch = rexponential(12) / factor
generate double cancellation = rexponential(16) / factor
generate byte active = mod(account, 10) == 1
replace invitation = 0 if active

/*
The first three accounts have the same dispatch at time 2 and later
cancellation. At entry they were already invited, newly invited, and
censored without invitation, respectively. A fourth, previously invited
account cancels precisely at entry, before incident invitations in ties().
*/
replace invitation = 0 in 2/4
replace active = 1 in 4
replace dispatch = 2 in 1/4
replace cancellation = 8 in 1/3
replace cancellation = 0 in 4

generate double tc = min(cancellation, 24)
generate double td = min(dispatch, tc)
generate double ti = min(invitation, td)
generate byte dispatched = td == dispatch
generate byte cancelled = tc == cancellation
generate byte invited = ti == invitation & !active & account != 3
generate double onset = ti if active | invited
generate byte zero = 0

local design failures(dispatched cancelled invited) id(account) ///
        closed1 closed3 ties(2 1 3) shift3(none) shiftcuts2(3) ///
        shiftinteract2(1 2) nolog
local modeled shift1(@3) shift2(@3 @1)
local external shift1(onset) shift2(onset @1)
local target outcome(2) closeon(3=1)
local select `target' intervene(3) landmark(0) horizons(1)
quietly count if invited
local incidents = r(N)

foreach value in 1 2 . {
        preserve
        if `value' == 1 {
                quietly replace active = 1 in 2
        }
        else {
                quietly replace active = `value' in 1
        }
        capture toehaz td tc ti, `design' `modeled' entryactive3(active)
        local rc = _rc
        restore
        assert `rc' == 459
}

preserve
quietly replace ti = 1 in 1
capture toehaz td tc ti, `design' `modeled' entryactive3(active)
local rc = _rc
restore
assert `rc' == 459

tempfile saved
constraint define 81 [u1]_cons = -.45
constraint define 82 [u2]_cons = -.65
constraint define 83 [u3]_cons = -.75
constraint define 84 [p000]_cons = 0

foreach model in none joint {
        local options frailty(none)
        if "`model'" == "joint" {
                local options support(p000 p111) constraints(81/84)
        }

        * An external onset changes the receivers and no failure flags.
        quietly toehaz td tc ti, `design' `external' `options'
        assert e(converged)
        scalar external_ll = e(ll)
        matrix external_b = e(b)
        matrix external_V = e(V)

        quietly toehaz td tc ti, `design' `modeled' `options' ///
                entryactive3(active)
        assert e(converged) & e(events3) == `incidents'
        assert abs(e(ll) - external_ll) < 1e-7
        mata: assert(mreldif(st_matrix("e(b)"), st_matrix("external_b")) ///
                < 1e-7)
        mata: assert(mreldif(st_matrix("e(V)"), st_matrix("external_V")) ///
                < 1e-7)

        estimates save "`saved'", replace
        ereturn clear
        estimates use "`saved'"
        assert "`e(entryactive3)'" == "active"

        predict double already in 1/3, `target' track(3) ///
                statistic(state) component(s_1) horizon(0)
        assert abs(already - (account != 3)) < 1e-12 in 1/3

        predict double incidence in 1/3, outcome(3) horizon(1)
        assert missing(incidence) in 1/2
        assert incidence == 0 in 3

        * A natural failure at entry updates the type weights only in row 2.
        local cell pooled
        scalar prior = 1
        local last 0
        if "`model'" == "joint" {
                local cell p000
                local last 1
                matrix W = e(mixing)
                scalar prior = W[1, 1]
        }
        predict double prob in 1/3, statistic(posterior) component(`cell')
        assert abs(prob - prior) < 1e-12 if inlist(account, 1, 3)
        if "`model'" == "joint" {
                assert abs(prob - prior / (prior + (1 - prior) * ///
                        exp(_b[u3:_cons]))) < 1e-12 in 2
        }

        /*
        At time 3 the invitation band changes. The dispatch at 2 added
        the interaction for rows 1 and 2, without restarting their clocks.
        Independently integrate history and survival for each type.
        */
        generate double numerator = 0 in 1/3
        generate double denominator = 0 in 1/3
        forvalues k = 0/`last' {
                local w = cond(`k', 1 - prior, prior)
                forvalues j = 1/3 {
                        local r`j' exp(_b[hazard`j':_cons])
                        if `k' {
                                local r`j' (`r`j'' * exp(_b[u`j':_cons]))
                        }
                }
                generate double first = `r2' * ///
                        exp((account != 3) * _b[post2_1_1:_cons]) in 1/3
                generate double overlap = exp(_b[post2_2_1:_cons] + ///
                        (account != 3) * _b[postjoint2:_cons]) in 1/3
                generate double post = `r2' * overlap * ///
                        exp((account != 3) * _b[post2_1_2:_cons]) in 1/3
                generate double x = `r1' * ///
                        exp((account != 3) * _b[post1_1_1:_cons]) in 1/3
                generate double weight = `w' * x * (`r3')^invited * ///
                        exp(-2 * x - (2 + overlap) * first) in 1/3
                quietly replace numerator = numerator + weight * ///
                        (1 - exp(-.5 * post)) in 1/3
                quietly replace denominator = denominator + weight in 1/3
                drop first overlap post x weight
        }
        predict double risk in 1/3, `target' landmark(3) horizon(.5)
        assert abs(risk - numerator / denominator) < 1e-10 in 1/3
        quietly toehazmargins in 1/3, `target' landmark(3) horizons(.5)
        assert r(N) == 3
        matrix risks = r(table)
        quietly summarize risk in 1/3, meanonly
        assert abs(risks[1, 3] - r(mean)) < 1e-10

        * The pre-incident landmark includes rows 2 and 3 only.
        quietly toehazmargins in 1/3, `select'
        assert r(N) == 2
        matrix arms = r(table)
        quietly toehazmargins in 2/3, `select'
        mata: assert(mreldif(st_matrix("r(table)"), st_matrix("arms")) ///
                < 1e-10)
        drop already incidence prob numerator denominator risk
}

* Without permanent closure, only genuinely lost trigger histories trim.
local open : subinstr local design "closed3" ""
local open : subinstr local open "shiftinteract2(1 2)" ""
quietly count if !active & !invited & ti < tc
local shortened = r(N)
quietly toehaz td tc ti, `open' `modeled' entryactive3(active) frailty(none)
assert e(shortened2) == `shortened'
predict double open_risk in 1/2, outcome(2) landmark(3) horizon(.5)
assert inrange(open_risk, 0, 1) in 1/2

* An all-zero entry flag reproduces the previous modeled-event fit.
quietly toehaz td tc ti, `design' `modeled' frailty(none)
scalar original_ll = e(ll)
quietly toehaz td tc ti, `design' `modeled' entryactive3(zero) frailty(none)
assert abs(e(ll) - original_ll) < 1e-8

* The selector forwards the flag to the pooled, search, and final fits.
local faces exclude(p100 p010 p110 p001 p101 p011) starts(1)
quietly toehazselect td tc ti, `design' `external' `faces'
assert e(converged)
scalar selected_ll = e(ll)
local cells "`e(cells)'"
quietly toehazselect td tc ti, `design' `modeled' `faces' entryactive3(active)
assert e(converged) & "`e(cells)'" == "`cells'"
assert abs(e(ll) - selected_ll) < 1e-6
assert "`e(entryactive3)'" == "active"
quietly toehazmargins in 1/3, `select'
assert r(N) == 2

constraint drop 81/84
display "Entry states, external onsets, frailty, and selector checks passed"
