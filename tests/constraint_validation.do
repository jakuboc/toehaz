* Validate numbered restrictions and the structural part of a warm start.
version 16.1
clear
set seed 854319
set obs 1400
generate long id = _n
generate byte kind = runiform() < .4
generate double score = rnormal()

forvalues j = 1/2 {
        generate double t`j' = rexponential(exp(1 + 1.6 * kind))
        generate byte d`j' = t`j' <= 15
        quietly replace t`j' = min(t`j', 15)
}

local common failures(d1 d2) id(id) x2(c.score) shift2(none) nolog
local design `common' shift1(@2) shiftcov1(1: c.score i.kind)
local search exclude(p10 p01) starts(1)
constraint define 81 [post1_1_1]score = .13
constraint define 82 [post1_1_1]1.kind + [hazard2]score = .07
constraint define 83 [post1_1_1]scorr = -.2
constraint define 84 [u]_cons = -.2

* Preserve both restrictions as well as the omitted FV reference.
quietly toehazselect t1 t2, `design' `search' constraints(81/82)
assert e(converged) & e(points) == 2
assert abs(_b[post1_1_1:score] - .13) < 1e-8
assert abs(_b[post1_1_1:1.kind] + _b[hazard2:score] - .07) < 1e-8
matrix C = e(Cns)
assert rowsof(C) == 3
scalar selected = e(ll)
tempname stored single
estimates store `stored'

* A misspelled restriction must fail even alongside a valid one.
foreach extra in "frailty(none)" "support(p00 p11) startmethod(em)" {
        capture toehaz t1 t2, `design' `extra' constraints(81 83)
        assert _rc == 111
        assert "`e(cmd)'" == "toehazselect" & e(ll) == selected
}

capture toehazselect t1 t2, `design' `search' constraints(81 83)
assert _rc == 111
capture toehazselect t1 t2, `design' maxpoints(1) constraints(81 84)
assert _rc == 303
assert "`e(cmd)'" == "toehazselect" & e(ll) == selected

* An undefined number may also be the next free temporary constraint.
constraint free
local unused = r(free)
capture toehaz t1 t2, `design' support(p00 p01) constraints(`unused')
assert _rc == 111
constraint get `unused'
assert !r(defined)

* The shorter design is a strict prefix of the stored structural stripe.
capture toehazselect t1 t2, `common' shift1(none) `search' ///
        warmstart(`stored')
assert _rc == 503
assert "`e(cmd)'" == "toehazselect" & e(ll) == selected

* Matching starts work with and without a tail of mixture coefficients.
quietly toehazselect t1 t2, `design' `search' constraints(81/82) ///
        warmstart(`stored')
assert e(converged) & abs(e(ll) - selected) < 1e-6
quietly toehazselect t1 t2, `design' constraints(81/82) maxpoints(1)
assert e(points) == 1
estimates store `single'
quietly toehazselect t1 t2, `design' `search' constraints(81/82) ///
        warmstart(`single')
assert e(converged) & abs(e(ll) - selected) < 1e-6

quietly toehaz t1 t2, `design' constraints(81/82) support(p00 p11) ///
        startmethod(em) starts(1)
assert e(converged) & abs(e(ll) - selected) < 1e-6
constraint drop 81/84
display "Verified restrictions, factor bases and warm-start structure"
