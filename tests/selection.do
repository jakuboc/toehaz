version 16.1
clear
set more off
set obs 1000
generate byte class = mod(_n, 5)
replace class = 7 if class == 3
generate byte firm = mod(_n, 31)

* Five joint types, each with a known 20% share. Bit one is near-immune.
forvalues j = 1/3 {
        generate byte d`j' = !mod(floor(class / 2^(`j'-1)), 2)
        generate double t`j' = cond(d`j', .8 + .4*mod(_n, 17)/16, 100)
}

local common failures(d1 d2 d3) vce(cluster firm) nolog
quietly toehazselect t1 t2 t3, `common'
assert e(converged) & e(full_checked)
assert e(points) == 5 & e(N_clust) == 31
assert "`e(cells)'" == "p000 p100 p010 p001 p111"
assert "`e(fixed_gaps)'" == "u1 u2 u3"
matrix checks = e(floor_checks)
forvalues j = 1/3 {
        assert checks[`j', 1] <= -10
        assert checks[`j', 2] >= -e(floortol)
}
matrix selected = e(mixing)
matrix path = e(search)
assert path[4, 2] > 1 & path[5, 2] < 1e-6 & path[8, 3] == 5
mata: assert(max(abs(st_matrix("selected") - (.2,.2,.2,0,.2,0,0,.2))) < 1e-8)
scalar selectedll = e(ll)
scalar selectedse = _se[hazard1:_cons]
quietly toehazselect, level(90)
estimates store fivecells

* Reproduce the selected five cells through the ordinary estimator.
matrix start5 = e(b)
matrix V5 = e(V)
matrix C5 = e(Cns)
assert rowsof(C5) == 3
forvalues j = 1/3 {
        constraint define `j' [u`j']_cons = -30
}
quietly toehaz t1 t2 t3, `common' support(p111 p001 p100 p000 p010) ///
        from(start5) constraints(1/3)
assert "`e(cmd)'" == "toehaz" & e(points) == 5 & "`e(reference)'" == "p111"
assert abs(e(ll) - selectedll) < 1e-8
mata: assert(max(abs(st_matrix("e(b)") - st_matrix("start5"))) < 1e-8)
mata: assert(max(abs(st_matrix("e(V)") - st_matrix("V5"))) < 1e-8)
mata: assert(max(abs(st_matrix("e(mixing)") - st_matrix("selected"))) < 1e-9)
constraint drop 1/3

* Compare to the original estimator with the same gaps and vanishing
* weights on the excluded cells. The retained logits share reference p111.
constraint define 1 /u1 = -30
constraint define 2 /u2 = -30
constraint define 3 /u3 = -30
constraint define 4 /p110 = -55
constraint define 5 /p101 = -55
constraint define 6 /p011 = -55
quietly toehaz t1 t2 t3, `common' constraints(1/6) starts(1)
assert e(converged) & abs(e(ll) - selectedll) < 1e-6
assert abs(_se[hazard1:_cons] - selectedse) < 1e-7
constraint drop 1/6

quietly toehazselect t1 t2 t3, `common' floor(-25) ///
        exclude(p110 p101 p011) starts(1) warmstart(fivecells)
assert e(points) == 5 & e(full_checked) & e(floor) == -25
assert "`e(fixed_gaps)'" == "u1 u2 u3"
assert abs(e(ll) - selectedll) < 1e-5

* A genuinely finite second gap must remain estimated when the first is fixed.
clear
set seed 72310
set obs 1700
generate long id = _n
generate int firm = mod(id, 64) if mod(id, 37)
generate byte shared = runiform() < .4
generate double x = rnormal()
generate byte plan = mod(_n, 3)
generate double entry = td(15dec2019) + mod(id, 42)
generate double t1 = cond(shared, 90, rexponential(2))
generate byte d1 = t1 < 90
generate double t2 = rexponential(exp(1 + 1.65*shared + .18*x))
generate byte d2 = t2 < 35
replace t2 = min(t2, 35)
constraint define 1 [hazard2]x = .18

quietly toehazselect t1 t2 if plan > 0, failures(d1 d2) ///
        id(id) x2(x ib1.plan) durint2(x) duration2(4) ///
        origin(entry) calendar(year) shift1(none) shift2(none) ///
        constraints(1) criterion(bic) vce(cluster firm) nolog
assert e(converged) & e(full_checked) & e(points) == 2
assert e(sample) == (plan > 0 & !missing(firm))
assert e(N_clust) == 64 & _se[hazard1:_cons] > 0
assert abs(_b[hazard2:x] - .18) < 1e-10
assert "`e(fixed_gaps)'" == "u"
matrix gaps = e(gaps)
assert gaps[1, 1] == -30 & inrange(gaps[1, 2], -2.5, -.8)
constraint drop 1

* A rejected constraint or input must restore the previous estimates.
matrix previous = e(b)
constraint define 1 /p10 = -30
capture toehazselect t1 t2, failures(d1 d2) constraints(1) nolog
assert _rc != 0
assert "`e(cmd)'" == "toehazselect"
mata: assert(mreldif(st_matrix("previous"), st_matrix("e(b)")) == 0)
constraint drop 1
capture toehazselect t1 t2, failures(d1 d2) maxpoints(5)
assert _rc == 198

* A constant frailty margin can share a restricted baseline coefficient.
constraint define 2 [hazard1]_cons = [hazard2]_cons
quietly toehazselect t1 t2, failures(d1 d2) shift1(none) shift2(none) ///
        exclude(p01 p11) constraints(2) starts(1) nolog
assert e(converged) & e(full_checked)
assert abs(_b[hazard1:_cons] - _b[hazard2:_cons]) < 1e-10
constraint drop 2

* When all subjects have the same failure time, a singleton attains the
* individual maximum in every hazard. Additional types cannot improve it.
clear
set obs 100
forvalues j = 1/5 {
        generate double t`j' = `j'
        generate byte d`j' = 1
}
quietly toehazselect t1 t2 t3, failures(d1 d2 d3) nolog
assert e(points) == 1 & e(full_checked) & abs(e(ll) + 100*(3+ln(6))) < 1e-8
quietly toehazselect t1 t2 t3 t4 t5, failures(d1 d2 d3 d4 d5) ///
        maxpoints(1) nolog
assert e(points) == 1 & e(hazards) == 5 & !e(full_checked)
matrix mix = e(mixing)
assert colsof(mix) == 32
* Four- and five-hazard joint refits on the two opposite corners.
forvalues j = 1/5 {
        replace d`j' = _n > 40
        replace t`j' = cond(d`j', `j', 150)
}
forvalues k = 4/5 {
        local times
        local failures
        local excluded
        forvalues j = 1/`k' {
                local times `times' t`j'
                local failures `failures' d`j'
        }
        forvalues code = 1/`=2^`k'-2' {
                local cell p
                forvalues j = 1/`k' {
                        local bit = mod(floor(`code' / 2^(`j'-1)), 2)
                        local cell `cell'`bit'
                }
                local excluded `excluded' `cell'
        }
        quietly toehazselect `times', failures(`failures') ///
                exclude(`excluded') starts(1) nolog
        assert e(converged) & e(full_checked) & e(points) == 2
        matrix P = e(mixing)
        assert abs(P[1, 1] - .6) < 1e-6
        assert abs(P[1, 2^`k'] - .4) < 1e-6
}
display "Support selection integration checks passed"
