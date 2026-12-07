* Run with the package under test on the ado path.
version 16.1
clear
set seed 768321
set obs 1800

generate long id = _n
generate byte firm = mod(id, 50) if mod(id, 13)
generate double x = rnormal()
generate byte plan = mod(id, 3)
generate double entry = td(01dec2019) + mod(id, 60)
generate byte shared = runiform() < 0.45

forvalues j = 1/3 {
        generate double rate = 0.025 * exp(1.6 * shared + ///
                (0.25 - 0.1 * `j') * x + 0.2 * (plan == 2))
        generate double t`j' = rexponential(1/rate)
        generate byte d`j' = t`j' < 35
        replace t`j' = min(t`j', 35)
        drop rate
}

* The projected pooled model must honor the implied difference in slopes.
constraint define 1 /p10 = -30
constraint define 2 /p01 = -30
constraint define 3 [hazard1]x + [u]_cons = 1.75
constraint define 4 [hazard2]x + [u]_cons = 1.65
constraint define 5 [dur1_2]x = 0
local design failures(d1 d2) id(id) x1(x ib1.plan) x2(x) ///
        duration1(15) durint1(x ib1.plan) shift1(none) shift2(none) ///
        origin(entry) calendar(year) frailty(joint) constraints(1/5)

tempfile trace
tempname output
log using "`trace'", name(`output') text
noisily toehaz t1 t2 if plan > 0, `design' vce(cluster firm) ///
        startmethod(em) emsteps(7)
log close `output'

assert e(converged) & e(N_clust) == 50 & e(emsteps) == 7
assert "`e(startmethod)'" == "em" & "`e(vce)'" == "cluster"
assert e(sample) == (!missing(firm) & plan > 0)
assert abs(_b[p10:_cons] + 30) < 1e-8 & abs(_b[p01:_cons] + 30) < 1e-8
assert abs(_b[hazard1:x] + _b[u:_cons] - 1.75) < 1e-8
assert abs(_b[hazard2:x] + _b[u:_cons] - 1.65) < 1e-8
assert abs(_b[dur1_2:x]) < 1e-8
matrix history = e(em_history)
assert rowsof(history) == 1 & history[1, 3] == 7
assert history[1, 2] >= history[1, 1] & e(ll) >= history[1, 2] - 1e-7
matrix initial = e(b)
matrix covariance = e(V)
scalar achieved = e(ll)

* Verify the warm likelihood against iteration zero in Stata's joint log.
tempname stream
file open `stream' using "`trace'", read text
file read `stream' line
local iteration0 .
while r(eof) == 0 {
        if regexm("`line'", "^Iteration 0:.*= *([-0-9.]+)") {
                local iteration0 = real(regexs(1))
                continue, break
        }
        file read `stream' line
}
file close `stream'
assert abs(`iteration0' - history[1, 2]) < 0.001

quietly toehaz t1 t2 if plan > 0, `design' vce(cluster firm) ///
        from(initial) nolog
assert abs(e(ll) - achieved) < 1e-6
mata: assert(mreldif(st_matrix("e(V)"), st_matrix("covariance")) < 1e-5)

* An invalid restriction fails and releases all cached sample data.
constraint define 6 [nonexistent]_cons = 1
python: import sys
python: toehaz_test_path = list(sys.path)
capture toehaz t1 t2, failures(d1 d2) constraints(6) startmethod(em)
assert _rc != 0
python: assert sys.path == toehaz_test_path
python: assert sys.modules["toehaz_em_setup"]._design is None
python: assert sys.modules["toehaz_em_setup"]._prepared is None
constraint drop 1/6

* Independent three-hazard starts support clustered or robust inference.
constraint define 1 [u1]_cons = 1.6
constraint define 2 [u2]_cons = [u3]_cons
constraint define 3 [p1]_cons = 0
constraint define 4 [p2]_cons = 0
constraint define 5 [p3]_cons = 0
quietly toehaz t1 t2 t3, failures(d1 d2 d3) shift2(@1) ///
        x1(x) duration3(15) frailty(independent) vce(robust) ///
        constraints(1/5) startmethod(em) starts(2) emsteps(4) nolog
assert e(converged) & e(hazards) == 3 & "`e(vce)'" == "robust"
assert abs(_b[u1:_cons] - 1.6) < 1e-8
assert abs(_b[u2:_cons] - _b[u3:_cons]) < 1e-8
matrix history = e(em_history)
assert rowsof(history) == 2 & colsof(history) == 3
forvalues j = 1/2 {
        assert history[`j', 2] >= history[`j', 1] & history[`j', 3] == 4
}
matrix mix = e(mixing)
assert colsof(mix) == 8
mata: assert(mreldif(st_matrix("mix"), J(1, 8, 1/8)) < 1e-8)
constraint drop 1/5

capture toehaz t1 t2, failures(d1 d2) startmethod(em) frailty(none)
assert _rc == 198
capture toehaz t1 t2, failures(d1 d2) startmethod(em) from(initial)
assert _rc == 198
capture toehaz t1 t2, failures(d1 d2) emsteps(5)
assert _rc == 198

display "Constrained EM initialization checks passed"
