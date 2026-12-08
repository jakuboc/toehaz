* Direct fixed-support estimation, EM, restrictions and boundary cases.
version 16.1
clear
set seed 120444
set obs 2400
generate long id = _n
generate int firm = mod(id, 50)
generate byte kind = runiform() < .4
forvalues j = 1/3 {
        generate double t`j' = rexponential(exp(1 + (`j' != 2)*2.1*kind))
        generate byte d`j' = t`j' < 24
        replace t`j' = min(t`j', 24)
}

local spec failures(d1 d2 d3) id(id) vce(cluster firm) nolog
local keep support(p111 p010)
quietly toehaz t1 t2 t3, `spec' `keep' starts(2)
assert e(converged) & e(points) == 2 & e(N_clust) == 50
assert "`e(cells)'" == "p010 p111" & "`e(reference)'" == "p111"
assert _b[u2:_cons] == 0
matrix P = e(mixing)
mata: assert(all(st_matrix("P")[1,(1,2,4,5,6,7)] :== 0))
matrix G = e(gaps)
scalar directll = e(ll)
quietly toehaz t1 t2 t3, `spec' `keep' startmethod(em) emsteps(8)
assert e(converged) & abs(e(ll) - directll) < 1e-5
assert _b[u2:_cons] == 0
matrix H = e(em_history)
assert H[1,2] >= H[1,1]
quietly toehaz t1 t2 t3, `spec' support(p101)
assert e(converged) & e(points) == 1
scalar singleton = e(ll)
matrix P = e(mixing)
mata: assert(all(st_matrix("P") :== (0,0,0,0,0,1,0,0)))
quietly toehaz t1 t2 t3, `spec' frailty(none)
assert abs(e(ll) - singleton) < 1e-8
capture toehaz t1 t2 t3, `spec' support(p001 p001)
assert _rc == 198
capture toehaz t1 t2 t3, `spec' support(p11)
assert _rc == 198
capture toehaz t1 t2 t3, `spec' support(p001 p111) frailty(independent)
assert _rc == 198
* Protect existing constraint definitions when a fit fails after setup.
constraint define 1 [hazard1]_cons = -1
capture toehaz t1 t2 t3, `spec' `keep' from(missing_start)
assert _rc != 0
constraint get 2
assert !r(defined)
constraint get 1
assert r(defined)
constraint drop 1
display "Direct support checks passed"
