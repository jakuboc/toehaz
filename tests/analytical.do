/*
Run with toehaz 0.8.0 and mlad 1.3.4 or later in a fresh session. The rest of
the suite also runs with older mlad releases. This test requires the
provider and checks clustered inference through a constrained refit.
*/
version 16.1
clear
set seed 982447
set obs 1400
generate long account = _n
generate int region = mod(account, 40)
generate byte kind = runiform() < .4
generate double size = rnormal()
forvalues j = 1/2 {
        generate double t`j' = rexponential(exp(1 + 1.8 * kind))
        generate byte d`j' = t`j' < 18
        replace t`j' = min(t`j', 18)
}

constraint free
local bound = r(free)
constraint define `bound' [hazard1]size = [hazard2]size
local spec failures(d1 d2) id(account) shift1(none) shift2(none)
local spec `spec' x1(c.size) x2(c.size) constraints(`bound') nolog
local spec `spec' vce(cluster region)

quietly toehaz t1 t2, `spec' support(p00 p11) startmethod(em)
assert e(converged) & e(N_clust) == 40
assert abs(_b[hazard1:size] - _b[hazard2:size]) < 1e-10
matrix b0 = e(b)
matrix V0 = e(V)
scalar ll0 = e(ll)
python:
import sys
from pathlib import Path

engine = sys.modules["toehaz_derivatives"]
source = Path(sys.modules["toehaz_ll"].__file__).resolve().parent
assert Path(engine.__file__).resolve().parent == source
end

quietly toehaz t1 t2, `spec' support(p00 p11) from(b0)
constraint drop `bound'
assert e(converged) & reldif(e(ll), ll0) < 1e-9
mata: assert(mreldif(st_matrix("V0"), st_matrix("e(V)")) < 1e-5)
predict double risk, outcome(1) horizon(5)
quietly summarize risk, meanonly
scalar average = r(mean)
quietly toehazmargins, outcome(1) horizons(5) per(1000)
matrix report = r(table)
assert abs(report[1, 3] - 1000 * average) < 1e-9
matrix jac = r(J)
matrix expected = jac * e(V) * jac'
mata: assert(mreldif(st_matrix("expected"), st_matrix("r(V)")) < 1e-9)
display "Analytical provider and clustered inference checks passed"
