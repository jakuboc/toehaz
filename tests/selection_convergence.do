* An embedded pooled start can be stationary on a larger candidate.
version 16.1
clear
set obs 1000
generate byte d1 = _n > 400
generate byte d2 = d1
generate double t1 = cond(d1, 1 + .2 * mod(_n, 19) / 18, 35)
generate double t2 = cond(d2, 2 + .2 * mod(_n, 23) / 22, 42)
local spec failures(d1 d2) shift1(none) shift2(none)
local corners exclude(p10 p01) starts(2)

quietly toehazselect t1 t2, `spec' `corners' iterate(1)
assert e(converged) & e(points) == 1
assert e(search_converged) == 0 & e(full_checked) == 0
matrix path = e(search)
assert path[2, colnumb(path, "converged")] > 0
assert path[2, colnumb(path, "spanning")] == 0
scalar limited_ll = e(ll)

tempname handle
tempfile replay
quietly log using "`replay'", name(`handle') text replace
toehazselect
quietly log close `handle'
python:
from pathlib import Path
from sfi import Macro
assert "Support search inconclusive." in Path(Macro.getLocal("replay")).read_text()
end

quietly toehazselect t1 t2, `spec' `corners' iterate(200)
assert e(search_converged) & e(full_checked) & e(converged)
assert e(points) == 2 & e(ll) > limited_ll + 1000

* Distinct starting types may legitimately converge to a single type.
replace t1 = 1
replace t2 = 2
replace d1 = 1
replace d2 = 1
quietly toehazselect t1 t2, `spec' `corners'
assert e(points) == 1 & e(search_converged) & e(full_checked)
matrix path = e(search)
assert path[2, colnumb(path, "spanning")] > 0

* The requested cap and the set of allowable cells are separate.
quietly toehazselect t1 t2, `spec' maxpoints(2)
assert e(search_converged) & !e(full_checked)
quietly toehazselect t1 t2, `spec' exclude(p10 p01 p11)
assert e(points) == 1 & e(search_converged) & e(full_checked)

display "Support-search convergence checks passed"
