* Pooled setup hooks and results display for calling programs.
version 16.1
clear
set obs 48
generate double t1 = 1 + mod(_n, 7)
generate double t2 = 2 + mod(_n, 5)
generate byte d1 = mod(_n, 3) > 0
generate byte d2 = mod(_n, 4) > 0
generate byte group = mod(_n, 8)

local spec failures(d1 d2) shift1(none) shift2(none) vce(cluster group)
quietly toehaz t1 t2, `spec' frailty(none)
matrix pooled = e(b)
matrix V = e(V)
scalar pooled_ll = e(ll)

* Wrappers may live in a different ado directory than the estimator.
python:
from pathlib import Path
from tempfile import TemporaryDirectory
from sfi import Macro
hook_dir = TemporaryDirectory()
hook_file = Path(hook_dir.name, "toehaz_test_setup.py")
hook_file.write_text("from toehaz_em_setup import mlad_setup, mlad_setup_design\n")
Macro.setLocal("hookdir", hook_dir.name)
end
adopath ++ "`hookdir'"

tempfile fit replay
tempname handle
quietly log using "`fit'", name(`handle') text replace
toehaz t1 t2, `spec' frailty(none) poolsetup(toehaz_test_setup) notable
quietly log close `handle'

assert e(converged) & e(N_clust) == 8
assert abs(e(ll) - pooled_ll) < 1e-8
mata: assert(mreldif(st_matrix("e(b)"), st_matrix("pooled")) < 1e-9)
mata: assert(mreldif(st_matrix("e(V)"), st_matrix("V")) < 1e-9)

quietly log using "`replay'", name(`handle') text replace
toehaz
quietly log close `handle'
python:
from pathlib import Path
from sfi import Macro
import toehaz_em_setup
data, design = toehaz_em_setup._design
assert len(data["first"]["fail"]) == 48 and design[1].shape[0] == 48
toehaz_em_setup.clear()
fit = Path(Macro.getLocal("fit")).read_text(errors="replace")
replay = Path(Macro.getLocal("replay")).read_text(errors="replace")
assert "Iteration 0:" in fit and "Bivariate timing-of-events model" not in fit
assert "Bivariate timing-of-events model" in replay
end

adopath - "`hookdir'"
python: hook_dir.cleanup()

capture toehaz t1 t2, `spec' frailty(joint) poolsetup(toehaz_em_setup)
assert _rc == 198

display "Pooled setup and display checks passed"
