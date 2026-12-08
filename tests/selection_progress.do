version 16.1
clear
set more off
set obs 100

forvalues j = 1/3 {
        generate double t`j' = `j'
        generate byte d`j' = 1
}
local spec failures(d1 d2 d3) maxpoints(2) starts(1)

tempname handle
tempfile visible nolog quiet
foreach mode in visible nolog quiet {
        local prefix
        local options
        if "`mode'" == "quiet" {
                local prefix quietly
        }
        if "`mode'" == "nolog" {
                local options nolog
        }

        quietly log using "``mode''", name(`handle') text replace
        `prefix' toehazselect t1 t2 t3, `spec' `options'
        quietly log close `handle'
        assert e(converged) & e(points) == 1
        assert abs(e(ll) + 100*(3 + ln(6))) < 1e-8
}

python:
from pathlib import Path
from sfi import Macro

markers = ("Estimating the pooled model", "Pooled risk intervals (hazards)",
           "Iteration 0:", "Pooled model converged", "Forward search (2 cells)",
           "19/19", "Restarts (2 cells)", "Fitting the selected toehaz model")
for mode in ("visible", "nolog", "quiet"):
    text = Path(Macro.getLocal(mode)).read_text(errors="replace")
    if mode == "visible":
        positions = [text.index(marker) for marker in markers]
        assert positions == sorted(positions)
    else:
        assert all(marker not in text for marker in markers)
    assert ("Joint frailty support search," in text) == (mode != "quiet")
end

display "Progress output checks passed"
