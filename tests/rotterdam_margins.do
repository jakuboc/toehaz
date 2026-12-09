* Pass the published data file as the sole argument.
version 16.1
args csv
quietly findfile toehaz_example.do
quietly do "`r(fn)'" "`csv'"
assert abs(e(ll) + 82889.419881353) < 1e-4

* Check the net risk of first sanction from entry. Up to day 21 the
* sanction baseline changes only at Ox quarter boundaries.
predict double sanction_risk, outcome(2) horizon(21)
quietly toehazmargins, outcome(2) horizons(7 21)
matrix tab = r(table)
assert r(N) == 17055
quietly summarize sanction_risk, meanonly
assert abs(r(mean) - tab[2, 3]) < 1e-12

* For each person's unique earliest spell the entry weights are the
* fitted cell shares. Compute cumulative hazard by direct period overlap.
bysort idnr (entry spell): generate byte first = _n == 1 & ///
        (_N == 1 | entry[1] < entry[2])
quietly _predict double xb, xb equation(hazard2)
generate double H = 0
local low 0
local multiplier 1
local j 0
foreach high in `e(calendarcuts2)' 2000 {
        quietly replace H = H + exp(xb) * `multiplier' * ///
                max(0, min(entry + 21, `high') - max(entry, `low'))
        local low `high'
        local ++j
        if `j' <= 14 {
                local multiplier = exp(_b[calcut`j'_2:_cons])
        }
}
matrix share = e(mixing)
generate double reference = share[1, colnumb(share, "p10")] * (1 - exp(-H)) ///
        + share[1, colnumb(share, "p01")] * (1 - exp(-exp(_b[v:_cons]) * H))
assert abs(sanction_risk - reference) < 1e-11 if first
quietly count if first & entry < 90 & entry + 21 > 90
assert r(N) > 0

* Verify the Jacobian and estimates for each standardized profile against
* separate calls using the identical joint frailty fit.
quietly toehazmargins, outcome(2) horizons(7 21) at(age_band=1 2)
matrix joint = r(table)
matrix jac = r(J)
forvalues a = 1/2 {
        quietly toehazmargins, outcome(2) horizons(7 21) at(age_band=`a')
        matrix single = r(table)
        matrix single_j = r(J)
        mata: rows = (2 * `a' - 1)..(2 * `a')
        mata: assert(mreldif(st_matrix("joint")[rows,.], ///
                st_matrix("single")) < 1e-11)
        mata: assert(mreldif(st_matrix("jac")[rows,.], ///
                st_matrix("single_j")) < 1e-11)
}
display "Full Rotterdam prediction checks passed"
