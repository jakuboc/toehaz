* Run after toehaz_states_example.do in the same Stata session.
version 16.1
estimates store accounts
tempfile output
toehazmargins, horizons(2 5) statistic(survival) over(plan) ///
        at(score=(.2 .8) plan=(0 1)) contrast(ratio) ///
        saving("`output'", replace) plot
matrix tab = r(table)
matrix ind = r(index)
matrix at = r(at)
matrix ratios = r(contrast)
matrix cov = r(V)
assert r(N) == 600 & rowsof(tab) == 16 & rowsof(ratios) == 12
assert at[1, 1] == .2 & at[4, 1] == .8 & at[4, 2] == 1
assert ind[9, 2] == 1 & ind[9, 5] == 300
assert abs(ratios[1, 3] - tab[3, 3] / tab[1, 3]) < 1e-12
scalar rr = ratios[1, 3]
assert abs(ratios[1, 4]^2 - (cov[3, 3] + rr^2 * cov[1, 1] - ///
        2 * rr * cov[3, 1]) / tab[1, 3]^2) < 1e-12
assert ratios[1, 5] > 0
forvalues i = 1/16 {
        local f = ind[`i', 3]
        scalar rate1 = exp(_b[hazard1:_cons] + ///
                at[`f', 1] * _b[hazard1:score] + at[`f', 2] * ///
                _b[hazard1:1.plan])
        scalar rate2 = exp(_b[hazard2:_cons])
        scalar shifted = rate1 * exp(_b[post1_1_1:_cons])
        scalar h = tab[`i', 2]
        scalar pre = exp(-h * (rate1 + rate2))
        scalar post = rate2 / (rate1 + rate2 - shifted) * ///
                (exp(-h * shifted) - pre)
        assert abs(tab[`i', 3] - pre - post) < 1e-10
}
assert e(cmd) == "toehaz" & score == mod(_n, 7) / 6
preserve
use "`output'", clear
assert _N == 16 & !missing(lower, upper, at1_score, at2_plan)
assert component_name == "survival"
restore

* Verify the cohort hazard with a separate risk-set calculation.
generate double s0 = exp(-6 * (a + x))
generate double s1 = x / (a + x - b) * (exp(-6 * b) - s0)
generate double density = a * s0 + b * s1
generate double alive = s0 + s1
predict double hazard, statistic(hazard) horizon(6)
assert abs(hazard - density / alive) < 1e-10
quietly summarize density, meanonly
scalar numerator = r(mean)
quietly summarize alive, meanonly
scalar expected = numerator / r(mean)
toehazmargins, statistic(hazard) horizons(6)
matrix tab = r(table)
assert abs(tab[1, 3] - expected) < 1e-10
quietly summarize hazard, meanonly
assert abs(tab[1, 3] - r(mean)) > 1e-5

* Compare observed groups with a common reference group.
toehazmargins, horizons(6) over(plan) contrast(difference)
matrix tab = r(table)
matrix diff = r(contrast)
assert abs(diff[1, 3] - tab[2, 3] + tab[1, 3]) < 1e-10

* State at the landmark includes activation if it was already observed.
predict double p0 if activated, statistic(state) component(s_1) ///
        track(2) landmark(ta) horizon(0)
assert p0 == 1 if activated
predict double cell, statistic(posterior) component(pooled) landmark(tc)
assert cell == 1
capture toehazmargins, horizons(2) at(tc=1)
assert _rc != 0
capture predict double invalid, statistic(state) component(s_2) ///
        track(2) horizon(6)
assert _rc != 0
capture toehazmargins, horizons(6) track(1) statistic(state)
assert _rc != 0
* A zero incidence at entry leaves the later ratio estimable.
toehazmargins, horizons(0 6) at(plan=0 1) contrast(ratio)
matrix ratios = r(contrast)
assert missing(ratios[1, 3]) & !missing(ratios[2, 4])
display "General Stata postestimation checks passed"
