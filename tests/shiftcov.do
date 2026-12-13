* Match a binary shift modifier to a second, manually switched trigger.
version 16.1
clear
set seed 19099
set obs 2200
generate long id = _n
generate int firm = ceil(id / 20)
generate byte high = runiform() < .4
generate double weight = cond(runiform() < .4, .25, 1)
generate double notice = rexponential(3) / weight
generate byte known = mod(id, 20) == 1
replace notice = 0 if known
generate byte posted = notice < 14 & !known
replace notice = min(notice, 14)
generate double onset = notice if posted | known
generate double bonus = onset if high
generate double finish = onset + 6

* Include entry cases, tied events, lag cuts and exact stop dates.
generate double paid = rexponential(5) / weight
replace paid = onset if mod(id, 25) == 1 & posted
replace paid = onset + 2 if mod(id, 29) == 1 & posted
replace paid = finish if mod(id, 31) == 1 & posted
generate byte received = paid < 18
replace paid = min(paid, 18)
local spec failures(received posted) id(id) entryactive2(known) ///
        closed2 shift2(none) ties(second) shiftcuts1(2) ///
        vce(cluster firm) nolog
local manual shift1(onset bonus) shiftstops1(finish finish)
local native shiftstops1(finish) shiftcov1(1: ib0.high)

constraint define 81 [u]_cons = -1.3
constraint define 82 [v]_cons = -1.2
constraint define 83 [p1]_cons = .4
constraint define 84 [p2]_cons = .6
tempfile saved

mata:
void shiftcov_check()
{
        order = (1, 2, 5, 8, 4, 7)
        b = st_matrix("e(b)")
        if (cols(b) > 8) order = (order, 9..cols(b))
        assert(mreldif(b[order], st_matrix("reference")) < 1e-5)
        V = st_matrix("e(V)")
        assert(mreldif(V[order, order], st_matrix("robust")) < 1e-5)
}
end

foreach model in none joint independent {
        local extra
        if "`model'" == "joint" {
                local extra support(p00 p11) startmethod(em)
        }
        if "`model'" == "independent" {
                local extra constraints(81/84)
        }
        local fit `spec' frailty(`model') `extra'

        quietly toehaz paid notice, `fit' `manual'
        assert e(converged)
        scalar ll = e(ll)
        matrix reference = e(b)
        matrix robust = e(V)
        quietly predict double risk, horizon(6) scheduled
        quietly toehazmargins, horizons(1 6) scheduled over(high)
        matrix margins = r(table)
        matrix vcov = r(V)

        quietly toehaz paid notice, `fit' shift1(onset) `native'
        assert e(converged) & abs(e(ll) - ll) < 1e-6
        assert "`e(shiftcov1_1)'" == "ib0.high"
        assert "`e(riskvars)'" == "high"

        * Reorder the two band slopes, dropping the FV base entries.
        matrix fitted_b = e(b)
        matrix fitted_V = e(V)
        mata: shiftcov_check()
        quietly estimates save "`saved'", replace
        quietly estimates use "`saved'"
        assert "`e(shiftcov1)'" == "1: ib0.high"
        quietly predict double fitted if 1, horizon(6) scheduled
        assert abs(fitted - risk) < 1e-6
        drop fitted risk
        quietly toehazmargins if 1, horizons(1 6) scheduled over(high)
        mata: assert(mreldif(st_matrix("margins"), ///
                st_matrix("r(table)")) < 1e-6)
        mata: assert(mreldif(st_matrix("vcov"), st_matrix("r(V)")) < 1e-6)
        capture toehazmargins if 1, horizons(1) scheduled at(high=2)
        assert _rc == 498

        * A modeled onset must use the same shift even for ties and
        * known entry states, with no density for a known event.
        quietly toehaz paid notice, `fit' shift1(@2) `native'
        assert e(converged) & abs(e(ll) - ll) < 1e-6
        mata: assert(mreldif(st_matrix("e(b)"), st_matrix("fitted_b")) < 1e-5)
        mata: assert(mreldif(st_matrix("e(V)"), st_matrix("fitted_V")) < 1e-5)
}
constraint drop 81/84
mata: mata drop shiftcov_check()
display "Binary modifier, saved estimates and clustered SE checks passed"
