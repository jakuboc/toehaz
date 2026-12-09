* Run with the local postestimation package first on the ado-path.
version 16.1
clear
set obs 240
generate double ta = 3 + mod(_n, 5)
generate byte da = !mod(_n, 2)
generate double tb = cond(mod(_n, 3), 1, .5)
generate byte db = tb < 1

* Source 2 closes without an event at day 1. Its earlier exposure remains.
quietly toehaz ta tb, failures(da db) shift1(other) shift2(none) ///
        closed1 closed2 frailty(none) nolog
foreach land in 1 2 {
        predict double net if !db, landmark(`land') horizon(1)
        predict double cif if !db, landmark(`land') horizon(1) competing(2)
        assert abs(net - cif) < 1e-12 if !db
        quietly toehazmargins if !db, landmark(`land') horizons(0 1)
        matrix plain = r(table)
        matrix plain_v = r(V)
        quietly toehazmargins if !db, landmark(`land') horizons(0 1) ///
                competing(2)
        mata: assert(mreldif(st_matrix("plain"), st_matrix("r(table)")) < 1e-12)
        mata: assert(mreldif(st_matrix("plain_v"), st_matrix("r(V)")) < 1e-12)
        drop net cif
}

* Before closure the second hazard still competes. The recipient cannot
* use a subsequently observed closure as prospective information.
predict double net if !db, landmark(.25) horizon(1)
predict double cif if !db, landmark(.25) horizon(1) competing(2)
assert net > cif if !db
drop net cif

* Both endpoints are known to be permanently closed at this landmark.
foreach stat in risk hazard survival {
        predict double value if !da & !db, outcome(2) competing(1) ///
                landmark(9) horizon(2) statistic(`stat')
        assert value == ("`stat'" == "survival") if !da & !db
        drop value
        quietly toehazmargins if !da & !db, outcome(2) competing(1) ///
                landmark(9) horizons(0 2) statistic(`stat')
        matrix tab = r(table)
        assert tab[2, 3] == ("`stat'" == "survival") & tab[2, 4] == 0
}

* Baseline levels and omitted terms must be checked on the fitted design.
clear
set seed 123456
set obs 360
generate byte category = mod(_n, 3)
generate double x = rnormal()
generate double z = x
generate double ta = rexponential(exp(1 - .7 * x - .5 * category))
generate double tb = rexponential(3)
generate byte da = ta < 3
generate byte db = tb < 4
replace ta = min(ta, 3)
replace tb = min(tb, 4)
local model failures(da db) shift1(none) shift2(none) frailty(none) nolog
quietly toehaz ta tb if category < 2, `model' x1(i.category)
capture predict double unknown if category == 2, horizon(1)
assert _rc == 498
capture toehazmargins if category == 2, horizons(1)
assert _rc == 498
capture toehazmargins, horizons(1) at(category=2)
assert _rc == 498
quietly toehazmargins if category == 2, horizons(1) at(category=0)
assert r(N) == 120

* Explicit indicator coding also supports observed reference levels that
* have no coefficient of their own.
quietly toehaz ta tb, `model' x1(1.category)
quietly toehazmargins, horizons(1) at(category=0 2)
matrix tab = r(table)
assert abs(tab[1, 3] - tab[2, 3]) < 1e-12

foreach terms in "x z" "z x" {
        quietly toehaz ta tb, `model' x1(`terms')
        capture toehazmargins, horizons(1) at(x=0 1)
        assert _rc == 498
        quietly toehazmargins, horizons(1) at(x=1 z=1)
        matrix tab = r(table)
        assert inrange(tab[1, 3], 0, 1)
        quietly replace z = x + 1 in 1
        capture predict double bad in 1, horizon(1)
        assert _rc == 498
        quietly replace z = x in 1
}

* A saved fit must check profiles against the original sample on disk.
tempfile saved
quietly estimates save "`saved'"
quietly estimates use "`saved'"
capture toehazmargins if 1, horizons(1) at(x=2)
assert _rc == 498
quietly toehazmargins if 1, horizons(1) at(x=2 z=2)
assert r(N) == 360

* A single-precision copy can be dropped because of rounding-level
* collinearity. Keep observed profiles and reject incompatible changes.
generate float rounded = 2.4 * x
quietly toehaz ta tb, `model' x1(x rounded)
predict double observed, horizon(1)
assert inrange(observed, 0, 1)
capture toehazmargins, horizons(1) at(x=0 1)
assert _rc == 498
quietly toehazmargins, horizons(1) at(x=2 rounded=4.8)
assert r(N) == 360
quietly replace x = . in 1
predict double incomplete in 1, horizon(1)
assert missing(incomplete) in 1
capture toehazmargins in 1, horizons(1)
assert _rc == 2000
quietly replace x = z in 1

* Unsupported joint cells in a saturated interaction fail even though
* each factor level was observed separately.
generate byte a = mod(_n, 2)
generate byte b = mod(floor(_n / 2), 2)
quietly toehaz ta tb if !(a & b), `model' x1(i.a##i.b)
capture predict double empty if a & b, horizon(1)
assert _rc == 498
capture toehazmargins, horizons(1) at(a=1 b=1)
assert _rc == 498
quietly toehazmargins, horizons(1) at(a=0 b=1)
assert r(N) > 0

* For an additive specification the missing joint cell is estimable.
quietly toehaz ta tb if !(a & b), `model' x1(i.a i.b)
quietly toehazmargins, horizons(1) at(a=1 b=1)
assert r(N) > 0

display "Prediction support checks passed"
