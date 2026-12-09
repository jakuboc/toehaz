version 16.1
args archive_csv
clear
input double(entry t1 t2) byte(d1 d2)
-1     .25    .375  1 1
-1     .5     .5    1 1
-1     .75    .875  1 1
-1    1      1      1 1
-1    1.25   1.375  1 1
-1    1.75   1.5    1 1
-1    1.875  1.75   1 0
-1    2      1.75   0 0
 .25   .25    .125  1 1
 200   0      0     0 0
end

local model failures(d1 d2) shift1(none) shift2(none) frailty(none)
local cuts -2 -1 -.5 0 .75 1 4
generate double end1 = entry + t1
generate double end2 = entry + t2

* Compare the fitted rates with failures divided by exposure in each band.
* The example's left-limit adjustment moves failures on cuts back in time.
foreach side in right left {
        preserve
        if "`side'" == "left" {
                forvalues j = 1/2 {
                        replace t`j' = t`j' - 1e-8 if d`j' & ///
                                inlist(end`j', -.5, 0, .75)
                }
        }
        quietly toehaz t1 t2, `model' origin(entry) calendarcuts(`cuts') nolog
        assert e(converged) & "`e(calendar)'" == "custom"
        assert wordcount("`e(calendarcuts)'") == 7
        assert wordcount("`e(calendarcuts1)'") == 3
        assert wordcount("`e(calendarcuts2)'") == 2
        scalar expected_ll = 0

        forvalues j = 1/2 {
                local bounds -1 -.5 0 .75 1
                if `j' == 2 {
                        local bounds -1 -.5 0 .75
                }
                local bands = wordcount("`bounds'") - 1
                forvalues k = 1/`bands' {
                        local a : word `k' of `bounds'
                        local b : word `=`k' + 1' of `bounds'
                        generate double exposure = max(0, ///
                                min(entry + t`j', `b') - max(entry, `a'))
                        quietly summarize exposure, meanonly
                        local total = r(sum)
                        drop exposure

                        if "`side'" == "left" {
                                quietly count if d`j' & end`j' > `a' & ///
                                        end`j' <= `b'
                        }
                        else {
                                quietly count if d`j' & end`j' >= `a' & ///
                                        end`j' < `b'
                        }
                        local events = r(N)
                        local rate = ln(`events' / `total')
                        local fitted = _b[hazard`j':_cons]
                        if `k' > 1 {
                                local index = `k' + 1
                                local fitted = `fitted' + ///
                                        _b[calcut`index'_`j':_cons]
                        }
                        assert abs(`fitted' - `rate') < 1e-6
                        scalar expected_ll = expected_ll + ///
                                `events' * (`rate' - 1)
                }
        }
        assert abs(e(ll) - expected_ll) < 1e-8
        restore
}

* All cuts outside follow-up reduce to the intercept-only model.
quietly toehaz t1 t2, `model' nolog
scalar baseline_ll = e(ll)
quietly toehaz t1 t2, `model' origin(entry) calendarcuts(-5 -3 2) nolog
assert abs(e(ll) - baseline_ll) < 1e-9
assert "`e(calendarcuts1)'`e(calendarcuts2)'" == ""
quietly toehaz t1 t2, `model' origin(entry) calendarcuts(2 5) nolog
assert abs(e(ll) - baseline_ll) < 1e-9
assert "`e(calendarcuts1)'`e(calendarcuts2)'" == ""

capture toehaz t1 t2, `model' calendarcuts(0)
assert _rc == 198
capture toehaz t1 t2, `model' origin(entry) calendar(year) calendarcuts(0)
assert _rc == 198
foreach invalid in "0 0" "1 0" "0 ." {
        capture toehaz t1 t2, `model' origin(entry) calendarcuts(`invalid')
        assert _rc != 0
}

* Optional offline check against the former Ox-quarter trigger specification.
if `"`archive_csv'"' != "" {
        quietly findfile toehaz_example.do
        quietly do "`r(fn)'" "`archive_csv'"
        assert abs(e(ll) + 82889.419881353) < 1e-4
        assert abs(_b[post1_7_1:_cons] - .1938640362) < 1e-5
        assert e(segments1) == 155206 & e(segments2) == 132223
        generate byte on_cut = 0
        foreach cut in `e(calendarcuts)' {
                quietly replace on_cut = 1 if outflow + 1 == `cut'
        }
        quietly count if left_welfare & on_cut
        assert r(N) == 15
        assert exit_days == (outflow - inflow) - 1e-8 if left_welfare & on_cut
}

display "Custom calendar checks passed"
