/*
Rotterdam, men's baseline in van der Klaauw and van Ours (2013), Table II.
Article https://doi.org/10.1002/jae.1265
Replication data https://doi.org/10.15456/jae.2022320.0731102574
Requires toehaz 0.7.0 or later and mlad. Pass the archive CSV to run offline.
Pass select as the second argument to compare the nested supports by BIC.
This do-file replaces the dataset in memory.

The first hazard is exit to any recorded destination. The sanction hazard
ends at the first sanction or at welfare exit or censoring. Spell clocks
and covariates reset at each entry. subject(idnr) shares the two latent
types across a person's spells.
*/
version 16.1
args csv mode
if !inlist("`mode'", "", "select") {
        display as error "The optional second argument is select."
        exit 198
}

if `"`csv'"' == "" {
        tempfile input
        local archive https://journaldata.zbw.eu/dataset
        local dataset 70c7446d-5b88-46ac-a1d2-384fab8ba1b5
        local file 4ade0a00-f692-460b-a8c7-acc5bd3a1ecf
        local url `archive'/`dataset'/resource/`file'/download
        copy "`url'/datacarrotstick.csv" "`input'", replace
        local csv "`input'"
}
import delimited using "`csv'", clear case(lower) encoding("UTF-8") ///
        asdouble

* Table II, men. Drop zero-length spells and keep each positive spell.
keep if gender == 0 & inflow < outflow & age < 100
generate long spell = _n
generate double entry = inflow + 1
generate double exit_days = outflow - inflow
generate byte left_welfare = destination != 0
generate byte sanctioned = sanction1 > inflow
generate double sanction_days = cond(sanctioned, sanction1 - inflow, ///
        exit_days)
assert !sanctioned | sanction_days < exit_days
generate double sanction_start = sanction_days if sanctioned
generate byte age_band = 1 + (age >= 25) + (age >= 35) ///
        + (age >= 45) + (age >= 55)
generate byte asylum = reason == 16
generate byte children = kids > 0
generate byte partnered = married == 1
generate byte nondutch = nationality > 1
generate byte school = reason == 1
generate byte lostwork = inlist(reason, 11, 12, 13)
generate byte uiexpired = reason == 14
generate byte joint = house == 3
local x ib1.age_band children partnered nondutch school lostwork ///
        uiexpired joint asylum
local duration 91 182 273 365 548 730 1095

* These 14 interior cutoffs define the 15 archived Ox quarters.
local calendar 90 181 273 365 455 546 638 730 ///
        820 911 1003 1095 1185 1271

* Intersect each policy year with anticipation, delay and incentive bands.
* The archived clock uses 365 and 730 as the two year starts.
forvalues y = 1/2 {
        local low = 365 * `y'
        local high = 365 * (`y' + 1)
        generate double pre`y' = max(334, `low' - entry) ///
                if max(334, `low' - entry) < min(365, `high' - entry)
        generate double preend`y' = min(365, `high' - entry) ///
                if !missing(pre`y')
        generate double delay`y' = max(365, `low' - entry) ///
                if max(365, `low' - entry) < min(396, `high' - entry)
        generate double delayend`y' = min(396, `high' - entry) ///
                if !missing(delay`y')
        generate double post`y' = max(396, `low' - entry) ///
                if max(396, `low' - entry) < `high' - entry
        generate double postend`y' = `high' - entry if !missing(post`y')
}

* Evaluate cutpoint failures on the left with a 10^-8 day adjustment.
* The sanction shift itself still starts at the unadjusted observed date.
foreach hazard in exit sanction {
        local event = cond("`hazard'" == "exit", ///
                "left_welfare", "sanctioned")
        generate byte boundary = 0
        foreach cut in `duration' 334 396 {
                quietly replace boundary = 1 if `hazard'_days == `cut'
        }
        foreach cut of local calendar {
                quietly replace boundary = 1 if entry + `hazard'_days == `cut'
        }
        quietly replace `hazard'_days = `hazard'_days - 1e-8 ///
                if `event' & boundary
        drop boundary
}

local start1 pre1 delay1 post1 pre2 delay2 post2 sanction_start
local stop1 preend1 delayend1 postend1 preend2 delayend2 postend2 .
local design failures(left_welfare sanctioned) id(spell) subject(idnr) ///
        x1(`x') x2(`x') origin(entry) calendarcuts(`calendar') ///
        duration1(`duration') duration2(`duration') ///
        shift1(`start1') shiftstops1(`stop1') ///
        shift2(none) iterate(200)

* Initialize the structural coefficients at the pooled fit. The paper's
* higher-exit type is p01. The other type, p10, has the higher sanction rate.
quietly toehaz exit_days sanction_days, `design' ///
        frailty(none) notable nolog
assert e(converged)

tempname start tail shares comparison
matrix `start' = e(b)
matrix `start'[1, colnumb(`start', "hazard1:_cons")] = -6.283
matrix `start'[1, colnumb(`start', "hazard2:_cons")] = -8.475
matrix `tail' = (-.681, -.212, ln(.614 / .386))
matrix colnames `tail' = u:_cons v:_cons p10:_cons
matrix `start' = `start', `tail'

toehaz exit_days sanction_days, `design' ///
        support(p10 p01) from(`start') nolog notable
assert e(converged)
assert e(N_subjects) == 15350 & e(N_spells) == 17055
assert e(events1) == 8393 & e(events2) == 2130

* Compare selected log hazard ratios and the higher-exit type's share.
matrix `shares' = e(mixing)
matrix `comparison' = ( ///
        .194, _b[post1_7_1:_cons] \ ///
        -.103, _b[post1_2_1:_cons] \ ///
        -.107, _b[post1_3_1:_cons] \ ///
        .092, _b[post1_4_1:_cons] \ ///
        .071, _b[post1_5_1:_cons] \ ///
        -.010, _b[post1_6_1:_cons] \ ///
        .386, `shares'[1, colnumb(`shares', "p01")])
matrix rownames `comparison' = sanction delay_2001 ///
        incentive_2001 anticipation_2002 delay_2002 incentive_2002 ///
        higher_exit_share
matrix colnames `comparison' = Table_II toehaz

display as text _newline "Rotterdam men, selected results from Table II"
display as text "People: " as result %9.0fc e(N_subjects) ///
        as text "   Spells: " as result %9.0fc e(N_spells)
matlist `comparison', format(%9.3f) twidth(20) rowtitle(Effect_or_share)

* Net first-sanction risk from spell entry, per 1,000 spells.
tempvar risk21
predict double `risk21', outcome(2) horizon(21)
toehazmargins, outcome(2) horizons(21) per(1000)

* Optionally compare the one-type model with the paper's two types.
if "`mode'" == "select" {
        toehazselect exit_days sanction_days, `design' exclude(p00 p11) ///
                criterion(bic) starts(2) nolog
        matrix list e(search)
        toehazmargins, outcome(2) horizons(21) per(1000)
}
