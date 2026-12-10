/*
Rotterdam men's welfare spells. This teaching example forecasts recorded
exits to work over one year under two timings of a first benefit sanction.
The separate toehaz_example.do reproduces the men's Table II baseline.

Article: van der Klaauw and van Ours (2013), doi:10.1002/jae.1265
Replication data: https://doi.org/10.15456/jae.2022320.0731102574
Requires toehaz 0.7.2 and mlad. Pass datacarrotstick.csv as the optional
first argument to run offline. This do-file replaces the data in memory.
*/
version 16.1
args csv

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

* Keep the positive-duration men's spells used in the replication.
keep if gender == 0 & inflow < outflow & age < 100
assert !missing(idnr, inflow, outflow, age, sanction1, destination)
generate long spell = _n

* Both exit equations are at risk until this welfare spell ends.
* A destination of zero denotes censoring. Unknown destinations among
* recorded exits are included in the competing endpoint.
generate double exit_days = outflow - inflow
clonevar other_days = exit_days
generate byte work_exit = destination == 11
generate byte other_exit = destination != 0 & destination != 11

* The first sanction is observed only while the spell is in progress.
generate byte sanctioned = sanction1 > inflow
generate double sanction_days = cond(sanctioned, sanction1 - inflow, ///
        exit_days)
assert sanction_days < exit_days if sanctioned

* Allow a sanction to change each exit rate by a different factor.
* Cluster inference by recipient because a recipient can have repeat spells.
toehaz exit_days other_days sanction_days, ///
        failures(work_exit other_exit sanctioned) id(spell) ///
        x1(c.age) x2(c.age) x3(c.age) ///
        duration1(90 365) duration2(90 365) duration3(90 365) ///
        shift1(@3) shift2(@3) shift3(none) closed3 ///
        frailty(none) vce(cluster idnr) nolog
assert e(converged)

* Start each forecast just before that spell's observed first sanction.
* Compare imposing it that day with deferring it for the next 365 days.
* Each arm uses the fitted exit rates over the full year, including for
* spells whose observed follow-up ended sooner.
toehazmargins if sanctioned == 1, outcome(1) intervene(3) competing(2) ///
        landmark(sanction_days) horizons(365) per(100)
