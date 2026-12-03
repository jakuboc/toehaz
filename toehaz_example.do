* Simulate time from signup to the first alert and first report.
version 16.1
clear
set seed 12022026
set obs 4500

generate long id = _n
generate byte team = runiform() < 0.5
generate double signup = td(01oct2018) + floor(700 * runiform())
format signup %td

* The four latent types give accounts correlated propensities for both uses.
generate double cell = runiform()
generate byte alert_type = cell < 0.35 | inrange(cell, 0.70, 0.80)
generate byte report_type = cell < 0.35 | cell >= 0.80

* Draw both waiting times to determine which feature the account uses first.
generate double alert_rate = exp(-5.3 + 0.25 * team + ln(6) * alert_type)
generate double report_rate = exp(-5.1 - 0.20 * team + ln(5) * report_type)
generate double t_alert = -ln(runiform()) / alert_rate
generate double t_report = -ln(runiform()) / report_rate
generate byte report_first = t_report < t_alert
generate double shock = -ln(runiform())

* After a report, multiply the alert hazard by 2 for 30 days, then by 1.2.
generate double alert_lag = min(shock / (2 * alert_rate), 30) + ///
        max(shock - 30 * 2 * alert_rate, 0) / (1.2 * alert_rate)
replace t_alert = t_report + alert_lag if report_first

* After an alert, multiply the report hazard by 0.6 for 30 days, then by 0.85.
generate double report_lag = min(shock / (0.6 * report_rate), 30) + ///
        max(shock - 30 * 0.6 * report_rate, 0) / (0.85 * report_rate)
replace t_report = t_alert + report_lag if !report_first

foreach feature in alert report {
        generate byte d_`feature' = t_`feature' <= 270
        replace t_`feature' = min(t_`feature', 270)
}

toehaz t_alert t_report, failures(d_alert d_report) id(id) ///
        x1(i.team) x2(i.team) origin(signup) calendar(year) ///
        duration1(60 150) duration2(90) ///
        shift1(other) shiftcuts1(30) shift2(other) shiftcuts2(30) ///
        frailty(joint) starts(3) nolog

* Alert hazard after first report, then report hazard after first alert.
lincom [post1_1_1]_cons, eform
lincom [post1_1_2]_cons, eform
lincom [post2_1_1]_cons, eform
lincom [post2_1_2]_cons, eform

matrix list e(mixing)
matrix list e(starts)
