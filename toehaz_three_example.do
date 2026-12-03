* Time from signup to first invitation, activation, and report.
version 16.1
clear
set seed 8064
set obs 3500

generate long id = _n
generate int organization = ceil(id / 10)
generate byte common = runiform() < 0.5

* The shared draw makes the three binary frailties positively correlated.
foreach event in invite activate report {
        generate byte type_`event' = cond(runiform() < 0.65, ///
                common, runiform() < 0.5)
        generate double rate_`event' = 0.006 * exp(1.7 * type_`event')
}

* Activation is possible from signup. Its rate doubles after invitation.
generate double t_invite = rexponential(1 / rate_invite)
generate double shock = rexponential(1)
generate double t_activate = min(shock / rate_activate, t_invite) + ///
        max(shock - rate_activate * t_invite, 0) / (2 * rate_activate)

* Reports can occur at any time. Both prior events multiply the report rate.
replace shock = rexponential(1)
generate double first = min(t_invite, t_activate)
generate double second = max(t_invite, t_activate)
generate double middle = rate_report * cond(t_invite < t_activate, 1.5, 2)
generate double remaining = max(shock - rate_report * first, 0)
generate double t_report = min(shock / rate_report, first) + ///
        min(remaining / middle, second - first) + ///
        max(remaining - middle * (second - first), 0) / (3 * rate_report)

foreach event in invite activate report {
        generate byte d_`event' = t_`event' <= 180
        replace t_`event' = min(t_`event', 180)
}

toehaz t_invite t_activate t_report, failures(d_invite d_activate d_report) ///
        id(id) shift2(@1) shift3(@1 @2) frailty(joint) ///
        vce(cluster organization) starts(3) nolog

matrix list e(mixing)
matrix list e(correlation)
