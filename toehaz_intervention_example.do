* Customer lifecycles in months. Dispatch (1) ends eligibility for an
* invitation (3). Account cancellation (2) remains possible after dispatch.
version 16.1
clear
set seed 189432
set obs 2400
generate long account = _n
generate int region = ceil(_n / 20)
generate double invitation = rexponential(9)
generate double clock = rexponential(1)
generate double dispatch = cond(clock < invitation / 12, 12 * clock, ///
        invitation + 6 * (clock - invitation / 12))
replace invitation = . if dispatch < invitation

* Generate cancellations under three sequential constant rates.
generate double early = min(invitation, dispatch)
generate double late = dispatch
generate double rate = cond(missing(invitation), .05, .035)
replace clock = rexponential(1)
generate double cancellation = cond(clock < .02 * early, clock / .02, ///
        cond(clock < .02 * early + rate * (late - early), ///
        early + (clock - .02 * early) / rate, ///
        late + (clock - .02 * early - rate * (late - early)) / ///
        cond(missing(invitation), .05, .065)))

* Half the accounts have a common lower rate for the three first events.
tempvar factor
generate double `factor' = cond(runiform() < .5, .45, 1.8)
foreach time in invitation dispatch cancellation {
        quietly replace `time' = `time' / `factor'
}

generate double tc = min(cancellation, 36)
generate double td = min(dispatch, tc)
generate double ti = min(invitation, td)
generate byte cancelled = cancellation <= 36
generate byte dispatched = td == dispatch
generate byte invited = ti == invitation
local design failures(dispatched cancelled invited) id(account) ///
        shift1(@3) shift2(@3 @1) shift3(none) closed1 closed3 ///
        ties(3 1 2) vce(cluster region)

toehaz td tc ti, `design' shiftinteract2(1 2) frailty(none) nolog
toehazmargins, outcome(2) intervene(3) closeon(3=1) landmark(2) ///
        horizons(3 8) per(100)

* Count cancellations before and after dispatch per 100 starting accounts.
* Both parts and both invitation policies share the same fitted covariance.
toehazmargins, outcome(2) intervene(3) closeon(3=1) landmark(2) ///
        horizons(3 8) per(100) decompose(1)

* Let invitations occur naturally while the account remains eligible.
predict double natural_cancel, outcome(2) closeon(3=1) landmark(2) horizon(8)
toehazmargins, outcome(2) closeon(3=1) landmark(2) horizons(3 8) per(100)
