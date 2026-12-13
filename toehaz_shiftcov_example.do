/*
First payment after a reminder, in days from signup. This simulation
replaces the data in memory. A reminder can arrive only before payment.
*/
version 16.1
clear
set seed 568219
set obs 4500
generate long account = _n
generate int branch = ceil(account / 30)
generate double score = rnormal()
generate byte plan = runiform() < .4
label define service 0 "Standard" 1 "Priority"
label values plan service

* Simulate a constant reminder rate and three successive payment rates.
generate double reminder = rexponential(5)
generate double base = exp(-2.6 + .25 * score + .1 * plan)
generate double first = base * exp(.75 - .35 * score + .45 * plan)
generate double later = base * exp(.2 + .25 * score - .3 * plan)
generate double draw = rexponential(1)
generate double rest = draw - base * reminder
generate double paid = cond(rest < 0, draw / base, reminder + ///
        min(3, rest / first) + max(0, rest - 3 * first) / later)

generate byte dp = paid <= 21
replace paid = min(paid, 21)
generate byte dr = reminder < paid
replace reminder = min(reminder, paid)

* x1() gives payment slopes before any reminder. The two post equations
* give changes relative to that baseline during days [0,3) and [3,...).
toehaz paid reminder, failures(dp dr) id(account) x1(c.score i.plan) ///
        shift1(@2) shiftcuts1(3) shiftcov1(1: c.score ib0.plan) ///
        shift2(none) vce(cluster branch) frailty(none)
if !e(converged) {
        exit 430
}

* First-band reminder hazard ratio for priority accounts at score one.
lincom [post1_1_1]_cons + [post1_1_1]score + [post1_1_1]1.plan, eform

* Natural timing integrates over the future reminder date.
predict double paid_by_7, outcome(1) horizon(7)

* Send at signup versus defer, with identical profiles in both arms.
toehazmargins, outcome(1) intervene(2) horizons(2 7) ///
        at(score=(-1 1)) over(plan) per(1000)
