* Customer activation and cancellation, in months since signup.
version 16.1
clear
set seed 95308
set obs 600
generate long account = _n
generate int region = ceil(_n / 10)
generate byte plan = mod(_n, 2)
generate double score = mod(_n, 7) / 6
generate double activation = rexponential(5)
generate double budget = rexponential(1)
generate double rate = .08 * exp(.4 * plan + .3 * score)
generate double cancel = cond(budget < rate * activation, ///
        budget / rate, activation + (budget - rate * activation) / ///
        (.55 * rate))
generate double tc = min(cancel, 12)
generate byte cancelled = cancel <= 12
generate double ta = min(activation, tc)
generate byte activated = activation <= tc

quietly toehaz tc ta, failures(cancelled activated) id(account) ///
        x1(i.plan c.score) shift1(@2) shift2(none) closed2 ///
        frailty(none) vce(cluster region)
assert e(converged)

* Four mutually exclusive states, followed from signup.
toehazmargins, outcome(1) track(2) statistic(state) horizons(0 3 6)
matrix states = r(table)
matrix state_V = r(V)
matrix state_J = r(J)
mata: assert(max(abs(rowsum(rowshape(st_matrix("states")[, 3], 3)) ///
        :- 1)) < 1e-10)
mata: assert(max(abs(colsum(st_matrix("state_J")[9..12,]))) < 1e-10)

* Contrast standardized cancellation risks at two subscription plans.
toehazmargins, outcome(1) horizons(3 6) at(plan = 0 1) ///
        contrast(difference) per(1000)
matrix comparison = r(contrast)
matrix risks = r(table)
matrix cov = r(V)
assert abs(comparison[2, 3] - risks[4, 3] + risks[2, 3]) < 1e-10
assert abs(comparison[2, 4]^2 - cov[4, 4] - cov[2, 2] + ///
        2 * cov[4, 2]) < 1e-9

* Expected months active before cancellation during the first six months.
predict double active_months, outcome(1) track(2) statistic(time) ///
        component(s_1) horizon(6)
generate double a = exp(_b[hazard1:_cons] + plan * _b[hazard1:1.plan] ///
        + score * _b[hazard1:score])
generate double x = exp(_b[hazard2:_cons])
generate double b = a * exp(_b[post1_1_1:_cons])
generate double exact = x / (a + x - b) * ((1 - exp(-6 * b)) / b ///
        - (1 - exp(-6 * (a + x))) / (a + x))
assert abs(active_months - exact) < 1e-10
display "State prediction example passed"
