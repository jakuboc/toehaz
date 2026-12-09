* Synthetic announcement, exit, and mortality example. Time is in months.
version 16.1
clear
set seed 816430
set obs 2400
generate long id = _n
generate int firm = ceil(_n / 8)
generate byte group = mod(_n, 2)

* Announcement and exit are observed from entry. Death ends both processes.
generate double ann = rexponential(8)
generate double leave = rexponential(14)
generate double exposure = rexponential(1)
generate double base = .012 * exp(.4 * group)
generate double first = min(ann, leave)
generate double pre = base * first
generate double during = 2 * base * max(0, leave - ann)
generate double death = cond(exposure <= pre, exposure / base, ///
        cond(exposure <= pre + during, ///
        ann + (exposure - pre) / (2 * base), ///
        leave + (exposure - pre - during) / (4 * base)))

generate double t1 = min(death, 30)
generate double t2 = min(ann, leave, t1)
generate double t3 = min(leave, t1)
generate byte died = death <= 30
generate byte announced = t2 == ann
generate byte exited = t3 == leave
generate double end_ann = t3 if announced & exited

quietly toehaz t1 t2 t3, failures(died announced exited) id(id) ///
        x1(i.group) shift1(@2 @3) shiftstops1(end_ann .) ///
        shift2(none) shift3(none) closed2 closed3 ///
        frailty(none) vce(cluster firm)
assert e(converged) == 1

* Reporting population consists of workers alive at their announcement.
predict double death12 if announced, outcome(1) landmark(t2) ///
        horizon(12) eventstop(end_ann=3)
predict double before12 if announced, outcome(1) landmark(t2) ///
        horizon(12) eventstop(end_ann=3) competing(3)
toehazmargins if announced, outcome(1) landmark(t2) horizons(6 12) ///
        eventstop(end_ann=3) per(1000)
matrix total = r(table)
matrix covariance = r(V)
toehazmargins if announced, outcome(1) landmark(t2) horizons(6 12) ///
        eventstop(end_ann=3) competing(3) per(1000)
matrix before = r(table)

* Closed-form validation conditional on the fitted hazards.
generate double a = exp(_b[hazard1:_cons] + group * _b[hazard1:1.group] ///
        + _b[post1_1_1:_cons])
generate double b = exp(_b[hazard1:_cons] + group * _b[hazard1:1.group] ///
        + _b[post1_2_1:_cons])
generate double x = exp(_b[hazard3:_cons])
generate double g = a + x - b
generate double exact = 1 - exp(-12 * (a + x)) - ///
        x * exp(-12 * b) * (1 - exp(-12 * g)) / g
assert abs(death12 - exact) < 1e-10 if announced
assert abs(before12 - a * (1 - exp(-12 * (a + x))) / (a + x)) ///
        < 1e-10 if announced
assert death12 > before12 if announced

* Independently differentiate the closed-form standardized risk using nlcom.
quietly summarize group if announced, meanonly
local share = r(mean)
local x exp(_b[hazard3:_cons])
forvalues z = 0/1 {
        local base _b[hazard1:_cons] + `z' * _b[hazard1:1.group]
        local a exp(`base' + _b[post1_1_1:_cons])
        local b exp(`base' + _b[post1_2_1:_cons])
        local g (`a' + `x' - `b')
        local f`z' (1 - exp(-12 * (`a' + `x')) - `x' * ///
                exp(-12 * `b') * (1 - exp(-12 * `g')) / `g')
}
quietly nlcom (risk: 1000 * ((1 - `share') * `f0' + `share' * `f1'))
matrix check_b = r(b)
matrix check_V = r(V)
assert abs(total[2, 3] - check_b[1, 1]) < 1e-8
assert abs(total[2, 4] - sqrt(check_V[1, 1])) < 1e-5

toehazmargins if announced, outcome(1) landmark(t2) horizons(12) ///
        eventstop(end_ann=3) at(group = 0 1) per(1000)
matrix standardized = r(table)
forvalues z = 0/1 {
        quietly summarize exact if group == `z' & announced, meanonly
        assert abs(standardized[`z' + 1, 3] - 1000 * r(mean)) < 1e-9
}

* Changing a worker's future observed exit cannot change the forecast.
quietly replace t3 = t2 + 1 if announced
quietly replace exited = 1 if announced
quietly replace end_ann = t3 if announced
predict double altered if announced, outcome(1) landmark(t2) ///
        horizon(12) eventstop(end_ann=3)
assert abs(death12 - altered) < 1e-12 if announced
display "Future-event synthetic Stata checks passed"
