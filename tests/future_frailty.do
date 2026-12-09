* Synthetic announcement, exit, and mortality example. Time is in months.
version 16.1
clear
set seed 816430
set obs 2400
generate long id = _n
generate int firm = ceil(_n / 8)
generate byte group = mod(_n, 2)

* Announcement and exit are observed from entry. Death ends both processes.
generate byte type = runiform() < .4
generate double ann = rexponential(8 * exp(-.9 * type))
generate double leave = rexponential(14 * exp(-.7 * type))
generate double exposure = rexponential(1)
generate double base = .012 * exp(.4 * group + 1.4 * type)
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
        shift2(none) shift3(none) closed2 closed3 support(p000 p111) ///
        vce(cluster firm) startmethod(em) starts(1) iterate(180)
assert e(converged) == 1
matrix list e(b)
matrix list e(mixing)
predict double risk if announced, outcome(1) horizon(12) landmark(t2) ///
        eventstop(end_ann=3)
toehazmargins if announced, outcome(1) horizons(12) landmark(t2) ///
        eventstop(end_ann=3)
matrix T = r(table)
matrix W = e(mixing)
generate double numerator = 0
generate double denominator = 0
forvalues m = 0/1 {
        local a0 exp(_b[hazard1:_cons] + group * _b[hazard1:1.group] ///
                + `m' * _b[u1:_cons])
        local a (`a0' * exp(_b[post1_1_1:_cons]))
        local b (`a0' * exp(_b[post1_2_1:_cons]))
        local x exp(_b[hazard3:_cons] + `m' * _b[u3:_cons])
        local ann exp(_b[hazard2:_cons] + `m' * _b[u2:_cons])
        local g (`a' + `x' - `b')
        generate double w = W[1, 1 + 7 * `m'] * `ann' * ///
                exp(-t2 * (`a0' + `ann' + `x'))
        generate double exact = 1 - exp(-12 * (`a' + `x')) - `x' * ///
                exp(-12 * `b') * (1 - exp(-12 * `g')) / `g'
        quietly replace numerator = numerator + w * exact
        quietly replace denominator = denominator + w
        drop w exact
}
assert abs(risk - numerator / denominator) < 1e-10 if announced
quietly summarize risk if announced, meanonly
assert abs(T[1, 3] - r(mean)) < 1e-12
display "Joint frailty Stata check passed"

* Compare the two landmark type probabilities with their Bayes weights.
predict double p0 if announced, statistic(posterior) component(p000) ///
        landmark(t2)
local a exp(_b[hazard1:_cons] + group * _b[hazard1:1.group])
local x exp(_b[hazard3:_cons])
local ann exp(_b[hazard2:_cons])
generate double exact0 = W[1, 1] * `ann' * ///
        exp(-t2 * (`a' + `ann' + `x')) / denominator
assert abs(p0 - exact0) < 1e-10 if announced

toehazmargins if announced, statistic(posterior) landmark(t2)
matrix posterior = r(table)
matrix posterior_V = r(V)
quietly summarize exact0 if announced, meanonly
assert abs(posterior[1, 3] - r(mean)) < 1e-10
assert abs(posterior[1, 3] + posterior[2, 3] - 1) < 1e-12
assert posterior[1, 4] > 0
assert abs(posterior_V[1, 1] + posterior_V[1, 2]) < 1e-12
display "Posterior mixture checks passed"
