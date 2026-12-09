* Run after installing toehaz 0.7.0, or with the checkout first on adopath.
version 16.1
clear
set obs 160
generate int firm = ceil(_n / 4)
generate byte z = mod(_n, 2)
generate double x = cos(_n / 11)
generate double t1 = 2 + mod(_n, 5)
generate double t2 = 1 + mod(_n, 7)
generate byte d1 = mod(_n, 3) == 1
generate byte d2 = mod(_n, 5) > 2
quietly toehaz t1 t2, failures(d1 d2) x1(i.z c.x) ///
        shift1(none) shift2(none) frailty(none) vce(cluster firm)

predict double p0, outcome(1) horizon(0) competing(2)
assert p0 == 0
predict double p, outcome(1) horizon(2) competing(2)
generate double a = exp(_b[hazard1:_cons] + z * _b[hazard1:1.z] + x * _b[hazard1:x])
generate double b = exp(_b[hazard2:_cons])
generate double exact = a / (a + b) * (1 - exp(-2 * (a + b)))
assert abs(p - exact) < 1e-12
predict double pnet, outcome(1) horizon(2)
assert abs(pnet - 1 + exp(-2 * a)) < 1e-12

toehazmargins, outcome(1) competing(2) horizons(1 2) at(z=0 1) per(1000)
matrix T = r(table)
matrix C = r(V)
matrix J = r(J)
forvalues z = 0/1 {
        forvalues h = 1/2 {
                quietly replace a = exp(_b[hazard1:_cons] + ///
                         `z' * _b[hazard1:1.z] + x * _b[hazard1:x])
                quietly replace exact = 1000 * a / (a+b) * (1-exp(-`h'*(a+b)))
                quietly summarize exact, meanonly
                assert abs(T[2*`z'+`h',3] - r(mean)) < 1e-9
        }
}
assert z == mod(_n, 2)
capture toehazmargins, outcome(1) horizons(1) at(z=7)
assert _rc != 0
capture toehazmargins, outcome(1) horizons(1) at(t1=1)
assert _rc != 0
predict double conditional, outcome(1) competing(2) landmark(3) horizon(2)
assert missing(conditional) if t1 < 3 | t2 < 3 | (t1 == 3 & d1) | (t2 == 3 & d2)

* Exercise a selected singleton.
quietly toehaz t1 t2, failures(d1 d2) x1(i.z c.x) ///
        shift1(none) shift2(none) support(p11) vce(cluster firm)
predict double singleton, outcome(1) horizon(2) competing(2)
assert abs(singleton - p) < 1e-8
predict double cell, statistic(posterior) component(p11)
assert cell == 1

* Nonlinear prediction from a selected nondegenerate support.
clear
set obs 600
generate byte class = mod(_n, 5)
replace class = 7 if class == 3
forvalues j = 1/3 {
        generate byte d`j' = !mod(floor(class / 2^(`j'-1)), 2)
        generate double t`j' = cond(d`j', .8 + .4*mod(_n, 17)/16, 100)
        if `j' == 2 {
                quietly replace t2 = t2 / 2 if d2
        }
}
quietly toehazselect t1 t2 t3, failures(d1 d2 d3) starts(1)
predict double q if d2, outcome(1) competing(3) landmark(t2) horizon(2)
matrix W = e(mixing)
generate double numerator = 0
generate double denominator = 0
forvalues m = 0/7 {
        local a = exp(_b[hazard1:_cons] + mod(`m',2)*_b[u1:_cons])
        local b = exp(_b[hazard2:_cons] + mod(floor(`m'/2),2)*_b[u2:_cons])
        local c = exp(_b[hazard3:_cons] + floor(`m'/4)*_b[u3:_cons])
        generate double weight = W[1,`m'+1] * `b' * exp(-(`a'+`b'+`c')*t2)
        quietly replace denominator = denominator + weight
        quietly replace numerator = numerator + weight * `a'/(`a'+`c') * ///
                (1-exp(-2*(`a'+`c')))
        drop weight
}
count if !missing(q)
assert r(N) > 0
assert abs(q - numerator / denominator) < 2e-12 if !missing(q)
* At entry all selected type probabilities equal their fitted shares.
toehazmargins, statistic(posterior)
matrix post = r(table)
local labels `r(components)'
local i = 0
foreach cell of local labels {
        local ++i
        local col = colnumb(W, "`cell'")
        assert abs(post[`i', 3] - W[1, `col']) < 1e-10
}
display "Postestimation Stata checks passed"
