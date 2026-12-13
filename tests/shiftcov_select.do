* The selector, explicit support and EM must agree on a restricted design.
version 16.1
clear
set seed 854319
set obs 1400
generate long person = _n
generate int firm = ceil(person / 10)
generate byte shared = runiform() < .4
expand 2
bysort person: generate double entry = (_n - 1) * 30
generate long spell = _n
generate double score = rnormal()
generate byte plan = mod(_n, 3)
generate double signal = runiform(1, 5)
generate double price = rnormal()

forvalues j = 1/2 {
        generate double t`j' = rexponential(exp(1.3 + ///
                1.7 * shared - .2 * score))
        generate byte d`j' = t`j' <= 20
        replace t`j' = min(t`j', 20)
}

* Only the shift terms depend on price. Omit its missing rows in each fit.
replace price = . if mod(person, 43) == 0
constraint define 1 [post2_1_1]score = [post2_1_2]score
local spec failures(d1 d2) id(spell) subject(person) origin(entry) ///
        x1(score) x2(score) shift1(none) shift2(@1 signal) ///
        shiftcuts2(2) shiftcov2(1: c.score ib1.plan, 2: c.price) ///
        shiftinteract2(1 2) constraints(1) vce(cluster firm) nolog
local forecast outcome(2) intervene(1) horizons(1 4) scheduled ///
        at(score=(-.5 .5)) over(plan)

quietly toehazselect t1 t2, `spec' exclude(p10 p01) starts(2)
assert e(converged) & e(search_converged) & e(full_checked)
assert e(points) == 2 & e(N_clust) == 140
assert e(sample) == !missing(price)
assert abs(_b[post2_1_1:score] - _b[post2_1_2:score]) < 1e-8
assert _se[post2_1_1:2.plan] > 0 & _se[post2_2_2:price] > 0
assert "`e(shiftcov2_2)'" == "price"
scalar selected_ll = e(ll)
matrix selected_b = e(b)
matrix selected_v = e(V)

quietly toehazmargins, `forecast'
matrix risks = r(table)
matrix risk_v = r(V)
assert rowsof(risks) == 36

quietly toehaz t1 t2, `spec' support(p00 p11) startmethod(em) emsteps(7)
assert e(converged) & abs(e(ll) - selected_ll) < 1e-6
assert e(emsteps) == 7
mata: assert(mreldif(st_matrix("selected_b"), st_matrix("e(b)")) < 1e-5)
mata: assert(mreldif(st_matrix("selected_v"), st_matrix("e(V)")) < 1e-5)
constraint drop 1

quietly toehazmargins, `forecast'
mata: assert(mreldif(st_matrix("risks"), st_matrix("r(table)")) < 1e-6)
mata: assert(mreldif(st_matrix("risk_v"), st_matrix("r(V)")) < 1e-6)
display "Shift covariate support selection and EM checks passed"
