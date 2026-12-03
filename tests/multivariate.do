* Exercise numbered hazards and joint, independent, and pooled inference.
version 16.1
clear
set seed 298110
set obs 1200
generate long id = _n
generate byte group = mod(id, 40)
generate double x = rnormal()
generate long origin = td(15dec2019) + mod(id, 12)
forvalues j = 1/5 {
        generate double t`j' = -ln(runiform()) / (0.03 * `j')
        generate byte d`j' = t`j' < 27
        replace t`j' = min(t`j', 27)
}

* Triple ties must have a consistent order for all active event links.
forvalues j = 1/3 {
        replace t`j' = 4 in 1/8
        replace d`j' = 1 in 1/8
        generate byte rank`j' = `j'
}
local common failures(d1 d2 d3) id(id) shift2(@1) shift3(@1 @2) ///
        closed1 closed2 x2(x) duration3(8) durint3(x) shiftcuts3(3) ///
        origin(origin) calendar(year) frailty(none) vce(cluster group) nolog
capture toehaz t1 t2 t3, `common'
assert _rc == 459
quietly toehaz t1 t2 t3, `common' ties(1 2 3)
assert e(converged) & e(hazards) == 3 & e(N_clust) == 40
assert _se[post3_2_1:_cons] > 0 & _se[dur3_2:x] > 0
matrix fit = e(b)
matrix V = e(V)
quietly toehaz t1 t2 t3, `common' ties(rank1 rank2 rank3)
mata: assert(mreldif(st_matrix("e(b)"), st_matrix("fit")) < 1e-8)
mata: assert(mreldif(st_matrix("e(V)"), st_matrix("V")) < 1e-8)

* Two censored trigger histories can shorten one receiving hazard only once.
preserve
        replace t1 = 1 in 1/10
        replace t2 = 2 in 1/10
        replace d1 = 0 in 1/10
        replace d2 = 0 in 1/10
        quietly count if (!d1 & t1 < t3) | (!d2 & t2 < t3)
        local trimmed = r(N)
        quietly toehaz t1 t2 t3, failures(d1 d2 d3) shift3(@1 @2) ///
                frailty(none) ties(1 2 3) nolog
        assert e(shortened3) == `trimmed'
restore

* Joint cell odds use 111 as reference; each p label follows hazard order.
local ids
local names u1 u2 u3 p000 p100 p010 p110 p001 p101 p011
local values -0.75 0.6 0.8 -1.1 -0.8 -0.5 -0.2 0.1 0.4 0.7
forvalues k = 1/10 {
        constraint free
        local c = r(free)
        local eq : word `k' of `names'
        local value : word `k' of `values'
        constraint define `c' [`eq']_cons = `value'
        local ids `ids' `c'
}
quietly toehaz t1 t2 t3, failures(d1 d2 d3) frailty(joint) ///
        constraints(`ids') starts(1) vce(cluster group) nolog
assert e(converged) & e(N_clust) == 40 & _se[hazard3:_cons] > 0
matrix P = e(mixing)
matrix R = e(correlation)
local columns : colnames P
assert "`columns'" == "p000 p100 p010 p110 p001 p101 p011 p111"
mata:
logits = (-1.1, -0.8, -0.5, -0.2, 0.1, 0.4, 0.7, 0)
p = exp(logits) / sum(exp(logits))
s = ((0,0,0) \ (1,0,0) \ (0,1,0) \ (1,1,0) \ ///
     (0,0,1) \ (1,0,1) \ (0,1,1) \ (1,1,1))
s = s :* (-0.75, 0.6, 0.8)
s = s :- p * s
cov = quadcross(s, p', s)
sd = sqrt(diagonal(cov))
assert(mreldif(st_matrix("P"), p) < 1e-8)
assert(mreldif(st_matrix("R"), cov :/ (sd * sd')) < 1e-8)
end
constraint drop `ids'

* Five hazards have 32 cells. Independent margins factor exactly.
local ids
forvalues j = 1/5 {
        foreach eq in u p {
                constraint free
                local c = r(free)
                constraint define `c' [`eq'`j']_cons = 0.7
                local ids `ids' `c'
        }
}
quietly toehaz t1 t2 t3 t4 t5, failures(d1 d2 d3 d4 d5) ///
        frailty(independent) constraints(`ids') starts(1) nolog
assert e(converged) & e(hazards) == 5
matrix P = e(mixing)
assert colsof(P) == 32
mata: assert(mreldif(st_matrix("e(correlation)"), I(5)) < 1e-8)
constraint drop `ids'

quietly toehaz t1 t2 t3 t4 t5, failures(d1 d2 d3 d4 d5) ///
        frailty(none) nolog
forvalues j = 1/5 {
        quietly summarize d`j', meanonly
        local events = r(sum)
        quietly summarize t`j', meanonly
        assert abs(_b[hazard`j':_cons] - ln(`events' / r(sum))) < 1e-7
}
capture toehaz t1 t2 t3, failures(d1 d2) frailty(none)
assert _rc != 0
capture toehaz t1 t2 t3, failures(d1 d2 d3) shift1(other)
assert _rc != 0
capture toehaz t1 t2 t3, failures(d1 d2 d3) shift2(@2)
assert _rc != 0
capture toehaz t1 t2 t3, failures(d1 d2 d3) ties(1 2 2)
assert _rc != 0

display "Multivariate Stata checks passed"
