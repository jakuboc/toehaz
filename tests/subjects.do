* Subject scores, sample membership, and chronology in a two-spell model.
version 16.1
clear
set seed 18431
set obs 1200
generate long who = _n
generate str8 person = string(who)
generate int firm = ceil(who / 6)
generate byte type = runiform() < 0.45
expand 2
bysort who: generate byte episode = _n
generate double entry = cond(episode == 1, 0, mod(who, 20))
generate long spell = _n
generate double x = rnormal()
generate double latent1 = rexponential(exp(1.7 + 1.4 * type - 0.2 * x))
generate double latent2 = rexponential(exp(1.5 + 0.9 * type))
generate double t1 = min(latent1, 12)
generate double t2 = min(latent2, 12)
generate byte d1 = latent1 <= 12
generate byte d2 = latent2 <= 12
local design failures(d1 d2) x1(c.x) id(spell) shift1(none) shift2(none)

quietly toehaz t1 t2, `design' frailty(none) vce(cluster person)
matrix baseline = e(b)
matrix covariance = e(V)
quietly toehaz t1 t2, `design' subject(person) frailty(none) vce(robust)
assert e(N) == 1200 & e(N_spells) == 2400
assert e(N_clust) == 1200
mata: assert(mreldif(st_matrix("baseline"), st_matrix("e(b)")) < 1e-10)
mata: assert(mreldif(st_matrix("covariance"), st_matrix("e(V)")) < 1e-10)
quietly count if e(sample)
assert r(N) == e(N_spells)

generate byte invalid = episode
capture toehaz t1 t2, `design' subject(person) vce(cluster invalid)
assert _rc == 459

quietly toehaz t1 t2, `design' subject(person) origin(entry) ///
        support(p00 p11) startmethod(em) vce(cluster firm) nolog
assert e(converged) & e(N_clust) == 200
matrix shares = e(mixing)

* Both overlapping spells contribute only through the absolute landmark.
local l = 3
generate double rate1 = exp(_b[hazard1:_cons] + _b[hazard1:x] * x)
generate double rate2 = exp(_b[hazard2:_cons])
forvalues i = 1/2 {
        bysort who (episode): generate double clock = ///
                entry[`i'] + `l' - entry
        generate double evidence = (d1 & t1 <= clock) * _b[u:_cons] ///
                + (d2 & t2 <= clock) * _b[v:_cons] ///
                - max(0, min(t1, clock)) * rate1 * (exp(_b[u:_cons]) - 1) ///
                - max(0, min(t2, clock)) * rate2 * (exp(_b[v:_cons]) - 1)
        by who: egen double total = total(evidence)
        generate double exact = 1 / (1 + shares[1, 4] / shares[1, 1] ///
                * exp(total))
        predict double prob if episode == `i', statistic(posterior) ///
                component(p00) landmark(`l')
        assert abs(prob - exact) < 1e-10 if episode == `i'
        local eligible episode == `i' & t1 > `l'
        generate double expected = exact * exp(-4 * rate1) ///
                + (1 - exact) * exp(-4 * rate1 * exp(_b[u:_cons]))
        predict double survival if `eligible', statistic(state) ///
                component(s) horizon(4) landmark(`l')
        assert abs(survival - expected) < 1e-10 if `eligible'
        drop survival expected
        drop prob exact total evidence clock
}

* Future data and row order do not change the first spell's entry posterior.
preserve
predict double p0 if episode == 1, statistic(posterior) component(p00)
gsort -spell
replace t1 = t1 + 100 if episode == 2 & entry > 0
predict double p1 if episode == 1, statistic(posterior) component(p00)
assert abs(p0 - p1) < 1e-12 if episode == 1
restore

* The search uses the subject count in its BIC and shares the final likelihood.
quietly toehazselect t1 t2, `design' subject(person) ///
        exclude(p10 p01) maxpoints(2) criterion(bic) starts(2) nolog
assert e(converged) & e(search_converged) & e(points) == 2
assert e(N_subjects) == 1200 & e(N_spells) == 2400
matrix search = e(search)
assert abs(search[2, 5] + 2 * e(ll) - search[2, 4] * ln(1200)) < 1e-7
display "Verified subject likelihood, histories, and support selection"
