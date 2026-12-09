* Shared frailty, clustered scores, and the selector with two spells.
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

* The search uses the subject count in its BIC and shares the final likelihood.
quietly toehazselect t1 t2, `design' subject(person) ///
        exclude(p10 p01) maxpoints(2) criterion(bic) starts(2) nolog
assert e(converged) & e(search_converged) & e(points) == 2
assert e(N_subjects) == 1200 & e(N_spells) == 2400
matrix search = e(search)
assert abs(search[2, 5] + 2 * e(ll) - search[2, 4] * ln(1200)) < 1e-7
display "Verified subject likelihood, inference, and support selection"
