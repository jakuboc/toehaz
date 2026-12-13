* State, timing-policy and covariate-profile checks on a synthetic fit.
version 16.1
clear
set seed 71132
set obs 2200
generate long id = _n
generate int region = mod(id, 50)
generate byte kind = runiform() < .4
generate double score = rnormal()
generate byte grade = runiform() < .5

* A subset is known to have activated before observation began.
generate byte initial = id <= 24
generate double active = cond(initial, 0, rexponential(exp(1 + 1.6 * kind)))
generate double waiting = rexponential(exp(1.4 + 1.5 * kind))
generate double early = exp(.4 + .25 * score - .3 * grade)
generate double late = exp(-.1 - .2 * score + .35 * grade)
generate double paid = min(waiting, active) ///
        + min(1, max(0, waiting - active) / early) ///
        + max(0, waiting - active - early) / late
generate byte dp = paid < 18
generate byte da = active < 18 & !initial
quietly replace paid = min(18, paid)
quietly replace active = min(18, active)
generate byte target = id < 75 & paid > .3 & active > .3

* The requested profiles affect only the force arm. Integrate the fitted
* piecewise rates independently and differentiate by central differences.
python:
def check_shiftcov_policy():
    import numpy as np
    from sfi import Matrix

    table = np.array(Matrix.get("table"))
    keys = np.array(Matrix.get("index"), int)
    profiles = np.array(Matrix.get("profiles"))
    b = np.array(Matrix.get("e(b)"))[0]
    v = np.array(Matrix.get("e(V)"))
    score, grade = profiles[keys[:, 2] - 1].T
    h = table[:, 1]
    z = np.column_stack((score, 0 * grade, grade, np.ones_like(h)))

    def policy(beta):
        paid, active = np.exp(beta[:2])
        if len(beta) == 10:
            rate = np.array([paid])
            weight = np.ones(1)
        else:
            rate = paid * np.exp([0, beta[10]])
            trigger = active * np.exp([0, beta[11]])
            log_mass = np.array([beta[12], 0])
            weight = np.exp(log_mass - 0.3 * (rate + trigger))
            weight /= weight.sum()
        early = np.exp(z @ beta[2:6])
        late = np.exp(z @ beta[6:10])
        exposure = early * np.minimum(h, 1) + late * np.maximum(h - 1, 0)
        now = -np.expm1(-np.outer(exposure, rate)) @ weight
        defer = -np.expm1(-np.outer(h, rate)) @ weight
        risks = np.array([now, defer, now - defer])
        return 1000 * risks[keys[:, 3] - 1, np.arange(len(h))]

    step = 1e-5
    fd = np.column_stack(
        [
            (policy(b + d) - policy(b - d)) / (2 * step)
            for d in step * np.eye(len(b))
        ]
    )
    cov = np.einsum("ni,ij,mj->nm", fd, v, fd)
    check = np.testing.assert_allclose
    check(table[:, 2], policy(b), rtol=0, atol=1e-9)
    check(Matrix.get("jac"), fd, rtol=0, atol=1e-7)
    check(Matrix.get("cov"), cov, rtol=0, atol=1e-6)
    check(table[:, 3], np.sqrt(cov.diagonal()), rtol=0, atol=1e-7)
end

local spec failures(dp da) id(id) entryactive2(initial) ///
        shift1(@2) shiftcuts1(1) shiftcov1(1: c.score i.grade) ///
        shift2(none) vce(cluster region) nolog
foreach model in none joint {
        local extra
        if "`model'" == "joint" {
                local extra support(p00 p11) startmethod(em)
        }

        quietly toehaz paid active, `spec' frailty(`model') `extra'
        assert e(converged) & e(N_clust) == 50

        quietly toehazmargins if target, landmark(.3) horizons(.4 1.5) ///
                intervene(2) at(score=(-.5 .5) grade=(0 1)) ///
                over(grade) per(1000)
        matrix table = r(table)
        matrix profiles = r(at)
        matrix index = r(index)
        matrix jac = r(J)
        matrix cov = r(V)
        assert rowsof(table) == 48
        python: check_shiftcov_policy()

        * With activation as a competing endpoint neither band is at risk.
        quietly toehazmargins if target, horizons(2) competing(2) ///
                at(score=(0 1) grade=(0 1))
        matrix table = r(table)
        matrix jac = r(J)
        assert abs(table[1, 3] - table[4, 3]) < 1e-11
        mata: assert(max(abs(st_matrix("jac")[, 3..10])) < 1e-12)

        * Active at entry. Neither hazard has provided any exposure at zero.
        scalar mass0 = 1
        scalar mult = 1
        local cell pooled
        if "`model'" == "joint" {
                scalar mass0 = invlogit(_b[p00:_cons])
                scalar mult = exp(_b[u:_cons])
                local cell p00
        }

        forvalues k = 1/2 {
                generate double rate`k' = exp(_b[hazard1:_cons] ///
                        + _b[post1_1_`k':_cons] + _b[post1_1_`k':score] ///
                        * score + _b[post1_1_`k':1.grade] * grade)
        }

        generate double total = rate1 + .5 * rate2
        generate double a = mass0 * exp(-total)
        generate double b = (1 - mass0) * exp(-mult * total)
        generate double survival = a + b
        generate double risk = 1 - survival
        generate double hazard = rate2 * (a + mult * b) / survival
        generate double time = 0

        foreach type in 1 2 {
                scalar share = cond(`type' == 1, mass0, 1 - mass0)
                scalar ratio = cond(`type' == 1, 1, mult)
                quietly replace time = time + share * ( ///
                        (1 - exp(-ratio * rate1)) / (ratio * rate1) ///
                        + exp(-ratio * rate1) ///
                        * (1 - exp(-.5 * ratio * rate2)) ///
                        / (ratio * rate2))
        }

        foreach stat in hazard risk survival time state {
                local opts
                local expected `stat'
                if inlist("`stat'", "time", "state") {
                        local opts track(2) component(s_1)
                }
                if "`stat'" == "state" {
                        local expected survival
                }

                predict double value if initial, horizon(1.5) ///
                        statistic(`stat') `opts'
                assert abs(value - `expected') < 1e-10 if initial
                drop value
        }

        predict double posterior if initial, landmark(1.5) ///
                statistic(posterior) component(`cell')
        assert abs(posterior - a / survival) < 1e-10 if initial & paid > 1.5
        drop rate1 rate2 total a b survival risk hazard time posterior

        * A modifier used only by shiftcov() retains its fitted support.
        tempfile saved
        quietly estimates save "`saved'"
        quietly estimates use "`saved'"
        capture toehazmargins if target, horizons(1) at(grade=2)
        assert _rc == 498
        quietly toehazmargins if target, horizons(1) at(grade=1)
        assert r(N) > 0
}

/*
A covariate named c must not overwrite the c. prefix of c.score in the
history of an earlier spell. Earlier spells keep their observed values
even when they are also selected for prediction.
*/
generate double c = rnormal()
expand 2
bysort id: generate byte entry = 30 * (_n - 1)
generate long spell = _n
quietly toehaz paid active, failures(dp da) id(spell) subject(id) ///
        origin(entry) entryactive2(initial) shift1(@2) shift2(none) ///
        shiftcov1(1: i.grade#c.score c.c) support(p00 p11) ///
        startmethod(em) nolog
assert e(converged)

local profile landmark(.3) horizons(1) intervene(2) at(c=.3)
quietly toehazmargins if target, `profile' over(entry)
matrix risks = r(table)
matrix slopes = r(J)
quietly toehazmargins if target & entry == 30, `profile'
mata: assert(mreldif(st_matrix("risks")[4..6,], st_matrix("r(table)")) < 1e-10)
mata: assert(mreldif(st_matrix("slopes")[4..6,], st_matrix("r(J)")) < 1e-10)

display "Verified shift modifiers in fitted forecasts and clustered inference"
