* Decompose cancellation risk by dispatch status at cancellation.
version 16.1
clear
set seed 610533
set obs 2200
generate long spell = _n
generate long account = ceil(spell / 2)
generate int region = ceil(account / 20)
generate byte entry = 20 * mod(spell - 1, 2)
generate byte plan = mod(account, 2)
generate double score = rnormal()
generate double cancel = rexponential(9)
generate double dispatch = rexponential(7)
generate double invite = rexponential(6)
generate double tc = min(cancel, 16)
generate double td = min(dispatch, tc)
generate double ti = min(invite, td)
generate byte cancelled = tc == cancel
generate byte dispatched = td == dispatch
generate byte invited = ti == invite

* Dispatch at entry, a prior dispatch, prior closure, and a landmark tie.
generate byte initial = spell == 1
quietly {
        replace tc = 9 in 1/4
        replace cancelled = 1 in 1/4
        replace td = cond(initial, 0, .5) in 1/3
        replace td = 1 in 4
        replace dispatched = inlist(spell, 2, 4) in 1/4
        replace ti = 4 in 1/3
        replace ti = 1 in 4
        replace invited = 1 in 1/4
}

local design id(spell) subject(account) origin(entry) entryactive1(initial) ///
        failures(dispatched cancelled invited) shift1(@3) shift3(none) ///
        closed3 ties(3 1 2) vce(cluster region) nolog
local change shift2(@3 @1) shiftcuts2(2) shiftinteract2(1 2) ///
        shiftcov2(1: c.score)
local policy outcome(2) intervene(3) landmark(1)
local paths `policy' closeon(3=1) horizons(6 0 2 2) per(1000) ///
        at(score=(-.5 .5)) over(plan)
local labels force_now defer difference before_force before_defer ///
        before_difference after_force after_defer after_difference
local labels : list retokenize labels

python:
def check_decomposition():
    import numpy as np
    from sfi import Matrix

    def read(name):
        return np.array(Matrix.get(name))

    full = read("split_table")
    index = read("split_index")
    jac = read("split_J")
    cov = read("split_V")
    total, before, after = np.split(np.arange(len(full)).reshape(-1, 9), 3, 1)
    total, before, after = (x.ravel() for x in (total, before, after))
    check = np.testing.assert_allclose
    for part, idx, offset in (("all", total, 0), ("first", before, 3)):
        check(full[idx], read(part + "_table"), atol=1e-8, rtol=0)
        check(jac[idx], read(part + "_J"), atol=1e-8, rtol=0)
        check(cov[np.ix_(idx, idx)], read(part + "_V"), atol=1e-8, rtol=0)
        keys = read(part + "_index")
        keys[:, 3] += offset
        np.testing.assert_array_equal(index[idx], keys)

    check(full[total, 2], full[before, 2] + full[after, 2], atol=1e-10)
    check(jac[total], jac[before] + jac[after], atol=1e-10)
    expected = np.einsum("ni,ij,mj->nm", jac, read("e(V)"), jac)
    check(cov, expected, atol=1e-9)
    check(full[:, 3], np.sqrt(cov.diagonal()), atol=1e-10)
    for result in (full[:, 2], jac):
        check(result[2::3], result[::3] - result[1::3], atol=1e-10)
end

tempfile fit
constraint define 81 [u1]_cons = -.45
constraint define 82 [u2]_cons = -.65
constraint define 83 [u3]_cons = -.75
constraint define 84 [p000]_cons = 0

foreach model in none joint {
        local extra frailty(none)
        if "`model'" == "joint" {
                local extra support(p000 p111) constraints(81/84)
        }

        quietly toehaz td tc ti, `design' `change' closed1 `extra'
        assert e(converged)
        quietly estimates save "`fit'", replace
        ereturn clear
        quietly estimates use "`fit'"

        foreach part in all first split {
                local opt
                if "`part'" == "first" {
                        local opt competing(1)
                }
                if "`part'" == "split" {
                        local opt decompose(1)
                }

                quietly toehazmargins if spell <= 100, `paths' `opt'
                if "`part'" == "all" {
                        local n = r(N)
                        assert "`r(components)'" == "force_now defer difference"
                }
                assert r(N) == `n'
                matrix `part'_table = r(table)
                matrix `part'_J = r(J)
                matrix `part'_V = r(V)
                matrix `part'_index = r(index)
        }

        assert "`r(components)'" == "`labels'" & "`r(decompose)'" == "1"
        assert rowsof(split_table) == 144
        python: check_decomposition()

        * Keeping eligibility for invitation lets earlier dispatches enter.
        local terms `policy' decompose(1) horizons(4)
        quietly toehazmargins in 1/2, `terms'
        assert r(N) == 2
        matrix T = r(table)
        assert T[4, 3] == 0 & T[5, 3] == 0 & T[7, 3] > 0

        quietly toehazmargins in 3, `terms'
        matrix T = r(table)
        assert T[7, 3] == 0 & T[8, 3] == 0 & T[4, 3] > 0

        * A tied dispatch is still pending. Forcing invitation closes it.
        quietly toehazmargins in 4, `terms' closeon(1=3)
        matrix T = r(table)
        assert T[7, 3] == 0 & T[8, 3] > 0

        * Moving the factual dispatch past the horizon changes neither arm.
        matrix J = r(J)
        quietly replace td = 6 in 4
        quietly toehazmargins in 4, `terms' closeon(1=3)
        mata: assert(mreldif(st_matrix("T"), st_matrix("r(table)")) < 1e-10)
        mata: assert(mreldif(st_matrix("J"), st_matrix("r(J)")) < 1e-10)
        quietly replace td = 1 in 4
}

* Even without a dispatch effect, policy changes dispatch timing.
quietly toehaz td tc ti, `design' shift2(none) frailty(none)
quietly toehazmargins in 4, `terms'
matrix T = r(table)
matrix V = r(V)
assert abs(T[3, 3]) < 1e-12 & abs(T[6, 3]) > 1e-6
assert abs(T[6, 3] + T[9, 3]) < 1e-12

* Constant rates give a closed form. nlcom differentiates independently.
local c exp(_b[hazard2:_cons])
local d exp(_b[hazard1:_cons])
local now (`c' + `d' * exp(_b[post1_1_1:_cons]))
local later (`c' + `d')
local first (`c' / `now' * (1 - exp(-4 * `now')))
local second (`c' / `later' * (1 - exp(-4 * `later')))
local total (1 - exp(-4 * `c'))
quietly nlcom (now: `first') (later: `second') ///
        (after_now: `total' - `first') (after_later: `total' - `second')
mata: idx = (4, 5, 7, 8)
mata: assert(mreldif(st_matrix("T")[idx, 3], st_matrix("r(b)")') < 1e-10)
mata: assert(mreldif(st_matrix("V")[idx, idx], st_matrix("r(V)")) < 1e-8)

* Unknown dispatch status cannot be treated as a permanent closure.
capture toehazmargins in 3, `terms'
assert _rc == 498
capture toehazmargins, `terms' competing(1)
assert _rc == 198
capture toehazmargins, outcome(2) horizons(4) decompose(1)
assert _rc == 198
foreach invalid in 0 2 3 4 {
        capture toehazmargins, `policy' horizons(4) decompose(`invalid')
        assert _rc == 498
}

* A second pending transition still works for the unsplit forecast.
generate double tt = rexponential(4)
quietly replace tt = 6 in 4
generate byte trial = tt < tc
quietly replace tt = min(tt, tc)
quietly toehaz td tc ti tt, failures(dispatched cancelled invited trial) ///
        shift2(@1 @4) closed1 closed4 frailty(none) nolog
capture toehazmargins in 4, `terms'
assert _rc == 498
quietly toehazmargins in 4, `policy' horizons(4)
assert r(N) == 1
display "Verified joint inference for before and after intervention risks"
