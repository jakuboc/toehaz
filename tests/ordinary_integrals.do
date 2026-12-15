* Natural dispatch and cancellation forecasts with two contracts per account.
version 16.1
clear
set seed 80605
set obs 1400
generate long account = _n
generate int region = mod(account, 70)
generate double speed = cond(runiform() < .5, 1, 2.5)
expand 2, generate(current)
sort account current
generate long contract = _n
generate int signed = 20 * current
generate double score = rnormal()
generate double dispatch = rexponential(5 * speed)
generate double invite = rexponential(4 * speed)
generate double cancel = rexponential(7 * speed)

* One account was invited exactly at the landmark. The other can still
* receive an invitation. Dispatch prevents any subsequent invitation.
generate byte selected = current & account <= 2
quietly {
        replace invite = cond(account == 1, 2, 2.5) if selected
        replace dispatch = 3 if selected
        replace cancel = 8 if selected
}
generate double tc = min(cancel, 12)
generate double td = min(dispatch, tc)
generate double ti = min(invite, td)
generate byte sent = td == dispatch
generate byte invited = ti == invite
generate byte cancelled = tc == cancel

local spec failures(sent invited cancelled) id(contract) subject(account) ///
        origin(signed) shift1(@2) shiftcuts1(.5) shift2(none) ///
        shift3(@1 @2) shiftcuts3(1) shiftinteract3(1 2) ///
        shiftcov3(2: c.score) closed1 closed2 vce(cluster region) nolog
quietly toehaz td ti tc, `spec' support(p000 p111) ///
        startmethod(em) emsteps(25)
assert e(converged) & e(N_clust) == 70
tempfile fit
quietly estimates save "`fit'", replace
ereturn clear
quietly estimates use "`fit'"

local dispatch outcome(1) competing(3)
local cancel outcome(3) closeon(2=1)
local horizons horizons(1.25 .5 0 1 .5)
foreach endpoint in dispatch cancel {
        local terms ``endpoint'' landmark(2) per(1000)
        local run toehazmargins if selected, `terms' `horizons'
        quietly `run'
        assert r(N) == 2

        foreach key in table index J V {
                matrix `endpoint'_`key' = r(`key')
        }
        matrix table = r(table)
        matrix idx = r(index)
        assert rowsof(table) == 5 & table[1, 2] == 0
        assert table[2, 2] == .5 & table[3, 2] == .5
        assert table[4, 2] == 1 & table[5, 2] == 1.25
        assert idx[1, 5] == 2

        * Reconstruct the full cross-horizon covariance from the fit.
        matrix slope = `endpoint'_J
        matrix check = slope * e(V) * slope'
        mata: assert(mreldif(st_matrix("check"), ///
                st_matrix("`endpoint'_V")) < 1e-10)
        mata: assert(mreldif(sqrt(diagonal(st_matrix("check"))), ///
                st_matrix("table")[., 4]) < 1e-10)

        * Compare all columns, including both confidence limits, and
        * all cross-horizon covariances against the original solver.
        python: from unittest.mock import patch
        python: import toehaz_future as future
        python: old = future.reference_batch
        python: swap = patch.object(future, "future_batch", wraps=old)
        python: calls = swap.start()
        capture quietly `run'
        local rc = _rc
        python: stopped = swap.stop()
        if `rc' {
                exit `rc'
        }
        python: assert calls.called
        assert r(N) == 2
        foreach key in table index J V {
                local saved `endpoint'_`key'
                mata: assert(mreldif(st_matrix("`saved'"), ///
                        st_matrix("r(`key')")) < 1e-8)
        }

        predict double p_`endpoint' if selected, `terms' horizon(1.25)
        quietly summarize p_`endpoint' if selected, meanonly
        assert r(N) == 2 & abs(r(mean) - table[5, 3]) < 1e-8
}

* Move only events strictly after the landmark and change their status.
quietly {
        replace td = 8 if selected
        replace sent = 0 if selected
        replace ti = 8 if selected & account == 2
        replace invited = 0 if selected & account == 2
}
foreach endpoint in dispatch cancel {
        local terms ``endpoint'' landmark(2) per(1000)
        quietly toehazmargins if selected, `terms' `horizons'
        assert r(N) == 2
        foreach key in table index J V {
                local saved `endpoint'_`key'
                mata: assert(mreldif(st_matrix("`saved'"), ///
                        st_matrix("r(`key')")) < 1e-12)
        }

        predict double q_`endpoint' if selected, `terms' horizon(1.25)
        assert abs(q_`endpoint' - p_`endpoint') < 1e-10 if selected
}
display "Ordinary forecasts match the general solver"

* With one endpoint, the sum of incidence and survival must be one.
quietly toehazmargins if selected, `cancel' landmark(2) per(1000) ///
        `horizons' statistic(survival)
assert r(N) == 2
matrix alive = r(table)
matrix total = r(J) + cancel_J
mata: assert(max(abs(st_matrix("total"))) < 1e-8)
mata: assert(mreldif(st_matrix("cancel_V"), st_matrix("r(V)")) < 1e-9)
forvalues i = 1/5 {
        assert abs(alive[`i', 3] + cancel_table[`i', 3] - 1000) < 1e-9
}

predict double alive if selected, `cancel' landmark(2) horizon(1.25) ///
        statistic(survival) per(1000)
assert abs(alive + p_cancel - 1000) < 1e-9 if selected

* Compare the clustered results after the first possible lag change.
python: import toehaz_states as states
python: old = states.reference_state_batch
foreach stat in survival hazard state time {
        local terms `dispatch' landmark(2) statistic(`stat')
        if inlist("`stat'", "state", "time") {
                local terms `terms' track(2)
        }

        local run toehazmargins if selected, `terms' horizons(0 .5 .625)
        quietly `run'
        assert r(N) == 2
        foreach key in table index J V {
                matrix fast_`key' = r(`key')
        }

        python: swap = patch.object(states, "state_batch", wraps=old)
        python: calls = swap.start()
        capture quietly `run'
        local rc = _rc
        python: stopped = swap.stop()
        if `rc' {
                exit `rc'
        }

        python: assert calls.called
        assert r(N) == 2
        foreach key in table index J V {
                mata: assert(mreldif(st_matrix("fast_`key'"), ///
                        st_matrix("r(`key')")) < 1e-8)
        }
}

display "Survival, hazard, probability and time checks passed"
