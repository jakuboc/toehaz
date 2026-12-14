* Two contracts per customer. Prior contracts inform the frailty posterior.
version 16.1
clear
set seed 70413
set obs 4096

generate long customer = _n
generate int region = mod(customer, 96)
generate byte kind = floor(5 * runiform())
generate double score = rnormal()
generate byte plan = runiform() < .4
generate int first = td(01jan2015) + floor(700 * runiform())
expand 2, generate(current)
sort customer current
generate long spell = _n
generate int signed = first + 1096 * current

* A scheduled promotion can start and stop during follow-up.
generate int promo = 90 + floor(100 * runiform())
generate int expiry = promo + 520 + floor(150 * runiform())

* Invitations end at dispatch. Cancellation is observed either way.
generate double invite = ceil(rexponential(290 * ///
        exp(.8 * inlist(kind, 1, 3, 4) + .1 * score)))
generate double baseline = ceil(rexponential(640 * ///
        exp(.9 * inlist(kind, 2, 3, 4) - .1 * score)))
generate double wait = max(0, baseline - invite)
generate double speed = exp(.4 + .25 * score - .15 * plan)
generate double dispatch = ceil(min(baseline, invite) + wait / speed)
generate double cancel = ceil(rexponential(970 * ///
        exp(1.1 * inlist(kind, 1, 2, 4) + .1 * score - .2 * plan)))

* Place ties, stops and duration changes exactly on forecast boundaries.
replace invite = 90 if customer <= 3
replace dispatch = cond(customer == 1, 90, 455) if customer <= 3
replace cancel = cond(customer == 2, 90, 800) if customer <= 3
replace promo = 90 if customer <= 3
replace expiry = 820 if customer <= 3

generate byte cancelled = cancel <= 950
replace cancel = min(cancel, 950)
generate byte dispatched = dispatch <= cancel
replace dispatch = min(dispatch, cancel)
generate byte invited = invite <= dispatch
replace invite = min(invite, dispatch)
generate byte selected = current & invited & sum(current & invited) <= 17

* One contract has a closed dispatch window before its invitation.
replace dispatched = 0 if customer == 3 & current
replace dispatch = 60 if customer == 3 & current

local fit failures(invited dispatched cancelled) id(spell) ///
        subject(customer) origin(signed) calendar(year) ///
        x1(c.score) x2(c.score i.plan) x3(c.score i.plan) ///
        duration1(180) duration2(240 480) duration3(455) ///
        shift1(none) shift2(@1) shiftcuts2(90 180 365) ///
        shiftcov2(1: c.score i.plan) shift3(@1 @2 promo) ///
        shiftcuts3(365) shiftstops3(. . expiry) ///
        shiftinteract3(1 2) shiftcov3(1: c.score) ///
        ties(1 2 3) closed1 closed2 vce(cluster region) nolog
local joint support(p000 p011 p101 p110 p111) startmethod(em) emsteps(25)
local policy outcome(3) intervene(1) closeon(1=2) scheduled ///
        landmark(invite) extendcalendar per(1000) at(score=(-.5 .5)) ///
        horizons(730 0 180 365 365 1825)
local before competing(2)
local arms force_now defer difference

tempname perturb
program define `perturb', eclass
        version 16.1
        args changed
        ereturn repost b = `changed'
end

foreach model in none joint {
        quietly toehaz invite dispatch cancel, `fit' frailty(`model') ``model''
        assert e(converged) & e(N_clust) == 96

        * Move every free coefficient, including frailty gaps and logits.
        matrix fitted = e(b)
        quietly _ms_omit_info fitted
        matrix omitted = r(omit)
        matrix delta = J(1, colsof(fitted), 0)
        forvalues k = 1/`=colsof(fitted)' {
                if !omitted[1, `k'] {
                        matrix delta[1, `k'] = sin(`k')
                }
        }

        foreach endpoint in total before {
                local run toehazmargins if selected, `policy' ``endpoint''
                quietly `run'
                assert r(N) == 17 & "`r(components)'" == "`arms'"
                foreach key in table index J V {
                        matrix `endpoint'_`key' = r(`key')
                }

                * Repeat with the original solver on the identical roster.
                python: from unittest.mock import patch
                python: import toehaz_future as mod
                python: original = mod.reference_batch
                python: swap = patch.object(mod, "future_batch", wraps=original)
                python: calls = swap.start()
                capture quietly `run'
                local rc = _rc
                python: stopped = swap.stop()
                if `rc' {
                        exit `rc'
                }
                python: assert calls.called

                assert r(N) == 17 & "`r(components)'" == "`arms'"
                foreach key in table index J V {
                        local saved `endpoint'_`key'
                        mata: assert(mreldif(st_matrix("`saved'"), ///
                                st_matrix("r(`key')")) < 1e-9)
                }

                * Check full policy derivatives with central differences.
                foreach sign in 1 -1 {
                        matrix moved = fitted + `sign' * 1e-5 * delta
                        `perturb' moved
                        quietly `run'
                        matrix values = r(table)
                        local side = cond(`sign' > 0, "plus", "minus")
                        matrix `side' = values[1..., 3]
                }

                matrix moved = fitted
                `perturb' moved
                matrix slope = `endpoint'_J * delta'
                matrix fd = (plus - minus) / 2e-5
                mata: assert(max(abs(st_matrix("fd") ///
                        - st_matrix("slope"))) < 1e-6)
        }
}

display "Verified paired policy curves against the general solver"
