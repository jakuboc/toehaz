*! version 0.8.2 14dec2026
program define toehazselect, eclass
        version 16.1
        if replay() {
                if "`e(cmd)'" != "toehazselect" {
                        error 301
                }
                syntax [, Level(cilevel)]
                _toehazselect_display, level(`level')
                exit
        }

        tempname previous
        _estimates hold `previous', restore nullok
        local show = cond(c(noisily), "noisily", "quietly")
        capture `show' _toehazselect_fit `0'
        local rc = _rc
        if `rc' {
                capture python: import sys
                capture python: "toehaz_em_setup" in sys.modules and ///
                        sys.modules["toehaz_em_setup"].clear()
                exit `rc'
        }
        _estimates unhold `previous', not
end

program define _toehazselect_fit, eclass
        version 16.1
        local command `"toehazselect `0'"'
        syntax varlist(min=2 max=5 numeric) [if] [in], ///
                [CRITerion(string) LLTol(real 0.00001) ///
                FLOOR(real -30) FLOORTol(real 0.000001) ///
                MAXPoints(integer 0) STARTS(integer 3) EXCLude(namelist) ///
                WARMStart(name) ///
                FRAILty(string) STARTMethod(string) FROM(name) ///
                EMSteps(integer 0) Level(cilevel) VCE(string) TRACE NOLOG ///
                ITERate(integer 200) Constraints(numlist integer >0) ///
                SUPport(namelist) *]
        if "`support'" != "" {
                display as error "Use toehaz with support() to fit named cells directly."
                exit 198
        }
        if "`criterion'" == "" {
                local criterion ll
        }
        local k : word count `varlist'
        if !inlist("`criterion'", "ll", "bic") | ///
                !inrange(`maxpoints', 0, 2^`k') | ///
                !inrange(`floor', -700, -1) | ///
                !inrange(`floortol', 0, .) | `floortol' >= . | ///
                !inrange(`lltol', 0, .) | `lltol' >= . | `starts' < 1 {
                display as error "Invalid support-search options."
                exit 198
        }
        if !inlist("`frailty'", "", "joint") | "`startmethod'`from'" != "" ///
                | `emsteps' != 0 {
                display as error "toehazselect supplies its own joint-frailty starts."
                exit 198
        }
        foreach cell of local exclude {
                if strlen("`cell'") != `k' + 1 | ///
                        !regexm("`cell'", "^p[01]+$") {
                        display as error "Invalid `k'-hazard cell `cell'."
                        exit 198
                }
        }
        local exclude : list uniq exclude
        local excluded : word count `exclude'
        if `excluded' == 2^`k' {
                display as error "At least one joint cell must remain."
                exit 198
        }
        if !`maxpoints' {
                local maxpoints = 2^`k'
        }
        local hazards `k'
        local multistarts `starts'
        local cap `maxpoints'
        local progress = c(noisily) & "`nolog'" == ""
        local poolsetup toehaz_em_setup
        local poolquiet quietly
        if `progress' {
                display as text "Estimating the pooled model"
                display as text "Loading the estimation sample and design matrices"
                local poolsetup toehaz_select_setup
                local poolquiet noisily
        }
        marksample touse
        if "`vce'" != "" {
                local inference vce(`vce')
                gettoken vcetype cluster : vce
                local cluster = strtrim("`cluster'")
                if !inlist("`vcetype'", "oim", "robust", "cluster") | ///
                        wordcount("`cluster'") != ("`vcetype'" == "cluster") {
                        display as error "Use vce(oim), vce(robust), or vce(cluster varname)."
                        exit 198
                }
                if "`vcetype'" == "cluster" {
                        confirm variable `cluster', exact
                        markout `touse' `cluster', strok
                }
        }
        if "`constraints'" != "" {
                local restrict constraints(`constraints')
        }

        tempname pooled cov omit initial atfloor path floorchecks
        if "`warmstart'" != "" {
                quietly estimates restore `warmstart'
                if "`e(cmd)'" != "toehazselect" | !e(converged) | ///
                        "`e(times)'" != "`varlist'" {
                        display as error "warmstart() requires a converged " ///
                                "toehazselect fit for the same durations."
                        exit 198
                }
                tempname seedb seedg seedp
                matrix `seedb' = e(b)
                matrix `seedg' = e(gaps)
                matrix `seedp' = e(mixing)

                * A singleton has no gap or logit equations.
                if e(points) > 1 {
                        local p = colsof(`seedb') - `k' - e(points) + 1
                        matrix `seedb' = `seedb'[1, 1..`p']
                }
        }

        `poolquiet' toehaz `varlist' if `touse', `options' ///
                frailty(none) poolsetup(`poolsetup') notable ///
                iterate(`iterate') `restrict' `nolog'
        if !e(converged) {
                display as error "Pooled model did not converge."
                exit 430
        }
        matrix `pooled' = e(b)
        matrix `cov' = e(V)
        local poolll : display %24.17g e(ll)
        local stripe : colfullnames `pooled'
        quietly _ms_omit_info `pooled'
        matrix `omit' = r(omit)
        if "`constraints'" != "" {
                tempname cns
                matrix `cns' = e(Cns)
        }
        if "`warmstart'" != "" {
                local seedstripe : colfullnames `seedb'
                local same : list seedstripe == stripe
                if !`same' {
                        display as error "Starting estimate has a " ///
                                "different structural design."
                        exit 503
                }
        }
        if `progress' {
                display as text "Pooled model converged, log likelihood = " ///
                        as result %16.6f e(ll)
                display as text "Preparing the joint frailty search"
        }
        quietly findfile toehaz_select_setup.py
        local modulepath `"`r(fn)'"'
        quietly _toehaz_runtime `"`modulepath'"'
        python: _toehazselect_search()

        local points : word count `cells'
        local reference : word `points' of `cells'
        local freecells : list cells - reference
        forvalues j = 1/`k' {
                local g = cond(`k' == 2, cond(`j' == 1, "u", "v"), "u`j'")
                local gapnames `gapnames' `g'
                if `points' > 1 {
                        local stripe `stripe' `g':_cons
                }
                if `atfloor'[1, `j'] {
                        local fixed `fixed' `g'
                }
        }
        foreach cell of local freecells {
                local stripe `stripe' `cell':_cons
        }
        matrix colnames `initial' = `stripe'
        matrix colnames `atfloor' = `gapnames'
        if `progress' {
                display as text "Fitting the selected toehaz model on cells `cells'"
                if "`fixed'" != "" {
                        display as text "Fixing `fixed' at `floor'"
                }
        }
        local show = cond(c(noisily), "noisily", "quietly")
        capture `show' {
                foreach g of local fixed {
                        constraint free
                        local c = r(free)
                        constraint define `c' [`g']_cons = `floor'
                        local generated `generated' `c'
                }
                local restrictions `constraints' `generated'
                if "`restrictions'" != "" {
                        local restrict constraints(`restrictions')
                }
                toehaz `varlist' if `touse', `options' frailty(joint) ///
                        support(`cells') from(`initial') iterate(`iterate') ///
                        `restrict' `inference' `trace' `nolog' notable
        }
        local rc = _rc
        if "`generated'" != "" {
                constraint drop `generated'
        }
        if `rc' {
                exit `rc'
        }
        if !e(converged) | abs(e(ll) - `selectedll') > ///
                max(1e-6, 1e-12*abs(`selectedll')) {
                display as error "Final toehaz fit failed to reproduce the selected maximum."
                exit 430
        }
        tempname gaps
        matrix `gaps' = e(gaps)
        forvalues j = 1/`k' {
                if !inrange(`gaps'[1,`j'], `floor' - 1e-6, 1e-6) {
                        display as error "Final fit moved outside the search bounds."
                        exit 430
                }
        }
        matrix colnames `path' = ll gap active df bic attempts ///
                converged spanning
        local rows = rowsof(`path')
        forvalues i = 1/`rows' {
                local rownames `rownames' points`i'
        }
        matrix rownames `path' = `rownames'
        matrix rownames `floorchecks' = `gapnames'
        matrix colnames `floorchecks' = free_gap ll_change
        ereturn local fixed_gaps "`fixed'"
        ereturn local criterion "`criterion'"
        ereturn local exclude "`exclude'"
        ereturn scalar pool_ll = `poolll'
        ereturn scalar full_checked = `fullchecked'
        ereturn scalar search_converged = `searchconverged'
        ereturn scalar search_failures = `nfailed'
        ereturn scalar search_attempts = `ntried'
        ereturn scalar lltol = `lltol'
        ereturn scalar floor = `floor'
        ereturn scalar floortol = `floortol'
        ereturn matrix floor_checks = `floorchecks'
        ereturn matrix at_floor = `atfloor'
        ereturn matrix search = `path'
        ereturn local cmd toehazselect
        ereturn local cmdline `"`command'"'
        ereturn local startmethod stepwise
        _toehazselect_display, level(`level')
end

python:
def _toehazselect_search():
    import importlib
    import sys
    from pathlib import Path

    from sfi import Macro

    sys.path.insert(0, str(Path(Macro.getLocal("modulepath")).parent))
    try:
        setup = importlib.import_module("toehaz_select_setup")
        setup.run()
    finally:
        sys.path.pop(0)
end

program define _toehazselect_display
        version 16.1
        syntax , Level(cilevel)
        display as text _newline "Joint frailty support search, " ///
                as result e(points) as text " active cell(s), " ///
                as text "criterion " as result "`e(criterion)'"
        tempname path
        matrix `path' = e(search)
        display as text " Cap Active    Log likelihood          Gap" ///
                "            BIC  Converged/attempted"
        forvalues k = 1/`=rowsof(`path')' {
                display as result %4.0f `k' %7.0f `path'[`k', 3] ///
                        %18.6f `path'[`k', 1] %13.6f `path'[`k', 2] ///
                        %15.3f `path'[`k', 5] %9.0f `path'[`k', 7] ///
                        "/" `path'[`k', 6]
        }
        display as text "Selected cells: " as result "`e(cells)'"
        display as text "Reference cell for log odds " as result "`e(reference)'"
        if e(search_converged) == 0 {
                forvalues k = 2/`=rowsof(`path')' {
                        if `path'[`k', 8] == 0 {
                                local unchecked `unchecked' `k'
                        }
                }
                display as text "Support search inconclusive."
                display as text "No converged start spanned the " ///
                        "candidate at size(s):" as result " `unchecked'"
        }
        if e(search_failures) | !e(full_checked) {
                display as text "Search attempts without convergence: " ///
                        as result e(search_failures) as text ///
                        "   Full allowed grid checked: " as result e(full_checked)
        }
        if "`e(fixed_gaps)'" != "" {
                display as text "Gaps fixed at " as result e(floor) ///
                        as text " after refitting: " as result "`e(fixed_gaps)'"
        }
        ereturn display, level(`level')
end
