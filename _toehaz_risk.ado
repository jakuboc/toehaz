*! version 0.8.3 15dec2026
program define _toehaz_risk, rclass
        version 16.1
        syntax [if] [in], OUTcome(integer) HOrizons(numlist >=0 sort) ///
                [LANDmark(string) COMPeting(numlist integer) ///
                PER(real 1) Generate(varname) SCHEDuled EXTENDCalendar ///
                EVENTStop(string) ATVar(varlist numeric) STATistic(name) ///
                INTERvene(numlist integer min=1 max=1) CLOSEOn(string) ///
                DECompose(numlist integer min=1 max=1) ///
                COMPOnent(name) TRACK(numlist integer) ///
                ORIGinals(varlist numeric) CHECK(name) COVars(varlist numeric)]
        if !inlist("`e(cmd)'", "toehaz", "toehazselect") {
                error 301
        }
        if !e(converged) | !inrange(`outcome', 1, e(hazards)) | ///
                `per' <= 0 | missing(`per') {
                display as error "Check convergence, outcome(), and per()."
                exit 198
        }
        marksample touse
        local subject `e(subject)'
        if "`subject'" != "" {
                tempvar person
                quietly egen long `person' = group(`subject')
                markout `touse' `person'
        }
        if "`landmark'" == "" {
                local landmark 0
        }
        tempvar start
        capture confirm number `landmark'
        if _rc {
                confirm numeric variable `landmark', exact
        }
        quietly generate double `start' = `landmark' if `touse'
        quietly replace `touse' = 0 if missing(`start')
        quietly count if `touse'
        if !r(N) {
                display as error "Empty prediction sample. For saved " ///
                        "estimates, supply if to define the target population."
                exit 2000
        }
        local ties `e(ties)'
        local times `e(times)'
        local failures `e(failures)'
        if "`check'" == "" {
                tempname check
                quietly _toehaz_designcheck
                scalar `check' = `"`r(design)'"'
                local covars `r(variables)'
        }
        markout `touse' `covars'
        quietly count if `touse'
        if !r(N) {
                if "`generate'" != "" {
                        return scalar N = 0
                        exit
                }
                error 2000
        }

        local calendar `e(calendar)'
        local calendarcuts `e(calendarcuts)'
        local origin `e(origin)'
        local frailty `e(frailty)'
        local cells `e(cells)'
        local k = e(hazards)
        local protected `times' `failures' `origin' `landmark' `subject' `e(id)'

        * A keyword may also be the name of a baseline covariate.
        if !inlist("`ties'", "first", "second") {
                local protected `protected' `ties'
        }

        forvalues j = 1/`k' {
                if "`e(shiftinteract`j')'" != "" & ///
                        "`e(shiftchecked)'" != "yes" {
                        display as error "Refit this model to " ///
                                "check support for its shift interaction."
                        exit 498
                }
                local calref`j' = e(calref`j')
                local calendarcuts`j' `e(calendarcuts`j')'
                foreach opt in duration shift shiftstops shiftcuts ///
                        shiftinteract closed entryactive {
                        local `opt'`j' `e(`opt'`j')'
                }
                if "`entryactive`j''" != "" {
                        confirm numeric variable `entryactive`j'', exact
                        local protected `protected' `entryactive`j''
                }
                foreach trigger of local shift`j' {
                        if !inlist("`trigger'", "other", "none") & ///
                                substr("`trigger'", 1, 1) != "@" {
                                local protected `protected' `trigger'
                        }
                }
                local protected `protected' `shiftstops`j''
                local first`j' = e(calfirst`j')
                local end`j' = e(calend`j')
        }
        local invalid : list atvar & protected
        if "`invalid'" != "" {
                display as error "at() requires baseline covariates."
                exit 198
        }

        tempname b omit J pred
        matrix `b' = e(b)
        quietly _ms_omit_info `b'
        matrix `omit' = r(omit)
        local equations : coleq `b'
        local names : colnames `b'
        local used `covars'
        forvalues i = 1/`=colsof(`b')' {
                local term : word `i' of `names'
                local eq : word `i' of `equations'
                local v .
                local hv .
                if `omit'[1, `i'] == 0 & "`term'" != "_cons" {
                        local pos : list posof "`term'" in terms
                        if !`pos' {
                                quietly fvrevar `term' if `touse'
                                local v `r(varlist)'
                                local terms `terms' `term'
                                local vars `vars' `v'
                                if "`subject'" != "" {
                                        local observed `term'
                                        if "`atvar'" != "" {
                                                _toehaz_histterm `term', ///
                                                        atvar(`atvar') ///
                                                        originals(`originals')
                                                local observed `r(term)'
                                        }
                                        quietly fvrevar `observed'
                                        local hv `r(varlist)'
                                        local hvars `hvars' `hv'
                                }
                                quietly fvrevar `term', list
                                local bases `r(varlist)'
                                markout `touse' `bases'
                                local used : list used | bases
                        }
                        else {
                                local v : word `pos' of `vars'
                                local hv : word `pos' of `hvars'
                        }
                }
                if `omit'[1, `i'] {
                        local v .omit
                        local hv .omit
                }
                local design `design' `v'
                local historydesign `historydesign' `hv'
        }
        if "`subject'" != "" & "`used'" != "" {
                tempvar validhistory
                quietly generate byte `validhistory' = 1
                local actual : list used - atvar
                markout `validhistory' `actual' `originals'
        }
        local unused : list atvar - used
        if "`unused'" != "" {
                display as error "No estimated covariate term for " ///
                        "`unused'"
                exit 198
        }
        quietly findfile toehaz_risk.py
        local engine `"`r(fn)'"'
        quietly _toehaz_runtime `"`engine'"'
        local progress = c(noisily)
        python: _toehaz_run_risk()
        if `"`riskerror'"' != "" {
                display as error `"`riskerror'"'
                exit 498
        }
        if "`intervene'" != "" {
                local expected force_now defer difference
                if "`decompose'" != "" {
                        local expected `expected' before_force before_defer ///
                                before_difference after_force after_defer ///
                                after_difference
                }
                if "`components'" != "`expected'" {
                        display as error "Incompatible prediction engine."
                        exit 498
                }
        }
        return local components "`components'"
        return scalar N = `nused'
        if "`generate'" == "" {
                return matrix b = `pred'
                return matrix J = `J'
        }
end

program define _toehaz_histterm, rclass
        version 16.1
        syntax anything, ATVar(varlist) ORIGinals(varlist)

        local term `anything'
        local i = 0
        foreach v of local atvar {
                local ++i
                local copy : word `i' of `originals'
                * Match variable names, leaving FV prefixes such as c. intact.
                local pattern (?<![a-zA-Z0-9_])`v'(?=#|$)
                local term = ustrregexra("`term'", "`pattern'", "`copy'")
        }
        return local term "`term'"
end

python:
def _toehaz_run_risk():
    import sys
    from pathlib import Path

    from sfi import Macro

    sys.path.insert(0, str(Path(Macro.getLocal("engine")).parent))
    try:
        import toehaz_risk

        if getattr(toehaz_risk, "FORECAST_API", None) != 2:
            raise ValueError(
                "Load the ado and Python files from the same toehaz version."
            )
        toehaz_risk.run()
    except ValueError as exc:
        Macro.setLocal("riskerror", str(exc))
    finally:
        sys.path.pop(0)
end
