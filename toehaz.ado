*! 0.3.0 Codex 02dec2026
program define toehaz, eclass
        version 16.1

        if replay() {
                if "`e(cmd)'" != "toehaz" {
                        error 301
                }
                syntax [, Level(cilevel)]
                _toehaz_display, level(`level')
                exit
        }

        local cmdline `"toehaz `0'"'
        syntax varlist(min=2 max=2 numeric) [if] [in], ///
                FAILures(varlist min=2 max=2 numeric) ///
                [ID(varname) X1(varlist fv numeric) X2(varlist fv numeric) ///
                DURation1(numlist ascending >0) ///
                DURation2(numlist ascending >0) ///
                DURINT1(varlist fv numeric) DURINT2(varlist fv numeric) ///
                SHIFTSTOPS1(string) SHIFTSTOPS2(string) ///
                SHIFT1(string) SHIFT2(string) ///
                SHIFTCuts1(numlist ascending >0) ///
                SHIFTCuts2(numlist ascending >0) ///
                ORigin(varname numeric) CALendar(string) ///
                TIES(string) CLOSED1 CLOSED2 FRAILty(string) ///
                VCE(string) STARTS(integer 0) ITERate(integer 200) ///
                FROM(name) Constraints(numlist integer >0) TRACE NOLOG ///
                Level(cilevel)]

        gettoken vcetype cluster : vce
        if "`vcetype'" == "" {
                local vcetype oim
        }
        local cluster = strtrim("`cluster'")
        if !inlist("`vcetype'", "oim", "robust", "cluster") | ///
                wordcount("`cluster'") != ("`vcetype'" == "cluster") {
                display as error "Use vce(oim), vce(robust), or " ///
                        "vce(cluster varname)."
                exit 198
        }
        if "`cluster'" != "" {
                confirm variable `cluster', exact
                local clusteropt cluster(`cluster')
        }

        marksample touse
        markout `touse' `failures' `origin'
        if "`cluster'" != "" {
                markout `touse' `cluster', strok
        }
        if "`id'" != "" {
                markout `touse' `id', strok
        }

        forvalues j = 1/2 {
                local t`j' : word `j' of `varlist'
                local d`j' : word `j' of `failures'
                if "`durint`j''" != "" & "`duration`j''" == "" {
                        display as error "durint`j'() requires duration`j'()."
                        exit 198
                }
                local covars `x`j'' `durint`j''
                if "`covars'" != "" {
                        quietly fvrevar `covars', list
                        markout `touse' `r(varlist)'
                }
        }
        quietly count if `touse'
        local N = r(N)
        if !`N' {
                error 2000
        }
        if "`id'" != "" {
                tempvar tag
                quietly egen byte `tag' = tag(`id') if `touse'
                capture assert `tag' == 1 if `touse'
                if _rc {
                        display as error "id() must identify one row per subject."
                        exit 459
                }
        }
        if "`frailty'" == "" {
                local frailty joint
        }
        if "`cluster'" != "" {
                tempvar firmtag
                quietly egen byte `firmtag' = tag(`cluster') if `touse'
                quietly count if `touse' & `firmtag'
                if r(N) < 2 {
                        display as error "Cluster inference requires " ///
                                "at least two clusters."
                        exit 459
                }
        }
        if !inlist("`frailty'", "joint", "independent", "none") {
                display as error "Use frailty(joint), frailty(independent), or frailty(none)."
                exit 198
        }
        if ("`calendar'" == "") != ("`origin'" == "") | ///
                !inlist("`calendar'", "", "year", "quarter", "month") {
                display as error "Specify origin() with calendar(year," ///
                        " quarter, or month)."
                exit 198
        }
        if `starts' < 0 | `iterate' < 1 {
                error 198
        }
        if !`starts' {
                local starts = cond("`frailty'" == "none" | ///
                        "`from'" != "", 1, 3)
        }
        if `starts' > 1 & ("`frailty'" == "none" | ///
                "`from'" != "") {
                display as error "Multiple starts require a mixture fit" ///
                        " with automatic starting values."
                exit 198
        }

        tempvar stop1 stop2 fail1 fail2 other1 other2 order

        forvalues j = 1/2 {
                capture assert `t`j'' >= 0 & ///
                        inlist(`d`j'', 0, 1) if `touse'
                if _rc {
                        display as error "Durations must be nonnegative" ///
                                " and failures must equal 0 or 1."
                        exit 459
                }
                quietly generate double `stop`j'' = `t`j'' if `touse'
                quietly generate byte `fail`j'' = `d`j'' if `touse'
                local k = 3 - `j'
                quietly generate double `other`j'' = `t`k'' ///
                        if `touse' & `d`k'' == 1

                if "`shift`j''" == "" {
                        local shift`j' other
                }
                if "`shift`j''" == "none" & "`shiftcuts`j''" != "" {
                        display as error "shiftcuts`j'() requires a trigger."
                        exit 198
                }
                local cross`j' 0
                local names
                foreach trigger of local shift`j' {
                        if "`trigger'" == "none" {
                                if "`shift`j''" != "none" {
                                        error 198
                                }
                                continue
                        }
                        if "`trigger'" == "other" {
                                local cross`j' = wordcount("`names'") + 1
                                local v `other`j''
                        }
                        else {
                                confirm numeric variable `trigger', exact
                                local v `trigger'
                        }
                        local found : list trigger in names
                        if `found' {
                                display as error "Repeated trigger `trigger'."
                                exit 198
                        }
                        local names `names' `trigger'
                        local triggers`j' `triggers`j'' `v'
                }

                if "`shiftstops`j''" != "" & ///
                        wordcount("`shiftstops`j''") != wordcount("`names'") {
                        display as error "Give one stop variable or . per " ///
                                "trigger in shiftstops`j'()."
                        exit 198
                }

                * End exposure once an active trigger history becomes unknown.
                local trimmed`j' 0
                if `cross`j'' & "`closed`k''" == "" {
                        quietly count if `touse' & !`d`k'' & ///
                                `t`k'' < `t`j''
                        local trimmed`j' = r(N)
                        quietly replace `fail`j'' = 0 if `touse' & ///
                                !`d`k'' & `t`k'' < `t`j''
                        quietly replace `stop`j'' = `t`k'' if `touse' & ///
                                !`d`k'' & `t`k'' < `t`j''
                }

                quietly count if `touse' & `fail`j''
                local events`j' = r(N)
                if !`events`j'' {
                        display as error "No observed failures in hazard `j'."
                        exit 2000
                }

                if "`calendar'" != "" {
                        tempvar enddate
                        quietly generate double `enddate' = ///
                                `origin' + `stop`j'' if `touse'
                        local period = cond("`calendar'" == "year", ///
                                "y", cond("`calendar'" == "month", "m", "q"))
                        * A censoring date on a boundary adds no new exposure.
                        quietly replace `enddate' = ceil(`enddate') - 1 ///
                                if `touse' & !`fail`j''
                        quietly summarize `origin' if `touse' & ///
                                (`stop`j'' > 0 | `fail`j''), meanonly
                        local low = `period'ofd(floor(r(min)))
                        quietly summarize `enddate' if `touse' & ///
                                (`stop`j'' > 0 | `fail`j''), meanonly
                        local high = `period'ofd(floor(r(max)))
                        forvalues p = `=`low' + 1'/`high' {
                                local cut = dof`period'(`p')
                                local label : display %t`period' `p'
                                local label = strtrim("`label'")
                                local calcuts`j' `calcuts`j'' `cut'
                                local calnames`j' `calnames`j'' cal`label'
                        }
                }
        }

        quietly generate byte `order' = . if `touse'
        if inlist("`ties'", "first", "second") {
                quietly replace `order' = 1 + ("`ties'" == "second") ///
                        if `touse'
        }
        else if "`ties'" != "" {
                confirm numeric variable `ties', exact
                quietly replace `order' = `ties' if `touse' & ///
                        inlist(`ties', 1, 2)
        }
        if `cross1' | `cross2' {
                quietly count if `touse' & `fail1' & `fail2' & ///
                        `stop1' == `stop2' & missing(`order')
                if r(N) {
                        display as error r(N) " tied failures require" ///
                                " ties(first), ties(second), or ties(varname)."
                        exit 459
                }
        }
        if "`from'" != "" {
                confirm matrix `from'
        }
        if `trimmed1' + `trimmed2' {
                display as text "Follow-up shortened at loss of trigger" ///
                        " history: hazard 1 = `trimmed1', hazard 2 = `trimmed2'."
        }

        capture which mlad
        if _rc {
                display as error "toehaz requires mlad on the Stata ado-path."
                exit 199
        }
        quietly findfile toehaz_ll.py
        local llpath `"`r(fn)'"'
        quietly findfile mladutil.py
        local utilpath `"`r(fn)'"'

        tempname crossA crossB
        scalar `crossA' = `cross1'
        scalar `crossB' = `cross2'
        local eqs (hazard1: = `x1') (hazard2: = `x2')
        local extra `stop1' `stop2' `fail1' `fail2' `order'
        local keys stop1 stop2 fail1 fail2 order
        if "`origin'" != "" {
                local extra `extra' `origin'
                local keys `keys' origin
        }

        forvalues j = 1/2 {
                quietly summarize `stop`j'' if `touse', meanonly
                if r(sum) <= 0 {
                        display as error "Hazard `j' has no positive exposure."
                        exit 459
                }
                local rate`j' = ln(`events`j'' / r(sum))
                local count 1
                foreach cut of local duration`j' {
                        local ++count
                        local eqs `eqs' (dur`j'_`count': = `durint`j'')
                }
                foreach label of local calnames`j' {
                        local eqs `eqs' (`label'_`j':)
                }
                local number 0
                foreach v of local triggers`j' {
                        local ++number
                        tempvar trig
                        quietly generate double `trig' = `v' if `touse'
                        local extra `extra' `trig'
                        local keys `keys' trigger`j'_`number'
                        local until : word `number' of `shiftstops`j''
                        if !inlist("`until'", "", ".") {
                                confirm numeric variable `until', exact
                                capture assert `until' >= `v' if `touse' ///
                                        & !missing(`v', `until')
                                if _rc {
                                        display as error "Trigger `number' " ///
                                                "in hazard `j' stops before it starts."
                                        exit 459
                                }
                                tempvar finish
                                quietly generate double `finish' = ///
                                        `until' if `touse'
                                local extra `extra' `finish'
                                local keys `keys' until`j'_`number'
                        }
                        local bands = 1 + wordcount("`shiftcuts`j''")
                        forvalues k = 1/`bands' {
                                local eqs `eqs' (post`j'_`number'_`k':)
                        }
                }
                foreach grid in duration calcuts shiftcuts {
                        if "``grid'`j''" == "" {
                                continue
                        }
                        tempname knots
                        local row : subinstr local `grid'`j' " " ",", all
                        matrix `knots' = (`row')
                        local mats `mats' `knots'
                        local key = cond("`grid'" == "duration", "dur", ///
                                cond("`grid'" == "calcuts", "cal", "lag"))
                        local mkeys `mkeys' `key'`j'
                }
        }
        if "`frailty'" != "none" {
                local eqs `eqs' (u:) (v:)
                if "`frailty'" == "joint" {
                        local eqs `eqs' (p00:) (p10:) (p01:)
                }
                else {
                        local eqs `eqs' (p1:) (p2:)
                }
        }
        if "`mats'" != "" {
                local matopt matrices(`mats') matnames(`mkeys')
        }
        if "`from'" != "" {
                local fromopt from(`from')
        }
        if "`constraints'" != "" {
                local constraintsopt constraints(`constraints')
        }

        * Make modules discoverable when using a checkout via adopath.
        python: import os, sys
        python: from sfi import Macro
        python: _toehaz_oldpath = sys.path.copy()
        python: sys.path[:0] = [os.path.dirname(Macro.getLocal(p)) ///
                for p in ("llpath", "utilpath")]

        local show = cond(c(noisily), "noisily", "quietly")
        capture `show' {
                _toehaz_run `eqs' if `touse', other(`extra') ///
                        names(`keys') `matopt' scalars(`crossA' `crossB') ///
                        frailty(`frailty') vce(`vcetype') `clusteropt' ///
                        starts(`starts') ///
                        iterate(`iterate') rates(`rate1' `rate2') ///
                        `fromopt' `constraintsopt' `trace' `nolog'
        }
        local rc = _rc
        python: sys.path[:] = _toehaz_oldpath
        if `rc' {
                exit `rc'
        }

        forvalues j = 1/2 {
                ereturn scalar events`j' = `events`j''
                ereturn scalar shortened`j' = `trimmed`j''
                ereturn local duration`j' "`duration`j''"
                ereturn local durint`j' "`durint`j''"
                ereturn local shiftstops`j' "`shiftstops`j''"
                ereturn local shift`j' "`shift`j''"
                ereturn local shiftcuts`j' "`shiftcuts`j''"
                ereturn local closed`j' "`closed`j''"
        }
        ereturn local frailty "`frailty'"
        ereturn local calendar "`calendar'"
        ereturn local origin "`origin'"
        ereturn local ties "`ties'"
        ereturn local times "`varlist'"
        ereturn local failures "`failures'"
        ereturn local cmdline `"`cmdline'"'
        ereturn local cmd toehaz
        _toehaz_display, level(`level')
end

program define _toehaz_run, eclass
        version 16.1
        syntax anything [if], OTHER(varlist) NAMES(string) ///
                SCALars(string) FRAILty(string) VCE(string) ///
                STARTS(integer) ITERate(integer) RATES(numlist) ///
                [MATrices(string) MATNames(string) FROM(name) ///
                Constraints(numlist) CLuster(varname) TRACE NOLOG]

        tempname init best history probability
        matrix `history' = J(`starts', 3, .)
        matrix colnames `history' = ll converged rc
        local bestconv -1
        local bestll .
        if "`matrices'" != "" {
                local grid matrices(`matrices') matnames(`matnames')
        }
        if "`constraints'" != "" {
                local restrict constraints(`constraints')
        }
        if "`frailty'" == "none" {
                local hessian pyhessian
        }
        if inlist("`vce'", "robust", "cluster") {
                local sandwich robustok scoretype(direct)
                if "`cluster'" != "" {
                        local sandwich `sandwich' id(`cluster')
                }
        }

        local show = cond(c(noisily), "noisily", "quietly")
        forvalues i = 1/`starts' {
                if "`from'" == "" {
                        local a : word 1 of `rates'
                        local b : word 2 of `rates'
                        local u = 0.7 + 0.25 * ln(`i')
                        local v = `u' * (1 + 0.2 * mod(`i', 3))
                        if "`frailty'" != "none" {
                                local a = `a' - ln((1 + exp(`u')) / 2)
                                local b = `b' - ln((1 + exp(`v')) / 2)
                        }
                        matrix `init' = (`a', `b')
                        local names0 hazard1:_cons hazard2:_cons
                        if "`frailty'" != "none" {
                                matrix `init' = `init', `u', `v'
                                local names0 `names0' u:_cons v:_cons
                        }
                        if "`frailty'" == "joint" {
                                local tilt = mod(`i' - 1, 3) - 1
                                matrix `init' = `init', `tilt', `tilt'
                                local names0 `names0' p10:_cons p01:_cons
                        }
                        matrix colnames `init' = `names0'
                        local initial `init'
                }
                else {
                        local initial `from'
                }

                if `starts' > 1 & "`nolog'" == "" {
                        display as text "Starting values `i' of `starts'"
                }
                capture `show' mlad `anything' `if', ///
                        llfile(toehaz_ll) pysetup(toehaz_ll) ///
                        mlmethod(d2) adtype(revfwd) `hessian' search(off) ///
                        init(`initial') iterate(`iterate') ///
                        othervars(`other') othervarnames(`names') ///
                        scalars(`scalars') scalarnames(cross1 cross2) ///
                        `grid' `restrict' `sandwich' `trace' `nolog'
                local rc = _rc
                matrix `history'[`i', 3] = `rc'
                if `rc' {
                        if `rc' != 430 {
                                exit `rc'
                        }
                        continue
                }

                local conv = e(converged)
                local ll = e(ll)
                matrix `history'[`i', 1] = `ll'
                matrix `history'[`i', 2] = `conv'
                if `conv' > `bestconv' | ///
                        (`conv' == `bestconv' & `ll' > `bestll') {
                        local bestconv = `conv'
                        local bestll = `ll'
                        estimates store `best', copy
                }
        }
        if `bestconv' < 0 {
                display as error "All optimization starts failed."
                exit 430
        }
        quietly estimates restore `best'
        python: import toehaz_ll
        python: Macro.setLocal("counts", ///
                " ".join(map(str, toehaz_ll.segment_counts)))
        forvalues j = 1/2 {
                local count : word `j' of `counts'
                ereturn scalar segments`j' = `count'
        }
        ereturn matrix starts = `history'
        if "`frailty'" != "none" {
                mata: _toehaz_mixing("`frailty'", "`probability'")
                matrix colnames `probability' = p00 p10 p01 p11
                ereturn matrix mixing = `probability'
                ereturn scalar rho = `rho'
        }
end

program define _toehaz_display
        syntax , Level(cilevel)
        display as text _newline "Bivariate timing-of-events model" ///
                "   (" as result "`e(frailty)'" as text " frailty)"
        display as text "Subjects = " as result %9.0fc e(N) ///
                as text "     Log likelihood = " as result %14.5f e(ll)
        if !e(converged) {
                display as error "Convergence was not achieved."
        }
        ereturn display, level(`level')
        if "`e(frailty)'" != "none" {
                display as text "Frailty correlation = " as result ///
                        %7.4f e(rho) as text "   (cell shares in e(mixing))"
        }
end

version 16.1
mata:
void _toehaz_mixing(string scalar method, string scalar destination)
{
        real rowvector b, logit, p
        real scalar k, rho, denom

        b = st_matrix("e(b)")
        k = cols(b)
        if (method == "joint") {
                logit = b[k-2..k], 0
                k = k - 3
        }
        else {
                logit = 0, b[k-1], b[k], b[k-1] + b[k]
                k = k - 2
        }
        p = exp(logit :- max(logit))
        p = p / sum(p)
        denom = sqrt((p[1]+p[3]) * (p[2]+p[4]) *
                (p[1]+p[2]) * (p[3]+p[4]))
        rho = sign(b[k-1]) * sign(b[k]) * (p[1]*p[4] - p[2]*p[3]) / denom
        if (!b[k-1] | !b[k]) rho = .
        st_matrix(destination, p)
        st_local("rho", strofreal(rho, "%24.17g"))
}
end
