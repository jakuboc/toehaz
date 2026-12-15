*! version 0.8.3 15dec2026
program define toehazmargins, rclass
        version 16.1
        syntax [if] [in], [OUTcome(integer 1) HOrizons(numlist >=0 sort) ///
                LANDmark(string) COMPeting(numlist integer) AT(string) ///
                OVER(varname numeric) CONTRast(string) PER(real 1) ///
                Level(cilevel) SCHEDuled EXTENDCalendar EVENTStop(string) ///
                STATistic(name) TRACK(numlist integer) COMPOnent(name) ///
                INTERvene(numlist integer min=1 max=1) CLOSEOn(string) ///
                DECompose(numlist integer min=1 max=1) ///
                PLOT SAVing(string asis)]

        if "`statistic'" == "" {
                local statistic risk
        }
        if "`horizons'" == "" {
                if "`statistic'" != "posterior" {
                        display as error "Specify horizons()."
                        exit 198
                }
                local horizons 0
        }
        if !inlist("`contrast'", "", "difference", "ratio") {
                display as error "Use contrast(difference) or contrast(ratio)."
                exit 198
        }

        if "`intervene'" != "" & ("`statistic'" != "risk" | ///
                "`track'`component'`contrast'" != "") {
                display as error "intervene() returns both risks and their " ///
                        "difference. Omit track(), component(), and contrast()."
                exit 198
        }

        if "`decompose'" != "" & ///
                ("`intervene'" == "" | "`competing'" != "") {
                display as error "decompose() requires intervene() " ///
                        "and excludes competing()."
                exit 198
        }

        marksample touse
        if "`if'`in'" == "" {
                quietly replace `touse' = e(sample)
        }

        tempvar group groupvalue
        tempname profiles index values slopes jac result cov ci
        tempname comparisons contrastjac contrastcov contrastci
        preserve
        if "`over'" == "" {
                quietly generate byte `groupvalue' = 1
        }
        else {
                quietly clonevar `groupvalue' = `over'
                markout `touse' `groupvalue'
        }

        * Read the observed design before the first profile changes the data.
        tempname check
        quietly _toehaz_designcheck
        scalar `check' = `"`r(design)'"'
        local covars `r(variables)'
        local opts check(`check')
        if "`covars'" != "" {
                local opts `opts' covars(`covars')
        }

        local nf = 1
        if "`at'" != "" {
                _toehaz_profiles, at(`at')
                matrix `profiles' = r(at)
                local atvars : colnames `profiles'
                local nf = rowsof(`profiles')
                markout `touse' `atvars'
                if "`e(subject)'" != "" {
                        foreach v of local atvars {
                                tempvar original
                                quietly clonevar `original' = `v'
                                local originals `originals' `original'
                        }
                }
                quietly recast double `atvars'
                local opts `opts' atvar(`atvars')
                if "`originals'" != "" {
                        local opts `opts' originals(`originals')
                }
        }
        foreach opt in landmark competing track component eventstop ///
                intervene closeon decompose {
                if "``opt''" != "" {
                        local opts `opts' `opt'(``opt'')
                }
        }

        quietly egen long `group' = group(`groupvalue') if `touse'
        quietly summarize `group' if `touse', meanonly
        if r(N) == 0 {
                error 2000
        }

        local ng = r(max)
        if "`contrast'" != "" & `nf' * `ng' < 2 {
                display as error "A contrast requires two profiles or groups."
                exit 198
        }

        local total = 0
        forvalues g = 1/`ng' {
                quietly summarize `groupvalue' if `group' == `g', meanonly
                local groupval : display %21.17g r(min)
                forvalues f = 1/`nf' {
                        local av = .
                        local j = 0
                        foreach v of local atvars {
                                local ++j
                                quietly replace `v' = `profiles'[`f', `j'] ///
                                        if `touse'
                                local av = `profiles'[`f', `j']
                        }
                        if `j' > 1 {
                                local av = `f'
                        }

                        _toehaz_risk if `touse' & `group' == `g', ///
                                outcome(`outcome') horizons(`horizons') ///
                                statistic(`statistic') per(`per') ///
                                `opts' `scheduled' `extendcalendar'
                        local n = r(N)
                        local labels `r(components)'
                        matrix `values' = r(b)'
                        matrix `slopes' = r(J)
                        matrix `jac' = nullmat(`jac') \ `slopes'
                        if `f' == 1 {
                                local total = `total' + `n'
                        }

                        local k = 0
                        foreach h of local horizons {
                                local c = 0
                                foreach label of local labels {
                                        local ++c
                                        local ++k
                                        matrix `result' = nullmat(`result') ///
                                                \ (`av', `h', `values'[`k', 1])
                                        local keys `g', `groupval', `f', `c'
                                        matrix `index' = nullmat(`index') ///
                                                \ (`keys', `n')
                                }
                        }
                }
        }

        matrix `cov' = `jac' * e(V) * `jac''
        mata: _toehaz_ci("`result'", "`cov'", "`ci'", `level', 0)
        matrix colnames `ci' = at horizon `statistic' se lower upper
        matrix colnames `index' = groupid groupvalue profile component N
        if "`contrast'" != "" {
                mata: _toehaz_contrast("`result'", "`jac'", "`index'", ///
                        `nf', "`contrast'", "`comparisons'", "`contrastjac'")
                matrix `contrastcov' = `contrastjac' * e(V) * `contrastjac''
                mata: _toehaz_ci("`comparisons'", "`contrastcov'", ///
                        "`contrastci'", `level', "`contrast'" == "ratio")
                matrix colnames `contrastci' = row reference `contrast' ///
                        se lower upper
        }

        local event : word `outcome' of `e(failures)'
        local axis "Cumulative incidence of `event'"
        if "`statistic'" == "survival" {
                local axis "Event-free survival probability"
        }
        if "`statistic'" == "hazard" {
                local axis "Hazard of `event' per time unit"
        }
        if "`statistic'" == "state" {
                local axis "State probability"
        }
        if "`statistic'" == "time" {
                local axis "Restricted mean time in state"
        }
        if "`statistic'" == "posterior" {
                local axis "Posterior frailty probability"
        }
        if `per' != 1 {
                local axis "`axis' (x `per')"
        }

        local unit = cond("`e(subject)'" == "", "subjects", "spells")
        display as text "`axis', " as result `total' as text " `unit'"
        if "`atvars'" != "" {
                matrix list `profiles', title("Covariate profiles") noheader
        }
        if "`over'" != "" | wordcount("`labels'") > 1 {
                tempname displaytable
                matrix `displaytable' = `index', `ci'
                display as text "Components in order: `labels'"
                matrix list `displaytable', noheader format(%10.5g)
        }
        else {
                matrix list `ci', noheader format(%10.5g)
        }
        if "`contrast'" != "" {
                matrix list `contrastci', title("`contrast' by table row") ///
                        noheader format(%10.5g)
        }

        if "`plot'" != "" | `"`saving'"' != "" {
                clear
                quietly svmat double `ci', names(col)
                quietly svmat double `index', names(col)
                label variable `statistic' "`axis'"
                label variable horizon "Time since landmark"
                quietly generate str32 component_name = ""
                local c = 0
                foreach label of local labels {
                        local ++c
                        quietly replace component_name = "`label'" ///
                                        if component == `c'
                }
                foreach v of local atvars {
                        local j = colnumb(`profiles', "`v'")
                        tempvar setting
                        quietly generate double `setting' = .
                        forvalues f = 1/`nf' {
                                quietly replace `setting' = ///
                                        `profiles'[`f', `j'] if profile == `f'
                        }
                        local settings `settings' `setting'
                        label variable `setting' "at(`v')"
                }
                if "`plot'" != "" {
                        tempvar series
                        quietly egen `series' = group(groupid profile component)
                        quietly summarize `series', meanonly
                        local nseries = r(max)
                        forvalues s = 1/`nseries' {
                                local style = mod(`s' - 1, 15) + 1
                                local lines `lines' (rarea lower upper ///
                                        horizon if `series' == `s', sort ///
                                        pstyle(p`style') fintensity(18) ///
                                        lwidth(none)) (connected `statistic' ///
                                        horizon if `series' == `s', sort ///
                                        pstyle(p`style'))
                                quietly levelsof component_name ///
                                        if `series' == `s', local(key) clean
                                if "`over'" != "" {
                                        quietly summarize groupvalue ///
                                                if `series' == `s', meanonly
                                        local key "`key' `over'=`r(min)'"
                                }
                                foreach setting of local settings {
                                        quietly summarize `setting' ///
                                                if `series' == `s', meanonly
                                        local name : variable label `setting'
                                        local key "`key' `name'=`r(min)'"
                                }
                                local order `order' `=2 * `s'' "`key'"
                        }
                        twoway `lines', legend(order(`order')) ///
                                xtitle("Time since landmark") ///
                                ytitle("`axis'")
                }
                if `"`saving'"' != "" {
                        * Use stable dataset names for the profile values.
                        local j = 0
                        foreach setting of local settings {
                                local ++j
                                local v : word `j' of `atvars'
                                local col = substr("at`j'_`v'", 1, 32)
                                rename `setting' `col'
                        }
                        if "`plot'" != "" {
                                drop `series'
                        }
                        save `saving'
                }
        }

        if "`atvars'" != "" {
                return matrix at = `profiles'
        }
        if "`contrast'" != "" {
                return matrix contrast = `contrastci'
                return matrix contrast_V = `contrastcov'
        }
        return local atvar "`atvars'"
        return local over "`over'"
        if "`decompose'" != "" {
                return local decompose "`decompose'"
        }
        return local intervene "`intervene'"
        return local statistic "`statistic'"
        return scalar outcome = `outcome'
        return scalar scale = `per'
        return local components "`labels'"
        return scalar N = `total'
        return matrix index = `index'
        return matrix table = `ci'
        return matrix V = `cov'
        return matrix J = `jac'
end

program define _toehaz_profiles, rclass
        version 16.1
        syntax, AT(string)
        tempname profiles levels
        local rest = strtrim("`at'")
        local assign "^[a-zA-Z_][a-zA-Z0-9_]* *="
        while "`rest'" != "" {
                gettoken var rest : rest, parse("=")
                local var = strtrim("`var'")
                confirm numeric variable `var', exact
                local duplicate : list var in atvars
                if `duplicate' {
                        display as error "Repeated variable in at()."
                        exit 198
                }
                local rest = strtrim("`rest'")
                if substr("`rest'", 1, 1) != "=" {
                        display as error "Use at(varname = numlist)."
                        exit 198
                }

                local rest = strtrim(substr("`rest'", 2, .))
                if substr("`rest'", 1, 1) == "(" {
                        gettoken vals rest : rest, match(paren)
                }
                else {
                        local vals
                        while "`rest'" != "" & ///
                                !regexm("`rest'", "`assign'") {
                                gettoken value rest : rest
                                local vals `vals' `value'
                                local rest = strtrim("`rest'")
                        }
                }
                numlist "`vals'"
                local vals `r(numlist)'
                local grid : subinstr local vals " " ",", all
                matrix `levels' = (`grid')'
                if "`atvars'" == "" {
                        matrix `profiles' = `levels'
                }
                else {
                        mata: _toehaz_cross("`profiles'", "`levels'")
                }
                local atvars `atvars' `var'
                local rest = strtrim("`rest'")
        }
        matrix colnames `profiles' = `atvars'
        return matrix at = `profiles'
end

mata:
void _toehaz_cross(string scalar dest, string scalar levels)
{
        real matrix a, b
        a = st_matrix(dest)
        b = st_matrix(levels)
        st_matrix(dest, (a # J(rows(b), 1, 1), J(rows(a), 1, 1) # b))
}

void _toehaz_ci(string scalar r, string scalar v, string scalar dest,
        real scalar level, real scalar ratio)
{
        real colvector se, y, lo, hi
        real scalar z
        real matrix a
        a = st_matrix(r)
        y = a[, 3]
        se = sqrt(diagonal(st_matrix(v)))
        z = invnormal(.5 + level / 200)
        lo = y - z * se
        hi = y + z * se
        if (ratio) {
                lo = y :* exp(-z * se :/ y)
                hi = y :* exp(z * se :/ y)
        }
        st_matrix(dest, (a, se, lo, hi))
}

void _toehaz_contrast(string scalar results, string scalar gradients,
        string scalar indices, real scalar nf, string scalar method,
        string scalar dest, string scalar jac)
{
        real matrix a, g, idx, b, d
        real scalar i, base, stride, block, y
        a = st_matrix(results)
        g = st_matrix(gradients)
        idx = st_matrix(indices)
        stride = rows(a) / (max(idx[, 1]) * nf)
        b = J(0, 3, .)
        d = J(0, cols(g), .)

        for (i = 1; i <= rows(a); i++) {
                block = nf > 1 ? idx[i, 3] : idx[i, 1]
                if (block == 1) continue
                base = i - (block - 1) * stride
                if (method == "difference") {
                        y = a[i, 3] - a[base, 3]
                        d = d \ (g[i,] - g[base,])
                }
                else {
                        if (min((a[i, 3], a[base, 3])) <= 0) {
                                y = .
                                d = d \ J(1, cols(g), .)
                        }
                        else {
                                y = a[i, 3] / a[base, 3]
                                d = d \ ((g[i,] - y * g[base,]) / a[base, 3])
                        }
                }
                b = b \ (i, base, y)
        }
        st_matrix(dest, b)
        st_matrix(jac, d)
}
end
