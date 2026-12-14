*! version 0.8.2 14dec2026
program define toehaz, eclass
        version 16.1

        if replay() {
                if "`e(cmd)'" != "toehaz" {
                        error 301
                }
                syntax [, Level(cilevel) NOTAble]
                if "`notable'" == "" {
                        _toehaz_display, level(`level')
                }
                exit
        }

        local cmdline `"toehaz `0'"'
        syntax varlist(min=2 max=5 numeric) [if] [in] [, *]
        local hazards : word count `varlist'
        forvalues j = 1/`hazards' {
                local indexed `indexed' X`j'(varlist fv numeric) ///
                        DURation`j'(numlist ascending >0) ///
                        DURINT`j'(varlist fv numeric) SHIFT`j'(string) ///
                        SHIFTCuts`j'(numlist ascending >0) ///
                        SHIFTCOV`j'(string) ///
                        SHIFTSTOPS`j'(string) CLOSED`j' ///
                        ENTRYActive`j'(varname numeric) ///
                        SHIFTINTERact`j'(numlist integer >0 min=2 max=2)
        }
        syntax varlist(min=2 max=5 numeric) [if] [in], ///
                FAILures(varlist min=`hazards' max=`hazards' numeric) ///
                [ID(varname) SUBJect(varname) `indexed' ///
                ORigin(varname numeric) CALendar(string) ///
                CALENDARCuts(numlist ascending) TIES(string) FRAILty(string) ///
                VCE(string) STARTS(integer 0) ITERate(integer 200) ///
                STARTMethod(string) EMSteps(numlist integer >0 max=1) ///
                FROM(name) Constraints(numlist integer >0) TRACE NOLOG ///
                Level(cilevel) SUPport(namelist) NOTAble POOLSetup(name)]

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
        if "`subject'" != "" {
                markout `touse' `subject', strok
        }
        if "`id'" != "" {
                markout `touse' `id', strok
        }

        forvalues j = 1/`hazards' {
                local t`j' : word `j' of `varlist'
                local d`j' : word `j' of `failures'
                if "`durint`j''" != "" & "`duration`j''" == "" {
                        display as error "durint`j'() requires duration`j'()."
                        exit 198
                }
                local covars `x`j'' `durint`j''
                if "`shiftcov`j''" != "" {
                        local n : word count `shift`j''
                        if inlist("`shift`j''", "", "none") {
                                local n = `hazards' == 2 & "`shift`j''" == ""
                        }
                        _toehaz_shiftcov `j' `n' `shiftcov`j''
                        local positions`j' `r(positions)'
                        foreach pos of local positions`j' {
                                local z`j'_`pos' `r(z`pos')'
                                local covars `covars' `z`j'_`pos''
                        }
                }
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
                        display as error "id() must uniquely identify each spell."
                        exit 459
                }
        }
        local subjects = `N'
        if "`subject'" != "" {
                tempvar person
                quietly egen long `person' = group(`subject') if `touse'
                quietly summarize `person' if `touse', meanonly
                local subjects = r(max)

                if "`cluster'" != "" {
                        tempvar pair
                        quietly egen byte `pair' = ///
                                tag(`person' `cluster') if `touse'
                        quietly count if `pair'
                        if r(N) != `subjects' {
                                display as error "Each subject must belong " ///
                                        "to a single variance cluster."
                                exit 459
                        }
                }
                else if "`vcetype'" == "robust" {
                        if `subjects' < 2 {
                                display as error "Robust inference " ///
                                        "requires at least two subjects."
                                exit 459
                        }
                        local clusteropt cluster(`subject')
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
        if "`support'" != "" & "`frailty'" != "joint" {
                display as error "support() requires joint frailty."
                exit 198
        }
        if "`poolsetup'" != "" & "`frailty'" != "none" {
                display as error "poolsetup() requires frailty(none)."
                exit 198
        }
        local fitfrailty `frailty'
        if "`support'" != "" {
                mata: st_local("allcells", invtokens(_toehaz_cellnames(`hazards')))
                local invalid : list support - allcells
                local unique : list uniq support
                local supplied : word count `support'
                local distinct : word count `unique'
                if "`invalid'" != "" | `supplied' != `distinct' {
                        display as error "support() requires distinct, valid " ///
                                "`hazards'-hazard cells."
                        exit 198
                }
                local cells : list allcells & support
                local points : word count `cells'
                local reference : word `points' of `cells'
                tempname bits
                mata: _toehaz_support("`cells'", `hazards', "`bits'")
                if `points' == 1 {
                        local fitfrailty none
                }
        }
        if !inlist("`calendar'", "", "year", "quarter", "month") {
                display as error "Use calendar(year), calendar(quarter), " ///
                        "or calendar(month)."
                exit 198
        }
        if "`calendarcuts'" != "" {
                if "`calendar'" != "" {
                        display as error "Specify only one of calendar() " ///
                                "and calendarcuts()."
                        exit 198
                }
                local calendar custom
        }
        if "`calendar'" != "" & "`origin'" == "" {
                display as error "Calendar effects require origin()."
                exit 198
        }
        if `starts' < 0 | `iterate' < 1 {
                error 198
        }
        if "`startmethod'" == "" {
                local startmethod default
        }
        if !inlist("`startmethod'", "default", "em") {
                display as error "Use startmethod(default) or startmethod(em)."
                exit 198
        }
        if "`startmethod'" == "em" {
                if "`frailty'" == "none" | "`from'" != "" {
                        display as error "startmethod(em) requires a " ///
                                "frailty model with automatic starting values."
                        exit 198
                }
                if "`emsteps'" == "" {
                        local emsteps 20
                }
        }
        else if "`emsteps'" != "" {
                display as error "emsteps() requires startmethod(em)."
                exit 198
        }
        if "`support'" != "" & "`fitfrailty'" == "none" {
                local startmethod default
                local emsteps
        }
        if !`starts' {
                local starts = cond("`fitfrailty'" == "none" | ///
                        "`from'" != "" | "`startmethod'" == "em", 1, 3)
        }
        if `starts' > 1 & ("`fitfrailty'" == "none" | ///
                "`from'" != "") {
                display as error "Multiple starts require a mixture fit" ///
                        " with automatic starting values."
                exit 198
        }

        * Ranks are needed only for a modeled source tied with its receiver.
        forvalues j = 1/`hazards' {
                local rank`j' .
        }
        if `hazards' == 2 & inlist("`ties'", "first", "second") {
                local rank1 = 1 + ("`ties'" == "second")
                local rank2 = 3 - `rank1'
        }
        else if `hazards' == 2 & wordcount("`ties'") == 1 {
                confirm numeric variable `ties', exact
                local rank1 `ties'
                local rank2 (3 - `ties')
        }
        else if "`ties'" != "" {
                if wordcount("`ties'") != `hazards' {
                        display as error "ties() requires an ordering of " ///
                                "all `hazards' events or one rank variable " ///
                                "per event."
                        exit 198
                }
                gettoken first remaining : ties
                capture confirm integer number `first'
                if !_rc {
                        forvalues j = 1/`hazards' {
                                local rank`j' : list posof "`j'" in ties
                                if !`rank`j'' {
                                        display as error "ties() must list " ///
                                                "each event number once."
                                        exit 198
                                }
                        }
                }
                else {
                        forvalues j = 1/`hazards' {
                                local rank`j' : word `j' of `ties'
                                confirm numeric variable `rank`j'', exact
                        }
                }
        }

        forvalues j = 1/`hazards' {
                capture assert `t`j'' >= 0 & ///
                        inlist(`d`j'', 0, 1) if `touse'
                if _rc {
                        display as error "Durations must be nonnegative" ///
                                " and failures must equal 0 or 1."
                        exit 459
                }
                tempvar stop`j' fail`j' observed`j'
                quietly generate double `stop`j'' = `t`j'' if `touse'
                quietly generate byte `fail`j'' = `d`j'' if `touse'
                quietly generate double `observed`j'' = `t`j'' ///
                        if `touse' & `d`j''

                if "`entryactive`j''" != "" {
                        local active `entryactive`j''
                        capture assert inlist(`active', 0, 1) if `touse'
                        if _rc {
                                display as error "entryactive`j'() " ///
                                        "must equal 0 or 1 in the sample."
                                exit 459
                        }

                        capture assert `t`j'' == 0 & `d`j'' == 0 ///
                                if `touse' & `active'
                        if _rc {
                                display as error "An active entry state " ///
                                        "requires zero duration and zero " ///
                                        "failure in hazard `j'."
                                exit 459
                        }

                        * A known entry state supplies only a trigger onset.
                        quietly replace `observed`j'' = 0 ///
                                if `touse' & `active'
                }
        }

        forvalues j = 1/`hazards' {
                if "`shift`j''" == "" {
                        local shift`j' = cond(`hazards' == 2, "other", "none")
                }
                if "`shift`j''" == "none" & "`shiftcuts`j''" != "" {
                        display as error "shiftcuts`j'() requires a trigger."
                        exit 198
                }
                local names
                local sources`j'
                foreach trigger of local shift`j' {
                        if "`trigger'" == "none" {
                                if "`shift`j''" != "none" {
                                        error 198
                                }
                                continue
                        }
                        if "`trigger'" == "other" {
                                if `hazards' != 2 {
                                        display as error "Use @# to name " ///
                                                "a modeled event in shift`j'()."
                                        exit 198
                                }
                                local trigger @`=3 - `j''
                        }
                        local found : list trigger in names
                        if `found' {
                                display as error "Repeated trigger `trigger'."
                                exit 198
                        }
                        local names `names' `trigger'
                        local source 0
                        if substr("`trigger'", 1, 1) == "@" {
                                if !regexm("`trigger'", "^@[1-`hazards']$") {
                                        display as error "Unknown modeled " ///
                                                "event `trigger' in shift`j'()."
                                        exit 198
                                }
                                local source = substr("`trigger'", 2, .)
                                if `source' == `j' {
                                        display as error "Hazard `j' cannot " ///
                                                "use its own event as a trigger."
                                        exit 198
                                }
                                local v `observed`source''
                                if "`closed`source''" == "" {
                                        quietly replace `stop`j'' = ///
                                                min(`stop`j'', `t`source'') ///
                                                if `touse' & missing(`v')
                                }
                        }
                        else {
                                confirm numeric variable `trigger', exact
                                local v `trigger'
                        }
                        local sources`j' `sources`j'' `source'
                        local triggers`j' `triggers`j'' `v'
                }

                if "`shiftstops`j''" != "" & ///
                        wordcount("`shiftstops`j''") != wordcount("`names'") {
                        display as error "Give one stop variable or . per " ///
                                "trigger in shiftstops`j'()."
                        exit 198
                }
                quietly count if `touse' & `stop`j'' < `t`j''
                local trimmed`j' = r(N)
                quietly replace `fail`j'' = 0 if `touse' & `stop`j'' < `t`j''

                quietly count if `touse' & `fail`j''
                local events`j' = r(N)
                if !`events`j'' {
                        display as error "No observed failures in hazard `j'."
                        exit 2000
                }

                if "`calendar'" == "custom" {
                        _toehaz_calgrid `origin' `stop`j'' `fail`j'' ///
                                `touse' "`calendarcuts'"
                        local calref`j' = r(reference)
                        local calcuts`j' "`r(cuts)'"
                        local calnames`j' "`r(names)'"
                }
                else if "`calendar'" != "" {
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
                        local calfirst`j' = dof`period'(`low')
                        local calend`j' = dof`period'(`high' + 1)
                        forvalues p = `=`low' + 1'/`high' {
                                local cut = dof`period'(`p')
                                local label : display %t`period' `p'
                                local label = strtrim("`label'")
                                local calcuts`j' `calcuts`j'' `cut'
                                local calnames`j' `calnames`j'' cal`label'
                        }
                }
        }

        if "`from'" != "" {
                confirm matrix `from'
        }
        forvalues j = 1/`hazards' {
                if `trimmed`j'' {
                        display as text "Follow-up shortened at loss of " ///
                                "trigger history in hazard `j': `trimmed`j''."
                }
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

        forvalues j = 1/`hazards' {
                local eqs `eqs' (hazard`j': = `x`j'')
                local extra `extra' `stop`j'' `fail`j''
                local keys `keys' stop`j' fail`j'
        }
        if `subjects' < `N' {
                local extra `extra' `person'
                local keys `keys' subject
        }
        if "`origin'" != "" {
                local extra `extra' `origin'
                local keys `keys' origin
        }

        forvalues j = 1/`hazards' {
                quietly summarize `stop`j'' if `touse', meanonly
                if r(sum) <= 0 {
                        display as error "Hazard `j' has no positive exposure."
                        exit 459
                }
                local rate`j' = ln(`events`j'' / r(sum))
                local rates `rates' `rate`j''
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
                        local source : word `number' of `sources`j''
                        if `source' {
                                local rj `rank`j''
                                local rs `rank`source''
                                quietly count if `touse' & `fail`j'' & ///
                                        `d`source'' & ///
                                        `stop`j'' == `v' & ( ///
                                        !inrange(`rj', 1, `hazards') | ///
                                        !inrange(`rs', 1, `hazards') | ///
                                        `rj' != int(`rj') | ///
                                        `rs' != int(`rs') | `rj' == `rs')
                                if r(N) {
                                        display as error r(N) " tied " ///
                                                "failures need distinct " ///
                                                "ranks for events `source' " ///
                                                "and `j' in ties()."
                                        exit 459
                                }
                                tempvar prior
                                quietly generate byte `prior' = ///
                                        (`rs' < `rj') if `touse'
                                if "`entryactive`source''" != "" {
                                        quietly replace `prior' = 1 if ///
                                                `touse' & `entryactive`source''
                                }
                                local extra `extra' `prior'
                                local keys `keys' prior`j'_`number'
                        }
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
                        local rhs
                        if "`z`j'_`number''" != "" {
                                local rhs = "= `z`j'_`number''"
                        }
                        forvalues k = 1/`bands' {
                                local eqs `eqs' (post`j'_`number'_`k': `rhs')
                        }
                }
                if "`positions`j''" != "" {
                        tempname modified
                        local row : subinstr local positions`j' " " ",", all
                        matrix `modified' = (`row')
                        local mats `mats' `modified'
                        local mkeys `mkeys' shiftcov`j'
                        local interaction 1
                }
                if "`shiftinteract`j''" != "" {
                        gettoken left right : shiftinteract`j'
                        if max(`left', `right') > `number' | `left' == `right' {
                                display as error "Invalid trigger pair in " ///
                                        "shiftinteract`j'()."
                                exit 198
                        }
                        tempname pair
                        matrix `pair' = (`left', `right')
                        local mats `mats' `pair'
                        local mkeys `mkeys' pair`j'
                        local interaction 1
                        local eqs `eqs' (postjoint`j':)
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
        local pooleqs `eqs'
        if "`fitfrailty'" != "none" {
                forvalues j = 1/`hazards' {
                        local gap u`j'
                        if `hazards' == 2 {
                                local gap = cond(`j' == 1, "u", "v")
                        }
                        local eqs `eqs' (`gap':)
                        local mixnames `mixnames' `gap'
                }
                if "`frailty'" == "joint" {
                        if "`support'" == "" {
                                mata: st_local("cells", ///
                                        invtokens(_toehaz_cellnames(`hazards')))
                                local reference : word `=2^`hazards'' of `cells'
                        }
                        local free : list cells - reference
                        foreach cell of local free {
                                local eqs `eqs' (`cell':)
                                local mixnames `mixnames' `cell'
                        }
                }
                else {
                        forvalues j = 1/`hazards' {
                                local eqs `eqs' (p`j':)
                                local mixnames `mixnames' p`j'
                        }
                }
        }
        if "`interaction'" != "" & "`constraints'" != "" {
                tempname restricted
                matrix `restricted' = (1)
                local mats `mats' `restricted'
                local mkeys `mkeys' overlaprestricted
        }
        if "`mats'" != "" {
                local matopt matrices(`mats') matnames(`mkeys')
        }
        if "`from'" != "" {
                local fromopt from(`from')
        }
        if "`support'" != "" & "`fitfrailty'" == "joint" {
                local supportopt supportbits(`bits')
        }
        if "`poolsetup'" != "" {
                local setupopt poolsetup(`poolsetup')
                capture findfile `poolsetup'.py
                if !_rc {
                        local setuppath `"`r(fn)'"'
                }
        }

        * Check user numbers before allocating temporary gap restrictions.
        foreach c of local constraints {
                constraint get `c'
                if !r(defined) {
                        display as error "Constraint `c' is not defined."
                        exit 111
                }
        }

        if "`startmethod'" == "em" | "`constraints'" != "" {
                tempname previous
                _estimates hold `previous', restore nullok
        }
        if "`startmethod'" == "em" {
                local emopt emsteps(`emsteps') pooleqs(`pooleqs') ///
                        mixnames(`mixnames')
        }

        quietly _toehaz_runtime `"`llpath'"'
        * Make modules discoverable when using a checkout via adopath.
        python: import os
        python: import sys
        python: from sfi import Macro
        python: _toehaz_oldpath = sys.path.copy()
        python: sys.path[:0] = [ ///
                os.path.dirname(os.path.abspath( ///
                        os.path.expanduser(Macro.getLocal(p)))) ///
                for p in ("llpath", "utilpath", "setuppath") ///
                if Macro.getLocal(p) ///
        ]

        local show = cond(c(noisily), "noisily", "quietly")
        capture `show' {
                * A constant margin is absorbed by its baseline intercept.
                if "`fitfrailty'" == "joint" {
                        foreach j of local constant {
                                local gap : word `j' of `mixnames'
                                constraint free
                                local c = r(free)
                                constraint define `c' [`gap']_cons = 0
                                local generated `generated' `c'
                        }
                }
                local restrictions `constraints' `generated'
                if "`restrictions'" != "" {
                        local constraintsopt constraints(`restrictions')
                }
                _toehaz_run `eqs' if `touse', other(`extra') ///
                        names(`keys') `matopt' hazards(`hazards') ///
                        frailty(`fitfrailty') vce(`vcetype') `clusteropt' ///
                        starts(`starts') `emopt' `supportopt' `setupopt' ///
                        iterate(`iterate') rates(`rates') ///
                        `fromopt' `constraintsopt' `trace' `nolog'
        }
        local rc = _rc
        if "`generated'" != "" {
                constraint drop `generated'
        }
        if "`startmethod'" == "em" | (`rc' & "`poolsetup'" != "") {
                python: "toehaz_em_setup" in sys.modules and ///
                        sys.modules["toehaz_em_setup"].clear()
        }
        python: sys.path[:] = _toehaz_oldpath
        if `rc' {
                exit `rc'
        }

        if "`interaction'" != "" {
                ereturn local shiftchecked "yes"
        }
        forvalues j = 1/`hazards' {
                ereturn scalar events`j' = `events`j''
                ereturn scalar shortened`j' = `trimmed`j''
                ereturn local duration`j' "`duration`j''"
                ereturn local durint`j' "`durint`j''"
                ereturn local shiftcov`j' "`shiftcov`j''"
                foreach pos of local positions`j' {
                        ereturn local shiftcov`j'_`pos' "`z`j'_`pos''"
                }
                ereturn local shiftinteract`j' "`shiftinteract`j''"
                ereturn local shiftstops`j' "`shiftstops`j''"
                ereturn local shift`j' "`shift`j''"
                ereturn local shiftcuts`j' "`shiftcuts`j''"
                ereturn local closed`j' "`closed`j''"
                ereturn local entryactive`j' "`entryactive`j''"
                if "`calendar'" == "custom" {
                        ereturn local calendarcuts`j' "`calcuts`j''"
                        ereturn scalar calref`j' = `calref`j''
                }
                else if "`calendar'" != "" {
                        ereturn scalar calfirst`j' = `calfirst`j''
                        ereturn scalar calend`j' = `calend`j''
                }
        }
        ereturn scalar N_spells = `N'
        ereturn scalar N_subjects = `subjects'
        ereturn scalar N = `subjects'
        ereturn local subject "`subject'"
        ereturn local id "`id'"
        ereturn scalar hazards = `hazards'
        ereturn local frailty "`frailty'"
        ereturn local startmethod "`startmethod'"
        ereturn local calendar "`calendar'"
        ereturn local calendarcuts "`calendarcuts'"
        ereturn local origin "`origin'"
        ereturn local ties "`ties'"
        ereturn local times "`varlist'"
        ereturn local failures "`failures'"
        ereturn local cmdline `"`cmdline'"'
        ereturn local cmd toehaz
        ereturn local predict toehaz_p
        if "`poolsetup'" == "" {
                quietly _toehaz_designcheck
                ereturn local riskdesign `"`r(design)'"'
                ereturn local riskvars "`r(variables)'"
        }
        if "`support'" != "" {
                ereturn local cells "`cells'"
                ereturn local reference "`reference'"
                ereturn scalar points = `points'
                if `points' == 1 {
                        tempname P C G
                        matrix `P' = J(1, `=2^`hazards'', 0)
                        local pos : list posof "`cells'" in allcells
                        matrix `P'[1, `pos'] = 1
                        matrix colnames `P' = `allcells'
                        matrix `C' = J(`hazards', `hazards', .)
                        matrix `G' = J(1, `hazards', 0)
                        forvalues j = 1/`hazards' {
                                local labels `labels' hazard`j'
                                local g = cond(`hazards' == 2, ///
                                        cond(`j' == 1, "u", "v"), "u`j'")
                                local gaps `gaps' `g'
                        }
                        matrix colnames `G' = `gaps'
                        matrix rownames `C' = `labels'
                        matrix colnames `C' = `labels'
                        ereturn matrix gaps = `G'
                        ereturn matrix mixing = `P'
                        ereturn matrix correlation = `C'
                        if `hazards' == 2 {
                                ereturn scalar rho = .
                        }
                }
        }
        if "`notable'" == "" {
                _toehaz_display, level(`level')
        }
        if "`previous'" != "" {
                _estimates unhold `previous', not
        }
end

program define _toehaz_calgrid, rclass
        version 16.1
        args origin stop failure touse cuts
        tempname first
        quietly summarize `origin' if `touse' & ///
                (`stop' > 0 | `failure'), meanonly
        scalar `first' = r(min)

        * Find the last cut reached by exposure or a failure. Compare on
        * the elapsed clock, as in the likelihood, also for fractional cuts.
        local low 0
        local high : word count `cuts'
        while `low' < `high' {
                local mid = ceil((`low' + `high') / 2)
                local cut : word `mid' of `cuts'
                quietly count if `touse' & (`stop' > 0 | `failure') & ///
                        (`stop' > (`cut' - `origin') | ///
                        (`failure' & `stop' == (`cut' - `origin')))
                if r(N) {
                        local low = `mid'
                }
                else {
                        local high = `mid' - 1
                }
        }

        * Preserve input indices when hazards have different risk windows.
        local reference 0
        forvalues k = 1/`low' {
                local cut : word `k' of `cuts'
                if `cut' <= `first' {
                        local reference = `k'
                }
                if `cut' > `first' {
                        local retained `retained' `cut'
                        local names `names' calcut`k'
                }
        }
        return scalar reference = `reference'
        return local cuts "`retained'"
        return local names "`names'"
end

program define _toehaz_shiftcov, rclass
        version 16.1
        gettoken j 0 : 0
        gettoken n pending : 0

        * Each comma starts a new trigger, not a new command option.
        while strtrim("`pending'") != "" {
                gettoken block pending : pending, parse(",") bind
                gettoken pos block : block, parse(":")
                gettoken colon block : block, parse(":")
                local pos = strtrim("`pos'")
                if !regexm("`pos'", "^[1-9][0-9]*$") | ///
                        real("`pos'") > `n' | strtrim("`colon'") != ":" | ///
                        strtrim("`block'") == "" {
                        display as error "In shiftcov`j'(), give a trigger " ///
                                "position in shift`j'() followed by : " ///
                                "and a numeric factor-variable list."
                        exit 198
                }
                local repeated : list pos in positions
                if `repeated' {
                        display as error "Repeated position `pos' in " ///
                                "shiftcov`j'(). Combine its covariates."
                        exit 198
                }

                local 0 `block'
                syntax varlist(numeric fv)
                return local z`pos' "`varlist'"
                local positions `positions' `pos'

                if "`pending'" != "" {
                        gettoken comma pending : pending, parse(",")
                        if strtrim("`pending'") == "" {
                                display as error "Incomplete shiftcov`j'()."
                                exit 198
                        }
                }
        }
        return local positions "`positions'"
end

program define _toehaz_run, eclass
        version 16.1
        syntax anything [if], OTHER(varlist) NAMES(string) ///
                HAZards(integer) FRAILty(string) VCE(string) ///
                STARTS(integer) ITERate(integer) RATES(numlist) ///
                [MATrices(string) MATNames(string) FROM(name) ///
                Constraints(numlist) CLuster(varname) TRACE NOLOG ///
                EMSteps(integer 0) POOLEQS(string) MIXNames(namelist) ///
                SUPPORTBits(name) POOLSetup(name)]

        python: from sfi import Macro
        tempname init best history probability correlation
        matrix `history' = J(`starts', 3, .)
        matrix colnames `history' = ll converged rc
        local bestconv -1
        local bestll .
        if "`matrices'" != "" {
                local grid matrices(`matrices') matnames(`matnames')
        }
        local fitgrid `grid'
        if "`supportbits'" != "" {
                local fitgrid matrices(`matrices' `supportbits') ///
                        matnames(`matnames' supportbits)
        }
        if "`poolsetup'" == "" {
                local poolsetup toehaz_ll
        }
        local nmix : word count `mixnames'
        if "`constraints'" != "" {
                local restrict constraints(`constraints')
                if `emsteps' {
                        tempname cns poolcns
                        local projection nmix(`nmix') full(`cns') ///
                                pooled(`poolcns')
                }
                _toehaz_constraints `anything' `if', `restrict' `projection'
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
        if `emsteps' {
                tempname poolinit pooled tail template omit emhistory

                if "`constraints'" != "" {
                        capture confirm matrix `poolcns'
                        if !_rc {
                                local poolrestrict constraints(`poolcns')
                        }
                }

                if "`nolog'" == "" {
                        display as text "Pooled fit for EM starting values"
                }
                mata: _toehaz_start("`poolinit'", `hazards', "none", 1)
                quietly mlad `pooleqs' `if', llfile(toehaz_ll) ///
                        pysetup(toehaz_em_setup) mlmethod(d2) adtype(revfwd) ///
                        pyhessian search(off) init(`poolinit') ///
                        iterate(`iterate') othervars(`other') ///
                        othervarnames(`names') `grid' `poolrestrict' nolog
                if !e(converged) {
                        display as error "The pooled fit for EM starting " ///
                                "values did not converge."
                        exit 430
                }
                local pooled_ll = e(ll)
                matrix `pooled' = e(b)
                quietly _ms_omit_info `pooled'
                matrix `omit' = r(omit)
                matrix `tail' = J(1, `nmix', 0)
                foreach eq of local mixnames {
                        local labels `labels' `eq':_cons
                }
                matrix colnames `tail' = `labels'
                local labels
                matrix `template' = `pooled', `tail'
                python: import toehaz_em_setup
                python: toehaz_em_setup.prepare( ///
                        Macro.getLocal("template"), ///
                        Macro.getLocal("omit"), ///
                        Macro.getLocal("cns"), ///
                        int(Macro.getLocal("hazards")), ///
                        Macro.getLocal("frailty"), ///
                        float(Macro.getLocal("pooled_ll")), ///
                        Macro.getLocal("supportbits") ///
                )

                matrix `emhistory' = J(`starts', 3, .)
                matrix colnames `emhistory' = ll_initial ll_warm steps
        }

        forvalues i = 1/`starts' {
                if `emsteps' {
                        local initial `init'
                        matrix `initial' = `template'
                        python: toehaz_em_setup.candidate( ///
                                Macro.getLocal("initial"), ///
                                int(Macro.getLocal("i")), ///
                                int(Macro.getLocal("emsteps")))
                        matrix `emhistory'[`i', 1] = ///
                                (`em_before', `em_after', `em_used')
                        if "`nolog'" == "" {
                                display as text "EM start `i': " ///
                                        as result %14.5f `em_before' ///
                                        as text " to " as result ///
                                        %14.5f `em_after' as text ///
                                        " in `em_used' updates"
                        }
                }
                else if "`from'" == "" {
                        mata: _toehaz_start("`init'", `hazards', ///
                                "`frailty'", `i', "`supportbits'")
                        local initial `init'
                }
                else {
                        local initial `from'
                }

                if `starts' > 1 & "`nolog'" == "" {
                        display as text "Starting values `i' of `starts'"
                }
                capture `show' mlad `anything' `if', ///
                        llfile(toehaz_ll) pysetup(`poolsetup') ///
                        mlmethod(d2) adtype(revfwd) `hessian' search(off) ///
                        init(`initial') iterate(`iterate') ///
                        othervars(`other') othervarnames(`names') ///
                        `fitgrid' `restrict' `sandwich' `trace' `nolog'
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
        if strpos(" `matnames' ", " overlaprestricted ") {
                python: Macro.setLocal("incomplete", ///
                        str(int(bool(toehaz_ll.overlap_checks) or ///
                        toehaz_ll.overlap_aliases is not None)))
                if `incomplete' {
                        tempname restrictions omitted
                        matrix `restrictions' = e(Cns)
                        local stripe : colfullnames `restrictions'
                        quietly _ms_omit_info e(b)
                        matrix `omitted' = r(omit)
                        python: toehaz_ll.check_stata_interactions()
                        if "`support_error'" != "" {
                                display as error "`support_error'"
                                exit 459
                        }
                }
        }
        python: Macro.setLocal("counts", ///
                " ".join(map(str, toehaz_ll.segment_counts)))
        forvalues j = 1/`hazards' {
                local count : word `j' of `counts'
                ereturn scalar segments`j' = `count'
        }
        ereturn matrix starts = `history'
        if `emsteps' {
                ereturn scalar emsteps = `emsteps'
                ereturn scalar pooled_ll = `pooled_ll'
                ereturn matrix em_history = `emhistory'
        }
        if "`frailty'" != "none" {
                mata: _toehaz_mixing(`hazards', "`frailty'", ///
                        "`probability'", "`correlation'", "`supportbits'")
                mata: st_local("cellnames", ///
                        invtokens(_toehaz_cellnames(`hazards')))
                matrix colnames `probability' = `cellnames'

                forvalues j = 1/`hazards' {
                        local labels `labels' hazard`j'
                }
                matrix rownames `correlation' = `labels'
                matrix colnames `correlation' = `labels'
                if `hazards' == 2 {
                        ereturn scalar rho = `correlation'[1, 2]
                }
                if "`supportbits'" != "" {
                        tempname gaps
                        matrix `gaps' = J(1, `hazards', .)
                        local gapnames
                        forvalues j = 1/`hazards' {
                                local g = cond(`hazards' == 2, ///
                                        cond(`j' == 1, "u", "v"), "u`j'")
                                matrix `gaps'[1, `j'] = _b[`g':_cons]
                                local gapnames `gapnames' `g'
                        }
                        matrix colnames `gaps' = `gapnames'
                        ereturn matrix gaps = `gaps'
                }
                ereturn matrix mixing = `probability'
                ereturn matrix correlation = `correlation'
        }
end

program define _toehaz_constraints, eclass
        version 16.1
        syntax anything [if], Constraints(numlist) [NMIX(integer 0) ///
                FULL(name) POOLED(name)]
        tempname b0 V omitted

        /*
        ml can silently discard individual restrictions in a longer list.
        Validate the whole list against its expanded coefficient names,
        keeping omitted FV terms in place. EM also needs the pooled rows.
        */
        quietly ml model d2 mlad_ll `anything' `if', nopreserve
        capture mata: Mopt_get_b0()
        local rc = _rc
        quietly ml clear
        if `rc' {
                exit `rc'
        }

        if `nmix' {
                quietly _ms_omit_info `b0'
                matrix `omitted' = r(omit)
        }
        matrix `V' = `b0'' * `b0'
        ereturn post `b0' `V'
        matrix makeCns `constraints'

        if `nmix' {
                matrix `full' = get(Cns)
                mata: _toehaz_pool_constraints("`full'", "`pooled'", ///
                        "`omitted'", `nmix')
        }
end

program define _toehaz_display
        syntax , Level(cilevel)
        local hazards = e(hazards)
        if missing(`hazards') {
                local hazards 2
        }
        local title = cond(`hazards' == 2, "Bivariate", "`hazards'-hazard")
        display as text _newline "`title' timing-of-events model" ///
                "   (" as result "`e(frailty)'" as text " frailty)"
        display as text "Subjects = " as result %9.0fc e(N) ///
                as text "     Log likelihood = " as result %14.5f e(ll)
        if "`e(subject)'" != "" {
                display as text "Spells   = " as result %9.0fc e(N_spells)
        }
        if !e(converged) {
                display as error "Convergence was not achieved."
        }
        if "`e(cells)'" != "" {
                display as text "Support cells " as result "`e(cells)'"
        }
        ereturn display, level(`level')
        if "`e(frailty)'" != "none" {
                if `hazards' == 2 {
                        display as text "Frailty correlation = " as result ///
                                %7.4f e(rho) as text ///
                                "   (cell shares in e(mixing))"
                }
                else {
                        display as text "Frailty correlations" ///
                                "   (cell shares in e(mixing))"
                        matlist e(correlation), format(%9.4f)
                }
        }
end

version 16.1
mata:
void _toehaz_thin_svd(real matrix A, U, real colvector singular,
        real matrix Vt)
{
        real matrix left, right

        if (rows(A) >= cols(A)) svd(A, U, singular, Vt)
        else {
                svd(A', left, singular, right)
                U = right'
                Vt = left'
        }
}

void _toehaz_pool_constraints(string scalar full, string scalar destination,
        string scalar omitted, real scalar nmix)
{
        real scalar k, r, tolerance, rhs_tolerance
        real colvector singular, rhs, fitted, scale
        real rowvector omit
        real matrix C, S, M, U, Vt
        string matrix stripe

        C = st_matrix(full)
        omit = st_matrix(omitted)
        C[,1..cols(omit)] = C[,1..cols(omit)] :* (1 :- omit)
        k = cols(C) - nmix - 1
        scale = rowmax(abs(C[,1..cols(omit)]))
        C = C :/ (scale + (scale :== 0))
        S = C[,1..k]
        M = C[,(k+1)..(k+nmix)]
        rhs = C[,cols(C)]
        tolerance = epsilon(1) * max((rows(C), cols(C))) *
                sqrt(sum(C[,1..cols(omit)]:^2))
        rhs_tolerance = max((tolerance, epsilon(1))) * max((1, norm(rhs)))

        /* If C imposes A*b + M*m = rhs, only linear combinations of
           rows annihilating M constrain the pooled coefficients b. */
        _toehaz_thin_svd(M, U, singular, Vt)
        r = sum(singular :> tolerance)
        if (r == rows(C)) return
        if (r) {
                U = U[,1..r]
                S = S - U * (U' * S)
                rhs = rhs - U * (U' * rhs)
        }

        /* Remove dependent rows, including cancellation from the first
           projection. Reject a nonzero rhs in the remaining null space. */
        _toehaz_thin_svd(S, U, singular, Vt)
        r = sum(singular :> tolerance)
        if (r) {
                U = U[,1..r]
                fitted = U' * rhs
                rhs = rhs - U * fitted
        }
        if (max(abs(rhs)) > rhs_tolerance) {
                _error(412, "Constraints are inconsistent with the model.")
        }
        if (!r) return

        S = Vt[1..r,] :* (1 :- omit[1..k])
        st_matrix(destination, (S, fitted :/ singular[1..r]))
        stripe = st_matrixcolstripe(full)
        st_matrixcolstripe(destination, (stripe[1..k,] \ stripe[rows(stripe),]))
}

real matrix _toehaz_cellbits(real scalar hazards)
{
        real scalar j
        real colvector code
        real matrix bits

        code = 0 :: (2^hazards - 1)
        bits = J(rows(code), hazards, 0)
        for (j = 1; j <= hazards; j++) {
                bits[,j] = mod(floor(code / 2^(j-1)), 2)
        }
        return(bits)
}

string rowvector _toehaz_cellnames(real scalar hazards)
{
        real matrix bits
        real scalar i
        string rowvector names

        bits = _toehaz_cellbits(hazards)
        names = J(1, rows(bits), "")
        for (i = 1; i <= rows(bits); i++) {
                names[i] = "p" + invtokens(strofreal(bits[i,]), "")
        }
        return(names)
}

void _toehaz_support(string scalar cells, real scalar hazards, string scalar destination)
{
        real matrix bits
        real colvector use
        string rowvector names, keep
        real scalar j
        names = _toehaz_cellnames(hazards)
        keep = tokens(cells)
        use = J(cols(names), 1, 0)
        for (j = 1; j <= cols(keep); j++) use = use :| (names' :== keep[j])
        bits = select(_toehaz_cellbits(hazards), use)
        st_matrix(destination, bits)
        st_local("constant", invtokens(strofreal(selectindex(colmin(bits) :== colmax(bits)))))
}

void _toehaz_start(string scalar destination, real scalar hazards,
        string scalar method, real scalar trial, | string scalar supportbits)
{
        real scalar j, u, tilt, last
        real rowvector values, jumps, active
        string rowvector names, labels

        real matrix bits
        real rowvector codes, marginal

        values = strtoreal(tokens(st_local("rates")))
        names = "hazard" :+ strofreal(1..hazards)
        if (method != "none") {
                u = 0.7 + 0.25 * ln(trial)
                jumps = J(1, hazards, u)
                for (j = 2; j <= hazards; j++) {
                        jumps[j] = u * (1 + 0.2 * mod(trial + j - 2, 3))
                }

                if (supportbits != "") {
                        bits = st_matrix(supportbits)
                        jumps = -jumps :* (colmin(bits) :!= colmax(bits))
                        marginal = mean(bits)
                        values = (values :- ln(1 :- marginal :+ marginal :* exp(jumps))), jumps
                }
                else values = (values :- ln((1 :+ exp(jumps)) / 2)), jumps
                if (hazards == 2) names = names, "u", "v"
                else names = names, ("u" :+ strofreal(1..hazards))

                if (method == "joint") {
                        /* Complementary cells receive the same weight, so
                           each initial marginal probability stays at 1/2. */
                        labels = _toehaz_cellnames(hazards)
                        if (supportbits != "") {
                                codes = 1 :+ (bits * (2 :^ (0..hazards-1))')'
                                labels = labels[codes]
                                active = J(1, cols(labels), 0)
                        }
                        else active = rowsum(_toehaz_cellbits(hazards))'
                        last = cols(active) - 1
                        active = active[1..last]
                        tilt = mod(trial - 1, 3) - 1
                        values = values, (tilt * active :*
                                (hazards :- active) / (hazards - 1))
                        names = names, labels[1..last]
                }
        }

        st_matrix(destination, values)
        st_matrixcolstripe(destination, (names', J(cols(names), 1, "_cons")))
}

void _toehaz_mixing(real scalar hazards, string scalar method,
        string scalar destination, string scalar correlation, string scalar supportbits)
{
        real rowvector b, jump
        real colvector logit, p, low, high, valid
        real matrix bits, standardized, rho
        real scalar j, k, nlogits, q0, q1

        bits = _toehaz_cellbits(hazards)
        b = st_matrix("e(b)")
        nlogits = (method == "joint" ? rows(bits) - 1 : hazards)
        if (supportbits != "") nlogits = rows(st_matrix(supportbits)) - 1
        k = cols(b) - nlogits
        jump = b[k-hazards+1..k]
        logit = b[k+1..cols(b)]'

        if (method == "joint") {
                logit = logit \ 0
                p = exp(logit :- max(logit))
                if (supportbits != "") {
                        low = 1 :+ st_matrix(supportbits) * (2 :^ (0..hazards-1))'
                        high = p
                        p = J(rows(bits), 1, 0)
                        p[low] = high
                }
        }
        else {
                p = J(rows(bits), 1, 1)
                for (j = 1; j <= hazards; j++) {
                        p = p :* exp(bits[,j] * logit[j] :-
                                max((0, logit[j]))) / (1 + exp(-abs(logit[j])))
                }
        }
        p = p / sum(p)
        st_matrix(destination, p')

        /* Scale indicators by the square root of the cell weight. Computing
           both marginal shares directly retains tiny nonzero shares. */
        standardized = J(rows(bits), hazards, 0)
        valid = J(hazards, 1, 0)
        for (j = 1; j <= hazards; j++) {
                low = selectindex(1 :- bits[,j])
                high = selectindex(bits[,j])
                q0 = sum(p[low])
                q1 = sum(p[high])
                valid[j] = jump[j] != 0 & q0 > 0 & q1 > 0
                if (valid[j] & method == "joint") {
                        standardized[low,j] = -sign(jump[j]) *
                                sqrt(p[low] / q0) * sqrt(q1)
                        standardized[high,j] = sign(jump[j]) *
                                sqrt(p[high] / q1) * sqrt(q0)
                }
        }

        rho = quadcross(standardized, standardized)
        for (j = 1; j <= hazards; j++) {
                if (valid[j]) rho[j,j] = 1
                else {
                        rho[j,] = J(1, hazards, .)
                        rho[,j] = J(hazards, 1, .)
                }
        }
        st_matrix(correlation, rho)
}
end
