*! version 0.8.0 12dec2026
program define toehaz_p
        version 16.1
        syntax newvarname [if] [in], [OUTcome(integer 1) ///
                HOrizon(string) STATistic(name) COMPOnent(name) ///
                TRACK(numlist integer) RISK LANDmark(string) ///
                COMPeting(numlist integer) PER(real 1) SCHEDuled ///
                EXTENDCalendar EVENTStop(string) CLOSEOn(string)]

        if inlist("`typlist'", "byte", "int", "long") {
                display as error "Store predictions as float or double."
                exit 198
        }

        if "`statistic'" == "" {
                local statistic risk
        }
        if "`horizon'" == "" {
                if "`statistic'" != "posterior" {
                        display as error "Specify horizon()."
                        exit 198
                }
                local horizon 0
        }
        confirm number `horizon'

        if "`risk'" != "" & "`statistic'" != "risk" {
                display as error "risk requires statistic(risk)."
                exit 198
        }

        marksample touse, novarlist
        tempvar prediction
        quietly generate double `prediction' = .
        foreach opt in landmark competing track component eventstop closeon {
                if "``opt''" != "" {
                        local opts `opts' `opt'(``opt'')
                }
        }

        _toehaz_risk if `touse', outcome(`outcome') horizons(`horizon') ///
                statistic(`statistic') per(`per') generate(`prediction') ///
                `opts' `scheduled' `extendcalendar'
        quietly generate `typlist' `varlist' = `prediction' if `touse'
        label variable `varlist' "`statistic' `component' at horizon `horizon'"
end
