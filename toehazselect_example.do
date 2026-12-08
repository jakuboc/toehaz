* Five equally frequent joint types in three synthetic account histories.
version 16.1
clear
set obs 1000
generate long account = _n
generate byte organization = mod(account, 31) + 1
generate byte type = mod(account, 5)
replace type = 7 if type == 3

* Each bit encodes an event censored at day 100 for that account type.
local j = 0
foreach event in alert report export {
        generate byte d_`event' = !mod(floor(type / 2^`j'), 2)
        generate double t_`event' = cond(d_`event', ///
                .8 + .4 * mod(account, 17) / 16, 100)
        local ++j
}

toehazselect t_alert t_report t_export, ///
        failures(d_alert d_report d_export) id(account) ///
        criterion(ll) vce(cluster organization)

display "Support search converged: " e(search_converged)
matrix list e(search)
matrix list e(mixing)
matrix list e(floor_checks)
