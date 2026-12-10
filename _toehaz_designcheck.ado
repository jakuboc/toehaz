*! version 0.7.1 10dec2026
program define _toehaz_designcheck, rclass
        version 16.1
        if !inlist("`e(cmd)'", "toehaz", "toehazselect") {
                error 301
        }
        if `"`e(riskdesign)'"' != "" {
                return local design `"`e(riskdesign)'"'
                return local variables "`e(riskvars)'"
                exit
        }

        tempvar sample
        tempname b omit
        quietly generate byte `sample' = e(sample)
        matrix `b' = e(b)
        local equations : coleq `b'
        local names : colnames `b'
        quietly _ms_omit_info `b'
        matrix `omit' = r(omit)
        quietly findfile toehaz_design.py
        local engine `"`r(fn)'"'
        quietly _toehaz_runtime `"`engine'"'
        python: _toehaz_read_design()
        if `"`message'"' != "" {
                display as error `"`message'"'
                exit 498
        }
        return local design `"`metadata'"'
        return local variables "`variables'"
end

python:
def _toehaz_read_design():
    import sys
    from pathlib import Path

    from sfi import Macro

    sys.path.insert(0, str(Path(Macro.getLocal("engine")).parent))
    try:
        from toehaz_design import from_stata

        from_stata()
    except ValueError as exc:
        Macro.setLocal("message", str(exc))
    finally:
        sys.path.pop(0)
end
