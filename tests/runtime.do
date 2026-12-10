* Stata may retain Python imports from a different installation after discard.
version 16.1
clear
set seed 1024
set obs 500
generate double a = rexponential(3)
generate double b = rexponential(3)
generate byte fa = a < 4
generate byte fb = b < 5
replace a = min(4, a)
replace b = min(5, b)
quietly toehaz a b, failures(fa fb) shift1(other) shift2(none) ///
        closed2 frailty(none)
local policy outcome(1) intervene(2) horizons(1 2)
quietly toehazmargins, `policy'
matrix expected = r(table)
quietly findfile toehaz_risk.py
local engine `"`r(fn)'"'

* A legacy module in the same interpreter silently interprets a paired call
* as an ordinary risk. Keep the ado-files on the current installation.
python:
import os
import py_compile
import sys
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from sfi import Macro

runtime_dir = TemporaryDirectory()
other = Path(runtime_dir.name)
source = Path(Macro.getLocal("engine")).resolve().parent
for file in source.glob("toehaz_*.py"):
    copyfile(file, other / file.name)
old = other / "toehaz_risk.py"
old.write_text(old.read_text() + '''
_current_run = run

def run():
    from sfi import Macro
    policy = Macro.getLocal("intervene")
    Macro.setLocal("intervene", "")
    try:
        _current_run()
    finally:
        Macro.setLocal("intervene", policy)
''')
sys.modules.pop("toehaz_risk")
sys.path.insert(0, str(other))
try:
    import toehaz_risk
finally:
    sys.path.pop(0)
assert Path(toehaz_risk.__file__).parent == other
Macro.setLocal("copydir", str(other))
end
quietly toehazmargins, `policy'
assert "`r(components)'" == "force_now defer difference"
mata: assert(mreldif(st_matrix("r(table)"), st_matrix("expected")) < 1e-12)
python: assert Path(sys.modules["toehaz_risk"].__file__).parent == source

* With mixed ado and Python code the guard must reject a one-row response.
adopath ++ "`copydir'"
capture noisily toehazmargins, `policy'
assert _rc == 498

* Replacing a file in place must refresh imports, including dependencies.
python:
copyfile(source / "toehaz_risk.py", old)
marker = other / "toehaz_future.py"
pristine = marker.read_text()
marker.write_text(pristine + "\nTEST_REVISION = 1\n")
stamp = marker.stat().st_mtime_ns
py_compile.compile(str(marker), doraise=True)
end
quietly toehazmargins, `policy'
python: assert sys.modules["toehaz_future"].TEST_REVISION == 1
python:
marker.write_text(pristine + "\nTEST_REVISION = 2\n")
os.utime(marker, ns=(stamp, stamp))
end
quietly toehazmargins, `policy'
assert "`r(components)'" == "force_now defer difference"
python: assert sys.modules["toehaz_future"].TEST_REVISION == 2
python: compiled = sys.modules["toehaz_risk"]._forward
quietly toehazmargins, `policy'
python: assert sys.modules["toehaz_risk"]._forward is compiled

adopath - "`copydir'"
quietly toehazmargins, `policy'
python: assert not hasattr(sys.modules["toehaz_future"], "TEST_REVISION")
python: runtime_dir.cleanup()
display "Python installation-switch checks passed"
