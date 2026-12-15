*! version 0.8.3 15dec2026
program define _toehaz_runtime
        version 16.1
        args engine
        python: _toehaz_check_runtime()
end

python:
import importlib
import sys
from importlib.machinery import PathFinder, SourceFileLoader
from pathlib import Path


class _ToehazSource(SourceFileLoader):
    def get_code(self, fullname):
        # Two releases can have equal file sizes and timestamps in a ZIP.
        # A timestamp-based .pyc cannot distinguish those source revisions.
        return self.source_to_code(self.get_data(self.path), self.path)


class _ToehazImports:
    def __init__(self):
        self.sources = {}
        self.installation = None

    def find_spec(self, fullname, path=None, target=None):
        source = self.sources.get(fullname)
        if source is not None:
            spec = PathFinder.find_spec(fullname, path, target)
            if spec and spec.origin and Path(spec.origin).resolve() == source:
                spec.loader = _ToehazSource(fullname, spec.origin)
                return spec
        return None


def _toehaz_check_runtime():
    """Keep the package imports together across adopath changes and updates."""
    from sfi import Macro

    directory = Path(Macro.getLocal("engine")).expanduser().resolve().parent
    modules = (
        "toehaz_derivatives", "toehaz_design", "toehaz_em", "toehaz_em_setup",
        "toehaz_competing", "toehaz_future", "toehaz_ll", "toehaz_ordered",
        "toehaz_panels", "toehaz_policy", "toehaz_risk",
        "toehaz_search", "toehaz_select_setup", "toehaz_sparse",
        "toehaz_states",
    )
    sources = {name: directory / (name + ".py") for name in modules}
    signature = []
    mismatch = False
    for name, source in sources.items():
        info = source.stat()
        signature.append((info.st_mtime_ns, info.st_ctime_ns, info.st_size))
        loaded = sys.modules.get(name)
        if loaded is not None:
            origin = getattr(loaded, "__file__", None)
            mismatch |= not origin or Path(origin).resolve() != source

    finder = getattr(sys, "_toehaz_imports", None)
    if finder is None:
        finder = _ToehazImports()
        sys.meta_path.insert(0, finder)
        sys._toehaz_imports = finder

    installation = (directory, tuple(signature))
    if mismatch or finder.installation != installation:
        # Keep compiled derivatives on repeat calls. On a change, invalidate
        # dependent modules too, since they retain the functions they import.
        for name in modules:
            sys.modules.pop(name, None)
        finder.sources = sources
        finder.installation = installation
        importlib.invalidate_caches()
end
