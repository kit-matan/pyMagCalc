"""Logging stays on across the session, so tests that read the log can see it.

`test_config_smoke.py` passes a shipped config only if it logged no ERROR and no
unexpected WARNING. Six test modules called `logging.disable(logging.CRITICAL)` at
import; every xdist worker imports every module at collection, so the whole gate ran
with logging off and that check passed on anything. Run alone it failed 10 of 64
configs. The fix is `conftest.py`'s `quiet_logging` fixture (off for one test, then
restored) and an autouse reset; this file pins both, and that no test module brings
the module-level call back.
"""
import ast
import glob
import logging
import os

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))


def _module_level_disable_calls(path):
    with open(path) as fh:
        tree = ast.parse(fh.read(), filename=path)
    out = []
    for node in tree.body:                       # module level only
        for sub in ast.walk(node) if not isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) else []:
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) \
                    and sub.func.attr == "disable" \
                    and isinstance(sub.func.value, ast.Name) \
                    and sub.func.value.id == "logging":
                out.append(sub.lineno)
    return out


def test_no_test_module_disables_logging_at_import():
    files = sorted(glob.glob(os.path.join(HERE, "*.py")))
    assert len(files) > 100
    bad = {os.path.basename(f): _module_level_disable_calls(f) for f in files}
    bad = {f: lines for f, lines in bad.items() if lines}
    assert not bad, (f"module-level logging.disable(...) switches logging off for the "
                     f"whole session; use the `quiet_logging` fixture: {bad}")


def test_the_scan_sees_a_module_level_call(tmp_path):
    p = tmp_path / "m.py"
    p.write_text("import logging\nlogging.disable(logging.CRITICAL)\n"
                 "def f():\n    logging.disable(logging.CRITICAL)\n")
    assert _module_level_disable_calls(str(p)) == [2]


def test_logging_is_on_at_the_start_of_a_test():
    assert logging.root.manager.disable == logging.NOTSET


def test_quiet_logging_is_off_inside(quiet_logging):
    assert logging.root.manager.disable == logging.CRITICAL


def test_a_disable_left_behind_by_one_test_is_undone_for_the_next_a():
    logging.disable(logging.CRITICAL)            # what an imported module might do


def test_a_disable_left_behind_by_one_test_is_undone_for_the_next_b():
    assert logging.root.manager.disable == logging.NOTSET
