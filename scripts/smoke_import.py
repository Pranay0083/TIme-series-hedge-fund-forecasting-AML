"""Smoke test: import every pipeline module without running any training.

The pipeline files start with numbers (e.g. 09_advanced_lgbm.py), so they
cannot be imported with a normal `import` statement. We load each one from
its file path instead. Entry scripts guard their work behind
`if __name__ == "__main__"`, so importing them only defines functions.
"""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PIPELINE = ROOT / "pipeline"

failures = []
files = sorted(PIPELINE.rglob("*.py"))
for path in files:
    # Shared modules are loaded by their siblings via sys.path, mirror that.
    sys.path.insert(0, str(path.parent.parent if path.parent.name == "submissions" else path.parent))
    name = "smoke_" + "_".join(path.relative_to(PIPELINE).with_suffix("").parts)
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        print(f"ok    {path.relative_to(ROOT)}")
    except Exception as exc:  # noqa: BLE001 - report every failure, then exit non-zero
        failures.append(path)
        print(f"FAIL  {path.relative_to(ROOT)}: {type(exc).__name__}: {exc}")
    finally:
        sys.path.pop(0)

print(f"\n{len(files) - len(failures)}/{len(files)} modules imported")
sys.exit(1 if failures else 0)
