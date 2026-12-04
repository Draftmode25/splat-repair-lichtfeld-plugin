"""Run the plugin tests and the vendored upstream engine tests. Each file is a plain script.

    python tests/run_tests.py            # plugin + upstream engine tests
    python tests/run_tests.py --plugin   # plugin tests only

Needs numpy, scipy, pillow, zstandard (the plugin's base dependencies). The
upstream GPU cases (picture fill/stamp) skip themselves without CUDA+gsplat.
Outside LichtFeld the tests use tests/fake_lf.py in place of ``lichtfeld``.
"""
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENGINE = HERE.parent / "engine"


def main(argv):
    scripts = sorted(HERE.glob("test_*.py"))
    if "--plugin" not in argv:
        scripts += sorted((HERE / "upstream").glob("test_*.py"))
    env = {**os.environ, "PYTHONUTF8": "1",
           "PYTHONPATH": os.pathsep.join([str(ENGINE), str(HERE), os.environ.get("PYTHONPATH", "")])}
    failed = []
    for s in scripts:
        print("\n--- %s ---" % s.relative_to(HERE), flush=True)
        r = subprocess.run([sys.executable, str(s)], cwd=str(s.parent), env=env)
        if r.returncode:
            failed.append(s.name)
    print("\n%d/%d test scripts passed." % (len(scripts) - len(failed), len(scripts)))
    for f in failed:
        print("FAILED:", f)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
