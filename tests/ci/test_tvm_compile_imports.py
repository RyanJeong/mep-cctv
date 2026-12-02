# Copyright (c) 2026 Munseong Jeong <ryan.m.jeong@hotmail.com>

"""Regression check for the OpenMP runtime clash that crashes TVM tuning."""

import subprocess
import sys
import unittest
from pathlib import Path


class TestTvmCompileImports(unittest.TestCase):
    ROOT: Path = Path(__file__).resolve().parents[2]
    SCRIPT: Path = ROOT / "models" / "convert" / "tvm_compile.py"
    PROBE: str = (
        "import importlib.util, sys\n"
        "spec = importlib.util.spec_from_file_location('tvm_compile', sys.argv[1])\n"
        "spec.loader.exec_module(importlib.util.module_from_spec(spec))\n"
        "print(repr(sys.modules.get('torch', 'absent')))\n"
    )
    TIMEOUT_PROBE: str = (
        "import importlib.util, sys\n"
        "spec = importlib.util.spec_from_file_location('tvm_compile', sys.argv[1])\n"
        "module = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(module)\n"
        "print(module.MetaScheduleTuner.BUILD_TIMEOUT_SEC)\n"
    )
    # A cortex-a72 conv2d candidate took about 48 s to build on the M-series
    # host while tuning ran; TVM's default 30 s limit failed nearly all of them.
    MEASURED_BUILD_SEC: float = 48.0

    def _run_probe(self, probe: str) -> str:
        result = subprocess.run(
            [sys.executable, "-I", "-c", probe, str(self.SCRIPT)],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()

    def _torch_entry_after_import(self) -> str:
        return self._run_probe(self.PROBE)

    def test_loading_the_compiler_keeps_torch_out_of_the_process(self) -> None:
        # tvm_ffi imports torch whenever it is installed; torch's bundled
        # libomp then clashes with xgboost's and MetaSchedule segfaults.
        self.assertEqual(self._torch_entry_after_import(), "None")

    def test_tuning_gives_each_candidate_build_room_beyond_tvm_default(self) -> None:
        timeout = float(self._run_probe(self.TIMEOUT_PROBE))
        self.assertGreaterEqual(timeout, 2 * self.MEASURED_BUILD_SEC)


if __name__ == "__main__":
    unittest.main()
