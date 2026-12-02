#!/usr/bin/env python3
"""Guard workflow runner labels and SDK paths against retired macOS images."""

from __future__ import annotations

from pathlib import Path
import subprocess
import unittest


ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"
CONDA_RECIPES = (
    ROOT / "conda" / ".meta.minimal.yaml",
    ROOT / "conda" / ".meta.buildall.yaml",
    ROOT / "conda" / "meta.yaml",
)


class WorkflowConfigurationTests(unittest.TestCase):
    def test_retired_macos_13_runner_is_not_referenced(self) -> None:
        offenders = [
            path.name
            for path in WORKFLOWS.glob("*.yml")
            if "macos-13" in path.read_text(encoding="utf-8")
        ]

        self.assertEqual(offenders, [])

    def test_intel_build_uses_a_supported_runner(self) -> None:
        workflow = (WORKFLOWS / "cmake-macos-intel.yml").read_text(encoding="utf-8")

        self.assertIn('os: ["macos-26-intel"]', workflow)

    def test_macos_package_workflows_discover_the_selected_xcode_sdk(self) -> None:
        for arch, xcode in (
            ("arm", "Xcode_26.3.app"),
            ("intel", "Xcode.app"),
        ):
            with self.subTest(arch=arch):
                workflow = (WORKFLOWS / f"cmake-macos-{arch}.yml").read_text(encoding="utf-8")

                self.assertIn(f"xcode-select -s /Applications/{xcode}/Contents/Developer", workflow)
                self.assertIn("xcrun --sdk macosx --show-sdk-path", workflow)
                self.assertNotIn("\n  MACOSX_DEPLOYMENT_TARGET:", workflow)
                self.assertNotIn("\n  SDKROOT:", workflow)
                self.assertNotIn("\n  CONDA_BUILD_SYSROOT:", workflow)

        build_script = (ROOT / "conda" / "build.sh").read_text(encoding="utf-8")
        self.assertIn("xcrun --sdk macosx --show-sdk-path", build_script)

    def test_windows_build_preserves_the_miniforge_base_python_abi(self) -> None:
        workflow = (WORKFLOWS / "cmake-windows.yml").read_text(encoding="utf-8")
        install_step = workflow.split(
            "- name: Install packaging tools into base", maxsplit=1
        )[1].split("- name: Fix Meta", maxsplit=1)[0]

        self.assertNotIn("python=", install_step)
        self.assertIn("from rpds import HashTrieMap", workflow)
        self.assertLess(
            workflow.index("from rpds import HashTrieMap"),
            workflow.index("conda-build . --override-channels"),
        )

    def test_post_link_resolver_runs_in_the_four_native_targets(self) -> None:
        workflow = (WORKFLOWS / "post-link-simulation.yml").read_text(encoding="utf-8")

        for runner in (
            "ubuntu-24.04",
            "windows-2025-vs2026",
            "macos-26",
            "macos-26-intel",
        ):
            self.assertIn(runner, workflow)
        self.assertIn("workflow_dispatch:", workflow)
        self.assertIn("python conda/test_post_link_real_resolver.py", workflow)
        self.assertNotIn("real-offline-resolution:", workflow)

    def test_macos_recipes_use_pthread_openblas(self) -> None:
        requirement = "libopenblas * *pthreads* # [osx]"
        for recipe in CONDA_RECIPES:
            with self.subTest(recipe=recipe.name):
                contents = recipe.read_text(encoding="utf-8")
                self.assertEqual(contents.count(requirement), 2)
                self.assertNotIn("pin_compatible('openblas'", contents)

    @unittest.skipUnless(Path("/bin/bash").exists(), "Unix Conda build script")
    def test_buildall_imports_opencv_before_linking_tests(self) -> None:
        script = (ROOT / "conda" / "build.sh").read_text(encoding="utf-8")
        build_steps = script.split('echo "Choose processor number = ${PROCS}"', 1)[1]
        build_steps = build_steps.split('echo "Build complete.', 1)[0]
        shell = r'''
PROCS=2
opencv_built=0
opencv_imported=0
uname() { printf 'Linux\n'; }
cmake() {
    case "$*" in
        *--target\ CustomOpenCV*)
            [ "$TREX_CONFIGURE" = buildall ] || return 91
            opencv_built=1
            ;;
        ..*)
            opencv_imported=$opencv_built
            ;;
        *--target\ runAllTests*)
            if [ "$TREX_CONFIGURE" = buildall ] && [ "$opencv_imported" != 1 ]; then
                printf 'OpenCV exports were not imported before linking tests\n' >&2
                return 92
            fi
            ;;
    esac
}
'''
        for profile in ("buildall", "minimal"):
            with self.subTest(profile=profile):
                result = subprocess.run(
                    ["/bin/bash", "-c", f"TREX_CONFIGURE={profile}\n" + shell + build_steps],
                    cwd=ROOT, capture_output=True, text=True, timeout=10,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
