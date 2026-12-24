#!/usr/bin/env python3
"""Simulate post-link platform and resolver outcomes without downloading wheels."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import textwrap
import unittest
from urllib.parse import urlsplit


REPOSITORY = Path(__file__).resolve().parents[1]
POST_LINK_SH = REPOSITORY / "conda" / "post-link.sh"
POST_LINK_BAT = REPOSITORY / "conda" / "post-link.bat"
REAL_RESOLVER = REPOSITORY / "conda" / "test_post_link_real_resolver.py"
PYPI_INDEX = "https://pypi.org/simple"
AMBIENT_INDEX = "https://ambient.invalid/simple"


FAKE_PYTHON = r'''#!/usr/bin/env python3
import json
import os
from pathlib import Path
import sys


state = Path(os.environ["TREX_FAKE_STATE"])
events_path = state / "events.jsonl"
args = sys.argv[1:]
if args[:2] == ["-X", "utf8"]:
    args = args[2:]


def event(kind, **values):
    with events_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"kind": kind, **values}) + "\n")


def index_value(arguments):
    try:
        return arguments[arguments.index("--index-url") + 1]
    except (ValueError, IndexError):
        return ""


def source_environment():
    return {
        name: os.environ.get(name, "")
        for name in (
            "PIP_CONFIG_FILE",
            "PIP_INDEX_URL",
            "PIP_EXTRA_INDEX_URL",
            "PIP_FIND_LINKS",
        )
    }


KNOWN_CHANNELS = ("cu118", "cu121", "cu124", "cu126", "cu128", "cu129", "cu130", "cu132")


def channel_code(channel):
    digits = channel[2:]
    return int(digits[:2]) * 100 + int(digits[2:])


def simulate_channel_selection(root, driver):
    event(
        "channels",
        root=root,
        driver=driver,
        sources=source_environment(),
    )
    channels = set(KNOWN_CHANNELS)
    if os.environ.get("TREX_FAKE_ROOT_OUTCOME", "success") == "success":
        channels.update(
            channel
            for channel in os.environ.get("TREX_FAKE_DISCOVERED_CHANNELS", "").split(",")
            if channel.startswith("cu") and channel[2:].isdigit()
        )
    driver_code = int(driver)
    selected = sorted(
        (channel for channel in channels if 1108 <= channel_code(channel) <= driver_code),
        key=channel_code,
        reverse=True,
    )
    print("\n".join(selected))
    raise SystemExit(0)


def simulate_pair_selection(index, flavor):
    for package in ("torch", "torchvision"):
        event(
            "index",
            args=["-m", "pip", "index", "versions", package, "--index-url", index],
            index=index,
            package=package,
            sources=source_environment(),
        )
    unavailable = set(filter(None, os.environ.get("TREX_FAKE_UNAVAILABLE_CHANNELS", "").split(",")))
    outcome = os.environ.get("TREX_FAKE_INDEX_OUTCOME", "success")
    if flavor in unavailable:
        outcome = "missing"
    if outcome == "missing":
        print("ERROR: simulated index lookup failure", file=sys.stderr)
        raise SystemExit(1)
    if outcome == "malformed":
        print("simulated malformed index response")
        raise SystemExit(0)
    print(f"2.7.1+{flavor}|0.22.1+{flavor}")
    raise SystemExit(0)


if args[:3] == ["-m", "pip", "--version"]:
    print("pip 99.0 (simulated)")
    raise SystemExit(0)

if args[:2] == ["-", "channels"] and len(args) >= 4:
    simulate_channel_selection(args[2], args[3])

if args[:2] == ["-", "pair"] and len(args) >= 4:
    import subprocess
    real_run = subprocess.run
    subprocess.run = lambda command, **kwargs: real_run(
        [command[0], __file__, *command[1:]], **kwargs
    )
    sys.argv = args
    exec(sys.stdin.read(), {"__name__": "__main__"})

if args[:4] == ["-m", "pip", "index", "versions"]:
    package = args[4] if len(args) > 4 else ""
    index = index_value(args)
    event(
        "index",
        args=args,
        index=index,
        package=package,
        sources=source_environment(),
    )
    outcome = os.environ.get("TREX_FAKE_INDEX_OUTCOME", "success")
    flavor = index.rstrip("/").rsplit("/", 1)[-1]
    if flavor in os.environ.get("TREX_FAKE_UNAVAILABLE_CHANNELS", "").split(","):
        outcome = "missing"
    if outcome == "missing":
        print("ERROR: simulated index lookup failure", file=sys.stderr)
        raise SystemExit(1)
    if outcome == "malformed":
        print("simulated malformed index response")
        raise SystemExit(0)
    if not flavor.startswith("cu"):
        print(f"ERROR: no simulated flavored releases for {index}", file=sys.stderr)
        raise SystemExit(1)
    versions = {
        "torch": [f"2.7.1+{flavor}", f"2.6.0+{flavor}"],
        "torchvision": [f"0.22.1+{flavor}", f"0.21.0+{flavor}"],
    }.get(package, [])
    if flavor in ("cu121", "cu124"):
        torch, vision = ("2.5.1", "0.20.1") if flavor == "cu121" else ("2.6.0", "0.21.0")
        versions = [f"{torch if package == 'torch' else vision}+{flavor}"]
    if os.environ.get("TREX_FAKE_CUDA_PAIR"):
        torch, vision = os.environ["TREX_FAKE_CUDA_PAIR"].split("|")
        versions = [f"{torch if package == 'torch' else vision}+{flavor}"]
    if not versions:
        raise SystemExit(1)
    print(f"{package} ({versions[0]})")
    print("Available versions: " + ", ".join(versions))
    raise SystemExit(0)

if args[:3] == ["-m", "pip", "install"]:
    counter_path = state / "install-count"
    count = int(counter_path.read_text(encoding="utf-8")) if counter_path.exists() else 0
    counter_path.write_text(str(count + 1), encoding="utf-8")
    outcomes = list(filter(None, os.environ.get("TREX_FAKE_INSTALL_OUTCOMES", "success").split(",")))
    outcome = outcomes[count] if count < len(outcomes) else outcomes[-1]
    constraint = ""
    if "--constraint" in args:
        constraint_path = Path(args[args.index("--constraint") + 1])
        constraint = constraint_path.read_text(encoding="utf-8").strip()
    torch_requirement = next((value for value in args if value.startswith("torch") and not value.startswith("torchvision")), "")
    if "===" in torch_requirement and "+cu" in torch_requirement:
        resolved_torch = torch_requirement.split("===", 1)[1]
        flavor = resolved_torch.rsplit("+", 1)[-1]
        compiled_code = channel_code(flavor)
        compiled_cuda = f"{compiled_code // 100}.{compiled_code % 100}"
        runtime_packages = [f"nvidia-cuda-runtime-{flavor[:4]}"]
    else:
        resolved_torch = "2.13.0"
        compiled_code = 1300
        compiled_cuda = "13.0"
        runtime_packages = ["cuda-toolkit==13.0.3", "nvidia-cuda-runtime==13.0.96"]
    driver = os.environ.get("TREX_FAKE_CUDA_VERSION", "")
    driver_code = 0
    if driver and "." in driver:
        major, minor = driver.split(".", 1)
        if major.isdigit() and minor.isdigit():
            driver_code = int(major) * 100 + int(minor)
    prior_events = events_path.read_text(encoding="utf-8") if events_path.exists() else ""
    event(
        "install",
        args=args,
        index=index_value(args),
        constraint=constraint,
        outcome=outcome,
        resolved_torch=resolved_torch,
        compiled_cuda=compiled_cuda,
        runtime_packages=runtime_packages,
        driver_warning=bool(driver_code and compiled_code > driver_code),
        channel_discovery_count=prior_events.count('"kind": "channels"'),
        sources=source_environment(),
    )
    if os.environ.get("TREX_FAKE_EMIT_INSTALL_OUTPUT") == "1":
        print("[fake-pip] resolver output captured by Conda")
        if "--progress-bar" in args and args[args.index("--progress-bar") + 1] == "raw":
            print("Downloading torch-2.7.1-win_amd64.whl (2.0 GB)")
            print("Progress 1073741824 of 2147483648")
            print("Progress 2147483648 of 2147483648")
            print("Installing collected packages: torchvision, torch")
    if outcome == "resolution":
        print("ERROR: ResolutionImpossible: simulated dependency conflict", file=sys.stderr)
        raise SystemExit(1)
    if outcome == "network":
        print("ERROR: simulated connection failure", file=sys.stderr)
        raise SystemExit(1)
    raise SystemExit(0)

if args and args[0] == "-c":
    code = args[1] if len(args) > 1 else ""
    if "compiled_with_cxx11_abi" in code:
        from types import SimpleNamespace
        event("abi-check")
        abi = os.environ.get("TREX_FAKE_TORCH_ABI", "1")
        torch = SimpleNamespace(__version__="2.7.1")
        if abi != "unavailable":
            torch.compiled_with_cxx11_abi = lambda: abi == "1"
        sys.modules["torch"] = torch
        exec(code, {"__name__": "__main__"})
    elif "TREX_TORCH_CHANNEL_SELECTOR" in code and len(args) >= 4:
        simulate_channel_selection(args[2], args[3])
    elif "TREX_TORCH_PAIR_SELECTOR" in code and len(args) >= 4:
        simulate_pair_selection(args[2], args[3])
    elif "json.load" in code and "['version']" in code:
        print("2.4.6", end="")
    elif "CUDA(?:" in code:
        print(os.environ.get("TREX_FAKE_CUDA_VERSION", ""))
    elif "from ultralytics import YOLO" in code and os.environ.get("TREX_FAKE_WARM_OUTCOME") == "failure":
        print("simulated cache warm-up failure", file=sys.stderr)
        raise SystemExit(1)
    raise SystemExit(0)

event("unhandled-python", args=args)
raise SystemExit(0)
'''


FAKE_UNAME = r'''#!/bin/sh
case "$1" in
    -m|-p) printf '%s\n' "$TREX_FAKE_MACHINE" ;;
    *) printf '%s\n' "$TREX_FAKE_SYSTEM" ;;
esac
'''


FAKE_NVIDIA_SMI_SH = r'''#!/bin/sh
if [ -z "$TREX_FAKE_CUDA_VERSION" ]; then
    echo "NVIDIA-SMI has failed because it could not communicate with the NVIDIA driver." >&2
    exit 1
fi
case "$1" in
    --query-gpu=name) printf '%s\n' "Simulated NVIDIA GPU" ;;
    *) printf '%s\n' "NVIDIA-SMI 999.0  Driver Version: 999.0  CUDA Version: $TREX_FAKE_CUDA_VERSION" ;;
esac
'''


def _write_executable(path: Path, contents: str) -> None:
    path.write_text(contents, encoding="utf-8")
    path.chmod(0o755)


def _fake_python_sitecustomize() -> str:
    return textwrap.dedent(
        f'''\
        import os
        import sys

        if os.environ.get("TREX_FAKE_PYTHON_SITE") == "1":
            sys.argv = list(sys.orig_argv)
            try:
                exec({FAKE_PYTHON!r}, {{"__name__": "__main__"}})
            except SystemExit as error:
                sys.stdout.flush()
                sys.stderr.flush()
                status = error.code if isinstance(error.code, int) else (0 if error.code is None else 1)
                os._exit(status)
        '''
    )


def _events(state: Path) -> list[dict[str, object]]:
    path = state / "events.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _install_events(state: Path) -> list[dict[str, object]]:
    return [item for item in _events(state) if item["kind"] == "install"]


def _index_events(state: Path) -> list[dict[str, object]]:
    return [item for item in _events(state) if item["kind"] == "index"]


def _load_real_resolver():
    spec = importlib.util.spec_from_file_location("trex_real_resolver", REAL_RESOLVER)
    if spec is None or spec.loader is None:
        raise AssertionError(f"could not load {REAL_RESOLVER}")
    resolver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(resolver)
    return resolver


class PostLinkProgressWiring(unittest.TestCase):
    def test_install_progress_bypasses_conda_captured_output(self) -> None:
        shell_hook = POST_LINK_SH.read_text(encoding="utf-8")
        windows_hook = POST_LINK_BAT.read_text(encoding="utf-8")

        self.assertIn("/dev/tty", shell_hook)
        self.assertIn("start_install_progress", shell_hook)
        self.assertIn("CONOUT$", windows_hook)
        self.assertIn(":install_progress_worker", windows_hook)

    def test_windows_requirement_variables_do_not_store_cmd_escape_characters(self) -> None:
        requirement_lines = [
            line
            for line in POST_LINK_BAT.read_text(encoding="utf-8").splitlines()
            if line.lstrip().casefold().startswith("set pip_args_")
        ]
        self.assertTrue(requirement_lines)
        self.assertTrue(all("^" not in line for line in requirement_lines))

    def test_windows_live_resolver_intercepts_python_exe_without_batch_shim(self) -> None:
        resolver_source = REAL_RESOLVER.read_text(encoding="utf-8")
        self.assertNotIn('fake_bin / "python.cmd"', resolver_source)
        self.assertIn('fake_bin / "sitecustomize.py"', resolver_source)

        resolver = _load_real_resolver()

        with tempfile.TemporaryDirectory(prefix="trex-windows-dispatch-") as temporary:
            fake_site = Path(temporary)
            cache = fake_site / "cache"
            cache.mkdir()
            events_path = fake_site / "events.jsonl"
            (fake_site / "sitecustomize.py").write_text(
                resolver.windows_dispatch_sitecustomize(REAL_RESOLVER),
                encoding="utf-8",
            )
            environment = os.environ.copy()
            existing_pythonpath = environment.get("PYTHONPATH")
            environment.update(
                {
                    "PYTHONPATH": str(fake_site)
                    + (os.pathsep + existing_pythonpath if existing_pythonpath else ""),
                    "TREX_REAL_PYTHON": sys.executable,
                    "TREX_RESOLVER_CACHE": str(cache),
                    "TREX_RESOLVER_CASE": "sitecustomize-test",
                    "TREX_RESOLVER_DISPATCH": "1",
                    "TREX_RESOLVER_EVENTS": str(events_path),
                }
            )

            delegated = subprocess.run(
                [sys.executable, "-X", "utf8", "-c", "print('delegated once')"],
                env=environment,
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            self.assertEqual(delegated.returncode, 0, delegated.stderr)
            self.assertEqual(delegated.stdout.strip(), "delegated once")

            pip_probe = subprocess.run(
                [sys.executable, "-X", "utf8", "-m", "pip", "--version"],
                env=environment,
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            self.assertEqual(pip_probe.returncode, 0, pip_probe.stderr)
            self.assertIn("pip ", pip_probe.stdout)

            intercepted = subprocess.run(
                [
                    sys.executable,
                    "-X",
                    "utf8",
                    "-c",
                    "import torch; print('probe was not intercepted')",
                ],
                env=environment,
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            self.assertEqual(intercepted.returncode, 0, intercepted.stderr)
            self.assertEqual(intercepted.stdout, "")

            failed = subprocess.run(
                [sys.executable, "-X", "utf8", "-c", "raise SystemExit(7)"],
                env=environment,
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            self.assertEqual(failed.returncode, 7, failed.stderr)

            sources = [
                "--index-url",
                "https://download.pytorch.org/whl/cu124",
                "--extra-index-url",
                PYPI_INDEX,
            ]
            requirements = ["torch===2.6.0+cu124", "torchvision===0.21.0+cu124"]
            cache_key = hashlib.sha256(
                json.dumps([sources, requirements]).encode()
            ).hexdigest()[:16]
            (cache / f"{cache_key}.status").write_text("0", encoding="ascii")
            (cache / f"{cache_key}.txt").write_text(
                "pre-seeded pip dry-run\n", encoding="utf-8"
            )

            pip_arguments = [
                "-X",
                "utf8",
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "--no-input",
                "--progress-bar",
                "off",
                "--no-color",
                *sources,
                *requirements,
            ]
            installed = subprocess.run(
                [sys.executable, *pip_arguments],
                env=environment,
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            self.assertEqual(installed.returncode, 0, installed.stderr)
            self.assertEqual(installed.stdout, "pre-seeded pip dry-run\n")
            events = [
                json.loads(line)
                for line in events_path.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0]["requirements"], requirements)
            self.assertEqual(events[0]["arguments"], pip_arguments)

    def test_live_resolver_accepts_os_specific_pairs_above_compatibility_floor(self) -> None:
        resolver = _load_real_resolver()
        cases = (
            ("Windows", "12.9", "cu129", "cu129", "2.8.0+cu129", "0.23.0+cu129"),
            ("Windows", "12.4", "cu124", "cu124", "2.6.0+cu124", "0.21.0+cu124"),
            ("Linux", "12.4", "cu118", "cu118", "2.7.1+cu118", "0.22.1+cu118"),
            ("Linux", "12.6", "cu126", "cu126", "2.6.0+cu126", "0.21.0+cu126"),
            ("Linux", "99.0", "cu132", "cu140", "2.14.0+cu140", "0.29.0+cu140"),
        )
        for system, cuda, minimum, selected, torch, vision in cases:
            with self.subTest(system=system, selected=selected):
                errors = resolver.compatibility_errors(
                    system=system,
                    label=cuda,
                    cuda=cuda,
                    minimum_channel=minimum,
                    selected=selected,
                    requirements=[f"torch==={torch}", f"torchvision==={vision}"],
                    packages={"torch": torch, "torchvision": vision},
                    urls={
                        "torch": f"https://download.pytorch.org/whl/{selected}/torch.whl",
                        "torchvision": f"https://download.pytorch.org/whl/{selected}/torchvision.whl",
                    },
                )
                self.assertEqual(errors, [])

    def test_live_resolver_rejects_old_abi_linux_wheels(self) -> None:
        resolver = _load_real_resolver()
        for channel in ("cu118", "cu124", "pypi"):
            with self.subTest(channel=channel):
                torch, vision = (f"2.6.0+{channel}", f"0.21.0+{channel}")
                if channel == "pypi":
                    torch, vision = "2.6.0", "0.21.0"
                errors = resolver.compatibility_errors(
                    system="Linux", label=channel, cuda="12.4",
                    minimum_channel=channel, selected=channel,
                    requirements=[f"torch==={torch}", f"torchvision==={vision}"],
                    packages={"torch": torch, "torchvision": vision},
                    urls={"torch": f"https://download.pytorch.org/whl/{channel}/torch.whl"},
                )
                self.assertTrue(any("CXX11_ABI=1" in error for error in errors))

    def test_live_resolver_flags_lost_channel_or_newer_runtime_requirement(self) -> None:
        resolver = _load_real_resolver()
        fallback_errors = resolver.compatibility_errors(
            system="Windows",
            label="12.9",
            cuda="12.9",
            minimum_channel="cu129",
            selected="pypi",
            requirements=["torch>=2.2", "torchvision>=0.17"],
            packages={"torch": "2.13.0", "torchvision": "0.28.0"},
            urls={},
        )
        self.assertTrue(any("lost the guaranteed cu129 GPU path" in error for error in fallback_errors))

        runtime_errors = resolver.compatibility_errors(
            system="Linux",
            label="12.9",
            cuda="12.9",
            minimum_channel="cu129",
            selected="cu129",
            requirements=["torch===2.13.0+cu129", "torchvision===0.28.0+cu129"],
            packages={
                "torch": "2.13.0+cu129",
                "torchvision": "0.28.0+cu129",
                "nvidia-cuda-runtime": "13.0.96",
            },
            urls={
                "torch": "https://download.pytorch.org/whl/cu129/torch.whl",
                "torchvision": "https://download.pytorch.org/whl/cu129/torchvision.whl",
            },
        )
        self.assertTrue(any("newer than the simulated driver's CUDA 12.9" in error for error in runtime_errors))


class PostLinkSimulationMixin:
    def assert_explicit_sources(self, events: list[dict[str, object]]) -> None:
        self.assertTrue(events, "the simulation did not record a pip operation")
        for event in events:
            sources = dict(event["sources"])
            self.assertIn(sources["PIP_CONFIG_FILE"].casefold(), {"/dev/null", "nul"})
            self.assertEqual(sources["PIP_INDEX_URL"], "")
            self.assertEqual(sources["PIP_EXTRA_INDEX_URL"], "")
            self.assertEqual(sources["PIP_FIND_LINKS"], "")

    def assert_safe_installs(
        self,
        installs: list[dict[str, object]],
        *,
        conda_numpy: bool,
        conda_opencv: bool,
    ) -> None:
        self.assertEqual(len(installs), 1, "post-link must perform exactly one installation")
        for install in installs:
            arguments = list(install["args"])
            self.assertEqual(
                install["constraint"],
                "numpy==2.4.6" if conda_numpy else "",
            )
            self.assertNotIn("--no-deps", arguments)
            self.assertNotIn("--force-reinstall", arguments)
            self.assertNotIn("uninstall", arguments)
            self.assertEqual(arguments.count("--index-url"), 1)
            self.assertTrue(any(str(value).startswith("torch") for value in arguments))
            self.assertTrue(any(str(value).startswith("torchvision") for value in arguments))
            for requirement in (
                "torchmetrics",
                "tqdm",
                "ultralytics>=8.4.52,<9",
                "rfdetr==1.13.2",
                "dill",
                "scikit-learn",
                "timm",
                "git+https://github.com/ultralytics/CLIP.git",
            ):
                self.assertIn(requirement, arguments)
            if conda_numpy:
                self.assertNotIn("numpy>=1.26,<3", arguments)
            else:
                self.assertIn("numpy>=1.26,<3", arguments)
            if conda_opencv:
                self.assertNotIn("opencv-python>=4.6,<5", arguments)
            else:
                self.assertIn("opencv-python>=4.6,<5", arguments)
            pytorch_extra_indexes = [
                arguments[position + 1]
                for position, value in enumerate(arguments[:-1])
                if value == "--extra-index-url"
                and urlsplit(str(arguments[position + 1])).hostname == "download.pytorch.org"
            ]
            self.assertEqual(pytorch_extra_indexes, [])


@unittest.skipIf(os.name == "nt", "Unix post-link simulation")
class UnixPostLinkSimulation(PostLinkSimulationMixin, unittest.TestCase):
    def run_scenario(
        self,
        *,
        system: str,
        machine: str,
        cuda: str = "",
        outcomes: tuple[str, ...] = ("success",),
        conda_numpy: bool = True,
        conda_opencv: bool = True,
        warm_outcome: str = "success",
        index_outcome: str = "success",
        root_outcome: str = "success",
        discovered_channels: tuple[str, ...] = (),
        unavailable_channels: tuple[str, ...] = (),
        expect_installs: bool = True,
        verify_progress_bypass: bool = False,
        torch_abi: str = "1",
        expected_status: int = 0,
        cuda_pair: str = "",
    ) -> tuple[list[dict[str, object]], str]:
        with tempfile.TemporaryDirectory(prefix="trex-post-link-") as temporary:
            root = Path(temporary)
            fake_bin = root / "bin"
            state = root / "state"
            prefix = root / "prefix"
            fake_bin.mkdir()
            state.mkdir()
            (prefix / "conda-meta").mkdir(parents=True)
            if conda_numpy:
                (prefix / "conda-meta" / "numpy-2.4.6-simulated.json").write_text(
                    '{"version":"2.4.6"}', encoding="utf-8"
                )
            if conda_opencv:
                (prefix / "conda-meta" / "py-opencv-4.12-simulated.json").write_text(
                    "{}", encoding="utf-8"
                )
            driver = root / "fake_python.py"
            _write_executable(driver, FAKE_PYTHON)
            _write_executable(
                fake_bin / "python",
                "#!/bin/sh\nexec "
                + shlex.quote(sys.executable)
                + " "
                + shlex.quote(str(driver))
                + ' "$@"\n',
            )
            _write_executable(fake_bin / "uname", FAKE_UNAME)
            _write_executable(fake_bin / "nvidia-smi", FAKE_NVIDIA_SMI_SH)

            environment = os.environ.copy()
            environment.pop("GITHUB_WORKSPACE", None)
            environment.update(
                {
                    "PATH": str(fake_bin) + os.pathsep + environment["PATH"],
                    "PREFIX": str(prefix),
                    "TMPDIR": str(root),
                    "TREX_FAKE_STATE": str(state),
                    "TREX_FAKE_SYSTEM": system,
                    "TREX_FAKE_MACHINE": machine,
                    "TREX_FAKE_CUDA_VERSION": cuda,
                    "TREX_FAKE_INSTALL_OUTCOMES": ",".join(outcomes),
                    "TREX_FAKE_WARM_OUTCOME": warm_outcome,
                    "TREX_FAKE_TORCH_ABI": torch_abi,
                    "TREX_FAKE_CUDA_PAIR": cuda_pair,
                    "TREX_FAKE_INDEX_OUTCOME": index_outcome,
                    "TREX_FAKE_ROOT_OUTCOME": root_outcome,
                    "TREX_FAKE_DISCOVERED_CHANNELS": ",".join(discovered_channels),
                    "TREX_FAKE_UNAVAILABLE_CHANNELS": ",".join(unavailable_channels),
                    "TREX_FAKE_EMIT_INSTALL_OUTPUT": "1" if verify_progress_bypass else "0",
                    "TREX_POST_LINK_OUTPUT": (
                        str(prefix / ".messages.txt") if verify_progress_bypass else "stdout"
                    ),
                    "PIP_CONFIG_FILE": str(root / "ambient-pip.conf"),
                    "PIP_INDEX_URL": AMBIENT_INDEX,
                    "PIP_EXTRA_INDEX_URL": AMBIENT_INDEX,
                    "PIP_FIND_LINKS": AMBIENT_INDEX,
                }
            )
            result = subprocess.run(
                ["bash", str(POST_LINK_SH)],
                cwd=REPOSITORY,
                env=environment,
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            output = result.stdout + result.stderr
            sys.stdout.write(result.stdout)
            sys.stderr.write(result.stderr)
            self.assertEqual(result.returncode, expected_status, output)
            if verify_progress_bypass:
                post_link_log = (prefix / ".messages.txt").read_text(encoding="utf-8")
                self.assertIn("[fake-pip] resolver output captured by Conda", post_link_log)
                if expected_status == 0:
                    self.assertNotIn("[fake-pip] resolver output captured by Conda", output)
                else:
                    self.assertIn("[fake-pip] resolver output captured by Conda", output)
                self.assertIn("[post-link] Installing Python ML packages", output)
                self.assertIn("[post-link] Installing Python ML packages finished", output)
                self.assertEqual(list(root.glob("trex_post_link_progress.*")), [])
            installs = _install_events(state)
            pip_events = _index_events(state) + installs
            if expect_installs and not installs:
                self.fail(output)
            if expect_installs:
                self.assert_safe_installs(
                    installs,
                    conda_numpy=conda_numpy,
                    conda_opencv=conda_opencv,
                )
                self.assert_explicit_sources(pip_events)
            else:
                self.assertEqual(installs, [])
            abi_checks = [item for item in _events(state) if item["kind"] == "abi-check"]
            if system != "Linux" or not installs or installs[0]["outcome"] != "success":
                self.assertEqual(abi_checks, [])
            else:
                self.assertEqual(len(abi_checks), 1)
            return installs, output

    def test_linux_requires_installed_torch_cxx11_abi(self) -> None:
        _, output = self.run_scenario(system="Linux", machine="x86_64")
        self.assertIn("CXX11_ABI=1", output)

    def test_linux_accepts_torch_26_cuda126_new_abi_wheel(self) -> None:
        installs, _ = self.run_scenario(
            system="Linux", machine="x86_64", cuda="12.6", cuda_pair="2.6.0|0.21.0",
        )
        self.assertIn("torch===2.6.0+cu126", installs[0]["args"])

    def test_linux_warns_on_unverified_abi_and_continues(self) -> None:
        for abi in ("0", "unavailable"):
            with self.subTest(abi=abi):
                _, output = self.run_scenario(
                    system="Linux", machine="x86_64", torch_abi=abi,
                )
                self.assertIn("WARNING: Could not verify PyTorch CXX11_ABI=1", output)
                self.assertIn("Warming the Ultralytics", output)
                self.assertIn("installation remains successful", output)

    def test_install_progress_bypasses_captured_pip_output(self) -> None:
        self.run_scenario(
            system="Linux",
            machine="x86_64",
            cuda="12.4",
            verify_progress_bypass=True,
        )

    def test_non_cuda_platforms_use_unqualified_pypi(self) -> None:
        cases = (
            ("Darwin", "arm64", "13.2", PYPI_INDEX),
            ("Darwin", "x86_64", "13.2", PYPI_INDEX),
            ("Linux", "aarch64", "13.2", PYPI_INDEX),
            ("Linux", "arm64", "13.2", PYPI_INDEX),
            ("FreeBSD", "amd64", "13.2", PYPI_INDEX),
        )
        for system, machine, cuda, expected_index in cases:
            with self.subTest(system=system, machine=machine):
                installs, _ = self.run_scenario(system=system, machine=machine, cuda=cuda)
                self.assertEqual([item["index"] for item in installs], [expected_index])
                self.assertFalse(any("+cu" in str(value) for value in installs[0]["args"]))
                self.assertIn("torch>=2.7" if system == "Linux" else "torch>=2.2", installs[0]["args"])
                self.assertIn("torchvision>=0.22" if system == "Linux" else "torchvision>=0.17", installs[0]["args"])

    def test_linux_without_a_usable_nvidia_driver_uses_pypi(self) -> None:
        installs, output = self.run_scenario(system="Linux", machine="x86_64")
        self.assertEqual([item["index"] for item in installs], [PYPI_INDEX])
        self.assertEqual(installs[0]["channel_discovery_count"], 0)
        self.assertIn("No usable NVIDIA driver detected", output)

    def test_resolution_failure_is_not_retried(self) -> None:
        installs, output = self.run_scenario(
            system="Linux",
            machine="x86_64",
            outcomes=("resolution",),
        )
        self.assertEqual([item["index"] for item in installs], [PYPI_INDEX])
        self.assertIn("torch>=2.7", installs[0]["args"])
        self.assertIn("torchvision>=0.22", installs[0]["args"])
        self.assertIn("no retry was attempted", output)

    def test_linux_selects_exactly_one_compatible_cuda_index(self) -> None:
        cases = {
            "11.7": PYPI_INDEX,
            "11.8": "https://download.pytorch.org/whl/cu118",
            "12.0": "https://download.pytorch.org/whl/cu118",
            "12.1": "https://download.pytorch.org/whl/cu118",
            "12.2": "https://download.pytorch.org/whl/cu118",
            "12.4": "https://download.pytorch.org/whl/cu118",
            "12.6": "https://download.pytorch.org/whl/cu126",
            "12.8": "https://download.pytorch.org/whl/cu128",
            "12.9": "https://download.pytorch.org/whl/cu129",
            "13.0": "https://download.pytorch.org/whl/cu130",
            "13.2": "https://download.pytorch.org/whl/cu132",
            "13.3": "https://download.pytorch.org/whl/cu132",
        }
        for cuda, expected_index in cases.items():
            with self.subTest(cuda=cuda):
                installs, _ = self.run_scenario(system="Linux", machine="x86_64", cuda=cuda)
                self.assertEqual([item["index"] for item in installs], [expected_index])
                if "/cu" in expected_index:
                    flavor = expected_index.rsplit("/", 1)[-1]
                    self.assertIn(f"torch===2.7.1+{flavor}", installs[0]["args"])
                    self.assertIn(f"torchvision===0.22.1+{flavor}", installs[0]["args"])
                    self.assertFalse(installs[0]["driver_warning"])
                else:
                    self.assertEqual(installs[0]["channel_discovery_count"], 0)

    def test_future_driver_selects_newest_discovered_channel(self) -> None:
        installs, _ = self.run_scenario(
            system="Linux",
            machine="x86_64",
            cuda="99.0",
            discovered_channels=("cu135", "cu140", "cu140-full"),
        )
        self.assertEqual(installs[0]["index"], "https://download.pytorch.org/whl/cu140")
        self.assertIn("torch===2.7.1+cu140", installs[0]["args"])

    def test_unavailable_newest_channel_uses_next_compatible_channel(self) -> None:
        installs, output = self.run_scenario(
            system="Linux",
            machine="x86_64",
            cuda="13.3",
            unavailable_channels=("cu132",),
        )
        self.assertEqual(installs[0]["index"], "https://download.pytorch.org/whl/cu130")
        self.assertIn("checking older compatible CUDA channels", output)

    def test_all_compatible_cuda_channels_unavailable_falls_back_to_pypi(self) -> None:
        installs, output = self.run_scenario(
            system="Linux",
            machine="x86_64",
            cuda="12.4",
            unavailable_channels=("cu124", "cu121", "cu118"),
        )
        self.assertEqual(installs[0]["index"], PYPI_INDEX)
        self.assertIn("torch>=2.7", installs[0]["args"])
        self.assertIn("No compatible CUDA channel", output)

    def test_root_discovery_failure_keeps_known_channels(self) -> None:
        for outcome in ("missing", "malformed"):
            with self.subTest(outcome=outcome):
                installs, _ = self.run_scenario(
                    system="Linux",
                    machine="x86_64",
                    cuda="12.4",
                    root_outcome=outcome,
                )
                self.assertEqual(installs[0]["index"], "https://download.pytorch.org/whl/cu118")
                self.assertEqual(installs[0]["channel_discovery_count"], 1)

    def test_cuda_metadata_failure_falls_back_to_one_unqualified_pypi_install(self) -> None:
        for outcome in ("missing", "malformed"):
            with self.subTest(outcome=outcome):
                installs, output = self.run_scenario(
                    system="Linux",
                    machine="x86_64",
                    cuda="12.4",
                    index_outcome=outcome,
                )
                self.assertEqual([item["index"] for item in installs], [PYPI_INDEX])
                self.assertIn("torch>=2.7", installs[0]["args"])
                self.assertIn("torchvision>=0.22", installs[0]["args"])
                self.assertIn("No compatible CUDA channel", output)

    def test_failed_cuda_install_is_not_retried_or_downgraded(self) -> None:
        installs, output = self.run_scenario(
            system="Linux",
            machine="x86_64",
            cuda="12.4",
            outcomes=("network",),
        )
        self.assertEqual(
            [item["index"] for item in installs],
            ["https://download.pytorch.org/whl/cu118"],
        )
        self.assertIn("no retry was attempted", output)

    def test_pip_owns_and_solves_numpy_when_conda_does_not(self) -> None:
        installs, output = self.run_scenario(
            system="Linux",
            machine="x86_64",
            conda_numpy=False,
        )
        self.assertEqual([item["index"] for item in installs], [PYPI_INDEX])
        self.assertEqual(installs[0]["constraint"], "")
        self.assertIn("numpy>=1.26,<3", installs[0]["args"])
        self.assertIn("Conda does not own NumPy", output)

    def test_buildall_uses_one_pip_opencv_provider(self) -> None:
        installs, output = self.run_scenario(
            system="Linux",
            machine="x86_64",
            conda_opencv=False,
        )
        self.assertIn("opencv-python>=4.6,<5", installs[0]["args"])
        self.assertIn("non-minimal profile", output)

    def test_yolo_cache_warm_failure_is_warning_only(self) -> None:
        installs, output = self.run_scenario(
            system="Darwin",
            machine="arm64",
            warm_outcome="failure",
        )
        self.assertEqual(len(installs), 1)
        self.assertIn("WARNING: YOLO runtime warm-up failed", output)
        self.assertNotIn("TRex PYTHON ML SETUP IS INCOMPLETE", output)

@unittest.skipUnless(os.name == "nt", "native Windows batch simulation")
class WindowsPostLinkSimulation(PostLinkSimulationMixin, unittest.TestCase):
    def run_scenario(
        self,
        *,
        cuda: str = "",
        outcomes: tuple[str, ...] = ("success",),
        conda_numpy: bool = True,
        conda_opencv: bool = True,
        warm_outcome: str = "success",
        index_outcome: str = "success",
        root_outcome: str = "success",
        discovered_channels: tuple[str, ...] = (),
        unavailable_channels: tuple[str, ...] = (),
        expect_installs: bool = True,
        verify_progress_capture: bool = False,
    ) -> tuple[list[dict[str, object]], str]:
        with tempfile.TemporaryDirectory(prefix="trex-post-link-") as temporary:
            root = Path(temporary)
            fake_bin = root / "bin"
            state = root / "state"
            prefix = root / "prefix"
            fake_bin.mkdir()
            state.mkdir()
            (prefix / "conda-meta").mkdir(parents=True)
            if conda_numpy:
                (prefix / "conda-meta" / "numpy-2.4.6-simulated.json").write_text(
                    '{"version":"2.4.6"}', encoding="utf-8"
                )
            if conda_opencv:
                (prefix / "conda-meta" / "py-opencv-4.12-simulated.json").write_text(
                    "{}", encoding="utf-8"
                )

            fake_site = root / "fake-site"
            fake_site.mkdir()
            (fake_site / "sitecustomize.py").write_text(
                _fake_python_sitecustomize(),
                encoding="utf-8",
            )
            if cuda:
                (fake_bin / "nvidia-smi.cmd").write_text(
                    textwrap.dedent(
                        """\
                        @echo off
                        if "%~1"=="--query-gpu=name" (
                          echo Simulated NVIDIA GPU
                          exit /b 0
                        )
                        echo NVIDIA-SMI 999.0  Driver Version: 999.0  CUDA Version: %TREX_FAKE_CUDA_VERSION%
                        """
                    ).replace("\n", "\r\n"),
                    encoding="utf-8",
                )

            system32 = Path(os.environ["SystemRoot"]) / "System32"
            environment = os.environ.copy()
            environment.pop("GITHUB_WORKSPACE", None)
            environment.update(
                {
                    "PATH": os.pathsep.join((str(fake_bin), str(Path(sys.executable).parent), str(system32))),
                    "PYTHONPATH": str(fake_site),
                    "PREFIX": str(prefix),
                    "TEMP": str(root),
                    "TMP": str(root),
                    "TREX_FAKE_PYTHON_SITE": "1",
                    "TREX_FAKE_STATE": str(state),
                    "TREX_FAKE_CUDA_VERSION": cuda,
                    "TREX_FAKE_INSTALL_OUTCOMES": ",".join(outcomes),
                    "TREX_FAKE_WARM_OUTCOME": warm_outcome,
                    "TREX_FAKE_INDEX_OUTCOME": index_outcome,
                    "TREX_FAKE_ROOT_OUTCOME": root_outcome,
                    "TREX_FAKE_DISCOVERED_CHANNELS": ",".join(discovered_channels),
                    "TREX_FAKE_UNAVAILABLE_CHANNELS": ",".join(unavailable_channels),
                    "TREX_FAKE_EMIT_INSTALL_OUTPUT": "1" if verify_progress_capture else "0",
                    "TREX_POST_LINK_OUTPUT": (
                        str(prefix / ".messages.txt") if verify_progress_capture else "stdout"
                    ),
                    "PIP_CONFIG_FILE": str(root / "ambient-pip.ini"),
                    "PIP_INDEX_URL": AMBIENT_INDEX,
                    "PIP_EXTRA_INDEX_URL": AMBIENT_INDEX,
                    "PIP_FIND_LINKS": AMBIENT_INDEX,
                }
            )
            result = subprocess.run(
                [os.environ.get("COMSPEC", str(system32 / "cmd.exe")), "/d", "/c", str(POST_LINK_BAT)],
                cwd=REPOSITORY,
                env=environment,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            output = result.stdout + result.stderr
            sys.stdout.write(result.stdout)
            sys.stderr.write(result.stderr)
            self.assertEqual(result.returncode, 0, output)
            if verify_progress_capture:
                post_link_log = (prefix / ".messages.txt").read_text(encoding="utf-8")
                self.assertIn("[fake-pip] resolver output captured by Conda", post_link_log)
                self.assertNotIn("[fake-pip] resolver output captured by Conda", output)
                self.assertIn("[post-link] Downloading torch-2.7.1-win_amd64.whl (50%)", post_link_log)
                self.assertIn("[post-link] Downloading torch-2.7.1-win_amd64.whl (100%)", post_link_log)
                self.assertIn("Installing collected packages: torchvision, torch", post_link_log)
                self.assertEqual(list(root.glob("trex_post_link_progress_*")), [])
            installs = _install_events(state)
            pip_events = _index_events(state) + installs
            if expect_installs and not installs:
                self.fail(output)
            if expect_installs:
                self.assert_safe_installs(
                    installs,
                    conda_numpy=conda_numpy,
                    conda_opencv=conda_opencv,
                )
                self.assert_explicit_sources(pip_events)
            else:
                self.assertEqual(installs, [])
            return installs, output

    def test_windows_progress_preserves_captured_pip_output(self) -> None:
        self.run_scenario(cuda="12.4", verify_progress_capture=True)

    def test_windows_without_nvidia_uses_pypi(self) -> None:
        installs, _ = self.run_scenario()
        self.assertEqual([item["index"] for item in installs], [PYPI_INDEX])

    def test_windows_resolution_failure_is_not_retried(self) -> None:
        installs, output = self.run_scenario(outcomes=("resolution",))
        self.assertEqual([item["index"] for item in installs], [PYPI_INDEX])
        self.assertIn("no retry was attempted", output)

    def test_windows_selects_exactly_one_compatible_cuda_index(self) -> None:
        cases = {
            "11.7": PYPI_INDEX,
            "11.8": "https://download.pytorch.org/whl/cu118",
            "12.0": "https://download.pytorch.org/whl/cu118",
            "12.1": "https://download.pytorch.org/whl/cu121",
            "12.2": "https://download.pytorch.org/whl/cu121",
            "12.4": "https://download.pytorch.org/whl/cu124",
            "12.6": "https://download.pytorch.org/whl/cu126",
            "12.8": "https://download.pytorch.org/whl/cu128",
            "12.9": "https://download.pytorch.org/whl/cu129",
            "13.0": "https://download.pytorch.org/whl/cu130",
            "13.2": "https://download.pytorch.org/whl/cu132",
            "13.3": "https://download.pytorch.org/whl/cu132",
        }
        for cuda, expected_index in cases.items():
            with self.subTest(cuda=cuda):
                installs, _ = self.run_scenario(cuda=cuda)
                self.assertEqual([item["index"] for item in installs], [expected_index])
                if "/cu" in expected_index:
                    flavor = expected_index.rsplit("/", 1)[-1]
                    self.assertIn(f"torch===2.7.1+{flavor}", installs[0]["args"])
                    self.assertIn(f"torchvision===0.22.1+{flavor}", installs[0]["args"])
                    self.assertFalse(installs[0]["driver_warning"])
                else:
                    self.assertEqual(installs[0]["channel_discovery_count"], 0)

    def test_windows_future_driver_selects_newest_discovered_channel(self) -> None:
        installs, _ = self.run_scenario(
            cuda="99.0",
            discovered_channels=("cu135", "cu140", "cu140-full"),
        )
        self.assertEqual(installs[0]["index"], "https://download.pytorch.org/whl/cu140")

    def test_windows_unavailable_newest_channel_uses_older_channel(self) -> None:
        installs, _ = self.run_scenario(cuda="13.3", unavailable_channels=("cu132",))
        self.assertEqual(installs[0]["index"], "https://download.pytorch.org/whl/cu130")

    def test_windows_all_cuda_channels_unavailable_falls_back(self) -> None:
        installs, output = self.run_scenario(
            cuda="12.4",
            unavailable_channels=("cu124", "cu121", "cu118"),
        )
        self.assertEqual(installs[0]["index"], PYPI_INDEX)
        self.assertIn("No compatible CUDA channel", output)

    def test_windows_root_discovery_failure_keeps_known_channels(self) -> None:
        installs, _ = self.run_scenario(cuda="12.4", root_outcome="missing")
        self.assertEqual(installs[0]["index"], "https://download.pytorch.org/whl/cu124")
        self.assertEqual(installs[0]["channel_discovery_count"], 1)

    def test_windows_cuda_metadata_failure_falls_back_to_pypi(self) -> None:
        for outcome in ("missing", "malformed"):
            with self.subTest(outcome=outcome):
                installs, output = self.run_scenario(cuda="12.4", index_outcome=outcome)
                self.assertEqual([item["index"] for item in installs], [PYPI_INDEX])
                self.assertIn("torch>=2.2", installs[0]["args"])
                self.assertIn("torchvision>=0.17", installs[0]["args"])
                self.assertIn("No compatible CUDA channel", output)

    def test_windows_failed_cuda_install_is_not_retried(self) -> None:
        installs, output = self.run_scenario(cuda="12.4", outcomes=("network",))
        self.assertEqual(
            [item["index"] for item in installs],
            ["https://download.pytorch.org/whl/cu124"],
        )
        self.assertIn("no retry was attempted", output)

    def test_windows_pip_owns_numpy_when_conda_does_not(self) -> None:
        installs, _ = self.run_scenario(conda_numpy=False)
        self.assertEqual(installs[0]["constraint"], "")
        self.assertIn("numpy>=1.26,<3", installs[0]["args"])

    def test_windows_buildall_uses_one_pip_opencv_provider(self) -> None:
        installs, output = self.run_scenario(conda_opencv=False)
        self.assertIn("opencv-python>=4.6,<5", installs[0]["args"])
        self.assertIn("non-minimal profile", output)

    def test_windows_yolo_cache_warm_failure_is_warning_only(self) -> None:
        installs, output = self.run_scenario(warm_outcome="failure")
        self.assertEqual(len(installs), 1)
        self.assertIn("WARNING: YOLO runtime warm-up failed", output)
        self.assertNotIn("TRex PYTHON ML SETUP IS INCOMPLETE", output)

    def test_windows_total_failure_warns_but_returns_success(self) -> None:
        installs, output = self.run_scenario(
            cuda="12.4",
            outcomes=("network",),
        )
        self.assertEqual(
            [item["index"] for item in installs],
            ["https://download.pytorch.org/whl/cu124"],
        )
        self.assertIn("WARNING: TRex PYTHON ML SETUP IS INCOMPLETE", output)


if __name__ == "__main__":
    unittest.main(verbosity=2)
