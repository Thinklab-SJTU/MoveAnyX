"""Adapter for ETH Zurich's ``hoi-retarget`` contact retargeter.

The solver has a large, tightly pinned scientific stack.  MoveAnyX runs it
in a separate Python process instead of importing it into an Unreal/SPEAR
process.  This also lets a project point at a dedicated conda environment.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Callable, Mapping, Sequence

from .base import (
    ObjectTrack,
    RetargetBackend,
    RetargetBackendUnavailable,
    RetargetRequest,
    RetargetResult,
    RetargetStage,
    RetargetStatus,
)


CommandRunner = Callable[..., subprocess.CompletedProcess[str]]

_SUPPORTED_SOURCE_FORMATS = frozenset(
    {
        "intermimic-pt",
        "cari4d-pth",
        "hoi-retarget-input",
        "smplx-hoi-npz",
    }
)
_MANIFEST_SCHEMA = 1


@dataclass(frozen=True)
class HoiRetargetConfig:
    """Runtime location and default arguments for :class:`HoiRetargetBackend`."""

    repository_path: Path | None = None
    python_executable: Path = Path(sys.executable)
    assets_path: Path | None = None
    dependency_paths: Sequence[Path] = ()
    wsl_distribution: str | None = None
    wsl_python_executable: str = "python"
    timeout_seconds: float | None = None
    record_video: bool = False
    headless: bool = True
    extra_environment: Mapping[str, str] | None = None

    @classmethod
    def from_environment(cls) -> "HoiRetargetConfig":
        """Build configuration from the optional MoveAnyX environment."""

        repo = os.environ.get("MOVEANYX_HOI_RETARGET_ROOT")
        python = os.environ.get("MOVEANYX_HOI_RETARGET_PYTHON")
        assets = os.environ.get("HOI_RETARGET_ASSETS")
        dependency_path = os.environ.get("MOVEANYX_HOI_RETARGET_PYTHONPATH", "")
        wsl_distribution = os.environ.get("MOVEANYX_HOI_RETARGET_WSL_DISTRO")
        wsl_python = os.environ.get("MOVEANYX_HOI_RETARGET_WSL_PYTHON", "python")
        return cls(
            repository_path=Path(repo) if repo else None,
            python_executable=Path(python) if python else Path(sys.executable),
            assets_path=Path(assets) if assets else None,
            dependency_paths=tuple(
                Path(entry) for entry in dependency_path.split(os.pathsep) if entry
            ),
            wsl_distribution=wsl_distribution or None,
            wsl_python_executable=wsl_python,
        )


def _fingerprint_file(path: Path) -> Mapping[str, object]:
    """Return a cheap but safe cache fingerprint for an input artifact."""

    resolved = path.expanduser().resolve()
    stat = resolved.stat()
    digest = hashlib.sha256()
    with resolved.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return {
        "path": str(resolved),
        "size": stat.st_size,
        "sha256": digest.hexdigest(),
    }


def _json_value(value: object) -> object:
    if isinstance(value, Path):
        return str(value.expanduser().resolve())
    if isinstance(value, Mapping):
        return {str(k): _json_value(v) for k, v in sorted(value.items(), key=lambda x: str(x[0]))}
    if isinstance(value, (tuple, list)):
        return [_json_value(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise TypeError(f"retarget option {value!r} is not JSON serialisable")


class HoiRetargetBackend(RetargetBackend):
    """Run the upstream contact-centric retargeting pipeline.

    Besides the upstream InterMimic/OMOMO and CARI4D inputs, MoveAnyX uses
    a native SMPL-X plus object trajectory container.  The native worker keeps
    the project's coordinate convention and injects explicit contact windows.
    """

    def __init__(
        self,
        config: HoiRetargetConfig | None = None,
        *,
        command_runner: CommandRunner = subprocess.run,
    ) -> None:
        self.config = config or HoiRetargetConfig.from_environment()
        self._run = command_runner

    @property
    def name(self) -> str:
        return "hoi-retarget"

    def supports(self, request: RetargetRequest) -> bool:
        return request.source.format.lower() in _SUPPORTED_SOURCE_FORMATS

    def _repository_path(self) -> Path | None:
        if self.config.repository_path is not None:
            return self.config.repository_path.expanduser().resolve()
        # Source checkout default used by this repository; callers installed as
        # a package should set MOVEANYX_HOI_RETARGET_ROOT instead.
        candidate = Path(__file__).resolve().parents[2] / "references" / "hoi-retarget"
        return candidate if candidate.is_dir() else None

    def _environment(self) -> dict[str, str]:
        env = dict(os.environ)
        repo = self._repository_path()
        moveanyx_root = Path(__file__).resolve().parents[2]
        python_paths = [
            str(path.expanduser().resolve()) for path in self.config.dependency_paths
        ]
        python_paths.append(str(moveanyx_root))
        if repo is not None:
            python_paths.insert(0, str(repo))
        old_pythonpath = env.get("PYTHONPATH")
        if old_pythonpath:
            python_paths.append(old_pythonpath)
        env["PYTHONPATH"] = os.pathsep.join(python_paths)
        assets = self.config.assets_path
        if assets is None and repo is not None:
            assets = repo / "assets"
        if assets is not None:
            env["HOI_RETARGET_ASSETS"] = str(assets.expanduser().resolve())
        if self.config.extra_environment:
            env.update({str(k): str(v) for k, v in self.config.extra_environment.items()})
        return env

    @property
    def _uses_wsl(self) -> bool:
        return self.config.wsl_distribution is not None

    @staticmethod
    def _windows_path_to_wsl(path: Path) -> str:
        """Translate a resolved drive path using WSL's default automount layout."""

        resolved = path.expanduser().resolve()
        drive = resolved.drive
        if len(drive) != 2 or drive[1] != ":":
            raise ValueError(f"WSL execution requires a Windows drive path, got {resolved}")
        relative = resolved.relative_to(drive + "\\").as_posix()
        return f"/mnt/{drive[0].lower()}/{relative}"

    def _solver_path(self, path: Path) -> str:
        resolved = path.expanduser().resolve()
        return self._windows_path_to_wsl(resolved) if self._uses_wsl else str(resolved)

    def _wsl_prefix(self, request_sidecar: Path) -> list[str]:
        if not self._uses_wsl:
            return []
        assert self.config.wsl_distribution is not None
        repo = self._repository_path()
        moveanyx_root = Path(__file__).resolve().parents[2]
        python_paths = [
            self._windows_path_to_wsl(path) for path in self.config.dependency_paths
        ]
        if repo is not None:
            python_paths.insert(0, self._windows_path_to_wsl(repo))
        python_paths.append(self._windows_path_to_wsl(moveanyx_root))
        assets = self.config.assets_path
        if assets is None and repo is not None:
            assets = repo / "assets"
        environment = [
            "PYTHONPATH=" + ":".join(python_paths),
            "MOVEANYX_RETARGET_REQUEST=" + self._windows_path_to_wsl(request_sidecar),
        ]
        if assets is not None:
            environment.append(
                "HOI_RETARGET_ASSETS=" + self._windows_path_to_wsl(assets)
            )
        return [
            str(Path(shutil.which("wsl.exe") or "wsl.exe")),
            "--distribution",
            self.config.wsl_distribution,
            "--exec",
            "env",
            *environment,
            self.config.wsl_python_executable,
        ]

    def _validate_runtime(self) -> None:
        if self._uses_wsl:
            if shutil.which("wsl.exe") is None:
                raise RetargetBackendUnavailable(
                    "WSL execution was requested but wsl.exe is unavailable"
                )
            if not self.config.wsl_python_executable.strip():
                raise RetargetBackendUnavailable("WSL solver Python cannot be empty")
            return
        python = self.config.python_executable.expanduser()
        if not python.is_file():
            raise RetargetBackendUnavailable(
                f"hoi-retarget Python executable does not exist: {python}. "
                "Set MOVEANYX_HOI_RETARGET_PYTHON to its conda Python."
            )
        repo = self._repository_path()
        if repo is not None and not (repo / "hoi_retarget" / "cli.py").is_file():
            raise RetargetBackendUnavailable(
                f"invalid hoi-retarget checkout (missing hoi_retarget/cli.py): {repo}"
            )

    def _request_record(self, request: RetargetRequest) -> dict[str, object]:
        source_path = request.source.path.expanduser().resolve()
        objects = []
        for obj in request.objects:
            objects.append(
                {
                    "name": obj.name,
                    "mesh": _fingerprint_file(obj.mesh_path),
                    "trajectory": _fingerprint_file(obj.trajectory_path),
                    "trajectory_format": obj.trajectory_format,
                    "scale": obj.scale,
                    "metadata": _json_value(obj.metadata),
                }
            )
        backend_source: dict[str, object] = {}
        repo = self._repository_path()
        if repo is not None:
            backend_source["repository"] = str(repo)
            for relative in (
                "hoi_retarget/cli.py",
                "hoi_retarget/config.py",
                "hoi_retarget/retargeting/source_data.py",
            ):
                path = repo / relative
                if path.is_file():
                    backend_source[relative] = _fingerprint_file(path)
        for relative in ("_hoi_retarget_worker.py", "source.py"):
            path = Path(__file__).with_name(relative)
            backend_source["moveanyx/retarget/" + relative] = _fingerprint_file(path)
        return {
            "schema": _MANIFEST_SCHEMA,
            "backend": self.name,
            "backend_source": backend_source,
            "source": {
                "file": _fingerprint_file(source_path),
                "format": request.source.format,
                "fps": request.source.fps,
                "start_frame": request.source.start_frame,
                "end_frame": request.source.end_frame,
                "metadata": _json_value(request.source.metadata),
            },
            "target": request.target,
            "stage": request.stage.value,
            "objects": objects,
            "contacts": [
                {
                    "object_name": c.object_name,
                    "human_link": c.human_link,
                    "target_link": c.target_link,
                    "start_frame": c.start_frame,
                    "end_frame": c.end_frame,
                    "weight": c.weight,
                }
                for c in request.contacts
            ],
            "options": _json_value(request.options),
        }

    @staticmethod
    def _cache_key(record: Mapping[str, object]) -> str:
        encoded = json.dumps(record, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    @staticmethod
    def _write_json_atomic(path: Path, payload: Mapping[str, object]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=path.parent, delete=False, suffix=".tmp"
        ) as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            temporary = Path(handle.name)
        temporary.replace(path)

    def _command(
        self,
        request: RetargetRequest,
        object_track: ObjectTrack,
        request_sidecar: Path,
    ) -> list[str]:
        module = (
            "moveanyx.retarget._hoi_retarget_worker"
            if request.source.format.lower() == "smplx-hoi-npz"
            else "hoi_retarget.cli"
        )
        python_command = (
            self._wsl_prefix(request_sidecar)
            if self._uses_wsl
            else [str(self.config.python_executable.expanduser().resolve())]
        )
        cmd = [
            *python_command,
            "-m",
            module,
            "--input_file",
            self._solver_path(request.source.path),
            "--out_dir",
            self._solver_path(request.output_dir),
            "--robot",
            request.target,
            "--mode",
            request.stage.value,
            "--object_model_path",
            self._solver_path(object_track.mesh_path),
            "--no-record_video" if not self.config.record_video else "--record_video",
            "--headless" if self.config.headless else "--no-headless",
        ]
        # ObjectTrack.scale is part of the backend-independent contract.  An
        # explicit backend option may override it for augmentation sweeps.
        if "object_scale" not in request.options and object_track.scale is not None:
            cmd.extend(["--object_scale", str(object_track.scale)])
        if request.source.fps is not None:
            cmd.extend(["--tgt_fps", str(round(request.source.fps))])

        supported_options = {
            "gender": "--gender",
            "object_scale": "--object_scale",
            "scale_object_trajectory": "--scale_object_trajectory",
            "object_traj_smooth_window": "--object_traj_smooth_window",
            "window_size": "--window_size",
            "overlap": "--overlap",
        }
        unknown = sorted(set(request.options) - set(supported_options))
        if unknown:
            raise ValueError("unsupported hoi-retarget options: " + ", ".join(unknown))
        for key, flag in supported_options.items():
            if key not in request.options:
                continue
            value = request.options[key]
            if isinstance(value, bool):
                cmd.append(flag if value else "--no-" + flag.removeprefix("--"))
            else:
                cmd.extend([flag, str(value)])
        return cmd

    def retarget(self, request: RetargetRequest) -> RetargetResult:
        request.validate()
        if not self.supports(request):
            raise ValueError(f"unsupported hoi-retarget source format: {request.source.format}")
        if len(request.objects) != 1:
            raise ValueError("hoi-retarget currently requires exactly one object track")
        if request.source.format.lower() == "smplx-hoi-npz":
            if request.stage is RetargetStage.CONTACT and not request.contacts:
                raise ValueError(
                    "native SMPL-X contact retargeting requires explicit contact intervals"
                )
            if any(contact.target_link is not None for contact in request.contacts):
                raise ValueError(
                    "hoi-retarget maps source contacts through its robot profile; "
                    "explicit target_link overrides are not supported"
                )
            if any(contact.weight != 1.0 for contact in request.contacts):
                raise ValueError("hoi-retarget currently supports only contact weight 1.0")
        self._validate_runtime()

        source_path = request.source.path.expanduser().resolve()
        obj = request.objects[0]
        for label, path in (
            ("motion source", source_path),
            ("object mesh", obj.mesh_path.expanduser().resolve()),
            ("object trajectory", obj.trajectory_path.expanduser().resolve()),
        ):
            if not path.is_file():
                raise FileNotFoundError(f"{label} does not exist: {path}")

        output_dir = request.output_dir.expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = output_dir / "walkanywhere_retarget_manifest.json"
        log_path = output_dir / "hoi_retarget.log"
        final_name = "contact_window.pkl" if request.stage is RetargetStage.CONTACT else "kinematic_window.pkl"
        motion_path = output_dir / final_name
        record = self._request_record(request)
        cache_key = self._cache_key(record)

        if request.cache and manifest_path.is_file() and motion_path.is_file():
            try:
                existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                existing = {}
            if existing.get("cache_key") == cache_key and existing.get("status") == "completed":
                cached_artifacts = {
                    str(name): Path(path)
                    for name, path in dict(existing.get("artifacts", {})).items()
                    if Path(path).is_file()
                }
                return RetargetResult(
                    backend=self.name,
                    target=request.target,
                    stage=request.stage,
                    status=RetargetStatus.CACHED,
                    output_dir=output_dir,
                    motion_path=motion_path,
                    manifest_path=manifest_path,
                    artifacts=cached_artifacts or {"log": log_path},
                    diagnostics={"cache_key": cache_key},
                )

        request_sidecar = output_dir / "walkanywhere_retarget_request.json"
        self._write_json_atomic(
            request_sidecar,
            {
                "source_format": request.source.format,
                "contacts": record["contacts"],
            },
        )
        command = self._command(request, obj, request_sidecar)
        pending_manifest = {
            **record,
            "cache_key": cache_key,
            "status": "running",
            # The executable is useful provenance; environment values are not
            # recorded because they may contain credentials.
            "command": command,
        }
        self._write_json_atomic(manifest_path, pending_manifest)
        try:
            process_environment = self._environment()
            if not self._uses_wsl:
                process_environment["MOVEANYX_RETARGET_REQUEST"] = str(request_sidecar)
            completed = self._run(
                command,
                cwd=str(self._repository_path() or Path.cwd()),
                env=process_environment,
                text=True,
                encoding="utf-8",
                errors="replace",
                capture_output=True,
                timeout=self.config.timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            self._write_json_atomic(
                manifest_path,
                {**pending_manifest, "status": "failed", "failure": "timeout"},
            )
            raise TimeoutError(
                f"hoi-retarget exceeded the {self.config.timeout_seconds}s timeout"
            ) from exc
        except OSError as exc:
            self._write_json_atomic(
                manifest_path,
                {**pending_manifest, "status": "failed", "failure": type(exc).__name__},
            )
            raise RetargetBackendUnavailable(
                f"could not start hoi-retarget with {self.config.python_executable}: {exc}"
            ) from exc

        stdout = completed.stdout or ""
        stderr = completed.stderr or ""
        log_path.write_text(
            "$ " + subprocess.list2cmdline(command) + "\n\n" + stdout + ("\n[stderr]\n" + stderr if stderr else ""),
            encoding="utf-8",
        )
        if completed.returncode != 0:
            self._write_json_atomic(
                manifest_path,
                {**pending_manifest, "status": "failed", "returncode": completed.returncode},
            )
            tail = (stderr or stdout)[-2000:]
            missing = re.search(r"No module named ['\"]([^'\"]+)['\"]", tail)
            if missing:
                package = missing.group(1)
                raise RetargetBackendUnavailable(
                    f"hoi-retarget solver Python is missing {package!r}; see {log_path}. "
                    "Use the upstream Linux conda environment (Pinocchio and CasADi "
                    "from conda-forge), then set MOVEANYX_HOI_RETARGET_PYTHON."
                )
            if "SMPL-X body models not found" in tail:
                raise RetargetBackendUnavailable(
                    f"hoi-retarget cannot find the licensed SMPL-X body models; see {log_path}. "
                    "Set HOI_RETARGET_ASSETS to an assets tree containing "
                    "body_models/smplx/SMPLX_NEUTRAL.npz."
                )
            raise RuntimeError(
                f"hoi-retarget failed with exit code {completed.returncode}; "
                f"see {log_path}\n{tail}"
            )
        if not motion_path.is_file():
            self._write_json_atomic(
                manifest_path,
                {
                    **pending_manifest,
                    "status": "failed",
                    "returncode": completed.returncode,
                    "failure": "missing-output",
                },
            )
            raise RuntimeError(
                f"hoi-retarget exited successfully but did not produce {motion_path}; see {log_path}"
            )

        artifacts: dict[str, Path] = {"log": log_path, "request": request_sidecar}
        kinematic = output_dir / "kinematic_window.pkl"
        if kinematic.is_file():
            artifacts["kinematic"] = kinematic
        contact = output_dir / "contact_window.pkl"
        if contact.is_file():
            artifacts["contact"] = contact
        final_manifest = {
            **pending_manifest,
            "status": "completed",
            "returncode": completed.returncode,
            "artifacts": {name: str(path) for name, path in artifacts.items()},
            "motion_path": str(motion_path),
        }
        self._write_json_atomic(manifest_path, final_manifest)
        return RetargetResult(
            backend=self.name,
            target=request.target,
            stage=request.stage,
            status=RetargetStatus.COMPLETED,
            output_dir=output_dir,
            motion_path=motion_path,
            manifest_path=manifest_path,
            artifacts=artifacts,
            diagnostics={"cache_key": cache_key, "returncode": completed.returncode},
        )
