"""Normal-Python client for an isolated Isaac Sim worker process."""

from __future__ import annotations

import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import threading
import time
from typing import Any, Mapping

from .config import IsaacBackendConfig
from .protocol import (
    IsaacProtocolError,
    IsaacRemoteError,
    PROTOCOL_NAME,
    make_request,
    receive_message,
    send_message,
    validate_envelope,
)


def _free_local_port(host: str) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as candidate:
        candidate.bind((host, 0))
        return int(candidate.getsockname()[1])


class IsaacProcessClient:
    """Launch and own one local Isaac worker, then issue serialized commands."""

    def __init__(self, config: IsaacBackendConfig):
        config.validate()
        self.config = config
        self.host = config.host
        self.port = config.port or _free_local_port(config.host)
        self._token = secrets.token_hex(24)
        self._request_id = 0
        self._lock = threading.Lock()
        self._connection: socket.socket | None = None
        self._process: subprocess.Popen[str] | None = None
        self._stdout_handle = None
        self._stderr_handle = None

    @property
    def process(self) -> subprocess.Popen[str] | None:
        return self._process

    @property
    def is_running(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def start(self) -> None:
        if self._connection is not None:
            return
        output = self.config.resolved_log_dir
        output.mkdir(parents=True, exist_ok=True)
        self._stdout_handle = (output / "isaac-worker.stdout.log").open(
            "w", encoding="utf-8", buffering=1
        )
        self._stderr_handle = (output / "isaac-worker.stderr.log").open(
            "w", encoding="utf-8", buffering=1
        )
        worker = Path(__file__).with_name("runtime_worker.py").resolve()
        runtime_config = output / "runtime-config.json"
        runtime_config.write_text(
            json.dumps(self.config.to_worker_payload(), indent=2), encoding="utf-8"
        )
        command = [
            str(self.config.python_path), str(worker),
            "--host", self.host, "--port", str(self.port),
            "--token", self._token, "--config", str(runtime_config),
        ]
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        self._process = subprocess.Popen(
            command,
            cwd=str(self.config.root_path),
            stdout=self._stdout_handle,
            stderr=self._stderr_handle,
            text=True,
            creationflags=creationflags,
        )
        deadline = time.monotonic() + self.config.startup_timeout_seconds
        last_error: Exception | None = None
        while time.monotonic() < deadline:
            return_code = self._process.poll()
            if return_code is not None:
                self._close_logs()
                raise RuntimeError(
                    f"Isaac worker exited during startup with code {return_code}; "
                    f"see {output / 'isaac-worker.stderr.log'}"
                )
            try:
                connection = socket.create_connection((self.host, self.port), timeout=1.0)
                connection.settimeout(self.config.request_timeout_seconds)
                self._connection = connection
                result = self.request("hello", {"token": self._token})
                if result.get("protocol") != PROTOCOL_NAME:
                    raise IsaacProtocolError("Isaac worker hello returned the wrong protocol")
                return
            except (ConnectionError, OSError, EOFError, IsaacProtocolError) as error:
                last_error = error
                if self._connection is not None:
                    self._connection.close()
                    self._connection = None
                time.sleep(0.2)
        self.close(force=True)
        raise TimeoutError(f"Isaac worker did not start on {self.host}:{self.port}: {last_error}")

    def request(self, command: str, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
        if self._connection is None:
            raise RuntimeError("Isaac worker is not connected")
        with self._lock:
            self._request_id += 1
            request_id = self._request_id
            send_message(self._connection, make_request(request_id, command, payload or {}))
            response = receive_message(self._connection)
            validate_envelope(response)
            if int(response.get("id", -1)) != request_id:
                raise IsaacProtocolError(
                    f"response id mismatch: expected {request_id}, got {response.get('id')!r}"
                )
            if not response.get("ok", False):
                error = response.get("error") or {}
                raise IsaacRemoteError(
                    str(error.get("message", "Isaac command failed")),
                    error_type=str(error.get("type", "RuntimeError")),
                    traceback=str(error.get("traceback", "")),
                )
            result = response.get("result") or {}
            if not isinstance(result, dict):
                raise IsaacProtocolError("Isaac response result must be an object")
            return result

    def close(self, *, force: bool = False) -> None:
        connection, process = self._connection, self._process
        self._connection = None
        self._process = None
        if connection is not None:
            if not force:
                try:
                    with self._lock:
                        self._request_id += 1
                        send_message(
                            connection, make_request(self._request_id, "shutdown", {})
                        )
                        receive_message(connection)
                except Exception:
                    pass
            try:
                connection.close()
            except OSError:
                pass
        if process is not None:
            try:
                process.wait(timeout=20.0)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=10.0)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5.0)
        self._close_logs()

    def _close_logs(self) -> None:
        for attribute in ("_stdout_handle", "_stderr_handle"):
            handle = getattr(self, attribute)
            if handle is not None:
                handle.close()
                setattr(self, attribute, None)

    def __enter__(self) -> "IsaacProcessClient":
        self.start()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()
