"""Run TWIST2 ONNX inference outside Isaac Kit's Python process.

Isaac Sim 6.0 ships its own Python runtime. Loading the system Python 3.11
onnxruntime extension inside that process can bind the wrong python311.dll.
This small JSON-lines sidecar keeps the two runtimes isolated.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, type=Path)
    return parser.parse_args()


def _reply(**payload) -> None:
    sys.stdout.write(json.dumps(payload, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def main() -> int:
    args = _arguments()
    model = args.model.expanduser().resolve()
    if not model.is_file():
        raise FileNotFoundError(model)
    session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    inputs = session.get_inputs()
    outputs = session.get_outputs()
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError("TWIST2 ONNX must have exactly one input and one output")
    input_name = inputs[0].name
    output_name = outputs[0].name
    probe = session.run(
        [output_name], {input_name: np.zeros((1, 1432), dtype=np.float32)},
    )[0]
    if np.asarray(probe).shape != (1, 29):
        raise ValueError(f"TWIST2 ONNX output must be (1,29), got {np.asarray(probe).shape}")

    for line in sys.stdin:
        try:
            request = json.loads(line)
            command = request.get("command")
            if command == "hello":
                _reply(ok=True, input_size=1432, output_size=29, model=str(model))
            elif command == "infer":
                observation = np.asarray(request["observation"], dtype=np.float32).reshape(1, 1432)
                action = np.asarray(
                    session.run([output_name], {input_name: observation})[0],
                    dtype=np.float32,
                ).reshape(29)
                if not np.isfinite(action).all():
                    raise RuntimeError("TWIST2 ONNX produced non-finite actions")
                _reply(ok=True, action=action.tolist())
            elif command == "shutdown":
                _reply(ok=True, shutdown=True)
                return 0
            else:
                raise KeyError(f"unknown sidecar command: {command}")
        except Exception as error:
            _reply(ok=False, error_type=type(error).__name__, error=str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
