"""Length-prefixed Isaac RPC with optional lossless binary sensor attachments.

Ordinary messages keep the original version-1 JSON wire representation.
Only an explicit ``data_bytes`` sensor array uses the WAB1 attachment format;
its dtype, shape, receipt and all other metadata remain JSON.
"""

from __future__ import annotations

import json
import socket
import struct
from typing import Any, Mapping


PROTOCOL_NAME = "walkanywhere-isaac"
PROTOCOL_VERSION = 1
MAX_MESSAGE_BYTES = 64 * 1024 * 1024
_HEADER = struct.Struct("!I")
_BINARY_MAGIC = b"WAB1"


class IsaacProtocolError(RuntimeError):
    pass


class IsaacRemoteError(RuntimeError):
    def __init__(self, message: str, *, error_type: str = "RuntimeError", traceback: str = ""):
        super().__init__(message)
        self.error_type = error_type
        self.remote_traceback = traceback


def _recv_exact(connection: socket.socket, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining:
        chunk = connection.recv(remaining)
        if not chunk:
            raise EOFError("Isaac runtime closed the connection")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _binary_parts(value: Mapping[str, Any]):
    result = value.get("result")
    arrays = result.get("arrays") if isinstance(result, Mapping) else None
    if not isinstance(arrays, Mapping):
        return None
    if not any(isinstance(a, Mapping) and "data_bytes" in a for a in arrays.values()):
        return None
    encoded_arrays = {}
    blobs = []
    offset = 0
    for channel, array in arrays.items():
        if not isinstance(array, Mapping) or "data_bytes" not in array:
            encoded_arrays[channel] = array
            continue
        if "data_base64" in array or "data_binary" in array:
            raise IsaacProtocolError("sensor array has conflicting transport encodings")
        data = array["data_bytes"]
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise IsaacProtocolError("binary sensor data must be a byte buffer")
        view = memoryview(data)
        if not view.c_contiguous:
            raise IsaacProtocolError("binary sensor buffer must be contiguous")
        view = view.cast("B")
        encoded = {k: v for k, v in array.items() if k != "data_bytes"}
        encoded["data_binary"] = {"offset": offset, "length": len(view)}
        encoded_arrays[channel] = encoded
        blobs.append(view)
        offset += len(view)
        if offset > MAX_MESSAGE_BYTES:
            raise IsaacProtocolError("binary sensor arrays exceed message size limit")
    envelope = dict(value)
    envelope["result"] = {**result, "arrays": encoded_arrays}
    header = json.dumps(envelope, separators=(",", ":"), allow_nan=False).encode("utf-8")
    prefix = _BINARY_MAGIC + _HEADER.pack(len(header)) + header
    size = len(prefix) + offset
    if size > MAX_MESSAGE_BYTES:
        raise IsaacProtocolError(f"message is too large: {size} bytes")
    return size, prefix, blobs


def send_message(connection: socket.socket, value: Mapping[str, Any]) -> None:
    binary = _binary_parts(value)
    if binary is not None:
        size, prefix, blobs = binary
        connection.sendall(_HEADER.pack(size) + prefix)
        for blob in blobs:
            connection.sendall(blob)
        return
    payload = json.dumps(value, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if len(payload) > MAX_MESSAGE_BYTES:
        raise IsaacProtocolError(f"message is too large: {len(payload)} bytes")
    connection.sendall(_HEADER.pack(len(payload)) + payload)


def _decode_binary(payload: bytes) -> dict[str, Any]:
    prefix_size = len(_BINARY_MAGIC) + _HEADER.size
    if len(payload) < prefix_size:
        raise IsaacProtocolError("truncated binary sensor header")
    (header_size,) = _HEADER.unpack_from(payload, len(_BINARY_MAGIC))
    if header_size <= 0 or prefix_size + header_size > len(payload):
        raise IsaacProtocolError("invalid binary sensor header size")
    try:
        value = json.loads(payload[prefix_size:prefix_size + header_size].decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as error:
        raise IsaacProtocolError("invalid binary sensor JSON header") from error
    if not isinstance(value, dict):
        raise IsaacProtocolError("protocol payload must be a JSON object")
    result = value.get("result")
    arrays = result.get("arrays") if isinstance(result, dict) else None
    if not isinstance(arrays, dict):
        raise IsaacProtocolError("binary message has no sensor arrays")
    data = memoryview(payload)[prefix_size + header_size:]
    offset = 0
    count = 0
    for array in arrays.values():
        if not isinstance(array, dict) or "data_binary" not in array:
            continue
        if "data_base64" in array or "data_bytes" in array:
            raise IsaacProtocolError("sensor array has conflicting transport encodings")
        descriptor = array.pop("data_binary")
        if not isinstance(descriptor, dict) or set(descriptor) != {"offset", "length"}:
            raise IsaacProtocolError("invalid binary sensor descriptor")
        start, size = descriptor["offset"], descriptor["length"]
        if type(start) is not int or type(size) is not int or start != offset or size < 0 or size > len(data) - offset:
            raise IsaacProtocolError("invalid binary sensor attachment range")
        array["data_bytes"] = data[offset:offset + size]
        offset += size
        count += 1
    if count == 0 or offset != len(data):
        raise IsaacProtocolError("binary sensor attachments do not cover payload exactly")
    return value


def receive_message(connection: socket.socket) -> dict[str, Any]:
    (size,) = _HEADER.unpack(_recv_exact(connection, _HEADER.size))
    if size <= 0 or size > MAX_MESSAGE_BYTES:
        raise IsaacProtocolError(f"invalid message size: {size}")
    payload = _recv_exact(connection, size)
    if payload.startswith(_BINARY_MAGIC):
        return _decode_binary(payload)
    value = json.loads(payload.decode("utf-8"))
    if not isinstance(value, dict):
        raise IsaacProtocolError("protocol payload must be a JSON object")
    return value


def make_request(request_id: int, command: str, payload: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "protocol": PROTOCOL_NAME,
        "version": PROTOCOL_VERSION,
        "id": int(request_id),
        "command": str(command),
        "payload": dict(payload),
    }


def validate_envelope(value: Mapping[str, Any]) -> None:
    if value.get("protocol") != PROTOCOL_NAME:
        raise IsaacProtocolError(f"unexpected protocol: {value.get('protocol')!r}")
    if int(value.get("version", -1)) != PROTOCOL_VERSION:
        raise IsaacProtocolError(
            f"protocol version mismatch: expected {PROTOCOL_VERSION}, got {value.get('version')!r}"
        )
