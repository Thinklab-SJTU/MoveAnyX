"""Validate source and crop identity before reusing a retarget cache."""
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import math
import os
import shutil
from tempfile import TemporaryDirectory


@lru_cache(maxsize=32)
def _digest(path,size,mtime):
    result=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b''):result.update(chunk)
    return result.hexdigest()


def _hash(path):
    path=Path(path);stat=path.stat()
    return _digest(str(path.resolve()),stat.st_size,stat.st_mtime_ns)


def validate_cached_action(conversion,config):
    metadata=json.loads((Path(config.sample)/'metadata.json').read_text(encoding='utf-8'))
    expected=dict(start_seconds=float(config.start_seconds),seconds=float(config.seconds),
        input_sha256=_hash(Path(config.sample)/'motion_actor.bvh'),mesh_sha256=_hash(config.mesh),
        model_sha256=_hash(config.model),object_track_sha256=_hash(Path(config.sample)/metadata['objects'][0]['trajectory_path']))
    mismatched=[]
    for key,value in expected.items():
        observed=conversion.get(key)
        if isinstance(value,float):
            equal=isinstance(observed,(float,int)) and math.isfinite(observed) and abs(observed-value)<=1e-6
        else:equal=observed==value
        if not equal:mismatched.append(key)
    if conversion.get('metadata',{}).get('motion_id')!=metadata['motion_id']:mismatched.append('motion_id')
    if mismatched:
        raise ValueError('Cached HiPHI source/crop differs in '+', '.join(mismatched)+
                         '; preserve this cache and choose a fresh cache_dir')
    return expected


def replay_variant(replay: Path, manifest: dict) -> Path:
    """Publish a phase-specific manifest beside the immutable source replay."""
    payload = json.dumps(manifest, separators=(",", ":"))
    key = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    target = replay.with_name(f"{replay.name}_phases_{key[:16]}")
    if not target.is_dir():
        def link_or_copy(source, destination):
            try:
                os.link(source, destination)
            except OSError:
                shutil.copy2(source, destination)

        def skip_source_manifest(directory, entries):
            return {"g1_replay.json"} if Path(directory) == replay else set()

        with TemporaryDirectory(prefix=".hiphi-phases-", dir=replay.parent) as directory:
            staging = Path(directory) / "replay"
            shutil.copytree(replay, staging, copy_function=link_or_copy, ignore=skip_source_manifest)
            (staging / "g1_replay.json").write_text(payload, encoding="utf-8")
            try:
                staging.rename(target)
            except OSError:
                if not target.is_dir():
                    raise
    if (target / "g1_replay.json").read_text(encoding="utf-8") != payload:
        raise ValueError(f"Derived HiPHI replay manifest differs: {target}")
    return target
