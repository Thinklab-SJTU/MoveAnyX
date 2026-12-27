"""Check/apply the tracked HOI mesh-sensor patch to an existing SPEAR checkout.

python tools/apply_spear_sensor_patch.py --spear-root "<SPEAR-checkout>" --check-only
python tools/apply_spear_sensor_patch.py --spear-root "<SPEAR-checkout>"

No clone, checkout, reset, commit or push. A conflicting checkout fails before
writing; an already-applied patch is a successful no-op. Rebuild UE afterward.
"""
import argparse
from pathlib import Path
import subprocess
import json
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spear-root', type=Path, required=True)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    root = args.spear_root.resolve()
    patch = Path(__file__).resolve().parent/'spear_patches/hoi_mesh_sensors.patch'
    if not (root/'.git').exists() or not patch.is_file():
        parser.error('Need an existing SPEAR Git checkout and the bundled patch')
    delta = patch.with_name('sensor_surface_queries.patch')
    precision = patch.with_name('sensor_numeric_precision.patch')
    upgrades = (delta,precision)
    manifests = [json.loads(p.with_suffix('.json').read_text()) for p in (patch,*upgrades)]
    paths = sorted({f['path'] for manifest in manifests for f in manifest['files']})
    originals = {rel:(root/rel).read_bytes() for rel in paths}
    # Simulate both the legacy and current upgrade on a disposable file copy.
    # A conflict anywhere leaves ALL user's files unchanged. No Git reset/index.
    with tempfile.TemporaryDirectory(prefix='spear-sensor-preflight-') as directory:
        scratch=Path(directory)
        for rel,data in originals.items():
            dest=scratch/rel;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(data)
        def run(p,*flags):
            return subprocess.run(['git','apply',*flags,str(p)],cwd=scratch,capture_output=True,text=True)
        def require(p,*flags):
            r=run(p,*flags)
            if r.returncode:
                raise RuntimeError('Patch conflicts; no checkout files changed.\n'+r.stderr)
        # Strip only OUR delta in the disposable copy to recognize a legacy
        # base patch even when delta edits overlap its reverse-check context.
        for upgrade in reversed(upgrades):
            if run(upgrade,'--reverse','--check').returncode==0:require(upgrade,'--reverse')
        if run(patch,'--reverse','--check').returncode!=0:
            require(patch,'--check');require(patch)
        for upgrade in upgrades:require(upgrade,'--check');require(upgrade)
        normalized=lambda data:data.replace(b'\r\n',b'\n')
        changed={rel:(scratch/rel).read_bytes() for rel in paths
                 if normalized((scratch/rel).read_bytes())!=normalized(originals[rel])}
        if not changed:
            print('All three SPEAR sensor patches are already applied; no files changed.');return
        if args.check_only:
            print(f'All three patches preflight passed; {len(changed)} files would change.');return
        if any((root/rel).read_bytes()!=data for rel,data in originals.items()):
            raise RuntimeError('Checkout changed during preflight; refusing to overwrite concurrent edits')
        for rel,data in changed.items():(root/rel).write_bytes(data)
    print('Applied SPEAR sensor patches. Rebuild UE 5.8 before capture.')


if __name__ == '__main__':
    main()
