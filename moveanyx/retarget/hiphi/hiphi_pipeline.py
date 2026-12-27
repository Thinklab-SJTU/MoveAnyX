"""Default HiPHI -> fitted SMPL-X -> contact-optimized G1 pipeline.

Heavy scientific dependencies remain lazy imports, but orchestration and all
coordinate/contact contracts are owned by :mod:`moveanyx.retarget`.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
import pickle
import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np
from moveanyx.retarget.hiphi import hiphi_source as h
from moveanyx.retarget.hiphi.hiphi_fit import fit_source


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def library_revision() -> str | None:
    """Return the checkout revision when available without requiring Git."""
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[3],
            capture_output=True, text=True, check=True,
        )
        return completed.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


@dataclass(frozen=True)
class HiphiRetargetConfig:
    sample: Path
    mesh: Path
    model: Path
    output: Path
    start_seconds: float = 6.0
    seconds: float = 6.0
    stage: str = "convert"
    iterations: int = 120
    resume_fit: Path | None = None

    def validate(self) -> None:
        for label, path in (("sample", self.sample), ("mesh", self.mesh), ("model", self.model)):
            resolved = Path(path).expanduser().resolve()
            if label == "sample" and not resolved.is_dir():
                raise FileNotFoundError(resolved)
            if label != "sample" and not resolved.is_file():
                raise FileNotFoundError(resolved)
        if self.stage not in {"fit", "convert"}:
            raise ValueError("stage must be 'fit' or 'convert'")
        if self.start_seconds < 0 or self.seconds <= 0 or self.iterations < 1:
            raise ValueError("invalid HiPHI time range or iteration count")


@dataclass(frozen=True)
class HiphiRetargetResult:
    output: Path
    report: dict

    @property
    def contact_replay(self) -> Path:
        return self.output / "contact"


@dataclass(frozen=True)
class HiphiRetargetExecutor:
    """Run the pipeline locally or in the configured Linux solver runtime."""

    wsl_distribution: str | None = None
    wsl_python: str = "/opt/hoi-retarget/bin/python"
    hoi_retarget_root: str | Path | None = None
    assets_path: str | Path | None = None

    @classmethod
    def from_environment(cls) -> "HiphiRetargetExecutor":
        root = os.environ.get("MOVEANYX_HOI_RETARGET_ROOT")
        assets = os.environ.get("HOI_RETARGET_ASSETS")
        return cls(
            wsl_distribution=(
                os.environ.get("MOVEANYX_HIPHI_WSL_DISTRO")
                or os.environ.get("MOVEANYX_HOI_RETARGET_WSL_DISTRO")
            ),
            wsl_python=os.environ.get(
                "MOVEANYX_HOI_RETARGET_WSL_PYTHON", "/opt/hoi-retarget/bin/python"
            ),
            hoi_retarget_root=root,
            assets_path=assets,
        )

    @staticmethod
    def _wsl_path(path: Path) -> str:
        resolved = path.expanduser().resolve()
        drive = resolved.drive.rstrip(":").lower()
        if not drive:
            raise ValueError(f"WSL execution requires an absolute Windows drive path: {resolved}")
        suffix = resolved.as_posix().split(":", 1)[1].lstrip("/")
        return f"/mnt/{drive}/{suffix}"

    def run(self, config: HiphiRetargetConfig) -> HiphiRetargetResult:
        config.validate()
        output = Path(config.output).expanduser().resolve()
        if output.exists():
            raise FileExistsError(output)
        wsl = shutil.which("wsl.exe") if self.wsl_distribution else None
        if self.wsl_distribution and wsl is None:
            raise RuntimeError("WSL execution requested but wsl.exe is unavailable")
        framework_root = Path(__file__).resolve().parents[3]
        if wsl is not None:
            solver_path = self._wsl_path
            def dependency_path(value):
                raw = str(value).replace("\\", "/")
                return raw if raw.startswith("/") and not raw.startswith("//") else solver_path(Path(value))
            environment = None
            roots = [solver_path(framework_root)]
            if self.hoi_retarget_root is not None:
                roots.append(dependency_path(self.hoi_retarget_root))
            command = [wsl, "--distribution", self.wsl_distribution, "--exec", "env",
                       "PYTHONPATH=" + ":".join(roots)]
            if self.assets_path is not None:
                command.append("HOI_RETARGET_ASSETS=" + dependency_path(self.assets_path))
            elif self.hoi_retarget_root is not None:
                command.append("HOI_RETARGET_ASSETS=" + roots[-1].rstrip("/") + "/assets")
            if os.getenv("MOVEANYX_RETARGET_ASSETS"):
                command.append("MOVEANYX_RETARGET_ASSETS=" + dependency_path(os.environ["MOVEANYX_RETARGET_ASSETS"]))
            command.append(self.wsl_python)
        else:
            def solver_path(path):
                return str(path.expanduser().resolve())

            environment = os.environ.copy()
            if self.hoi_retarget_root is not None:
                solver_root = Path(self.hoi_retarget_root).expanduser().resolve()
                python_path = environment.get("PYTHONPATH")
                environment["PYTHONPATH"] = os.pathsep.join(filter(None, (str(solver_root), python_path)))
                environment["HOI_RETARGET_ASSETS"] = str(solver_root / "assets")
            if self.assets_path is not None:
                environment["HOI_RETARGET_ASSETS"] = solver_path(Path(self.assets_path))
            command = [sys.executable]
        command += [
            "-m", "moveanyx.retarget.hiphi.hiphi_pipeline",
            "--sample", solver_path(Path(config.sample)),
            "--mesh", solver_path(Path(config.mesh)),
            "--model", solver_path(Path(config.model)),
            "--output", solver_path(output),
            "--start-seconds", str(config.start_seconds),
            "--seconds", str(config.seconds),
            "--stage", config.stage,
            "--iterations", str(config.iterations),
        ]
        if config.resume_fit is not None:
            command.extend(("--resume-fit", solver_path(Path(config.resume_fit))))
        completed = subprocess.run(
            command, capture_output=True, text=True, encoding="utf-8",
            errors="replace", check=False, cwd=framework_root, env=environment,
        )
        log = output.with_suffix(".log")
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(
            "$ " + subprocess.list2cmdline(command) + "\n\n" +
            (completed.stdout or "") +
            ("\n[stderr]\n" + completed.stderr if completed.stderr else ""),
            encoding="utf-8",
        )
        if completed.returncode:
            raise RuntimeError(
                f"HiPHI solver exited with code {completed.returncode}; see {log}"
            )
        report_path = Path(config.output).expanduser().resolve() / "conversion.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        return HiphiRetargetResult(Path(config.output).expanduser().resolve(), report)


def validate_solver_windows(windows):
    if not windows or any(w.get('status')!='solved' for w in windows):
        raise ValueError('Contact optimization contains unsolved windows; cannot accept/export as completed')

def retarget_hiphi_action(config: HiphiRetargetConfig) -> HiphiRetargetResult:
    """Run the authoritative pipeline and return its engine replay directory."""
    return HiphiRetargetExecutor.from_environment().run(config)


def _run_hiphi_worker(config: HiphiRetargetConfig) -> HiphiRetargetResult:
    from scipy.spatial.transform import Rotation
    config.validate()
    args = config
    root=Path(args.output).expanduser().resolve(); root.mkdir(parents=True,exist_ok=False)
    import torch
    torch.set_num_threads(4)
    report=dict(passed=False,source_adaptation_passed=False,conversion_passed=False,integration_passed=False,
                contact_quality_passed=False,motion_quality_passed=False,stage='source')
    def save(): (root/'conversion.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
    save()
    try:
        import importlib.metadata
        dependencies = ('numpy', 'scipy', 'torch', 'smplx', 'trimesh')
        if args.stage == 'convert':
            dependencies += ('mujoco', 'pin', 'casadi')
        report['versions'] = {name: importlib.metadata.version(name) for name in dependencies}
        report['implementation_sha256']={p.name:sha256(p) for p in Path(__file__).parent.glob('hiphi_*.py')}
        meta,motion,track=h.read_package(args.sample); vertices,faces=h.read_object_mesh(args.mesh)
        object_id = str(meta['objects'][0]['object_id'])
        if Path(args.mesh).stem != object_id:
            raise ValueError(
                f'Object mesh does not match HiPHI metadata: '
                f'{Path(args.mesh).stem!r} != {object_id!r}')
        old_times=np.arange(motion['frames'])*motion['frame_time']; times=h.sample_times(motion['frames'],motion['frame_time'],args.start_seconds,args.seconds)
        # Slerp over the entire multi-minute HiPHI recording for every joint is
        # needlessly expensive.  Cubic-free position interpolation and Slerp
        # only depend on the two neighbouring source samples, so crop one
        # bracketing frame on either side without changing the sampled clip.
        dt=motion['frame_time']
        lo=max(0,int(np.floor(times[0]/dt))-1)
        hi=min(motion['frames'],int(np.ceil(times[-1]/dt))+2)
        source_times=old_times[lo:hi]
        positions,rotations=h.world_motion(motion,slice(lo,hi))
        op,oq=h.read_object_track(track,motion['frames'],motion['frame_time'])
        names=[j['name'] for j in motion['joints']]; sampled=np.empty((len(times),len(names),3)); sampled_rot=np.empty((len(times),len(names),3,3))
        for j in range(len(names)):
            sampled[:,j],q=h.resample_poses(positions[:,j],Rotation.from_matrix(rotations[:,j]).as_quat(),source_times,times)
            sampled_rot[:,j]=Rotation.from_quat(q).as_matrix()
        op,oq=h.resample_poses(op[lo:hi],oq[lo:hi],source_times,times)
        report.update(metadata=meta,frames=len(times),fps=30.,source_fps=1/motion['frame_time'],source_time_seconds=times.tolist(),
                      start_seconds=args.start_seconds,seconds=args.seconds,input_sha256=sha256(Path(args.sample)/'motion_actor.bvh'),
                      object_track_sha256=sha256(track),mesh_sha256=sha256(args.mesh),model_sha256=sha256(args.model),
                      source_floor_shift_m=0.,hand_policy='Fit all 30 finger joints and hand directions; no flat-hand substitution',
                      library_commit=library_revision())
        np.savez_compressed(root/'source_sampled.npz',positions=sampled,rotations=sampled_rot,joint_names=names,
                            object_pos=op,object_quat_xyzw=oq,time_seconds=times,object_vertices=vertices,object_faces=faces)
        print('Fitting real HiPHI human joints',flush=True)
        if args.resume_fit:
            import shutil,torch,smplx
            from moveanyx.retarget.hiphi.hiphi_fit import fit_quality,validate_cached_vertices,joint_mapping
            from smplx.joint_names import JOINT_NAMES
            prior=Path(args.resume_fit); previous=json.loads((prior/'conversion.json').read_text())
            for key in ('input_sha256','model_sha256','mesh_sha256','object_track_sha256','start_seconds','seconds'):
                if report[key]!=previous[key]: raise ValueError('Cached fit input mismatch: '+key)
            for filename in ('smplx_fitted.npz','fit_errors.npz','source_vertices.npy'): shutil.copy2(prior/filename,root/filename)
            parameters=dict(np.load(root/'smplx_fitted.npz')); mesh=np.load(root/'source_vertices.npy')
            body=smplx.create(args.model,'smplx',gender='neutral',use_pca=False,flat_hand_mean=True,ext='npz',num_betas=10)
            n=len(times)
            with torch.no_grad():
                out=body(betas=torch.tensor(parameters['betas']).reshape(1,-1),global_orient=torch.tensor(parameters['root_orient']),
                         body_pose=torch.tensor(parameters['pose_body']),transl=torch.tensor(parameters['trans']),
                         left_hand_pose=torch.tensor(parameters['left_hand_pose']),right_hand_pose=torch.tensor(parameters['right_hand_pose']),
                         jaw_pose=torch.zeros(n,3),leye_pose=torch.zeros(n,3),reye_pose=torch.zeros(n,3),expression=torch.zeros(n,body.num_expression_coeffs),return_full_pose=True)
            validate_cached_vertices(mesh,out.vertices.numpy())
            mapping=joint_mapping(names); keys=list(mapping); ids=[JOINT_NAMES.index(k) for k in keys]
            source_ids=[names.index(mapping[k]) for k in keys]
            errors=np.linalg.norm(out.joints[:,ids].numpy()-sampled[:,source_ids],axis=-1)
            fit=fit_quality(errors,keys)
            np.savez_compressed(root/'fit_errors.npz',joint_names=keys,errors_m=errors,
                                source_positions=sampled[:,source_ids],fitted_positions=out.joints[:,ids].numpy())
            report.update(fit_reused=str(prior),fit_cache_geometry_verified=True)
        else:
            body,out,parameters,mesh,fit=fit_source(args.model,sampled,sampled_rot,names,root,args.iterations)
        from moveanyx.retarget.hiphi.hiphi_fit import joint_mapping
        report['surface_query_backend']=h.surface_query_backend()
        report['source_fit_landmarks']=joint_mapping(names)
        report['source_skeleton_profile']='compact_observed_landmarks' if 'Spine2' not in names else 'expanded_hiphi'
        report['fit_artifact_sha256']={f:sha256(root/f) for f in ('smplx_fitted.npz','fit_errors.npz','source_vertices.npy')}
        report['source_roots']=sampled[:,0].tolist()
        report.update(fit); report['stage']='fitted'; save()
        if not fit['source_adaptation_passed']: raise ValueError('SMPL-X fit exceeds source preservation thresholds; no contact acceptance')
        if args.stage=='fit': return HiphiRetargetResult(root, report)
        convert(root,report,body,out,parameters,mesh,sampled,names,op,oq,vertices,faces,meta)
        save()
    except Exception as error:
        report['error']=repr(error); save(); raise
    return HiphiRetargetResult(root, report)


def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument('--sample',type=Path,required=True); p.add_argument('--mesh',type=Path,required=True); p.add_argument('--model',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True); p.add_argument('--start-seconds',type=float,default=6.)
    p.add_argument('--seconds',type=float,default=6.); p.add_argument('--stage',choices=['fit','convert'],default='convert')
    p.add_argument('--iterations',type=int,default=120)
    p.add_argument('--resume-fit',type=Path,help='Explicit prior fit directory; input/model hashes must match')
    args=p.parse_args(argv)
    return _run_hiphi_worker(HiphiRetargetConfig(**vars(args)))


def convert(root,report,body,out,parameters,mesh,sampled,names,op,oq,vertices,faces,meta,
            *, explicit_target=None):
    """Run the same native contact solve used by retarget_motion before exporting."""
    from moveanyx.retarget.refinement.pipeline import finish_joint, object_track
    from moveanyx.retarget.refinement.profiles import load_profile
    from moveanyx.retarget.refinement.observations import phased

    profile = load_profile("unitree_g1")
    position, scale = (op, 1.0) if explicit_target is None else explicit_target
    baseline, projected, obs = project(
        root, report, body, out, parameters, sampled, names, op, oq, vertices, faces, meta,
        explicit_target=(position, scale), profile=profile)
    with np.load(root / "source_sampled.npz", allow_pickle=False) as data:
        source = phased(dict(data), obs, report.get("phase_boundaries"))
    result, order = finish_joint(root, profile, source, obs, projected,
                                 object_track(position, oq, profile.config["offset"]), scale)
    # The legacy replay adapters consume a named floating-root trajectory.
    # Replace every articulated driver, preserving their original joint order.
    q = result["qpos"]
    columns = [order.index(name) + 7 for name in projected["dof_names"]]
    refined = dict(projected, root_pos=q[:, :3], root_rot=q[:, 3:7], dof_pos=q[:, columns])
    report["refinement"] = json.loads((root / "refinement.json").read_bytes())
    export_replays(root,report,body,mesh,baseline,refined,op,oq,vertices,faces,str(meta["objects"][0]["object_id"]))


def project(root, report, body, out, parameters, sampled, names, op, oq, vertices, faces, meta,
            *, explicit_target, profile):
    """Return the upstream projection separately for diagnostics and ablations."""
    from moveanyx.retarget.refinement.observations import measure
    from moveanyx.retarget._upstream_motion import initialize_solver
    robot = json.loads(profile.path("profile").read_bytes())["id"]
    initialize_solver(robot)
    import trimesh
    from dataclasses import replace
    from hoi_retarget.gmr.utils.smpl import get_smplx_data_offline_fast
    from hoi_retarget.datasets.object_assets import stage_object
    from hoi_retarget.config import ProjectionConfig
    from hoi_retarget.optimization.window import PinocchioMotionProjectorWindow
    from hoi_retarget.gmr.params import ROBOT_URDF_DICT
    from moveanyx.retarget._upstream_motion import build_motion_data
    frames,fps,_=get_smplx_data_offline_fast(parameters,body,out,tgt_fps=30.)
    if len(frames)!=len(op) or abs(fps-30)>1e-6: raise ValueError('Fitting/resampling lost time alignment')
    obs = measure(sampled, names, op, oq, vertices, faces, report["source_time_seconds"])
    nearest = obs["object_local_points"]
    flags, distance_flags = obs["inference_flags"], obs["flags"]
    np.savez_compressed(root/'contact_candidates.npz', **obs)
    contacts=dict(origin='Geometry-derived candidate labels, not HiPHI annotations',threshold_m=.04,finger_threshold_m=.02,minimum_frames=3,
                  method=h.CONTACT_METHOD,field='inference_flags',distance_field='flags',
                  added_hand_frames=int((flags & ~distance_flags).sum()),
                  reviewed=False,left_frames=int(flags[:,0].sum()),right_frames=int(flags[:,1].sum()))
    (root/'contacts.json').write_text(json.dumps(contacts,indent=2))
    # Stage the genuine metric mesh without recentering its measured local origin.
    object_id = str(meta['objects'][0]['object_id'])
    target_position, input_scale = explicit_target
    target_position = np.asarray(target_position, dtype=np.float64)
    input_scale = float(input_scale)
    if target_position.shape != op.shape or not np.isfinite(target_position).all():
        raise ValueError('The explicit object track must cover the full source clock')
    if not np.isfinite(input_scale) or input_scale <= 0.:
        raise ValueError('The explicit object geometry scale must be positive and finite')
    geometry = vertices * input_scale
    metric=root/f'{object_id}_metric.obj'; trimesh.Trimesh(vertices=geometry,faces=faces,process=False).export(metric)
    np.random.seed(0); urdf=stage_object(metric,object_id,root/'object_assets',recenter=False)
    # Include all exact corners as floor samples, avoiding random floor underestimation.
    sp=root/f'object_assets/objects/{object_id}/sample_points.npy'
    np.save(sp,np.concatenate([np.load(sp),geometry]))
    cfg=replace(ProjectionConfig(),urdf_path=ROBOT_URDF_DICT[robot],object_model_path=str(urdf))
    links=list(profile.config['projection_links'])
    grounded=np.zeros((len(op),1),np.int8)
    human_contacts=np.zeros((len(op),52),np.int32)
    from hoi_retarget.datasets.intermimic import INTERMIMIC_OMOMO_BODY_NAMES
    for side,col in [('L_',0),('R_',1)]:
        for j,name in enumerate(INTERMIMIC_OMOMO_BODY_NAMES):
            if name.startswith(side) and any(f in name for f in ('Index','Middle','Pinky','Ring','Thumb')): human_contacts[:,j]=flags[:,col]
    md=build_motion_data(smplx_frames=frames,fps=30.,object_pos=op,object_rot_wxyz=oq[:,[3,0,1,2]],
        object_contact=flags.any(axis=1)[:,None],object_ground_contact=grounded,robot=robot,
        actual_human_height=meta['actor_metadata']['height_cm']*.01,device='cpu',contact_links=links,
        contact_human=human_contacts,object_model_path=str(urdf),object_scale=None,ground_contact_tol=cfg.object.ground_contact_tol,
        foot_contact_enabled=True,contact_points_per_frame_mode=True)
    md.pop('_s_root')
    from scipy.spatial.transform import Rotation
    object_up = Rotation.from_quat(oq).as_matrix()[:, 2]
    minimum = -np.min(object_up @ geometry.T, axis=1)
    md.update(object_pos=target_position.copy(), object_rot=oq[:, [3, 0, 1, 2]].copy(),
              object_vel=np.gradient(target_position, 1/30, axis=0),
              object_min_height_per_frame=minimum,
              object_near_floor_flags=target_position[:, 2] <= minimum + cfg.object.ground_contact_tol)
    geom_scale = input_scale
    solver_geometry_scale = 1.0
    # Measured surface points replace fitted palm proxies, at the same object geometry scale.
    targets=nearest.astype(np.float32)*geom_scale; targets[~flags]=np.nan
    md.update(fixed_contact_points_per_frame_in_object_frame=targets,
              object_scale=solver_geometry_scale,object_model_path=str(urdf))
    with (root/'kinematic_window.pkl').open('wb') as stream: pickle.dump(md,stream)
    projector=PinocchioMotionProjectorWindow(cfg,min_object_height=float(-geometry[:,2].min()),contact_links=links,compute_analysis=True)
    projected=projector.project_motion(md)
    with (root/'contact_window.pkl').open('wb') as stream: pickle.dump(projected,stream)
    (root/'solver_windows.json').write_text(json.dumps(projector.window_status,indent=2))
    validate_solver_windows(projector.window_status)
    report.update(stage='contact_projected',object_scale=float(geom_scale),contact_candidates=contacts,
                  solver_windows=projector.window_status,object_mesh_origin_preserved=True)
    return md, projected, obs


def export_replays(root,report,body,mesh,baseline,projected,op,oq,vertices,faces,object_id):
    # Implemented by the replay adapter; imported here to keep source fitting separate.
    from moveanyx.retarget.hiphi.hiphi_replay import export_replays as export
    export(root,report,body,mesh,baseline,projected,op,oq,vertices,faces,object_id)

if __name__=='__main__': main()
