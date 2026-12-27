"""SMPL-X fitting against HiPHI world joints, including articulated fingers."""
import numpy as np


def joint_mapping(source_names=None):
    result=dict(pelvis='Hips',left_hip='LeftUpLeg',right_hip='RightUpLeg',spine1='Spine1',
                left_knee='LeftLeg',right_knee='RightLeg',spine2='Spine2',left_ankle='LeftFoot',
                right_ankle='RightFoot',spine3='Spine3',left_foot='LeftToeBase',right_foot='RightToeBase',
                neck='Spine4',left_collar='LeftShoulder',right_collar='RightShoulder',head='Neck1',
                left_shoulder='LeftArm',right_shoulder='RightArm',left_elbow='LeftForeArm',right_elbow='RightForeArm',
                left_wrist='LeftHand',right_wrist='RightHand')
    for side in ('left','right'):
        for finger in ('index','middle','pinky','ring','thumb'):
            for n in (1,2,3): result[f'{side}_{finger}{n}']=f'{side.title()}Hand{finger.title()}{n}'
    if source_names is not None:
        available=set(source_names)
        if not set(result.values()).issubset(available):
            compact={'Hips','Spine','Spine1','Neck','Head'}
            if compact.issubset(available) and 'Spine2' not in available:
                # This capture has only two torso joints. Internal centres do
                # not correspond to the expanded HiPHI chain; constrain the
                # torso using observed pelvis, shoulders, head and limb ends.
                # Never assign several SMPL-X vertebrae to one source point.
                result={k:v for k,v in result.items() if k not in
                        {'spine1','spine2','spine3','neck'}}
                result['head']='Head'
            missing=sorted(set(result.values())-available)
            if missing: raise ValueError('Missing observed HiPHI landmarks: '+str(missing))
    return result


def fit_quality(error,keys):
    if not np.isfinite(error).all(): raise ValueError('Nonfinite fitted joint errors')
    # The internal hip/spine/collar centres are different anatomical landmarks
    # across these skeletons. Preserve their errors, but gate corresponding
    # visible endpoints and hands rather than silently treating centres as equal.
    excluded={'left_hip','right_hip','spine1','spine2','spine3','left_collar','right_collar','neck'}
    fingers=[i for i,k in enumerate(keys) if any('_'+f in k for f in ('index','middle','pinky','ring','thumb'))]
    body_ids=[i for i in range(len(keys)) if i not in fingers]
    visible=[i for i in body_ids if keys[i] not in excluded]
    wrist=error[:,[keys.index('left_wrist'),keys.index('right_wrist')]]
    endpoint_mean=float(error[:,visible].mean()); wrist95=float(np.percentile(wrist,95))
    finger_mean=float(error[:,fingers].mean()) if fingers else 0.
    finger95=float(np.percentile(error[:,fingers],95)) if fingers else 0.
    return dict(body_mean_error_m=float(error[:,body_ids].mean()),visible_landmark_mean_error_m=endpoint_mean,
                wrist_p95_error_m=wrist95,wrist_max_error_m=float(wrist.max()),
                finger_mean_error_m=finger_mean,finger_p95_error_m=finger95,
                source_adaptation_passed=bool(endpoint_mean<=.04 and wrist95<=.05 and finger_mean<=.03 and finger95<=.05))


def validate_cached_vertices(saved,reconstructed):
    if saved.shape!=reconstructed.shape or not np.isfinite(saved).all() or not np.isfinite(reconstructed).all() or not np.allclose(saved,reconstructed,atol=2e-5,rtol=1e-5):
        raise ValueError('Cached source mesh does not match fitted parameters/model')


def fit_source(model_path,positions,rotations,names,output,iterations=60,fixed_betas=None):
    import torch
    import smplx
    from smplx.joint_names import JOINT_NAMES
    from moveanyx.retarget.smplx_fit_joints import supports_native_joint_fit, native_fit_joint_positions
    from scipy.spatial.transform import Rotation
    from moveanyx.retarget.hiphi.hiphi_source import Y_TO_Z
    torch.set_num_threads(4)
    body=smplx.create(str(model_path),'smplx',gender='neutral',ext='npz',use_pca=False,flat_hand_mean=True,num_betas=10)
    mapping=joint_mapping(names); keys=list(mapping)
    ids=[JOINT_NAMES.index(k) for k in keys]; source_ids=[names.index(mapping[k]) for k in keys]
    use_native_fit=supports_native_joint_fit(body,ids)
    targets=torch.tensor(positions[:,source_ids],dtype=torch.float32)
    count=len(positions); parameters={k:np.zeros((count,n),np.float32) for k,n in [('root_orient',3),('pose_body',63),('left_hand_pose',45),('right_hand_pose',45),('trans',3)]}
    if fixed_betas is not None:
        fixed_betas=np.asarray(fixed_betas,dtype=np.float32).reshape(1,10)
        if not np.isfinite(fixed_betas).all(): raise ValueError('Nonfinite calibrated shape')
    betas=torch.nn.Parameter(torch.zeros(1,10) if fixed_betas is None else torch.tensor(fixed_betas),
                             requires_grad=fixed_betas is None)
    previous=None; mesh=np.empty((count,len(body.v_template),3),np.float32)
    joints=np.empty((count,55,3),np.float32); error=np.empty((count,len(ids)),np.float32)
    initial_go=Rotation.from_matrix(rotations[:,names.index('Hips')]@Y_TO_Z).as_rotvec()
    for start in range(0,count,12):
        end=min(start+12,count); size=end-start
        go=torch.nn.Parameter(torch.tensor(initial_go[start:end],dtype=torch.float32))
        bp=torch.nn.Parameter(torch.zeros(size,63)); lh=torch.nn.Parameter(torch.zeros(size,45)); rh=torch.nn.Parameter(torch.zeros(size,45))
        tr=torch.nn.Parameter(torch.tensor(positions[start:end,0],dtype=torch.float32))
        if previous is not None:
            for param,key in [(bp,'pose_body'),(lh,'left_hand_pose'),(rh,'right_hand_pose')]:
                param.data[:]=torch.tensor(previous[key])
        optimized=[go,bp,lh,rh,tr]+([betas] if start==0 and fixed_betas is None else [])
        optimizer=torch.optim.LBFGS(optimized,max_iter=iterations,line_search_fn='strong_wolfe')
        weights=torch.ones(len(ids)); weights[[keys.index(k) for k in ('left_wrist','right_wrist','pelvis','left_ankle','right_ankle')]]=5
        def pose_arguments():
            return dict(betas=betas.detach() if start else betas,global_orient=go,body_pose=bp,transl=tr,
                        left_hand_pose=lh,right_hand_pose=rh,jaw_pose=torch.zeros(size,3),
                        leye_pose=torch.zeros(size,3),reye_pose=torch.zeros(size,3),
                        expression=torch.zeros(size,body.num_expression_coeffs))
        def evaluate():
            return body(**pose_arguments(),return_full_pose=True)
        def closure():
            optimizer.zero_grad()
            fitted=(native_fit_joint_positions(body,**pose_arguments())
                    if use_native_fit else evaluate().joints)
            residual=fitted[:,ids]-targets[start:end]
            loss=(residual.square().sum(-1)*weights).mean()+1e-5*(bp.square().mean()+lh.square().mean()+rh.square().mean())
            loss=loss+1e-5*betas.square().mean()
            for param in (bp,lh,rh,go):
                if size>1: loss=loss+1e-5*(param[1:]-param[:-1]).square().mean()
            loss.backward(); return loss
        optimizer.step(closure)
        with torch.no_grad():
            out=evaluate(); mesh[start:end]=out.vertices.numpy(); joints[start:end]=out.joints[:,:55].numpy()
            error[start:end]=np.linalg.norm(out.joints[:,ids].numpy()-targets[start:end].numpy(),axis=-1)
        for param,key in [(go,'root_orient'),(bp,'pose_body'),(lh,'left_hand_pose'),(rh,'right_hand_pose'),(tr,'trans')]:
            parameters[key][start:end]=param.detach().numpy()
        previous={k:v[end-1] for k,v in parameters.items()}
        print(f'Fitted {end}/{count}: mean {error[start:end].mean():.4f}m wrists {error[start:end,[keys.index("left_wrist"),keys.index("right_wrist")]].max():.4f}m',flush=True)
    parameters.update(betas=betas.detach().numpy().reshape(-1),gender=np.array('neutral'),mocap_frame_rate=np.array(30.))
    np.savez_compressed(output/'smplx_fitted.npz',**parameters)
    np.savez_compressed(output/'fit_errors.npz',joint_names=keys,errors_m=error,source_positions=positions[:,source_ids],fitted_positions=joints[:,ids])
    np.save(output/'source_vertices.npy',mesh)
    checks=fit_quality(error,keys)
    # Return the full fitted pose without another resampling pass.
    with torch.no_grad():
        out=body(betas=torch.tensor(parameters['betas']).reshape(1,-1),global_orient=torch.tensor(parameters['root_orient']),
                 body_pose=torch.tensor(parameters['pose_body']),transl=torch.tensor(parameters['trans']),
                 left_hand_pose=torch.tensor(parameters['left_hand_pose']),right_hand_pose=torch.tensor(parameters['right_hand_pose']),
                 jaw_pose=torch.zeros(count,3),leye_pose=torch.zeros(count,3),reye_pose=torch.zeros(count,3),
                 expression=torch.zeros(count,body.num_expression_coeffs),return_full_pose=True)
    return body,out,parameters,mesh,checks
