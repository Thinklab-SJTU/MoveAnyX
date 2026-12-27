"""Offline mesh-based diagnostics, not contact physics or robot safety limits."""
import json
from types import SimpleNamespace
import numpy as np

THRESHOLDS = dict(support_height_m=.02, penetration_m=-.02, floating_m=.05,
                  sliding_speed_m_s=.2, support_displacement_m=.05,
                  root_step_m=.1, turn_deg=15., joint_step_deg=45.)


def transform_vertices(vertices, rotation, position):
    return np.asarray(vertices) @ np.asarray(rotation).reshape(3,3).T + np.asarray(position)


def select_sole(vertices):
    vertices = np.asarray(vertices)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) == 0 or not np.isfinite(vertices).all():
        raise ValueError('Invalid foot mesh')
    return vertices[vertices[:,2] <= vertices[:,2].min()+.01]


def foot_meshes(model):
    import mujoco as mj
    result = []
    for side in ('left','right'):
        body = mj.mj_name2id(model,mj.mjtObj.mjOBJ_BODY,side+'_ankle_roll_link')
        if body < 0:
            raise ValueError('Missing foot body: '+side)
        pieces = []
        for geom in range(model.ngeom):
            if model.geom_bodyid[geom] != body or int(model.geom_type[geom]) != int(mj.mjtGeom.mjGEOM_MESH):
                continue
            mesh = int(model.geom_dataid[geom])
            start, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
            # MuJoCo has baked file scale and mesh centering into mesh_vert and geom pose.
            rotation = np.empty(9)
            mj.mju_quat2Mat(rotation,model.geom_quat[geom])
            pieces.append(transform_vertices(model.mesh_vert[start:start+count],rotation,model.geom_pos[geom]))
        if not pieces:
            raise ValueError('Missing foot mesh: '+side)
        vertices = np.concatenate(pieces)
        result.append((body,vertices,select_sole(vertices)))
    return result


def segments(mask, minimum=1):
    mask = np.asarray(mask,dtype=bool)
    edges = np.diff(np.r_[False,mask,False].astype(int))
    return [(int(a),int(b)) for a,b in zip(np.where(edges==1)[0],np.where(edges==-1)[0]) if b-a>=minimum]


def analyze_arrays(points, heights, qpos, fps):
    points, heights, qpos = map(np.asarray,(points,heights,qpos))
    n = len(qpos)
    if n < 2 or fps <= 0 or not np.isfinite(fps) or points.ndim!=4 or points.shape[:2]!=(n,2) or points.shape[-1]!=3 or heights.shape!=(n,2) or qpos.shape!=(n,36):
        raise ValueError('Invalid diagnostic dimensions/FPS')
    if not all(np.isfinite(x).all() for x in (points,heights,qpos)) or not np.allclose(np.linalg.norm(qpos[:,3:7],axis=1),1,atol=1e-4):
        raise ValueError('Nonfinite data or invalid quaternion')
    speed = np.zeros((n,2))
    speed[1:] = np.linalg.norm(np.diff(points[:,:,:,:2],axis=0),axis=-1).max(axis=-1)*fps
    root_step = np.r_[0,np.linalg.norm(np.diff(qpos[:,:3],axis=0),axis=-1)]
    # Antipodal quaternions describe the same orientation.
    w,x,y,z = qpos[:,3:7].T
    heading = np.unwrap(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))
    turn = np.r_[0,np.degrees(np.abs(np.diff(heading)))]
    orientation_step = np.r_[0,np.degrees(2*np.arccos(np.clip(np.abs(np.sum(qpos[1:,3:7]*qpos[:-1,3:7],axis=1)),0,1)))]
    joint_step = np.r_[0,np.degrees(np.abs(np.diff(qpos[:,7:],axis=0)).max(axis=1))]
    support = np.zeros((n,2),dtype=bool)
    events, stances = [], []
    def add(kind,a,b,side=None,**extra):
        events.append(dict(kind=kind,start_frame=a,end_frame=b-1,start_seconds=a/fps,end_seconds=(b-1)/fps,side=side,**extra))
    for side in range(2):
        for a,b in segments(heights[:,side]<=THRESHOLDS['support_height_m'],3):
            support[a:b,side] = True
            displacement = float(np.linalg.norm(points[a:b,side,:,:2]-points[a,side,:,:2],axis=-1).max())
            stances.append(dict(side=side,start_frame=a,end_frame=b-1,displacement_m=displacement))
            if displacement>.05:
                add('sliding_displacement',a,b,side,displacement_m=displacement)
            # Frame a's velocity crosses into the interval, so exclude it.
            for x,y in segments(speed[a+1:b,side]>.2,3):
                add('sliding',a+1+x,a+1+y,side)
        for a,b in segments(heights[:,side]<-.02,3):
            add('penetration',a,b,side)
    for a,b in segments((heights>.05).all(axis=1),6):
        add('floating',a,b)
    for kind,mask in [('root_jump',root_step>.1),('turn_jump',turn>15),('joint_jump',joint_step>45)]:
        for a,b in segments(mask):
            add(kind,a,b)
    events.sort(key=lambda e:(e['start_frame'],e['kind']))
    interior_support = support & np.vstack([np.zeros((1,2),dtype=bool),support[:-1]])
    return dict(events=events,stances=stances,thresholds=THRESHOLDS,
                summary=dict(min_sole_height_m=float(heights.min()),max_both_sole_height_m=float(heights.min(axis=1).max()),
                             max_support_speed_m_s=float(speed[interior_support].max()) if interior_support.any() else 0.,
                             support_max_displacement_m=max((s['displacement_m'] for s in stances),default=0.),
                             max_root_step_m=float(root_step.max()),max_turn_deg=float(turn.max()),max_joint_step_deg=float(joint_step.max()),
                             event_count=len(events)),
                arrays=dict(sole_heights=heights,fixed_sole_speed=speed,support_mask=support,root_step=root_step,heading_rad=heading,
                            turn_deg=turn,orientation_step_deg=orientation_step,joint_step_deg=joint_step))


def analyze_model(model,qpos,fps):
    import mujoco as mj
    feet = foot_meshes(model)
    size = max(len(f[2]) for f in feet)
    points = np.empty((len(qpos),2,size,3))
    heights = np.empty((len(qpos),2))
    data = mj.MjData(model)
    for i,pose in enumerate(qpos):
        data.qpos[:] = pose
        mj.mj_forward(model,data)
        for side,(body,vertices,sole) in enumerate(feet):
            all_vertices = transform_vertices(vertices,data.xmat[body],data.xpos[body])
            world = transform_vertices(sole,data.xmat[body],data.xpos[body])
            heights[i,side] = all_vertices[:,2].min()
            points[i,side,:len(world)] = world
            points[i,side,len(world):] = world[-1]
    result = analyze_arrays(points,heights,qpos,fps)
    result['arrays']['fixed_sole_points'] = points
    result['mesh'] = dict(sole_vertex_counts=[len(f[2]) for f in feet],method='compiled MuJoCo mesh scale/centering + geom local pose + body world pose')
    return result


def shift_ground(qpos,amount):
    if not np.isfinite(amount) or abs(amount)>.03+1e-9:
        raise ValueError('Ground correction exceeds 3cm')
    result = np.asarray(qpos).copy()
    result[:,2] += amount
    return result


def smooth(qpos,ranges,window):
    from scipy.signal import savgol_filter
    result = np.asarray(qpos).copy()
    if len(result)>=window:
        result[:,7:] = np.clip(savgol_filter(result[:,7:],window,2,axis=0),ranges[:,0],ranges[:,1])
    return result


def body_batch(body,source,start,end):
    import torch
    n = end-start
    with torch.no_grad():
        return body(betas=torch.as_tensor(source['betas']).float().view(1,-1),
                    global_orient=torch.as_tensor(source['root_orient'][start:end]).float(),
                    body_pose=torch.as_tensor(source['pose_body'][start:end]).float(),
                    transl=torch.as_tensor(source['trans'][start:end]).float(),
                    left_hand_pose=torch.zeros(n,45),right_hand_pose=torch.zeros(n,45),
                    jaw_pose=torch.zeros(n,3),leye_pose=torch.zeros(n,3),reye_pose=torch.zeros(n,3),
                    expression=torch.zeros(n,body.num_expression_coeffs),return_full_pose=True)


def batched_source(body,source,root,target_count):
    import torch
    n = len(source['trans'])
    times = np.linspace(0,n-1,target_count)
    lo = np.floor(times).astype(int); hi = np.minimum(lo+1,n-1); alpha = times-lo
    vertices = np.lib.format.open_memmap(root/'source_vertices.npy',mode='w+',dtype=np.float32,shape=(target_count,len(body.v_template),3))
    vertices[:] = 0
    joints,poses,orients = [],[],[]
    for start in range(0,n,120):
        end = min(start+120,n)
        output = body_batch(body,source,start,end)
        dense = output.vertices.numpy()
        for indices,weights in [(lo,1-alpha),(hi,alpha)]:
            selected = np.where((indices>=start)&(indices<end))[0]
            vertices[selected] += dense[indices[selected]-start]*weights[selected,None,None]
        joints.append(output.joints); poses.append(output.full_pose); orients.append(output.global_orient)
        print(f'Body batch {end}/{n}',flush=True)
    vertices.flush()
    return SimpleNamespace(joints=torch.cat(joints),full_pose=torch.cat(poses),global_orient=torch.cat(orients)),vertices,times


def save_diagnostics(root,name,result,fps):
    arrays = result['arrays']
    np.savez_compressed(root/f'diagnostics_{name}.npz',fps=fps,**arrays)
    public = {k:v for k,v in result.items() if k!='arrays'}
    (root/f'diagnostics_{name}.json').write_text(json.dumps(public,indent=2),encoding='utf-8')
    from PIL import Image,ImageDraw
    image = Image.new('RGB',(1400,1000),'white'); draw = ImageDraw.Draw(image)
    series = [('sole height (m)',arrays['sole_heights'],-.02),('fixed sole speed (m/s)',arrays['fixed_sole_speed'],.2),
              ('joint step (degrees)',arrays['joint_step_deg'],45),('root step (m)',arrays['root_step'],.1)]
    for panel,(label,values,threshold) in enumerate(series):
        values = np.asarray(values).reshape(len(values),-1)
        low,high = min(float(values.min()),threshold,0),max(float(values.max()),threshold,1e-6)
        span = max(high-low,.001); low-=span*.05; high+=span*.05
        top,bottom = panel*240+40,panel*240+210
        draw.text((10,top-25),f'{label} | {name} | blue=left red=right',fill='black')
        draw.line((90,top,90,bottom,1370,bottom),fill='black')
        draw.text((10,top),f'{high:.3f}',fill='black'); draw.text((10,bottom-12),f'{low:.3f}',fill='black')
        y = lambda v: bottom-(float(v)-low)/(high-low)*(bottom-top)
        draw.line((90,y(threshold),1370,y(threshold)),fill='orange',width=2)
        for col in range(values.shape[1]):
            line = [(90+i/max(1,len(values)-1)*1280,y(v)) for i,v in enumerate(values[:,col])]
            draw.line(line,fill=('blue','red')[col%2],width=2)
        draw.text((90,bottom+8),'0s',fill='black')
        draw.text((1300,bottom+8),f'{(len(values)-1)/fps:.2f}s',fill='black')
    image.save(root/f'diagnostics_{name}.png')
    return public
