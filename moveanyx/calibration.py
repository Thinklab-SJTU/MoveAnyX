"""Declared camera models, projection and extrinsic conventions shared by backends."""
from dataclasses import dataclass
import math
import numpy as np

CAMERA_WORLD_TO_OPENCV = np.array([[0.,-1.,0.],[0.,0.,-1.],[1.,0.,0.]])


@dataclass(frozen=True)
class CameraLensConfig:
    """Pixel intrinsics and a named projection; no engine-specific fields.

    ``opencv_fisheye`` uses Kannala-Brandt k1..k4. Zero coefficients mean
    equidistant fisheye, NOT an undistorted perspective camera.
    """
    model: str = 'pinhole'
    fx: float = 480.
    fy: float = 480.
    cx: float = 480.
    cy: float = 270.
    distortion: tuple[float, ...] = ()

    def validate(self, width, height):
        if self.model not in ('pinhole','opencv_fisheye'):
            raise ValueError('Unknown camera projection model')
        values=(self.fx,self.fy,self.cx,self.cy,*self.distortion)
        if not all(math.isfinite(x) for x in values) or min(self.fx,self.fy)<=0:
            raise ValueError('Camera intrinsics must be finite, with positive focal lengths')
        if not (0<=self.cx<width and 0<=self.cy<height):
            raise ValueError('Camera principal point is outside the image')
        expected=4 if self.model=='opencv_fisheye' else 0
        if len(self.distortion)!=expected:
            raise ValueError(f'{self.model} needs {expected} distortion coefficients')
        if self.model=='opencv_fisheye':
            theta=np.linspace(0.,math.pi/2,256)
            k1,k2,k3,k4=self.distortion
            derivative=1+3*k1*theta**2+5*k2*theta**4+7*k3*theta**6+9*k4*theta**8
            if np.min(derivative)<=0:raise ValueError('Fisheye projection must be monotone in the forward hemisphere')

    @property
    def matrix(self):
        return np.array([[self.fx,0.,self.cx],[0.,self.fy,self.cy],[0.,0.,1.]])


def quaternion_matrix(wxyz):
    value=np.asarray(wxyz,dtype=float)
    if value.shape!=(4,) or not np.isfinite(value).all() or np.linalg.norm(value)<1e-12:
        raise ValueError('Invalid camera quaternion')
    w,x,y,z=value/np.linalg.norm(value)
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])


def camera_extrinsics(position_m, orientation_wxyz):
    """Matrices use column vectors; T_A_B maps coordinates in B to A."""
    rotation=quaternion_matrix(orientation_wxyz)
    world_camera=np.eye(4)
    world_camera[:3,:3]=rotation @ CAMERA_WORLD_TO_OPENCV.T
    world_camera[:3,3]=position_m
    return world_camera,np.linalg.inv(world_camera)


def project_points(points_opencv, model, matrix, distortion=()):
    """Project camera-local XYZ (+Z forward, +X right, +Y down) to pixels."""
    points=np.asarray(points_opencv,dtype=float)
    if points.ndim!=2 or points.shape[1]!=3:raise ValueError('Need Nx3 camera points')
    valid=np.isfinite(points).all(axis=1)&(points[:,2]>1e-9)
    normalized=points[:,:2]/np.maximum(points[:,2,None],1e-12)
    if model=='opencv_fisheye':
        if len(distortion)!=4:raise ValueError('Need four fisheye coefficients')
        radius=np.linalg.norm(normalized,axis=1)
        theta=np.arctan(radius)
        k1,k2,k3,k4=distortion
        distorted=theta*(1+k1*theta**2+k2*theta**4+k3*theta**6+k4*theta**8)
        normalized*=np.divide(distorted,radius,out=np.ones_like(radius),where=radius>1e-12)[:,None]
    elif model!='pinhole':raise ValueError('Unsupported projection')
    matrix=np.asarray(matrix)
    pixels=normalized*matrix[[0,1],[0,1]]+matrix[:2,2]
    pixels[~valid]=np.nan
    return pixels,valid


def calibrated_sensor_gate(samples, specs, receipts):
    """Fail closed on lost calibration, capture timing, lens changes or pair drift."""
    reasons=[]
    names=[s['name'] for s in specs]
    if not samples:return {'available':False,'passed':False,'reasons':['No samples']}
    for spec in specs:
        name=spec['name'];entries=receipts.get(name,[])
        if len(entries)!=len(samples):reasons.append(name+': capture receipt count')
        for i,sample in enumerate(samples):
            by_name={s['name']:s for s in sample['sensors']}
            if set(by_name)!=set(names):reasons.append('Sensor names changed');break
            sensor=by_name[name];c=sensor.get('calibration')
            if not c:reasons.append(name+': missing calibration');break
            if c['resolution']!=[spec['width'],spec['height']]:reasons.append(name+': resolution');break
            if c.get('model')!=spec.get('lens',{}).get('model','pinhole'):reasons.append(name+': projection');break
            if i<len(entries):
                r=entries[i]
                if r['frame']!=sample['physics_frame'] or abs(r['timestamp']-sample['simulation_time_seconds'])>1e-6:
                    reasons.append(name+': time mismatch');break
                if not all(k in r for k in ('calibration','position_m','orientation_wxyz','T_world_camera_opencv','T_camera_opencv_world')):
                    reasons.append(name+': incomplete capture calibration receipt');break
                if (r['calibration']!=c or not np.allclose(r['position_m'],sensor['position_m'],atol=1e-6,rtol=0)
                    or abs(np.dot(r['orientation_wxyz'],sensor['orientation_wxyz']))<1-1e-8):
                    reasons.append(name+': capture differs from observed calibration/pose');break
            try:
                world_cv,cv_world=camera_extrinsics(sensor['position_m'],sensor['orientation_wxyz'])
                for field,expected_matrix in [('T_world_camera_opencv',world_cv),('T_camera_opencv_world',cv_world)]:
                    if (not np.allclose(np.asarray(sensor[field]),expected_matrix,atol=1e-6,rtol=0)
                        or i<len(entries) and not np.allclose(np.asarray(entries[i][field]),expected_matrix,atol=1e-6,rtol=0)):
                        raise ValueError('Extrinsic matrix does not match actual pose')
                k=np.asarray(c['K']);D=c['distortion']
                lens=CameraLensConfig(c['model'],k[0,0],k[1,1],k[0,2],k[1,2],tuple(D))
                lens.validate(spec['width'],spec['height'])
                declared=spec.get('lens')
                if declared:
                    expected=CameraLensConfig(**declared)
                    if not np.allclose(k,expected.matrix,rtol=0,atol=1e-3) or not np.allclose(D,expected.distortion,rtol=0,atol=1e-7):
                        reasons.append(name+': declared/readback intrinsics differ');break
            except (ValueError,KeyError,TypeError,IndexError):
                reasons.append(name+': invalid calibration');break
    pairs={spec['name']:spec.get('paired_with') for spec in specs if spec.get('paired_with')}
    for name,reference in pairs.items():
        if reference not in names:reasons.append(name+': unknown pair');continue
        for i,sample in enumerate(samples):
            sensors={s['name']:s for s in sample['sensors']};a,b=sensors[name],sensors[reference]
            if not np.allclose(a['position_m'],b['position_m'],atol=1e-6,rtol=0):reasons.append(name+': pair positions differ');break
            qa=np.asarray(a['orientation_wxyz']);qb=np.asarray(b['orientation_wxyz'])
            if abs(np.dot(qa,qb))<1-1e-8:reasons.append(name+': pair orientations differ');break
            ra,rb=receipts.get(name,[]),receipts.get(reference,[])
            if i<len(ra) and i<len(rb) and ra[i]['render_group']!=rb[i]['render_group']:
                reasons.append(name+': paired images rendered in different groups');break
    return {'available':True,'passed':not reasons,'reasons':list(dict.fromkeys(reasons)),
            'frames':len(samples),'sensors':names,'paired_views':pairs,
            'method':'Authored simulator parameters read back from native camera; actual capture frame/time/render-group receipts; same-pose pairs'}
