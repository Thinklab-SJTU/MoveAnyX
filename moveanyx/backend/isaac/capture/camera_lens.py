"""Native Isaac lens setup and readback; domain model names remain backend independent."""
import numpy as np
from moveanyx.calibration import CameraLensConfig


def configure_lens(camera, value, width, height):
    if value is None:return
    lens=CameraLensConfig(**value)
    lens.validate(width,height)
    # The native OmniLensDistortion renderer casts rays for this model. This is
    # not a warp of an existing narrow-field RGB image.
    camera.set_lens_aperture(0.0)
    if lens.model=='opencv_fisheye':
        camera.set_opencv_fisheye_properties(cx=lens.cx,cy=lens.cy,fx=lens.fx,fy=lens.fy,
                                              fisheye=list(lens.distortion))
    else:
        camera.set_opencv_pinhole_properties(cx=lens.cx,cy=lens.cy,fx=lens.fx,fy=lens.fy,pinhole=[0.]*12)


def read_calibration(camera):
    native=str(camera.get_lens_distortion_model())
    if 'fisheye' in native.lower():
        cx,cy,fx,fy,D=camera.get_opencv_fisheye_properties()
        model='opencv_fisheye'
    elif 'opencv' in native.lower():
        cx,cy,fx,fy,D=camera.get_opencv_pinhole_properties()
        if np.max(np.abs(D),initial=0)>1e-12:raise ValueError('Nonzero pinhole distortion is not in the declared domain model')
        model='pinhole';D=[]
    else:
        matrix=np.asarray(camera.get_intrinsics_matrix())
        fx,fy,cx,cy=matrix[0,0],matrix[1,1],matrix[0,2],matrix[1,2]
        model='pinhole';D=[]
    return {'model':model,'K':[[float(fx),0.,float(cx)],[0.,float(fy),float(cy)],[0.,0.,1.]],
            'distortion':[float(x) for x in D], 'resolution':[int(x) for x in camera.get_resolution()],
            'native_model':native,'source':'simulator_camera_parameter_readback',
            'distortion_order':['k1','k2','k3','k4'] if model=='opencv_fisheye' else [],
            'camera_axes':'OpenCV: +X right, +Y down, +Z forward',
            'pixel_convention':'Continuous image coordinates; use K and the named model together; no crop/resize applied'}
