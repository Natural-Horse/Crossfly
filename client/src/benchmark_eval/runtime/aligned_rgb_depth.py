"""Opt-in depth/CameraInfo writers sharing the existing RGB render product."""
from __future__ import annotations

RGB_TOPIC = '/x500_camera/image/rgb/raw'
DEPTH_TOPIC = '/x500_camera/image/depth_aligned/raw'
INFO_TOPIC = '/x500_camera/camera_info'
OPTICAL_FRAME = 'x500_rgb_optical'


def install_aligned_rgb_depth(stage, camera_status, config):
    import numpy as np
    import omni.graph.core as og
    from pxr import UsdGeom

    graph = '/World/X500CameraRgbActionGraph'
    camera_path = camera_status['camera_rgb_prim_path']
    base_path = config['camera_mount_path']
    cache = UsdGeom.XformCache()
    world_base = np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(base_path))).T
    world_camera = np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(camera_path))).T
    actual = np.linalg.inv(world_base) @ world_camera
    expected = np.asarray(config['depth_expected_base_camera_usd'], dtype=float)
    if expected.shape != (4,4) or not np.isfinite(expected).all():
        raise ValueError('Expected finite 4x4 base-to-camera calibration')
    error = float(np.max(np.abs(actual-expected)))
    if error > 1e-5:
        raise ValueError(f'RGB rig differs from fixed camera calibration: matrix max abs error={error}')
    keys = og.Controller.Keys
    values = [(graph+'/ROS2CameraHelper.inputs:frameId', OPTICAL_FRAME)]
    for node, topic in [('AlignedDepthHelper', DEPTH_TOPIC), ('AlignedCameraInfoHelper', INFO_TOPIC)]:
        values += [(node+'.inputs:topicName', topic), (node+'.inputs:frameId', OPTICAL_FRAME),
                   (node+'.inputs:useSystemTime', True), (node+'.inputs:frameSkipCount', 0)]
    values += [('AlignedDepthHelper.inputs:type', 'depth')]
    connections = []
    for node in ('AlignedDepthHelper', 'AlignedCameraInfoHelper'):
        connections += [(graph+'/CreateRenderProduct.outputs:execOut', node+'.inputs:execIn'),
                        (graph+'/CreateRenderProduct.outputs:renderProductPath', node+'.inputs:renderProductPath'),
                        (graph+'/ROS2Context.outputs:context', node+'.inputs:context')]
    og.Controller.edit(graph, {
        keys.CREATE_NODES: [('AlignedDepthHelper', 'isaacsim.ros2.bridge.ROS2CameraHelper'),
                            ('AlignedCameraInfoHelper', 'isaacsim.ros2.bridge.ROS2CameraInfoHelper')],
        keys.SET_VALUES: values, keys.CONNECT: connections,
    })
    return {'enabled': True, 'mode': 'aligned_rgb', 'rgb_topic': RGB_TOPIC,
            'depth_topic': DEPTH_TOPIC, 'camera_info_topic': INFO_TOPIC,
            'frame_id': OPTICAL_FRAME, 'depth_encoding': '32FC1', 'depth_semantics': 'axial_z_m',
            'camera_prim_path': camera_path, 'render_product_source': graph+'/CreateRenderProduct',
            'timestamp_source': 'shared render-product IsaacReadSystemTime',
            'timestamp_pairing_required': 'exact secs/nsecs across RGB, depth and CameraInfo',
            'T_base_camera_optical': (actual @ np.diag([1.,-1.,-1.,1.])).tolist(),
            'camera_calibration_max_abs_error': error,
            'intrinsics_source': 'ROS2CameraInfoHelper.read_camera_info on existing RGB render product; square pixels',
            'matrix_convention': 'column_vector'}
