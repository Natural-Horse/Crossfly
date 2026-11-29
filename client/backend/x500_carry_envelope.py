"""Bound a physical robot/load sphere from complete native collision covers."""
import math
import xml.etree.ElementTree as ET

import numpy as np

from x500_so100_robot import ARM_JOINT_NAMES, GRIPPER_JOINT_NAME, URDF_PATH
from x500_grasp_geometry import quaternion_rotation_xyzw
from x500_assisted_attachment import ASSISTED_DRIFT_M, ASSISTED_ROTATION_RAD, ATTACHMENT_MODE


CARRIED_FLIGHT_DRIFT_M = .01
CARRIED_FLIGHT_ROTATION_RAD = .15


def payload_motion_cover(raw_spheres, frozen_reference, drift_m, rotation_rad, *,
                         attachment_mode=None):
    """Expand all original geometry about the original frozen COM reference."""
    allowed = ((ASSISTED_DRIFT_M, ASSISTED_ROTATION_RAD),) if attachment_mode == ATTACHMENT_MODE else (
        (.005, .03), (.01, .03), (CARRIED_FLIGHT_DRIFT_M, CARRIED_FLIGHT_ROTATION_RAD))
    if (isinstance(drift_m, bool) or isinstance(rotation_rad, bool) or
            attachment_mode not in (None, ATTACHMENT_MODE) or
            (drift_m, rotation_rad) not in allowed):
        raise ValueError('Unsupported explicit payload motion domain')
    if not raw_spheres:
        raise ValueError('Complete original flight payload geometry is missing')
    target, jaw = frozen_reference['target'], frozen_reference['jaw']
    jaw_rotation = quaternion_rotation_xyzw(jaw['quaternion_xyzw']).T
    target_rotation = quaternion_rotation_xyzw(target['quaternion_xyzw'])
    target_position = np.asarray(target['position_world_m'], dtype=float)
    jaw_position = np.asarray(jaw['position_world_m'], dtype=float)
    if (target_position.shape != (3,) or jaw_position.shape != (3,) or
            not np.isfinite(target_position).all() or not np.isfinite(jaw_position).all()):
        raise ValueError('Original payload reference positions are invalid')
    translation = target_position - jaw_position
    com = np.asarray(target['com_body_m'])
    if com.shape != (3,) or not np.isfinite(com).all():
        raise ValueError('Original payload COM is invalid')
    result = []
    for sphere in raw_spheres:
        center, radius = np.asarray(sphere['center'], dtype=float), float(sphere['radius'])
        if (center.shape != (3,) or not np.isfinite(center).all() or
                not math.isfinite(radius) or radius <= 0):
            raise ValueError('Original payload sphere is invalid')
        reserve = (drift_m +
                   2 * math.sin(rotation_rad / 2) * (np.linalg.norm(center-com) + radius))
        result.append({'center': (jaw_rotation @ (target_rotation @ center + translation)).tolist(),
                       'radius': float(radius + reserve)})
    return result


def flight_payload_cover(raw_spheres, frozen_reference):
    return payload_motion_cover(raw_spheres, frozen_reference,
                                CARRIED_FLIGHT_DRIFT_M, CARRIED_FLIGHT_ROTATION_RAD)


def assisted_payload_cover(raw_spheres, frozen_reference):
    """Fixed visual attachment cover, with its small explicit synchronization margin."""
    return payload_motion_cover(raw_spheres, frozen_reference, ASSISTED_DRIFT_M,
                                ASSISTED_ROTATION_RAD, attachment_mode=ATTACHMENT_MODE)


class CarryEnvelope:
    def __init__(self, dc, robot_path, spheres, joint_uncertainty_rad=.02):
        self.dc, self.robot_path = dc, str(robot_path)
        self.spheres = spheres
        self.uncertainty = float(joint_uncertainty_rad)
        if not math.isfinite(self.uncertainty) or not 0 < self.uncertainty <= .1:
            raise ValueError('Invalid carry joint uncertainty')
        tree = ET.parse(URDF_PATH).getroot()
        self.by_child = {joint.find('child').get('link'): joint for joint in tree.findall('joint')}
        self.handles = {}
        self.arrays = {}
        self.margins = {}
        from omni.isaac.dynamic_control import _dynamic_control
        for link, cover in spheres.items():
            self.handles[link] = dc.get_rigid_body(self.robot_path + '/base_link/' + link)
            if self.handles[link] == _dynamic_control.INVALID_HANDLE:
                raise ValueError('Missing actual envelope body: ' + link)
            self.arrays[link] = (np.asarray([sphere['center'] for sphere in cover]),
                                 np.asarray([sphere['radius'] for sphere in cover]))
            self.margins[link] = self._joint_margin(link, *self.arrays[link])

    def _joint_margin(self, link, centers, radii, joint_bounds=None):
        """All-angle lever-arm upper bound for each perturbed ancestor joint.

        Each descendant translation has invariant length under rotations.
        Triangle inequality bounds distance to every ancestor's rotation axis,
        including downstream joint perturbations. Telescoping individual joint
        perturbations then bounds full simultaneous +/- uncertainty changes.
        """
        distance = np.linalg.norm(centers, axis=1) + radii
        margin = np.zeros_like(distance)
        while link != 'base_link':
            joint = self.by_child[link]
            name = joint.get('name')
            if joint_bounds is not None and name in joint_bounds:
                bound = joint_bounds[name]
                if (isinstance(bound, bool) or not math.isfinite(bound)
                        or not 0 < bound <= self.uncertainty):
                    raise ValueError('Per-joint departure bound exceeds the original uncertainty')
                margin += 2 * math.sin(bound / 2) * distance
            elif joint_bounds is None and name in (*ARM_JOINT_NAMES, GRIPPER_JOINT_NAME):
                margin += 2 * math.sin(self.uncertainty / 2) * distance
            origin = joint.find('origin')
            translation = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ') if origin is not None else np.zeros(3)
            distance += np.linalg.norm(translation)
            link = joint.find('parent').get('link')
        return margin

    def radius(self, base_position, payload_spheres=None, relative_slip_m=.01):
        if not math.isfinite(relative_slip_m) or relative_slip_m < 0:
            raise ValueError('Invalid payload slip margin')
        maximum, critical = 0.0, None
        for link, (centers, radii) in self.arrays.items():
            pose = self.dc.get_rigid_body_pose(self.handles[link])
            rotation = quaternion_rotation_xyzw(pose.r)
            world_centers = centers @ rotation.T + np.asarray(pose.p)
            bounds = np.linalg.norm(world_centers - base_position, axis=1) + radii + self.margins[link]
            value = float(bounds.max())
            if value > maximum:
                maximum, critical = value, link
        if payload_spheres:
            centers = np.asarray([sphere['center'] for sphere in payload_spheres])
            radii = np.asarray([sphere['radius'] for sphere in payload_spheres])
            pose = self.dc.get_rigid_body_pose(self.handles['so100_gripper'])
            world_centers = centers @ quaternion_rotation_xyzw(pose.r).T + np.asarray(pose.p)
            bounds = (np.linalg.norm(world_centers - base_position, axis=1) + radii +
                      self._joint_margin('so100_gripper', centers, radii) + relative_slip_m)
            value = float(bounds.max())
            if value > maximum:
                maximum, critical = value, 'original_payload'
        if not math.isfinite(maximum) or maximum <= 0:
            raise ValueError('Physical carry collision envelope is invalid')
        return {'required_collision_radius_m': maximum, 'critical_link': critical,
                'joint_uncertainty_rad': self.uncertainty,
                'payload_relative_slip_margin_m': relative_slip_m if payload_spheres else 0.0}
