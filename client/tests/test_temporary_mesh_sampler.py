import json
import tempfile
import time
import unittest
from pathlib import Path
import numpy as np
from benchmark_eval.runtime.temporary_mesh_sampler import TemporaryMeshSampler
from benchmark_eval.client.relative_grounding_policy_client import camera_point_to_base


class MeshCaptureTest(unittest.TestCase):
    def sampler(self,fail=False):
        s=TemporaryMeshSampler.__new__(TemporaryMeshSampler);events=[]
        def op(name,args,deadline):
            events.append(name)
            if name=='begin':return {'changed_wall_s':1,'token':'t'}
            if name=='restore_pending':return {'restored_wall_s':5,'all_properties_restored':True}
            return {'stationary_exposure_bracket_verified':True}
        calls=[]
        def fresh(after,deadline):
            calls.append(after)
            if fail and len(calls)==1:raise TimeoutError('depth missing')
            return {'wall_stamp':after+1,'stamp':[int(after+1),0],
                    'rgb':np.zeros((480,640,3),dtype=np.uint8),
                    'depth':np.ones((480,640),dtype=np.float32),'K':np.eye(3)}
        s.operation=op;s.fresh=fresh
        return s,events,calls

    def test_restores_and_flushes_after_depth_failure(self):
        s,events,calls=self.sampler(fail=True)
        with tempfile.TemporaryDirectory() as t:
            output=Path(t)/'capture'
            with self.assertRaises(TimeoutError):s.capture(output,time.monotonic()+10)
            self.assertIn('restore_pending',events)
            self.assertEqual(len(calls),3)
            self.assertTrue((output/'restored_rgb.png').exists())
            self.assertTrue(json.loads((output/'capture.json').read_text())['visibility_restore']['all_properties_restored'])

    def test_success_preserves_raw_float32_depth_and_separate_stamps(self):
        s,events,calls=self.sampler()
        with tempfile.TemporaryDirectory() as t:
            measured,receipt=s.capture(Path(t)/'capture',time.monotonic()+10)
            depth=np.load(Path(t)/'capture/depth_mesh.npz')['depth_m']
            self.assertEqual(depth.dtype,np.float32)
            self.assertNotEqual(receipt['depth_stamp'],receipt['restored_stamp'])
            self.assertEqual(events,['begin','guard_check','restore_pending','guard_check'])

    def test_lost_begin_ack_still_restores_owned_transaction(self):
        s,events,calls=self.sampler()
        operation=s.operation
        def lost_ack(name,args,deadline):
            if name=='begin':raise TimeoutError('begin response lost after edit')
            return operation(name,args,deadline)
        s.operation=lost_ack
        with tempfile.TemporaryDirectory() as t:
            with self.assertRaisesRegex(TimeoutError,'begin response lost'):
                s.capture(Path(t)/'capture',time.monotonic()+10)
            self.assertIn('restore_pending',events)
            self.assertEqual(len(calls),2)

    def test_camera_conversion_uses_optical_axis_and_translation(self):
        transform=np.eye(4);transform[:3,3]=[.2,.3,.4]
        response={'status':'ok','frame':'camera_optical','units':'m','point_camera_m':[1,2,3]}
        np.testing.assert_allclose(camera_point_to_base(response,{'T_base_camera_usd':transform.tolist()}),[1.2,-1.7,-2.6])
        response['frame']='world'
        with self.assertRaises(ValueError):camera_point_to_base(response,{'T_base_camera_usd':transform.tolist()})


if __name__=='__main__':unittest.main()
