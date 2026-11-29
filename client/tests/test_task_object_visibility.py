"""Real OpenUSD composition/rollback fixtures; no simulated controller or IPC."""
from pathlib import Path
import tempfile
import unittest

from benchmark_eval.runtime.task_object_visibility import isolate_task_objects

try:
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
except ImportError:
    Usd = None


@unittest.skipIf(Usd is None, 'requires OpenUSD')
class TaskObjectVisibilityTests(unittest.TestCase):
    def scene(self, directory, *, hidden_scope=False):
        directory = Path(directory)
        environment = Usd.Stage.CreateNew(str(directory/'environment.usda'))
        UsdGeom.Xform.Define(environment, '/Environment')
        room = UsdGeom.Mesh.Define(environment, '/Environment/RoomMesh')
        room.CreatePointsAttr([Gf.Vec3f(0,0,0),Gf.Vec3f(1,0,0),Gf.Vec3f(0,1,0)])
        UsdPhysics.CollisionAPI.Apply(room.GetPrim()).CreateCollisionEnabledAttr(True)
        UsdGeom.Xform.Define(environment, '/Environment/StaticFurniture')
        environment.GetRootLayer().Save()
        prop = Usd.Stage.CreateNew(str(directory/'usd_prop.usda'))
        UsdGeom.Xform.Define(prop, '/Prop')
        UsdGeom.Mesh.Define(prop, '/Prop/ActualGeometry').CreateVisibilityAttr(UsdGeom.Tokens.invisible)
        prop.GetRootLayer().Save()
        stage = Usd.Stage.CreateNew(str(directory/'scene.usda'))
        UsdGeom.Xform.Define(stage, '/World')
        scope = UsdGeom.Xform.Define(stage, '/World/gauss')
        scope.GetPrim().GetReferences().AddReference(str(directory/'environment.usda'), '/Environment')
        scope.AddTranslateOp().Set(Gf.Vec3d(1,2,3))
        if hidden_scope: scope.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
        target = UsdGeom.Xform.Define(stage, '/World/gauss/target')
        target.GetPrim().GetReferences().AddReference(str(directory/'usd_prop.usda'), '/Prop')
        target.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
        target.AddTranslateOp().Set(Gf.Vec3d(4,5,6))
        UsdPhysics.CollisionAPI.Apply(target.GetPrim()).CreateCollisionEnabledAttr(True)
        other = UsdGeom.Xform.Define(stage, '/World/gauss/other')
        other.GetPrim().GetReferences().AddReference(str(directory/'usd_prop.usda'), '/Prop')
        UsdGeom.Xform.Define(stage, '/World/Robot')
        UsdGeom.Mesh.Define(stage, '/World/scene_collision')
        stage.GetRootLayer().Save()
        return stage

    def visibility(self, stage, path):
        return UsdGeom.Imageable(stage.GetPrimAtPath(path)).ComputeVisibility()

    def test_only_authored_direct_task_props_change_in_session_and_usd_props_work(self):
        with tempfile.TemporaryDirectory() as temporary:
            stage=self.scene(temporary)
            original={path: path.read_bytes() for path in Path(temporary).glob('*.usda')}
            root_text=stage.GetRootLayer().ExportToString()
            gauss=stage.GetPrimAtPath('/World/gauss')
            target=stage.GetPrimAtPath('/World/gauss/target')
            original_transforms={str(prim.GetPath()):UsdGeom.Xformable(prim).GetLocalTransformation()
                                 for prim in (gauss,target)}
            old_edit_target=stage.GetEditTarget().GetLayer().identifier
            result=isolate_task_objects(stage, '/World/gauss/target', ['/World/gauss'])
            self.assertEqual(['/World/gauss/target'], result['visible_paths'])
            self.assertEqual(['/World/gauss/other'], result['hidden_paths'])
            self.assertEqual('session', result['edit_layer'])
            self.assertEqual(UsdGeom.Tokens.inherited, self.visibility(stage,'/World/gauss/target'))
            self.assertEqual(UsdGeom.Tokens.inherited, self.visibility(stage,'/World/gauss/target/ActualGeometry'))
            self.assertEqual(UsdGeom.Tokens.invisible, self.visibility(stage,'/World/gauss/other'))
            for path in ('/World/gauss','/World/gauss/RoomMesh','/World/gauss/StaticFurniture',
                         '/World/Robot','/World/scene_collision'):
                self.assertEqual(UsdGeom.Tokens.inherited,self.visibility(stage,path))
            for prim in (gauss,target):
                self.assertEqual(original_transforms[str(prim.GetPath())],UsdGeom.Xformable(prim).GetLocalTransformation())
            for path in ('/World/gauss/RoomMesh','/World/gauss/target'):
                self.assertTrue(UsdPhysics.CollisionAPI(stage.GetPrimAtPath(path)).GetCollisionEnabledAttr().Get())
            self.assertEqual(old_edit_target,stage.GetEditTarget().GetLayer().identifier)
            self.assertEqual(root_text,stage.GetRootLayer().ExportToString())
            for path,data in original.items(): self.assertEqual(data,path.read_bytes())
            self.assertIsNone(stage.GetSessionLayer().GetPrimAtPath('/World/gauss/RoomMesh'))

    def test_missing_or_unscoped_target_fails_before_any_edit(self):
        with tempfile.TemporaryDirectory() as temporary:
            stage=self.scene(temporary)
            before=stage.GetSessionLayer().ExportToString()
            for target,roots in (('target',['/World/gauss']),('/World/gauss/missing',['/World/gauss']),
                ('/World/gauss/RoomMesh',['/World/gauss']),('/World/gauss/target',[]),
                ('/World/gauss/target',['/World/not_here']),('/World/gauss/target','/World/gauss')):
                with self.subTest(target=target,roots=roots),self.assertRaises(ValueError):
                    isolate_task_objects(stage,target,roots)
                self.assertEqual(before,stage.GetSessionLayer().ExportToString())

    def test_failed_final_visibility_verification_restores_exact_session_opinions(self):
        with tempfile.TemporaryDirectory() as temporary:
            stage=self.scene(temporary,hidden_scope=True)
            with Usd.EditContext(stage,stage.GetSessionLayer()):
                stage.GetPrimAtPath('/World/Robot').CreateAttribute('keep',Sdf.ValueTypeNames.String).Set('untouched')
                UsdGeom.Imageable(stage.GetPrimAtPath('/World/gauss/other')).CreateVisibilityAttr('inherited')
            before=stage.GetSessionLayer().ExportToString();root_before=stage.GetRootLayer().ExportToString()
            with self.assertRaisesRegex(RuntimeError,'verification failed'):
                isolate_task_objects(stage,'/World/gauss/target',['/World/gauss'])
            self.assertEqual(before,stage.GetSessionLayer().ExportToString())
            self.assertEqual(root_before,stage.GetRootLayer().ExportToString())
            self.assertIsNone(stage.GetSessionLayer().GetPrimAtPath('/World/gauss/target'))

    def test_absolute_identity_handles_equal_names_in_different_object_scopes(self):
        stage=Usd.Stage.CreateInMemory()
        for root in ('/World/A','/World/B'):
            UsdGeom.Xform.Define(stage,root)
            UsdGeom.Xform.Define(stage,root+'/same_name')
        result=isolate_task_objects(stage,'/World/B/same_name',['/World/A','/World/B','/World/A'])
        self.assertEqual(['/World/B/same_name'],result['visible_paths'])
        self.assertEqual(['/World/A/same_name'],result['hidden_paths'])
        self.assertEqual(['/World/A','/World/B'],result['object_roots'])

    def test_readonly_session_is_rejected_without_writing_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            stage=self.scene(temporary);before=stage.GetRootLayer().ExportToString()
            stage.GetSessionLayer().SetPermissionToEdit(False)
            with self.assertRaisesRegex(RuntimeError,'editable USD session'):
                isolate_task_objects(stage,'/World/gauss/target',['/World/gauss'])
            self.assertEqual(before,stage.GetRootLayer().ExportToString())


if __name__=='__main__':unittest.main()
