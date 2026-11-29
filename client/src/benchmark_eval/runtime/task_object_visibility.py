"""Pre-Play task-object isolation using the existing collection scope rule.

Only direct imageable children authored in the selected scene's root layer
are task objects. Referenced room geometry is deliberately not enumerated.
Call before runtime edits add new root-layer specs beneath the object roots.
"""
from __future__ import annotations

from typing import Any


def isolate_task_objects(stage: Any, target_path: str, object_roots: list[str] | tuple[str, ...]) -> dict[str, Any]:
    """Keep the exact target visible and hide other authored task roots.

    Edits are confined to the session layer. A failed visibility check restores
    its complete previous contents, including the absence of authored opinions.
    No source layer, transforms, physics properties or activation are modified.
    """
    from pxr import Sdf, Usd, UsdGeom

    if stage is None:
        raise ValueError('task isolation requires an open USD stage')

    def prim_path(value: Any, label: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(label+' must be an absolute prim path')
        path = Sdf.Path(value.strip())
        if not path.IsAbsolutePath() or not path.IsPrimPath() or path == Sdf.Path.absoluteRootPath:
            raise ValueError(label+' must be an absolute prim path')
        return str(path)

    target_path = prim_path(target_path, 'target_path')
    if not isinstance(object_roots, (list, tuple)) or not object_roots:
        raise ValueError('object_roots must contain the scene task-object scopes')
    roots = list(dict.fromkeys(prim_path(value, 'object root') for value in object_roots))
    authored_layer = stage.GetRootLayer()
    candidates = {}
    for root_path in roots:
        root = stage.GetPrimAtPath(root_path)
        if not root.IsValid():
            raise ValueError('task object root is missing: '+root_path)
        for child in root.GetChildren():
            if (child.IsValid() and child.IsA(UsdGeom.Imageable)
                    and authored_layer.GetPrimAtPath(child.GetPath()) is not None):
                candidates.setdefault(str(child.GetPath()), child)
    if not candidates:
        raise ValueError('scene roots contain no authored imageable task objects')
    if target_path not in candidates:
        raise ValueError('exact target is not an authored task object: '+target_path)

    session = stage.GetSessionLayer()
    if session is None or not session.permissionToEdit:
        raise RuntimeError('task isolation requires an editable USD session layer')
    original_session = session.ExportToString()
    try:
        with Usd.EditContext(stage, session):
            for path, prim in candidates.items():
                # The legacy pickup implementation could hide descendants.
                # Restore target descendants without changing its ancestors.
                subtree = Usd.PrimRange(prim) if path == target_path else (prim,)
                value = UsdGeom.Tokens.inherited if path == target_path else UsdGeom.Tokens.invisible
                for descendant in subtree:
                    if descendant.IsValid() and descendant.IsA(UsdGeom.Imageable):
                        if not UsdGeom.Imageable(descendant).GetVisibilityAttr().Set(value):
                            raise RuntimeError('could not author task visibility: '+str(descendant.GetPath()))
            for path, prim in candidates.items():
                visible = UsdGeom.Imageable(prim).ComputeVisibility() != UsdGeom.Tokens.invisible
                if visible != (path == target_path):
                    raise RuntimeError('task visibility verification failed: '+path)
    except Exception as error:
        if not session.ImportFromString(original_session):
            raise RuntimeError('task visibility failed and the session rollback failed') from error
        raise

    return {'enabled': True, 'mode': 'isolate', 'object_roots': roots, 'target_path': target_path,
            'object_paths': list(candidates), 'visible_paths': [target_path],
            'hidden_paths': [path for path in candidates if path != target_path],
            'edit_layer': 'session'}
