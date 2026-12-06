"""Fail closed when a replacement USD silently omits HY body colliders."""
from pxr import Usd, UsdPhysics
from isaaclab.sim import get_current_stage

BODY_NAMES = ["base"] + [f"{leg}_{part}" for leg in ("LF", "LH", "RF", "RH")
                         for part in ("hip", "thigh", "calf", "foot")]


def audit_body_collisions(env, env_ids=None):
    root = get_current_stage().GetPrimAtPath("/World/envs/env_0/Robot")
    if not root.IsValid():
        raise RuntimeError("HY_1021 collision audit: env_0 Robot is missing")
    found = {name: [] for name in BODY_NAMES}
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            body = prim
            while body.IsValid() and not body.HasAPI(UsdPhysics.RigidBodyAPI):
                body = body.GetParent()
            if body.IsValid() and body.GetName() in found:
                if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
                    found[body.GetName()].append(str(prim.GetPath()))
    missing = [name for name, colliders in found.items() if not colliders]
    if missing:
        raise RuntimeError(f"HY_1021 requires terrain colliders on ALL 17 bodies; missing: {missing}")
    print("[HY collision audit] all 17 bodies have enabled colliders (base + 12 leg links + 4 wheels).")
    env._hy1021_collision_audit = found
