"""Register the wheel-legged robot training tasks for the lh_robot package."""
import gymnasium as gym
from . import agents

for terrain in ("Flat", "Rough"):
    task_id = f"Isaac-Velocity-{terrain}-HY-1021-v0"
    entry_point = f"{__name__}.environment:HY1021Env"
    if task_id in gym.registry and gym.spec(task_id).entry_point != entry_point:
        raise RuntimeError(f"{task_id} already belongs to another package; use a fresh process for this training copy")
    if task_id not in gym.registry:
        gym.register(
            id=task_id, entry_point=entry_point, disable_env_checker=True,
            kwargs={"env_cfg_entry_point": f"{__name__}.env_cfg:HY1021{terrain}EnvCfg",
                    "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_cfg:HY1021{terrain}RunnerCfg"},
        )
