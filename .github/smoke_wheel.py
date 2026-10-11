"""Build, reset, step and render every public RoboEval task from an installed wheel.

Run outside the source tree so `roboeval` resolves to the installed package. Fails if any
task cannot load its models, which is what the wheel's asset exclusions could break.
"""

import importlib
import inspect
import sys

import roboeval.const
from roboeval.action_modes import JointPositionActionMode
from roboeval.robots.configs.panda import BimanualPanda
from roboeval.roboeval_env import RoboEvalEnv
from roboeval.utils.observation_config import CameraConfig, ObservationConfig

# Broken upstream: its preset defines LighterBreakfastTray but the task looks up BreakfastTray.
KNOWN_BROKEN = {"DragOverAndLiftTray"}
MODULES = ["lift_pot", "manipulation", "stack_books", "pack_objects", "lift_tray", "rotate_utility_objects"]
CAMERAS = ("head", "left_wrist", "right_wrist")

assert "site-packages" in str(roboeval.const.PACKAGE_PATH), roboeval.const.PACKAGE_PATH
assert roboeval.const.THIRD_PARTY_PATH.is_relative_to(roboeval.const.PACKAGE_PATH)

tasks = []
for module_name in MODULES:
    module = importlib.import_module(f"roboeval.envs.{module_name}")
    for name, cls in vars(module).items():
        if (inspect.isclass(cls) and issubclass(cls, RoboEvalEnv) and cls.__module__ == module.__name__
                and not name.startswith("_") and getattr(cls, "_PRESET_PATH", None)
                and name not in KNOWN_BROKEN):
            tasks.append((name, cls))

failures = []
for name, cls in tasks:
    try:
        env = cls(
            action_mode=JointPositionActionMode(floating_base=True, absolute=True, ee=True, floating_dofs=[]),
            observation_config=ObservationConfig(cameras=[
                CameraConfig(name=c, rgb=True, depth=False, resolution=(64, 64)) for c in CAMERAS
            ]),
            render_mode=None,
            robot_cls=BimanualPanda,
            control_frequency=20,
        )
        env.reset(seed=0)
        obs, *_ = env.step(None)  # physics-only step
        for c in CAMERAS:
            assert obs[f"rgb_{c}"].shape == (3, 64, 64) and obs[f"rgb_{c}"].any(), f"blank {c} render"
        env.close()
        print(f"ok   {name}")
    except Exception as error:  # noqa: BLE001
        failures.append(name)
        print(f"FAIL {name}: {type(error).__name__}: {error}")

print(f"{len(tasks) - len(failures)}/{len(tasks)} tasks ok")
sys.exit(1 if failures or len(tasks) < 30 else 0)
