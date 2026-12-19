# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Couple a FlashNeRD ANYmal C to a free box simulated by MuJoCo Warp.

Launch the box at a standing robot, or pass an exported velocity policy to walk into the box.
Use --coupling fast for one impulse exchange or --coupling admm for Newton's iterative solver.
See the neural robot dynamics guide for recording, training and policy export commands.
"""

import argparse
from pathlib import Path

import newton
import numpy as np
import torch
import warp as wp
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCollisionPipelineCfg
from isaaclab_newton.physics.coupling import CouplerAdmmCfg, CouplerEntryCfg
from isaaclab_newton.sim.schemas import NewtonCollisionCfg
from scipy.spatial import ConvexHull

from pxr import Sdf, Usd, UsdGeom, UsdPhysics, Vt

import isaaclab.sim as sim_utils
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.assets import RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnv, ManagerBasedRLEnvCfg
from isaaclab.envs.mdp import reset_scene_to_default
from isaaclab.managers import EventTermCfg
from isaaclab.scene import CollisionGroupCfg

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config

TASK = "IsaacContrib-Velocity-Flat-AnymalC"


def _contact_hull(points: np.ndarray, *, tolerance: float = 0.001, max_vertices: int = 128) -> newton.Mesh:
    """Fit a link hull until its maximum plane error is within tolerance [m] or the vertex budget is full."""
    points = points[ConvexHull(points).vertices]
    selected = np.unique([points.argmin(axis=0), points.argmax(axis=0)])
    # The most distant vertex preserves protrusions on the torso and hips under a tight budget.
    while len(selected) < max_vertices:
        planes = ConvexHull(points[selected]).equations
        distance = points @ planes[:, :3].T + planes[:, 3]
        vertex, face = np.unravel_index(distance.argmax(), distance.shape)
        if distance[vertex, face] <= tolerance:
            break
        selected = np.append(selected, vertex)
    return newton.Mesh(points[selected], [], maxhullvert=max_vertices, compute_inertia=False).compute_convex_hull()


def _spawn_robot(*args, **kwargs) -> Usd.Prim:
    """Add a convex hull for each visible link and retain the task's locomotion shapes."""
    root = sim_utils.spawn_from_usd(*args, **kwargs)
    cache = UsdGeom.XformCache(0)
    links = {}
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh) or "collisions" in str(prim.GetPath()).lower():
            continue
        mesh = UsdGeom.Mesh(prim)
        if mesh.ComputeVisibility() == "invisible" or mesh.ComputePurpose() in ("proxy", "guide"):
            continue
        body = prim
        while body and not body.HasAPI(UsdPhysics.RigidBodyAPI):
            body = body.GetParent()
        if body:
            local, _ = cache.ComputeRelativeTransform(prim, body)
            transform = np.asarray(local)
            points = np.asarray(mesh.GetPointsAttr().Get()) @ transform[:3, :3] + transform[3, :3]
            links.setdefault(body, []).append(points)
    for body, chunks in links.items():
        hull = _contact_hull(np.concatenate(chunks))
        shape = UsdGeom.Mesh.Define(root.GetStage(), body.GetPath().AppendChild("contact_hull"))
        shape.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(hull.vertices))
        shape.CreateFaceVertexCountsAttr([3] * (len(hull.indices) // 3))
        shape.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(hull.indices))
        shape.CreateSubdivisionSchemeAttr("none")
        shape.CreatePurposeAttr("guide")
        shape.CreateVisibilityAttr("invisible")
        shape.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(shape.GetPointsAttr().Get()))
        prim = shape.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
        prim.CreateAttribute("newton:maxHullVertices", Sdf.ValueTypeNames.Int).Set(hull.maxhullvert)
    return root


def configure(cfg: ManagerBasedRLEnvCfg, coupling: str, *, walk: bool) -> None:
    """Add one box per world and select who resolves its contacts with the robot."""
    if coupling not in ("fast", "admm"):
        raise ValueError(f"Unknown coupling mode: {coupling!r}")
    # Cover a frame of closing motion without inflating the physical shapes.
    contact_gap = 0.08
    cfg.scene.box = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Box",
        spawn=sim_utils.CuboidCfg(
            size=(0.4, 0.4, 0.4),
            mass_props=sim_utils.MassCfg(mass=5.0),
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(rigid_body_enabled=True),
            collision_props=[
                sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True),
                NewtonCollisionCfg(contact_gap=contact_gap),
            ],
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.72, 0.35, 0.12)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(1.4, 0.0, 0.205) if walk else (1.0, 0.0, 0.61),
            lin_vel=(0.0, 0.0, 0.0) if walk else (-2.5, 0.0, 0.0),
        ),
    )
    # Use the link hulls against the box and to catch the torso and legs when
    # the robot tips. Only the original foot shapes should touch the floor.
    cfg.scene.robot.spawn.func = _spawn_robot
    cfg.scene.collision_filter = {
        "floor": CollisionGroupCfg(prim_path_exprs=(cfg.scene.terrain.prim_path + "/.*",)),
        "box": CollisionGroupCfg(
            prim_path_exprs=(f"{cfg.scene.box.prim_path}/.*",),
            filtered_groups=("links", "foot_hulls", "floor"),
            invert_filtered_groups=True,
        ),
        "links": CollisionGroupCfg(
            prim_path_exprs=(f"{cfg.scene.robot.prim_path}/.*/contact_hull",),
            filtered_groups=("box", "floor"),
            invert_filtered_groups=True,
        ),
        "foot_hulls": CollisionGroupCfg(
            prim_path_exprs=(f"{cfg.scene.robot.prim_path}/.*_FOOT/contact_hull",),
            filtered_groups=("floor",),
        ),
    }
    physics = cfg.sim.physics
    physics.collision_cfg = NewtonCollisionPipelineCfg(
        rigid_contact_max=128 * cfg.scene.num_envs, speculative_contact_gap_max=contact_gap
    )
    robot = physics.solver_cfg
    if coupling == "fast":
        from newton.solvers.experimental.coupled import FloatingBaseCoupling

        robot.coupling = FloatingBaseCoupling(nconmax=64)
        robot.overlap_inference = True
    else:
        # Only the box needs contacts with the floor. The checkpoint already models foot support.
        physics.solver_cfg = CouplerAdmmCfg(
            entries=[
                CouplerEntryCfg(name="robot", solver_cfg=robot, bodies=[cfg.scene.robot.prim_path]),
                CouplerEntryCfg(
                    name="box",
                    solver_cfg=MJWarpSolverCfg(
                        nconmax=16, njmax=64, cone="elliptic", use_mujoco_contacts=False, use_speculative_contacts=True
                    ),
                    bodies=[cfg.scene.box.prim_path],
                    include_static_shapes=True,
                ),
            ],
            outer_contact_entry="box",
            contact_pairs=[("robot", "box")],
            # Exchange forces at the full 20 ms learning timestep. Light feet and
            # simultaneous contacts need more iterations than a single torso impact.
            iterations=80,
            rho=1.5,
            baumgarte=1.0,
            rigid_contact_matching="latest",
        )

    # Use identical resets and observations in both modes. Playback needs no reward or contact sensors.
    cfg.events = {
        "reset_scene": EventTermCfg(func=reset_scene_to_default, mode="reset", params={"reset_joint_targets": True})
    }
    cfg.scene.contact_forces = None
    cfg.terminations.base_contact = None
    cfg.rewards = {}
    cfg.observations.policy.enable_corruption = False
    command = cfg.commands.base_velocity
    command.rel_standing_envs = command.rel_heading_envs = 0.0
    command.heading_command = command.debug_vis = False
    command.ranges.heading = None
    command.ranges.lin_vel_x = (0.8, 0.8) if walk else (0.0, 0.0)
    command.ranges.lin_vel_y = command.ranges.ang_vel_z = (0.0, 0.0)


@torch.inference_mode()
def run(env: ManagerBasedRLEnv, policy_path: Path | None, steps: int, clip_actions: float | None) -> None:
    """Drive the robot through the task's ordinary joint targets."""
    policy = torch.jit.load(str(policy_path), map_location=env.device).eval() if policy_path else None
    obs, _ = env.reset()
    action = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
    start = {name: env.scene[name].data.root_pos_w.torch[:, :2].clone() for name in ("robot", "box")}
    for _ in range(steps):
        if policy is not None:
            action = policy(obs["policy"])
            if clip_actions is not None:
                action = action.clamp(-clip_actions, clip_actions)
        obs, _, _, _, _ = env.step(action)
    print(f"Mean displacement over {steps * env.step_dt:.2f} s")
    for name, initial in start.items():
        dx, dy = (env.scene[name].data.root_pos_w.torch[:, :2] - initial).mean(dim=0).tolist()
        print(f"  {name:5s}  x {dx:+.3f} m  y {dy:+.3f} m")


def main() -> None:
    wp.config.enable_backward = False
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coupling", choices=("fast", "admm"), default="fast")
    parser.add_argument("--checkpoint", type=Path, help="FlashNeRD checkpoint. Defaults to the task's trained model.")
    parser.add_argument("--policy", type=Path, help="Trusted TorchScript walking policy exported by RSL-RL.")
    parser.add_argument("--num_envs", type=int, default=1)
    parser.add_argument("--steps", type=int, default=175)
    add_launcher_args(parser)
    args = parser.parse_args()
    if args.steps < 1 or args.num_envs < 1:
        parser.error("--steps and --num_envs must be positive")
    # Use the same action limits as training when playing back an exported policy.
    agent_entry = "rsl_rl_cfg_entry_point" if args.policy else None
    cfg, agent = resolve_task_config(TASK, agent_entry, overrides=["physics=newton_nerd"], play_mode=True)
    cfg.scene.num_envs = args.num_envs
    cfg.seed = 0
    if args.checkpoint:
        cfg.sim.physics.solver_cfg.checkpoint = str(args.checkpoint)
    configure(cfg, args.coupling, walk=args.policy is not None)
    with launch_simulation(cfg, args):
        env = ManagerBasedRLEnv(cfg)
        try:
            run(env, args.policy, args.steps, agent.clip_actions if agent is not None else None)
        finally:
            env.close()


if __name__ == "__main__":
    main()
