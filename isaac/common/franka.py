"""A Franka Panda driven by differential IK on ``panda_hand`` (Isaac Sim core API only).

The same control law the demos were tuned with: every PHYSICS step the joint position targets of the arm are
``q + pinv(J) [dp, d_axis_angle]`` (Jacobian of the hand body, pose error to the stored target, gain 1), the joints
are implicit PD drives (400 / 80 arm, 2000 / 100 fingers), gravity is off for the robot's links.  The gripper is
binary: closed = both finger targets 0, open = ``open_width / 2`` each.

Frames: the hand target is a pose of the ``panda_hand`` link in the WORLD frame (wxyz).  With the robot base at
``base_pos`` and no base rotation, the demos' "env-local" poses are world poses.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np

from . import sim as S

FRANKA_USD = S.ASSETS / "franka" / "panda_instanceable.usd"

ARM_JOINTS = [f"panda_joint{i}" for i in range(1, 8)]
FINGER_JOINTS = ["panda_finger_joint1", "panda_finger_joint2"]


class Franka:
    def __init__(
        self,
        sim: "S.Sim",
        prim_path: str = "/World/Franka",
        base_pos: Sequence[float] = (0.0, 0.0, 0.0),
        init_q: Optional[Dict[str, float]] = None,
        usd: Optional[str] = None,
        ee_body: str = "panda_hand",
        arm_gains=(400.0, 80.0),
        arm_effort=(87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0),
        finger_gains=(2.0e3, 1.0e2),
        finger_effort: float = 200.0,
        finger_open: float = 0.04,
        has_fingers: bool = True,
        self_collisions: bool = True,
        solver_iterations=(8, 0),
        max_depenetration_velocity: float = 5.0,
    ):
        from pxr import PhysxSchema, UsdPhysics

        self.sim = sim
        self.prim_path = prim_path
        self.base_pos = np.asarray(base_pos, dtype=np.float64)
        self.ee_body = ee_body
        self.finger_open = finger_open
        self.has_fingers = has_fingers
        self._arm_gains, self._arm_effort = arm_gains, arm_effort
        self._finger_gains, self._finger_effort = finger_gains, finger_effort
        self.init_q = dict(init_q or {})
        stage = sim.stage
        prim = S.add_reference(stage, prim_path, str(usd or FRANKA_USD), pos=base_pos)
        # rigid bodies: no gravity (the PD drives hold the arm), bounded depenetration
        for p in iter_prims(prim):
            if p.HasAPI(UsdPhysics.RigidBodyAPI):
                rb = PhysxSchema.PhysxRigidBodyAPI.Apply(p)
                rb.CreateDisableGravityAttr(True)
                rb.CreateMaxDepenetrationVelocityAttr(float(max_depenetration_velocity))
            if p.HasAPI(UsdPhysics.ArticulationRootAPI):
                art = PhysxSchema.PhysxArticulationAPI.Apply(p)
                art.CreateEnabledSelfCollisionsAttr(bool(self_collisions))
                art.CreateSolverPositionIterationCountAttr(int(solver_iterations[0]))
                art.CreateSolverVelocityIterationCountAttr(int(solver_iterations[1]))
        self.art = None
        self.target_pos: Optional[np.ndarray] = None
        self.target_quat: Optional[np.ndarray] = None
        self.gripper_closed = False
        self.ik_enabled = True
        sim.pre_physics.append(self._apply)

    # ------------------------------------------------------------------ after sim.start()
    def initialize(self):
        from isaacsim.core.prims import Articulation, RigidPrim

        self.art = Articulation(prim_paths_expr=self.prim_path, name=self.prim_path.strip("/").replace("/", "_"))
        self.art.initialize()
        self.hand = RigidPrim(prim_paths_expr=f"{self.prim_path}/{self.ee_body}", name=f"{self.ee_body}_view")
        self.hand.initialize()
        names = list(self.art.dof_names)
        self.dof_names = names
        self.arm_idx = np.array([names.index(n) for n in ARM_JOINTS])
        self.finger_idx = np.array([names.index(n) for n in FINGER_JOINTS]) if self.has_fingers else np.array([], int)
        bodies = list(self.art.body_names)
        self.ee_jac_idx = bodies.index(self.ee_body) - 1  # fixed base: the root link has no Jacobian row
        n = len(names)
        kp, kd = np.zeros((1, n)), np.zeros((1, n))
        eff = np.zeros((1, n))
        kp[0, self.arm_idx], kd[0, self.arm_idx] = self._arm_gains
        eff[0, self.arm_idx] = self._arm_effort
        if self.has_fingers:
            kp[0, self.finger_idx], kd[0, self.finger_idx] = self._finger_gains
            eff[0, self.finger_idx] = self._finger_effort
        other = [i for i in range(n) if i not in set(self.arm_idx) | set(self.finger_idx)]
        if other:  # extra joints of a tool variant keep their authored drives
            kp0, kd0 = self.art.get_gains()
            kp[0, other], kd[0, other] = kp0[0, other], kd0[0, other]
            eff[0, other] = self.art.get_max_efforts()[0, other]
        self.art.set_gains(kps=kp, kds=kd)
        self.art.set_max_efforts(eff)
        limits = self.art.get_dof_limits()[0]
        self.q_lo, self.q_hi = limits[:, 0].copy(), limits[:, 1].copy()
        self.reset()

    def reset(self, init_q: Optional[Dict[str, float]] = None):
        """Teleport to the initial joint configuration and hold it."""
        if init_q is not None:
            self.init_q = dict(init_q)
        q = np.zeros((1, len(self.dof_names)))
        for i, name in enumerate(self.dof_names):
            q[0, i] = float(self.init_q.get(name, 0.0))
        self.art.set_joint_positions(q)
        self.art.set_joint_velocities(np.zeros_like(q))
        self.art.set_joint_position_targets(q)
        self._q_target = q.copy()
        self.target_pos = self.target_quat = None
        self.gripper_closed = False

    # ------------------------------------------------------------------ state
    def hand_pose(self):
        """``(pos (3,), quat wxyz (4,))`` of the controlled link in the world frame."""
        p, q = self.hand.get_world_poses()
        return np.asarray(p[0], dtype=np.float64), np.asarray(q[0], dtype=np.float64)

    def hand_pose7(self) -> np.ndarray:
        p, q = self.hand_pose()
        return np.concatenate([p, q])

    def joint_positions(self) -> np.ndarray:
        return np.asarray(self.art.get_joint_positions()[0], dtype=np.float64)

    def gripper_width(self) -> float:
        if not self.has_fingers:
            return 0.0
        return float(self.joint_positions()[self.finger_idx].sum())

    # ------------------------------------------------------------------ commands
    def set_target(self, pos, quat, gripper_closed: Optional[bool] = None):
        self.target_pos = np.asarray(pos, dtype=np.float64).copy()
        q = np.asarray(quat, dtype=np.float64)
        self.target_quat = q / np.linalg.norm(q)
        if gripper_closed is not None:
            self.gripper_closed = bool(gripper_closed)

    def set_target7(self, pose7, gripper_closed: Optional[bool] = None):
        self.set_target(pose7[:3], pose7[3:7], gripper_closed)

    def hold(self):
        """Target = where the hand is now."""
        p, q = self.hand_pose()
        self.set_target(p, q)

    def set_joint_targets(self, q_arm):
        """Joint-space command of the arm (bypasses the IK until the next ``set_target``)."""
        self.target_pos = self.target_quat = None
        self._q_target[0, self.arm_idx] = np.asarray(q_arm, dtype=np.float64)

    def _apply(self):
        """Pre-physics: differential IK to the stored hand target + the finger targets."""
        if self.art is None:
            return
        q = self.joint_positions()
        if self.ik_enabled and self.target_pos is not None:
            jac = np.asarray(self.art.get_jacobians()[0], dtype=np.float64)
            J = jac[self.ee_jac_idx][:, self.arm_idx]
            p, quat = self.hand_pose()
            err = np.concatenate([self.target_pos - p, S.quat_error_axis_angle(self.target_quat, quat)])
            dq = np.linalg.pinv(J) @ err
            self._q_target[0, self.arm_idx] = q[self.arm_idx] + dq
        if self.has_fingers:
            self._q_target[0, self.finger_idx] = 0.0 if self.gripper_closed else self.finger_open
        self._q_target[0] = np.clip(self._q_target[0], self.q_lo, self.q_hi)
        self.art.set_joint_position_targets(self._q_target)


def iter_prims(root):
    from pxr import Usd

    return Usd.PrimRange(root)
