"""Observation terms with real-robot sensor errors (2026-11-30).

* joint_pos_rel_cal: joint position as the motor reports it, q + calibration offset (offset lives in the
  DelayedJointPositionAction term, which also shifts the applied targets).
* projected_gravity_tilt / base_ang_vel_tilt: IMU mounted with a fixed tilt. The per-env mount rotation is
  sampled at reset by the event ``randomize_imu_tilt`` (identity before the first reset).
"""
from __future__ import annotations

import torch
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def joint_pos_rel_cal(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
                      action_name: str = "joint_pos") -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    q = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    am = getattr(env, "action_manager", None)
    if am is not None and action_name in am.active_terms:
        q = q + am.get_term(action_name).cal_offset
    return q


def _imu_mount(env, asset):
    q = getattr(env, "_imu_mount_quat", None)
    if q is None or q.shape[0] != env.num_envs:
        q = torch.zeros(env.num_envs, 4, device=asset.device)
        q[:, 0] = 1.0
        env._imu_mount_quat = q
    return q


def projected_gravity_tilt(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    return math_utils.quat_apply_inverse(_imu_mount(env, asset), asset.data.projected_gravity_b)


def base_ang_vel_tilt(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    return math_utils.quat_apply_inverse(_imu_mount(env, asset), asset.data.root_ang_vel_b)
