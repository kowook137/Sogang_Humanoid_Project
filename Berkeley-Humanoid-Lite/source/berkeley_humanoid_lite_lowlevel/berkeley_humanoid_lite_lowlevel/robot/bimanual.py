# Copyright (c) 2025, The Berkeley Humanoid Lite Project Developers.

import struct
import time

import serial
import numpy as np

import berkeley_humanoid_lite_lowlevel.recoil as recoil


ARM_JOINT_NAMES = [
    "shoulder_pitch_joint",
    "shoulder_roll_joint",
    "shoulder_yaw_joint",
    "elbow_joint",
    "wrist_yaw_joint",
]


class Bimanual:
    def __init__(
        self,
        left_channel: str | None = "can0",
        right_channel: str | None = "can1",
        gripper_port: str | None = "/dev/ttyUSB0",
        # CAN device IDs in ARM_JOINT_NAMES order. Each arm is on its own bus,
        # so both arms may use the same IDs.
        left_ids: tuple = (1, 2, 3, 4, 5),
        right_ids: tuple = (1, 2, 3, 4, 5),
    ):
        """
        Set a channel/port to None to run without that part (e.g. left arm only:
        Bimanual(right_channel=None, gripper_port=None)).
        Disabled joints keep their slot in all arrays (always 10 joints + 2 gripper
        values), so observation/action shapes stay the same.
        """
        assert len(left_ids) == len(ARM_JOINT_NAMES)
        assert len(right_ids) == len(ARM_JOINT_NAMES)

        self.left_arm_transport = recoil.Bus(left_channel) if left_channel else None
        self.right_arm_transport = recoil.Bus(right_channel) if right_channel else None
        self.gripper = serial.Serial(gripper_port, 115200) if gripper_port else None

        # (bus or None, device_id, joint_name)
        self.joints = \
            [(self.left_arm_transport, i, f"left_{n}") for i, n in zip(left_ids, ARM_JOINT_NAMES)] + \
            [(self.right_arm_transport, i, f"right_{n}") for i, n in zip(right_ids, ARM_JOINT_NAMES)]

        self.joint_axis_directions = np.array([
            +1, +1, -1, -1, -1,
            -1, +1, -1, +1, -1,
            +1, +1,  # gripper
        ], dtype=np.float32)

        self.position_offsets = np.array([
            0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0,
            0.2, 0.2,  # gripper
        ], dtype=np.float32)

        self.joint_position_target = np.zeros(len(self.joints), dtype=np.float32)
        self.joint_position_measured = np.zeros(len(self.joints), dtype=np.float32)
        self.joint_velocity_measured = np.zeros(len(self.joints), dtype=np.float32)
        self.gripper_left_target = 0.5
        self.gripper_right_target = 0.5

    def active_joints(self):
        """Yields (index, bus, device_id, joint_name) for joints whose bus is connected."""
        for i, (bus, device_id, joint_name) in enumerate(self.joints):
            if bus is not None:
                yield i, bus, device_id, joint_name

    def start(self, kp=20, kd=2, torque_limit=1):
        self.joint_kp = np.zeros((len(self.joints),), dtype=np.float32)
        self.joint_kd = np.zeros((len(self.joints),), dtype=np.float32)
        self.torque_limit = np.zeros((len(self.joints),), dtype=np.float32)

        self.joint_kp[:] = kp
        self.joint_kd[:] = kd
        self.torque_limit[:] = torque_limit

        for i, bus, device_id, joint_name in self.active_joints():
            print(f"Initializing joint {joint_name} (id {device_id}):")
            print(f"  kp: {self.joint_kp[i]}, kd: {self.joint_kd[i]}, torque limit: {self.torque_limit[i]}")

            # Set the joint mode to idle
            bus.set_mode(device_id, recoil.Mode.IDLE)
            time.sleep(0.001)
            bus.write_position_kp(device_id, self.joint_kp[i])
            time.sleep(0.001)
            bus.write_position_kd(device_id, self.joint_kd[i])
            time.sleep(0.001)
            bus.write_torque_limit(device_id, self.torque_limit[i])
            time.sleep(0.001)
            bus.feed(device_id)
            bus.set_mode(device_id, recoil.Mode.POSITION)

            self.position_offsets[i] = bus.read_position_measured(device_id) * self.joint_axis_directions[i]

        print("Motors enabled")
        print(self.position_offsets)

    def stop(self):
        for _, bus, device_id, _ in self.active_joints():
            bus.set_mode(device_id, recoil.Mode.DAMPING)

        print("Entered damping mode. Press Ctrl+C again to exit.\n")

        try:
            while True:
                pass
        except KeyboardInterrupt:
            print("Exiting damping mode.")

        for _, bus, device_id, _ in self.active_joints():
            bus.set_mode(device_id, recoil.Mode.IDLE)

        for transport in (self.left_arm_transport, self.right_arm_transport):
            if transport is not None:
                transport.stop()

    def get_observations(self) -> np.ndarray:
        return np.concatenate([
            self.joint_position_measured[:],
            [self.gripper_left_target, self.gripper_right_target],
        ])

    def update_joint(self, joint_id):
        bus, device_id, _ = self.joints[joint_id]
        if bus is None:
            return

        # adjust direction and offset of target values
        position_target = (self.joint_position_target[joint_id] + self.position_offsets[joint_id]) * self.joint_axis_directions[joint_id]
        bus.transmit_pdo_2(device_id, position_target=position_target, velocity_target=0.0)

    def receive_joint(self, joint_id):
        bus, device_id, _ = self.joints[joint_id]
        if bus is None:
            return

        position_measured, velocity_measured = bus.receive_pdo_2(device_id)

        # adjust direction and offset of measured values
        if position_measured is not None:
            self.joint_position_measured[joint_id] = (position_measured * self.joint_axis_directions[joint_id]) - self.position_offsets[joint_id]
        if velocity_measured is not None:
            self.joint_velocity_measured[joint_id] = velocity_measured * self.joint_axis_directions[joint_id]

    def update_joint_group(self, joint_id_l, joint_id_r):
        # send to both arms first, then read both (same ordering as the original two-bus version)
        self.update_joint(joint_id_l)
        self.update_joint(joint_id_r)
        self.receive_joint(joint_id_l)
        self.receive_joint(joint_id_r)

    def update_joints(self):

        # communicate with actuators
        self.update_joint_group(0, 5)
        self.update_joint_group(1, 6)
        self.update_joint_group(2, 7)
        self.update_joint_group(3, 8)
        self.update_joint_group(4, 9)

        # communicate with gripper
        # 0.2: open
        # 0.85: closed
        # 0.9: tightly closed
        if self.gripper is not None:
            gripper_left_raw_value = 0.2 + self.gripper_left_target * 0.6
            gripper_right_raw_value = 0.2 + self.gripper_right_target * 0.6
            data = struct.pack("<ffb", gripper_left_raw_value, gripper_right_raw_value, 0x0C)
            self.gripper.write(data)

    def reset(self):
        obs = self.get_observations()
        return obs

    def step(self, actions: np.ndarray):
        """
        actions: np.ndarray of shape (n_joints, )
        """
        self.joint_position_target[:] = actions[0:10]
        if len(actions) >= 12:
            self.gripper_left_target = actions[10]
            self.gripper_right_target = actions[11]

        self.update_joints()

        obs = self.get_observations()

        return obs

    def check_connection(self):
        for _, bus, device_id, joint_name in self.active_joints():
            print(f"Pinging {joint_name} (id {device_id}) ... ", end="\t")
            result = bus.ping(device_id)
            if result:
                print("OK")
            else:
                print("ERROR")
            time.sleep(0.1)
