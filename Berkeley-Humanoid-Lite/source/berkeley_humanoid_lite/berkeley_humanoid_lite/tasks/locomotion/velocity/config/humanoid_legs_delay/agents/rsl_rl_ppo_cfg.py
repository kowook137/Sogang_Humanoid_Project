from isaaclab.utils import configclass

from berkeley_humanoid_lite.tasks.locomotion.velocity.config.humanoid.agents.rsl_rl_ppo_cfg import (
    BerkeleyHumanoidLitePPORunnerCfg,
)


@configclass
class HumanoidLegsDelayPPORunnerCfg(BerkeleyHumanoidLitePPORunnerCfg):
    experiment_name = "humanoid_legs_delay"

    # run 1 (entropy 0.008, 6000 it): action noise std grew 1.0 -> ~1.5 and 87% of episodes still
    # ended in a fall. Lower entropy bonus so the policy can sharpen; train longer.
    max_iterations = 10000

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.entropy_coef = 0.002


@configclass
class HumanoidLegsLowLatPPORunnerCfg(HumanoidLegsDelayPPORunnerCfg):
    experiment_name = "humanoid_legs_lowlat"
    max_iterations = 2000


@configclass
class HumanoidLegsStandPPORunnerCfg(HumanoidLegsDelayPPORunnerCfg):
    experiment_name = "humanoid_legs_lowlat"
    max_iterations = 1000


@configclass
class HumanoidLegsHistPPORunnerCfg(HumanoidLegsDelayPPORunnerCfg):
    experiment_name = "humanoid_legs_hist"
    max_iterations = 2000


@configclass
class HumanoidLegsLagPPORunnerCfg(HumanoidLegsDelayPPORunnerCfg):
    experiment_name = "humanoid_legs_lag"
    max_iterations = 3000
