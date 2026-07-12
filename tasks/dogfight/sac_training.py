import os
from datetime import datetime
import supersuit as ss
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import VecMonitor, VecNormalize
from tasks.dogfight.dogfight import SelfPlayDogfightEnv
from tasks.callbacks import DogfightMetricsCallback, TimedSAC
import torch
import numpy as np
import wandb
from wandb.integration.sb3 import WandbCallback

custom_policy_kwargs = dict(
    activation_fn=torch.nn.ReLU, net_arch=dict(pi=[256, 128], qf=[256, 256])
)


def train():
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    tb_log = f"./tasks/dogfight/tensorboard/{run_id}/"

    env = SelfPlayDogfightEnv(render_mode="none", dummy_opponent=True)

    env = ss.black_death_v3(env)
    env = ss.frame_stack_v1(env, stack_size=4)
    env = ss.pettingzoo_env_to_vec_env_v1(env)

    env = ss.concat_vec_envs_v1(
        env, num_vec_envs=72, num_cpus=6, base_class="stable_baselines3"
    )
    env = VecMonitor(env)
    env = VecNormalize(env, norm_obs=False, norm_reward=False)

    run = wandb.init(
        project="f16-dogfight-selfplay",
        sync_tensorboard=True,
        monitor_gym=True,
    )

    global_save_freq = 500_000
    real_save_freq = max(1, global_save_freq // env.num_envs)

    checkpoint_dir = f"./tasks/dogfight/models_checkpoints/{run_id}"
    os.makedirs(checkpoint_dir, exist_ok=True)

    checkpoint_callback = CheckpointCallback(
        save_freq=real_save_freq, save_path=checkpoint_dir, name_prefix="sac_dogfight"
    )

    metrics_callback = DogfightMetricsCallback()

    model = TimedSAC(
        "MlpPolicy",
        env,
        policy_kwargs=custom_policy_kwargs,
        verbose=1,
        learning_rate=3e-4,
        buffer_size=1_000_000,
        learning_starts=50_000,
        batch_size=1024,
        ent_coef="auto_0.1",    # Entropiyi sıfıra çökmeden 0.1 civarında tutmaya zorlar
        gamma=0.99,
        tensorboard_log=tb_log,
    )

    model.learn(
        total_timesteps=250_000_000,
        callback=[checkpoint_callback, WandbCallback(), metrics_callback],
    )

    model.save("tasks/dogfight/sac_dogfight_final")
    run.finish()


if __name__ == "__main__":
    train()
