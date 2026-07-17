import argparse
import os
from datetime import datetime
import supersuit as ss
from stable_baselines3.common.vec_env import VecMonitor, VecNormalize
from tasks.dogfight.dogfight import SelfPlayDogfightEnv
from tasks.dogfight.experiment_config import config_to_dict, load_experiment_config
from tasks.callbacks import (
    DogfightMetricsCallback,
    FullStateCheckpointCallback,
    TimedPPO,
)
from tasks.run_metadata import write_run_metadata
import wandb
from wandb.integration.sb3 import WandbCallback


def train(experiment_name="current", num_cpus=6):
    cfg = load_experiment_config(experiment_name)

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    tb_log = f"./tasks/dogfight/tensorboard/{run_id}/"

    env = SelfPlayDogfightEnv(
        render_mode="none",
        reward_weights=cfg.reward_weights,
        dummy_opponent=cfg.dummy_opponent,
        offensive_gate_outer_ft=cfg.offensive_gate_outer_ft,
        offensive_gate_span_ft=cfg.offensive_gate_span_ft,
    )

    env = ss.black_death_v3(env)
    env = ss.frame_stack_v1(env, stack_size=cfg.stack_size)
    env = ss.pettingzoo_env_to_vec_env_v1(env)

    env = ss.concat_vec_envs_v1(
        env, num_vec_envs=cfg.num_vec_envs, num_cpus=num_cpus, base_class="stable_baselines3"
    )
    env = VecMonitor(env)
    env = VecNormalize(env, norm_obs=False, norm_reward=True, clip_reward=cfg.clip_reward)

    checkpoint_dir = f"./tasks/dogfight/models_checkpoints/{run_id}"
    os.makedirs(checkpoint_dir, exist_ok=True)

    write_run_metadata(
        checkpoint_dir,
        config_to_dict(cfg),
        extra={"experiment_name": experiment_name, "num_cpus": num_cpus, "run_id": run_id},
    )

    run = wandb.init(
        project="f16-dogfight-selfplay",
        config=config_to_dict(cfg),
        sync_tensorboard=True,
        monitor_gym=True,
    )

    global_save_freq = 5_000_000
    real_save_freq = max(1, global_save_freq // env.num_envs)

    checkpoint_callback = FullStateCheckpointCallback(
        save_freq=real_save_freq,
        save_path=checkpoint_dir,
        name_prefix="ppo_dogfight",
        save_vecnormalize=True,
    )

    metrics_callback = DogfightMetricsCallback()

    model = TimedPPO(
        "MlpPolicy",
        env,
        policy_kwargs=dict(activation_fn=cfg.activation_fn, net_arch=cfg.net_arch),
        verbose=1,
        learning_rate=cfg.lr,
        n_steps=cfg.n_steps,
        n_epochs=cfg.n_epochs,
        ent_coef=cfg.ent_coef,
        batch_size=cfg.batch_size,
        gamma=cfg.gamma,
        device=cfg.device,
        tensorboard_log=tb_log,
    )

    model.learn(
        total_timesteps=cfg.total_timesteps,
        callback=[checkpoint_callback, WandbCallback(), metrics_callback],
    )

    model.save("tasks/dogfight/ppo_dogfight_final")
    run.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "experiment",
        nargs="?",
        default="current",
        help="Experiment name (tasks/dogfight/configs/<name>.yaml) or a path to a config YAML file.",
    )
    parser.add_argument("--num-cpus", type=int, default=6)
    args = parser.parse_args()
    train(experiment_name=args.experiment, num_cpus=args.num_cpus)
