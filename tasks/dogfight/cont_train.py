import argparse
import os
from pathlib import Path
import supersuit as ss
from stable_baselines3.common.vec_env import VecMonitor, VecNormalize
from tasks.dogfight.dogfight import SelfPlayDogfightEnv
from tasks.callbacks import DogfightMetricsCallback, FullStateCheckpointCallback, TimedPPO, load_rng_state
import wandb
from wandb.integration.sb3 import WandbCallback

REPO_ROOT = Path(__file__).resolve().parents[2]


def latest_checkpoint():
    """(run_id, checkpoint_prefix) for the highest-step checkpoint in the most recent run."""
    checkpoint_base = REPO_ROOT / "tasks/dogfight/models_checkpoints"
    run_dirs = sorted(checkpoint_base.glob("2*"), reverse=True)
    for run_dir in run_dirs:
        ckpts = list(run_dir.glob("ppo_dogfight_*_steps.zip"))
        if ckpts:
            latest = max(ckpts, key=lambda p: int(p.stem.split("_")[-2]))
            return run_dir.name, str(latest.with_suffix(""))
    return None, None


def train(checkpoint_prefix=None):
    if checkpoint_prefix is None:
        run_id, checkpoint_prefix = latest_checkpoint()
        if checkpoint_prefix is None:
            raise FileNotFoundError("tasks/dogfight/models_checkpoints/ altinda checkpoint bulunamadi.")
    else:
        run_id = Path(checkpoint_prefix).parent.name

    checkpoint_dir = str(Path(checkpoint_prefix).parent)
    steps = Path(checkpoint_prefix).name.split("_")[-2]
    vecnormalize_path = f"{checkpoint_dir}/ppo_dogfight_vecnormalize_{steps}_steps.pkl"
    rng_path = f"{checkpoint_dir}/ppo_dogfight_rng_{steps}_steps.pt"

    for path in (checkpoint_prefix + ".zip", vecnormalize_path, rng_path):
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{path} bulunamadi. Bu checkpoint FullStateCheckpointCallback ile "
                "alinmamis olabilir (eski run'lardan kalma checkpoint'ler icin VecNormalize/RNG dosyalari yok)."
            )

    print(f"Devam ediliyor: run={run_id}, checkpoint={checkpoint_prefix}.zip")

    tb_log = f"./tasks/dogfight/tensorboard/{run_id}/"

    env = SelfPlayDogfightEnv(render_mode="none", dummy_opponent=True)
    env = ss.black_death_v3(env)
    env = ss.frame_stack_v1(env, stack_size=4)
    env = ss.pettingzoo_env_to_vec_env_v1(env)
    env = ss.concat_vec_envs_v1(
        env, num_vec_envs=72, num_cpus=6, base_class="stable_baselines3"
    )
    env = VecMonitor(env)
    env = VecNormalize.load(vecnormalize_path, env)
    env.training = True

    load_rng_state(rng_path)

    run = wandb.init(
        project="f16-dogfight-selfplay",
        sync_tensorboard=True,
        monitor_gym=True,
    )

    model = TimedPPO.load(checkpoint_prefix, env=env)
    model.tensorboard_log = tb_log

    global_save_freq = 500_000
    real_save_freq = max(1, global_save_freq // env.num_envs)

    checkpoint_callback = FullStateCheckpointCallback(
        save_freq=real_save_freq,
        save_path=checkpoint_dir,
        name_prefix="ppo_dogfight",
        save_vecnormalize=True,
    )
    metrics_callback = DogfightMetricsCallback()

    # Same total budget as ppo_training.py (Experiment 4); reset_num_timesteps=False
    # means training resumes toward this total instead of restarting the count.
    model.learn(
        total_timesteps=250_000_000,
        reset_num_timesteps=False,
        callback=[checkpoint_callback, WandbCallback(), metrics_callback],
    )

    model.save("tasks/dogfight/ppo_dogfight_final")
    run.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        default=None,
        help=(
            "Checkpoint prefix without extension, e.g. "
            "tasks/dogfight/models_checkpoints/<run_id>/ppo_dogfight_500000_steps. "
            "Defaults to the latest checkpoint of the most recent run."
        ),
    )
    args = parser.parse_args()
    train(checkpoint_prefix=args.checkpoint)
