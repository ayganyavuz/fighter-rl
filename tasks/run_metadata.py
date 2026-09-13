import json
import subprocess
from pathlib import Path


def capture_git_state(repo_root: Path) -> dict:
    """Best-effort snapshot of what code actually ran: commit hash, dirty flag,
    and (if dirty) the full working-tree diff. Never raises — a run should not
    fail to launch because git metadata couldn't be captured."""
    state = {"commit": None, "dirty": None, "diff": None}
    try:
        state["commit"] = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root, capture_output=True, text=True, encoding="utf-8", check=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo_root, capture_output=True, text=True, encoding="utf-8", check=True,
        ).stdout
        state["dirty"] = bool(status.strip())
        if state["dirty"]:
            state["diff"] = subprocess.run(
                ["git", "diff", "HEAD"],
                cwd=repo_root, capture_output=True, text=True, encoding="utf-8", check=True,
            ).stdout
    except Exception as e:
        state["error"] = str(e)
    return state


def write_run_metadata(run_dir, config_dict: dict, extra: dict | None = None) -> Path:
    """Persist the resolved config (already JSON-safe dict) + run metadata + git
    state to run_dir/config.json, so the run is recoverable even if the code
    that produced it was never committed."""
    run_dir = Path(run_dir)
    repo_root = Path(__file__).resolve().parents[1]
    payload = {
        **config_dict,
        **(extra or {}),
        "git": capture_git_state(repo_root),
    }
    out_path = run_dir / "config.json"
    out_path.write_text(json.dumps(payload, indent=2))
    return out_path


def read_run_metadata(run_dir) -> dict:
    path = Path(run_dir) / "config.json"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found — this run predates config.json persistence. "
            "Specify hyperparameters by hand or backfill a config.json manually."
        )
    return json.loads(path.read_text())
