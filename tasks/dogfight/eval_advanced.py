import argparse
import os
from pathlib import Path
import numpy as np
import supersuit as ss
from stable_baselines3 import PPO
import torch
import zipfile
import io
import gc

from tasks.dogfight.dogfight import SelfPlayDogfightEnv
from tasks.run_metadata import read_run_metadata

# Windows miniz yamasını ekliyoruz
_original_torch_load = torch.load
def _patched_torch_load(f, *args, **kwargs):
    if isinstance(f, zipfile.ZipExtFile):
        f = io.BytesIO(f.read())
    return _original_torch_load(f, *args, **kwargs)
torch.load = _patched_torch_load

def classify(rc_a: dict, rc_b: dict = None) -> str:
    if rc_a.get("victory_reward", 0.0) > 0: return "victory"
    if rc_a.get("defeat_penalty", 0.0) < 0: return "defeat"
    if rc_a.get("collision_penalty", 0.0) < 0: return "collision"

    # Bug fix: the old version checked rc_a's own crash first and returned
    # immediately, so a genuine MUTUAL crash (both agents hit the 1000ft floor
    # in the same episode -- confirmed via telemetry to be common, not rare)
    # was always attributed as "crash" (our fault only) and never reached the
    # opp_crash check below. Now both sides are checked before deciding.
    a_crashed = rc_a.get("crash_penalty", 0.0) < 0
    b_crashed = (rc_b is not None and rc_b.get("crash_penalty", 0.0) < 0) or rc_a.get("opponent_crash", 0.0) > 0
    if a_crashed and b_crashed:
        return "mutual_crash"
    if a_crashed:
        return "crash"
    if rc_a.get("out_of_bounds_penalty", 0.0) < 0: return "out_of_bounds"
    if b_crashed:
        return "opp_crash"

    return "truncation"

def evaluate_target(target_checkpoint, episodes_per_test=10, deterministic=True):
    target_path = Path(target_checkpoint)
    if not target_path.exists():
        target_path = Path(target_checkpoint + ".zip")
        if not target_path.exists():
            raise FileNotFoundError(f"Checkpoint bulunamadı: {target_checkpoint}")

    cfg = read_run_metadata(str(target_path.parent))
    eval_dir = Path("tasks/dogfight/eval_results") / target_path.parent.name
    # Stochastic sonuclar deterministic olanlarin uzerine yazilmasin diye ayri dosya.
    suffix = "" if deterministic else "_stochastic"
    output_file = f"{eval_dir}_{target_path.stem}_eval_results{suffix}.txt"
    
    behaviors = ["straight", "weaving", "defensive", "aggressive", "jinking", "break_extend"]
    ic_modes = ["random", "neutral", "offensive", "defensive"]
    run_folders = ["20260914_003101", "20260916_204943", "20260918_040439", "20260921_140802", "20260930_010732", "20260930_180100"]
    base_dir = Path("tasks/dogfight/models_checkpoints")

    # Hedef modeli RAM'e 1 kere yüklüyoruz
    print(f"\n[{target_path.parent.name}/{target_path.stem}] yükleniyor...")
    model_a = PPO.load(str(target_path), device="auto")

    with open(output_file, "w", encoding="utf-8") as f:
        f.write(f"=== TEST EDİLEN MODEL: {target_path.parent.name}/{target_path.stem} ===\n")
        f.write(f"deterministic={deterministic}\n\n")

        # ==========================================
        # BÖLÜM 1: SCRIPTED BOTLARA KARŞI TEST
        # ==========================================
        f.write("==========================================================\n")
        f.write("BÖLÜM 1: KURAL TABANLI BOTLARA (DUMMY) KARŞI PERFORMANS\n")
        f.write("==========================================================\n\n")
        
        for behavior in behaviors:
            f.write(f"\n--- Rakip Bot: {behavior.upper()} ---\n")
            print(f"Bot testi yapılıyor: {behavior}")
            
            for ic in ic_modes:
                env = SelfPlayDogfightEnv(
                    render_mode="debug", reward_weights=cfg["reward_weights"],
                    dummy_opponent=True, opponent_behavior=behavior,
                    stack_size=cfg["stack_size"],
                    use_temporal_stack=cfg.get("use_temporal_stack", False),
                    temporal_stack_lags=cfg.get("temporal_stack_lags"),
                )
                env.ic_mode = ic
                env = ss.black_death_v3(env)
                env = ss.frame_stack_v1(env, stack_size=cfg["stack_size"])
                env = ss.pettingzoo_env_to_vec_env_v1(env)
                env = ss.concat_vec_envs_v1(env, num_vec_envs=1, num_cpus=1, base_class="stable_baselines3")
                
                outcomes = {"victory": 0, "defeat": 0, "collision": 0, "crash": 0, "mutual_crash": 0, "out_of_bounds": 0, "opp_crash": 0, "truncation": 0}
                metrics_agg = {"a_en": [], "o_en": [], "a_wez": [], "o_wez": [], "a_f": [], "o_f": [], "a_vf": [], "o_vf": [], "a_dom": [], "o_dom": []}
                total_steps = 0
                
                for ep in range(episodes_per_test):
                    obs = env.reset()
                    done = False
                    ep_steps = 0
                    last_info = None
                    
                    while not done and ep_steps < 3000:
                        action, _ = model_a.predict(obs, deterministic=deterministic)
                        obs, _, dones, infos = env.step(action)
                        ep_steps += 1
                        if infos[0].get("reward_components"): last_info = infos[0]
                        done = dones[0]
                    
                    total_steps += ep_steps
                    outcomes[classify(last_info["reward_components"])] += 1
                    
                    em = last_info["eval_metrics"]
                    metrics_agg["a_en"].append(last_info["energy"])
                    metrics_agg["o_en"].append(last_info.get("opponent_debug", {}).get("energy", 0))
                    metrics_agg["a_wez"].append(em["agent_1"]["total_wez_time"])
                    metrics_agg["o_wez"].append(em["agent_2"]["total_wez_time"])
                    metrics_agg["a_f"].append(em["agent_1"]["fine_aim_time"])
                    metrics_agg["o_f"].append(em["agent_2"]["fine_aim_time"])
                    metrics_agg["a_vf"].append(em["agent_1"]["very_fine_aim_time"])
                    metrics_agg["o_vf"].append(em["agent_2"]["very_fine_aim_time"])
                    metrics_agg["a_dom"].append(em["agent_1"]["dominance_time"])
                    metrics_agg["o_dom"].append(em["agent_2"]["dominance_time"])

                env.close()

                f.write(f"  Başlangıç: {ic.upper():<10} | Win: {outcomes['victory']:<2} | Defeat: {outcomes['defeat']:<2} | Çarpışma: {outcomes['collision']:<2} | Çakılma: {outcomes['crash']:<2} | Karşılıklı Çak.: {outcomes['mutual_crash']:<2} | M.Kill (Rakip Çak.): {outcomes['opp_crash']:<2} | OOB: {outcomes['out_of_bounds']:<2} | Timeout: {outcomes['truncation']:<2}\n")
                f.write(f"    Ort. Adım: {total_steps/episodes_per_test:<4.0f} | Ort. Enerji: {np.mean(metrics_agg['a_en']):.0f} vs {np.mean(metrics_agg['o_en']):.0f} | Ort. Üstünlük: {np.mean(metrics_agg['a_dom']):.1f} adım vs {np.mean(metrics_agg['o_dom']):.1f} adım\n")
                f.write(f"    Ort. WEZ: {np.mean(metrics_agg['a_wez']):.1f} adım vs {np.mean(metrics_agg['o_wez']):.1f} adım | Ort. Fine(<3°): {np.mean(metrics_agg['a_f']):.1f} adım vs {np.mean(metrics_agg['o_f']):.1f} adım | Ort. VeryFine(<1°): {np.mean(metrics_agg['a_vf']):.1f} adım vs {np.mean(metrics_agg['o_vf']):.1f} adım\n")
                f.flush()

        # ==========================================
        # BÖLÜM 2: GEÇMİŞ CHECKPOINTLERE KARŞI TEST
        # ==========================================
        f.write("\n==========================================================\n")
        f.write("BÖLÜM 2: GEÇMİŞ MODELLERE (RL) KARŞI ÇAPRAZ TEST\n")
        f.write("==========================================================\n")

        for run_id in run_folders:
            folder_path = base_dir / run_id
            if not folder_path.exists(): continue
            checkpoints = sorted(folder_path.glob("ppo_dogfight_*_steps.zip"), key=lambda x: int(x.stem.split("_")[-2]))
            
            f.write(f"\n--- Rakip Havuzu: {run_id} ---\n")
            
            for ckpt in checkpoints:
                model_b_path = str(ckpt)
                print(f"RL Testi yapılıyor: {ckpt.name}")
                model_b = PPO.load(model_b_path, device="auto")

                f.write(f"\n  Rakip Checkpoint: {ckpt.name}\n")

                # Rakip kendi run'inin config.json'indan kendi formatini okur --
                # hedef (Exp 12.3.2 gibi) yeni (temporal-stack) formattaysa ve
                # rakip eskiyse (Exp <=12.2), ortami rakibin formatina gore degil
                # -- ne zaman gerekiyorsa -- en genis (temporal) formatta kurup
                # eski tarafa sadece kendi bekledigi [t-3,t-2,t-1,t] 112-dim
                # bloğunu (son 112 sütun) dilimliyoruz. İkisi de eskiyse davranış
                # aynen eskisi gibi (manual _opp_stack). İkisi de temporal ama
                # farklı lag setindeyse (ör. Exp 12.3'ün eski replace-based
                # şeması) uyumsuz, o eşleşme atlanır.
                # Exp 12.3's two runs (20260919_024443, 20260919_141208) predate
                # the temporal_stack_lags config field -- their config.json has
                # use_temporal_stack=true but no recorded lags. They actually
                # used the old 4-frame replace scheme (100,2,1,0); the CURRENT
                # class default is (100,3,2,1,0) (Exp 12.3.2's additive scheme),
                # so falling back to today's default here would be wrong for
                # them specifically. Fall back to the historical value instead.
                LEGACY_LAGS_FALLBACK = (100, 2, 1, 0)
                target_temporal = cfg.get("use_temporal_stack", False)
                target_lags = cfg.get("temporal_stack_lags") or (LEGACY_LAGS_FALLBACK if target_temporal else None)
                b_cfg = read_run_metadata(str(ckpt.parent))
                b_temporal = b_cfg.get("use_temporal_stack", False)
                b_lags = b_cfg.get("temporal_stack_lags") or (LEGACY_LAGS_FALLBACK if b_temporal else None)

                if target_temporal and b_temporal and tuple(target_lags) != tuple(b_lags):
                    print(f"  [ATLANDI] {ckpt.name}: temporal_stack_lags uyuşmuyor "
                          f"({target_lags} vs {b_lags})")
                    del model_b
                    continue

                temporal = target_temporal or b_temporal
                lags = tuple(target_lags) if target_temporal else (tuple(b_lags) if b_temporal else None)
                if temporal and tuple(lags[-4:]) != (3, 2, 1, 0):
                    print(f"  [ATLANDI] {ckpt.name}: lags {lags} eski format icin "
                          f"uyumlu bir [t-3,t-2,t-1,t] blogu icermiyor")
                    del model_b
                    continue

                stack_size = 1 if temporal else cfg["stack_size"]
                env = SelfPlayDogfightEnv(
                    render_mode="debug", reward_weights=cfg["reward_weights"], dummy_opponent=False,
                    stack_size=stack_size, use_temporal_stack=temporal, temporal_stack_lags=lags,
                )

                for ic in ic_modes:
                    env.ic_mode = ic

                    outcomes = {"victory": 0, "defeat": 0, "collision": 0, "crash": 0, "mutual_crash": 0, "out_of_bounds": 0, "opp_crash": 0, "truncation": 0}
                    metrics_agg = {"a_en": [], "o_en": [], "a_wez": [], "o_wez": [], "a_f": [], "o_f": [], "a_vf": [], "o_vf": [], "a_dom": [], "o_dom": []}
                    total_steps = 0

                    for ep in range(episodes_per_test):
                        obs, _ = env.reset()
                        if temporal:
                            # Each side takes its OWN model's expected slice --
                            # full lags-width vector if that model is itself
                            # temporal-stack, else just the trailing 112-dim
                            # [t-3,t-2,t-1,t] block (validated above to exist).
                            # -112: (not a hardcoded [28:140]) stays correct
                            # for any richer-format width (140, 168, ...).
                            obs_a = obs["agent_1"] if target_temporal else obs["agent_1"][-112:]
                            obs_b = obs["agent_2"] if b_temporal else obs["agent_2"][-112:]
                        else:
                            stack_a = np.zeros(28 * stack_size, dtype=np.float32)
                            stack_b = np.zeros(28 * stack_size, dtype=np.float32)
                            stack_a[-28:] = obs["agent_1"]
                            stack_b[-28:] = obs["agent_2"]

                        done = False
                        ep_steps = 0
                        last_info_a, last_info_b = None, None

                        while not done and ep_steps < 3000:
                            model_a_in = obs_a if temporal else stack_a
                            model_b_in = obs_b if temporal else stack_b
                            action_a, _ = model_a.predict(model_a_in[None, :], deterministic=deterministic)
                            action_b, _ = model_b.predict(model_b_in[None, :], deterministic=deterministic)

                            obs, _, terms, truncs, infos = env.step(
                                {"agent_1": action_a[0], "agent_2": action_b[0]}
                            )
                            ep_steps += 1

                            if infos.get("agent_1", {}).get("reward_components"):
                                last_info_a = infos["agent_1"]
                            if infos.get("agent_2", {}).get("reward_components"):
                                last_info_b = infos["agent_2"]

                            if temporal:
                                if "agent_1" in obs:
                                    obs_a = obs["agent_1"] if target_temporal else obs["agent_1"][-112:]
                                if "agent_2" in obs:
                                    obs_b = obs["agent_2"] if b_temporal else obs["agent_2"][-112:]
                            else:
                                if "agent_1" in obs:
                                    stack_a[:-28] = stack_a[28:]
                                    stack_a[-28:] = obs["agent_1"]
                                if "agent_2" in obs:
                                    stack_b[:-28] = stack_b[28:]
                                    stack_b[-28:] = obs["agent_2"]

                            done = any(terms.values()) or any(truncs.values())  # Biri ölürse maç biter

                        total_steps += ep_steps
                        rc_b = last_info_b.get("reward_components") if last_info_b else None
                        outcomes[classify(last_info_a["reward_components"], rc_b)] += 1

                        em = last_info_a["eval_metrics"]

                        # --- GÜVENLİ VERİ ÇEKME BLOĞU ---
                        metrics_agg["a_en"].append(last_info_a.get("energy", 0))
                        metrics_agg["o_en"].append(last_info_b.get("energy", 0) if last_info_b else 0)

                        metrics_agg["a_wez"].append(em["agent_1"]["total_wez_time"])
                        metrics_agg["o_wez"].append(em["agent_2"]["total_wez_time"])
                        metrics_agg["a_f"].append(em["agent_1"]["fine_aim_time"])
                        metrics_agg["o_f"].append(em["agent_2"]["fine_aim_time"])
                        metrics_agg["a_vf"].append(em["agent_1"]["very_fine_aim_time"])
                        metrics_agg["o_vf"].append(em["agent_2"]["very_fine_aim_time"])
                        metrics_agg["a_dom"].append(em["agent_1"]["dominance_time"])
                        metrics_agg["o_dom"].append(em["agent_2"]["dominance_time"])
                        # --------------------------------

                    f.write(f"  Başlangıç: {ic.upper():<10} | Win: {outcomes['victory']:<2} | Defeat: {outcomes['defeat']:<2} | Çarpışma: {outcomes['collision']:<2} | Çakılma: {outcomes['crash']:<2} | Karşılıklı Çak.: {outcomes['mutual_crash']:<2} | M.Kill (Rakip Çak.): {outcomes['opp_crash']:<2} | OOB: {outcomes['out_of_bounds']:<2} | Timeout: {outcomes['truncation']:<2}\n")
                    f.write(f"      Ort. Adım: {total_steps/episodes_per_test:<4.0f} | Ort. Enerji: {np.mean(metrics_agg['a_en']):.0f} vs {np.mean(metrics_agg['o_en']):.0f} | Ort. Üstünlük: {np.mean(metrics_agg['a_dom']):.1f} adım vs {np.mean(metrics_agg['o_dom']):.1f} adım\n")
                    f.write(f"      Ort. WEZ: {np.mean(metrics_agg['a_wez']):.1f} adım vs {np.mean(metrics_agg['o_wez']):.1f} adım | Ort. Fine(<3°): {np.mean(metrics_agg['a_f']):.1f} adım vs {np.mean(metrics_agg['o_f']):.1f} adım | Ort. VeryFine(<1°): {np.mean(metrics_agg['a_vf']):.1f} adım vs {np.mean(metrics_agg['o_vf']):.1f} adım\n")
                    f.flush()

                env.close()
                # Çakışmaları önlemek ve RAM'i temizlemek için rakip modeli sil
                del model_b
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        

    print(f"\n[BAŞARILI] Tüm testler bitti! Sonuçlar '{output_file}' dosyasına yazıldı.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="Test edilecek modelin tam yolu veya adı (örn: tasks/dogfight/models_checkpoints/20260905_230308/ppo_dogfight_99998720_steps)")
    parser.add_argument("--episodes", type=int, default=10, help="Her senaryo için oynanacak maç sayısı")
    parser.add_argument("--stochastic", action="store_true", help="Aksiyonlari policy dagilimindan ornekle (deterministic=False); test.py/play.py ile ayni davranis")
    args = parser.parse_args()
    
    evaluate_target(args.checkpoint, args.episodes, deterministic=not args.stochastic)