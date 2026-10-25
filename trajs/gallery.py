"""Side-by-side Rerun gallery of the trajectory representations (reps.py), one 3D view each.

    PATH=$PWD/.venv/bin:$PATH .venv/bin/python -m trajs.gallery [--samples 40] [--stats 500] [--no-viewer]

Every scenario (our aircraft at the origin, flying north at 15,000 ft, the opponent somewhere) is one step of
the "senaryo" timeline. Each view shows the rep's random samples (uniform in its [-1, 1]^dim, as an untrained
policy would draw them) and its fit to every rule's goal state (rules.py, thick, labelled), coloured by
reps.load_ratio (load factor / n_max, and a timed path's speed limits): green <= 0.7, yellow <= 1, red above
(not flyable). The text panel and the
terminal give, per rep: flyable fraction of the samples, coverage (distinct end states of the flyable samples:
3000 ft cells x 8 headings x 3 climb angles) and each rule's end error.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from trajs.reps import REPS, Scene, load_ratio
from trajs.rules import RULES, end_dir, fit, goal_error

FT_TO_M = 0.3048
V0, ALT = 750.0, 15000.0
GREEN, YELLOW, RED = [60, 200, 90], [240, 200, 40], [230, 50, 50]
BLUE_AC, RED_AC = [100, 150, 255], [255, 80, 80]


def _scene(opp_p, opp_heading_deg, opp_speed=700.0):
    h = np.radians(opp_heading_deg)
    return Scene(v=np.array([V0, 0.0, 0.0]), opp_p=np.array(opp_p, dtype=float),
                 opp_v=opp_speed * np.array([np.cos(h), np.sin(h), 0.0]), alt_ft=ALT, mach=0.7)


SCENARIOS = {
    "head_on": _scene([9000.0, 1500.0, 0.0], 180.0),
    "offensive": _scene([6000.0, 800.0, 0.0], 30.0),
    "defensive": _scene([-4000.0, -500.0, 0.0], 0.0),
    "beam": _scene([0.0, 8000.0, -1000.0], 0.0),
    "crossing": _scene([5000.0, -5000.0, 0.0], 90.0),
}


def enu(p):
    p = np.atleast_2d(p)
    return np.stack([p[:, 1], p[:, 0], -p[:, 2]], axis=1) * FT_TO_M


def color_runs(pts, ratio):
    """Split a path into runs of one colour class of its load ratio: ([strip], [colour])."""
    cls = np.where(ratio <= 0.7, 0, np.where(ratio <= 1.0, 1, 2))
    # load_ratio resamples geometric paths: map the classes back onto the path's own points
    cls = cls[np.round(np.linspace(0, len(cls) - 1, len(pts))).astype(int)]
    strips, colors = [], []
    start = 0
    for i in range(1, len(pts) + 1):
        if i == len(pts) or cls[i] != cls[start]:
            strips.append(enu(pts[max(start - 1, 0):i]))
            colors.append((GREEN, YELLOW, RED)[cls[start]])
            start = i
    return strips, colors


def end_cell(path):
    p, d = path.pts[-1], end_dir(path)
    head = int(((np.degrees(np.arctan2(d[1], d[0])) + 22.5) % 360.0) // 45.0)
    climb = int(np.digitize(-np.degrees(np.arcsin(np.clip(d[2], -1, 1))), [-20.0, 20.0]))
    return tuple(np.floor(p / 3000.0).astype(int)) + (head, climb)


def analyse(job):
    """Stats, drawn samples and rule fits of one (scenario, rep)."""
    sc_name, rep_name, n_draw, n_stats = job
    sc, rep = SCENARIOS[sc_name], REPS[rep_name]
    rng = np.random.default_rng(0)
    xs = rng.uniform(-1.0, 1.0, (max(n_draw, n_stats), rep.dim))
    flyable, cells, drawn = 0, set(), []
    for i, x in enumerate(xs):
        path = rep.build(x, sc)
        ratio = load_ratio(path, sc)
        ok = ratio.max() <= 1.0
        if i < n_stats:
            flyable += ok
            if ok:
                cells.add(end_cell(path))
        if i < n_draw:
            drawn.append((path.pts, ratio))
    rules = {}
    for rule, goal in RULES.items():
        gp, gd = goal(sc)
        x, _ = fit(rep, sc, gp, gd, global_search=True, restarts=1)
        path = rep.build(x, sc)
        ratio = load_ratio(path, sc)
        pos_e, ang_e = goal_error(path, gp, gd)
        rules[rule] = dict(pts=path.pts, ratio=ratio, goal_p=gp, goal_d=gd, pos_e=pos_e, ang_e=ang_e,
                           max_ratio=float(ratio.max()))
    return sc_name, rep_name, dict(flyable=flyable / n_stats, cells=len(cells), drawn=drawn, rules=rules)


def summary_md(sc_name, results):
    sc = SCENARIOS[sc_name]
    lines = [f"## {sc_name}", f"n_max = {sc.n_max:.1f} g, V = {sc.speed:.0f} ft/s, rakip {np.round(sc.opp_p).astype(int).tolist()} ft",
             "", "| temsil | dim | uçulabilir % | kapsama | " + " | ".join(RULES) + " |",
             "|---|---|---|---|" + "---|" * len(RULES)]
    for rep_name, r in results.items():
        cells = [f"{q['pos_e']:.0f} ft / {q['ang_e']:.0f}° / {q['max_ratio']:.2f}" for q in r["rules"].values()]
        lines.append(f"| {rep_name} | {REPS[rep_name].dim} | {100 * r['flyable']:.0f} | {r['cells']} | " + " | ".join(cells) + " |")
    lines += ["", "Kural hücresi: uç konum hatası / uç yön hatası / limit oranı (max n ÷ n_max; zamanlı yollarda hız ve teğetsel ivme sınırları da, > 1 uçulamaz)."]
    return "\n".join(lines)


def ref_grid(half_m=6000.0, step_m=2000.0):
    ticks = np.arange(-half_m, half_m + 1.0, step_m)
    return ([[[x, -half_m, 0.0], [x, half_m, 0.0]] for x in ticks]
            + [[[-half_m, y, 0.0], [half_m, y, 0.0]] for y in ticks])


def log_scene(rr, sc_name, results):
    sc = SCENARIOS[sc_name]
    for rep_name, r in results.items():
        root = f"/{rep_name}"
        rr.log(f"{root}/izgara", rr.LineStrips3D(ref_grid(), colors=[[90, 90, 90]], radii=rr.Radius.ui_points(0.5)))
        rr.log(f"{root}/ucaklar", rr.Arrows3D(
            origins=enu(np.stack([np.zeros(3), sc.opp_p])), vectors=enu(np.stack([sc.v, sc.opp_v]) * 2.0),
            colors=[BLUE_AC, RED_AC], labels=["biz", "rakip"], radii=rr.Radius.ui_points(3.0)))
        strips, colors = [], []
        for pts, ratio in r["drawn"]:
            s, c = color_runs(pts, ratio)
            strips += s
            colors += c
        rr.log(f"{root}/ornekler", rr.LineStrips3D(strips, colors=colors, radii=rr.Radius.ui_points(0.8)))
        for rule, q in r["rules"].items():
            s, c = color_runs(q["pts"], q["ratio"])
            rr.log(f"{root}/kurallar/{rule}/yol", rr.LineStrips3D(s, colors=c, radii=rr.Radius.ui_points(3.0)))
            rr.log(f"{root}/kurallar/{rule}/hedef", rr.Arrows3D(
                origins=enu(q["goal_p"]), vectors=enu(q["goal_d"] * 1500.0), colors=[[255, 255, 255]],
                labels=[f"{rule}: {q['pos_e']:.0f} ft, {q['ang_e']:.0f}°"], radii=rr.Radius.ui_points(2.0)))
    rr.log("/ozet", rr.TextDocument(summary_md(sc_name, results), media_type=rr.MediaType.MARKDOWN))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", type=int, default=40, help="random samples drawn per rep and scenario")
    ap.add_argument("--stats", type=int, default=500, help="random samples behind the flyable / coverage stats")
    ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--no-viewer", action="store_true", help="print the stats only")
    ap.add_argument("--save", help="write the recording to this .rrd instead of spawning the viewer")
    args = ap.parse_args()

    jobs = [(s, r, args.samples, args.stats) for s in SCENARIOS for r in REPS]
    with ProcessPoolExecutor(args.procs) as ex:
        out = list(ex.map(analyse, jobs))
    by_sc = {s: {} for s in SCENARIOS}
    for s, r, res in out:
        by_sc[s][r] = res
    for s in SCENARIOS:
        print(summary_md(s, by_sc[s]), "\n")
    if args.no_viewer:
        return

    import rerun as rr
    import rerun.blueprint as rrb

    rr.init("trajs_gallery")
    views = [rrb.Spatial3DView(origin=f"/{r}", name=r) for r in REPS]
    bp = rrb.Blueprint(rrb.Horizontal(rrb.Grid(*views), rrb.TextDocumentView(origin="/ozet", name="ozet"),
                                      column_shares=[3, 1]))
    if args.save:
        rr.save(args.save, default_blueprint=bp)
    else:
        rr.spawn(default_blueprint=bp)
    for i, s in enumerate(SCENARIOS):
        rr.set_time("senaryo", sequence=i)
        log_scene(rr, s, by_sc[s])


if __name__ == "__main__":
    main()
