"""PPO round 2, meant to run overnight on your own machine (Windows, Linux or macOS).

    python scripts/run_round2.py                # 5 seeds, 3 million steps, 4 runs at a time
    python scripts/run_round2.py --workers 3    # fewer at a time if the laptop gets hot
    python scripts/run_round2.py --steps 30000 --seeds 0 1 --max-weeks 2 --out results/ppo_smoke   # a few-minute trial

Stage A: P3 (Beta head + R6 forecast input) trained 3x longer than round 1, acting with the Beta's mode.
Stage B: the live learner P4, started from each seed's Stage A agent, run through 2021 to July 2025.
Each run writes to <out>/runs/<name>_s<seed>/ and logs to <out>/logs/. A run whose years.json exists is
skipped, so after a crash or a reboot the same command picks up where it stopped.
"""
import argparse
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(cmd, log_path, done_file):
    if done_file.exists():
        print(f"skip (done): {done_file.parent.name}", flush=True)
        return 0
    t0 = time.time()
    print(f"start: {log_path.stem}", flush=True)
    with open(log_path, "a") as log:
        code = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
    print(f"{'done' if code == 0 else 'FAILED (code %d)' % code}: {log_path.stem} in {(time.time() - t0) / 60:.0f} min", flush=True)
    return code


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--steps", type=int, default=3_000_000)
    ap.add_argument("--workers", type=int, default=4, help="runs at the same time (1 CPU core each)")
    ap.add_argument("--out", default="results/ppo_round2")
    ap.add_argument("--name", default="P3_mode_3M")
    ap.add_argument("--max-weeks", type=int, default=None, help="trial runs only: cut the live learner short")
    args = ap.parse_args()
    out = ROOT / args.out; runs = out / "runs"; logs = out / "logs"
    runs.mkdir(parents=True, exist_ok=True); logs.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    t0 = time.time()

    print(f"Stage A: {args.name}, seeds {args.seeds}, {args.steps:,} steps each, {args.workers} at a time", flush=True)
    with ThreadPoolExecutor(args.workers) as ex:
        codes = list(ex.map(lambda s: run(
            [py, "-u", "scripts/10_train_ppo.py", "--action", "beta", "--forecast", "--act", "mode",
             "--steps", str(args.steps), "--seed", str(s), "--threads", "1", "--name", args.name, "--out", str(runs)],
            logs / f"{args.name}_s{s}.log", runs / f"{args.name}_s{s}" / "years.json"), args.seeds))

    ok = [s for s, c in zip(args.seeds, codes) if c == 0 or (runs / f"{args.name}_s{s}" / "years.json").exists()]
    print(f"Stage B: live learner from {args.name}, seeds {ok}", flush=True)
    live = f"P4_live_from_{args.name}"
    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(lambda s: run(
            [py, "-u", "scripts/11_live_ppo.py", "--start", str(runs / f"{args.name}_s{s}"), "--seed", str(s),
             "--name", live, "--out", str(runs)] + (["--max-weeks", str(args.max_weeks)] if args.max_weeks else []),
            logs / f"{live}_s{s}.log", runs / f"{live}_s{s}" / "years.json"), ok))
    print(f"all done in {(time.time() - t0) / 60:.0f} min; results in {out}", flush=True)


if __name__ == "__main__":
    main()
