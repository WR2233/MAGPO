"""logs/rware_magpoold_<task>_s<seed>_<jobid>.out から、TRAINER 行(Actor/Guider/Kl/Value loss と Entropy)と、
ACTOR(guider のロールアウト)・EVALUATOR(student の評価)の return を時系列で抜き出して JSON にする。
使い方: python analysis/extract_trainer_logs.py <logsディレクトリ> <出力.json> <task1,task2,...> [system1,system2,...(既定 magpoold)]
キーは "system|task|seed|jobid"。"""
import re, sys, json, glob
logs, out_path, tasks = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
systems = sys.argv[4].split(",") if len(sys.argv) > 4 else ["magpoold"]
num = r"([-\d.eE+]+|nan)"
KEYS = {"actor_loss": rf"Actor loss: {num}", "entropy": rf"Entropy: {num}", "guider_loss": rf"Guider loss: {num}", "kl_loss": rf"Kl loss: {num}", "value_loss": rf"Value loss: {num}"}
RET = rf"Episode return mean: {num}"
out = {}
for system in systems:
  for task in tasks:
    for f in sorted(glob.glob(f"{logs}/rware_{system}_{task}_s[0-9]_*.out")):
        m = re.search(rf"rware_{system}_{re.escape(task)}_s(\d)_(\d+)\.out", f)
        d = {"TRAINER": {k: [] for k in KEYS}, "ACT": [], "EVAL": []}
        for line in open(f, errors="ignore"):
            line = re.sub(r"\x1b\[[0-9;]*m", "", line)
            if line.startswith("TRAINER -"):
                for k, p in KEYS.items():
                    mm = re.search(p, line); d["TRAINER"][k].append(float(mm.group(1)) if mm else float("nan"))
            elif line.startswith("ACTOR -") or line.startswith("EVALUATOR -"):
                mm = re.search(RET, line)
                if mm: d["ACT" if line.startswith("ACTOR") else "EVAL"].append(float(mm.group(1)))
        out[f"{system}|{task}|{m.group(1)}|{m.group(2)}"] = d
json.dump(out, open(out_path, "w")); print(len(out), {k: len(v["TRAINER"]["kl_loss"]) for k, v in out.items()})
