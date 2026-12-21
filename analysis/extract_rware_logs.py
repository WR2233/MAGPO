"""logs/*.out から評価(EVALUATOR)・学習中(ACTOR)の return/長さ/衝突率と MISC の衝突回数を抜き出して JSON にする。"""
import re, sys, json, glob
num = r"([-\d.]+|nan)"
pats = {"ret": rf"Episode return mean: {num}", "len": rf"Episode length mean: {num}", "col": rf"Collided mean: {num}"}
out = {}
for f in sorted(glob.glob(sys.argv[1] + "/rware_*_s[0-9]_*.out")):
    m = re.search(r"rware_(\w+?)_([\w-]+)_s(\d)_(\d+)\.out", f)
    if not m: continue
    d = {"EVAL": {k: [] for k in pats}, "ACT": {k: [] for k in pats}, "MISC": []}
    for line in open(f, errors="ignore"):
        line = re.sub(r"\x1b\[[0-9;]*m", "", line)
        for tag, key in (("EVALUATOR", "EVAL"), ("ACTOR", "ACT")):
            if line.startswith(tag + " -"):
                for k, p in pats.items():
                    mm = re.search(p, line)
                    if mm: d[key][k].append(float(mm.group(1)))
        if line.startswith("MISC - Num collisions"):
            a = re.findall(r"(\d+)", line)
            d["MISC"].append([int(a[0]), int(a[1]), int(a[2])])
    out[f"{m.group(1)}|{m.group(2)}|{m.group(3)}|{m.group(4)}"] = d
json.dump(out, open(sys.argv[2], "w"))
print(len(out))
