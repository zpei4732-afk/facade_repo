"""Summarise a v4 'analyze4.py all' run log: how roles changed against v3."""
import re, sys
L = [l for l in open(sys.argv[1] if len(sys.argv) > 1 else "all_run.log", encoding="utf-8", errors="ignore") if "| bays" in l]
has = lambda l, s: s in l
n = len(L)
b_unob = sum(has(l, "B:unob") for l in L)
b_unob_v3base = sum(has(l, "B:unob") and has(l, "'base'") for l in L)
t_not = sum((has(l, "T:unob") or has(l, "T:abse")) and has(l, "'top'") for l in L)
rep = [l for l in L if re.search(r"\[M1\]x([2-9]|\d\d)", l)]
longg = [l for l in L if re.search(r"M1\+M2\+M3", l)]
alt = [l for l in L if re.search(r"\[M1\+M2\]x([2-9])", l)]
multi = sum("| bays 1 |" not in l for l in L)
print(f"facades {n} | B unobserved {b_unob} (v3 had called them base: {b_unob_v3base}) | v3 'top' not T in v4: {t_not}")
print(f"M1 x n>=2: {len(rep)} | no repetition found (>=3 floor types x1): {len(longg)} | alternating M1+M2 x n>=2: {len(alt)} | multi-bay: {multi}")
for l in longg:
    print("  no-rep:", l.split("|")[0].strip())
for l in alt:
    print("  ALT:", l.strip())
