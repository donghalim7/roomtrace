"""Analyze the simulated pilot as the questionnaire page prescribes (no scipy: exact tests by enumeration).
Usage: python experiments/pilot_sim/analyze.py <pilot_out_dir> <study_log_dir>
Writes <pilot_out_dir>/summary.md and prints it.
"""
import itertools, json, math, statistics as st, sys
from pathlib import Path

out, logs = Path(sys.argv[1]), Path(sys.argv[2])
ans = {p.parent.name: json.loads(p.read_text()) for p in sorted(out.glob("P*/answers.json"))}
pids = sorted(ans)
# Items v3 (2026-12-17): scope of the change is measured directly (3-6), plus pixel change outside the declared target.
CONS = {"Ease of expressing (1-2)": (0, 1), "Scope: only the intended part changed (3-4)": (2, 3),
        "Predictability & control (5-6)": (4, 5), "Intent match & understanding (7-8)": (6, 7),
        "Preference discovery (9-10)": (8, 9)}
SINGLE = {"Usefulness (11)": 10, "Intention to use (12)": 11, "Final room fits taste (13)": 12}


def mean2(items, i, j):
    """Mean of two items; item j may be null (e.g. item 8 after a single generation)."""
    v = [items[k] for k in (i, j) if items[k] is not None]
    return sum(v) / len(v)


def wilcoxon_exact(d):
    """Two-sided exact signed-rank p (zeros dropped, average ranks for ties)."""
    d = [x for x in d if x != 0]
    n = len(d)
    if n == 0:
        return 1.0, 0
    a = sorted(abs(x) for x in d)
    rank = {v: (sum(i + 1 for i, w in enumerate(a) if w == v) / a.count(v)) for v in set(a)}
    r = [rank[abs(x)] for x in d]
    w_plus = sum(ri for ri, x in zip(r, d) if x > 0)
    mean = sum(r) / 2
    obs = abs(w_plus - mean)
    cnt = sum(1 for signs in itertools.product((0, 1), repeat=n)
              if abs(sum(ri for ri, s in zip(r, signs) if s) - mean) >= obs - 1e-9)
    return cnt / 2 ** n, n


def binom_two_sided(k, n):
    pk = math.comb(n, k) / 2 ** n
    return min(1.0, sum(math.comb(n, i) / 2 ** n for i in range(n + 1) if math.comb(n, i) / 2 ** n <= pk + 1e-12))


def cronbach(rows):
    k = len(rows[0])
    if len(rows) < 3:
        return float("nan")
    var_items = sum(st.variance([r[i] for r in rows]) for i in range(k))
    var_tot = st.variance([sum(r) for r in rows])
    return float("nan") if var_tot == 0 else k / (k - 1) * (1 - var_items / var_tot)


L = [f"# Simulated pilot (LLM personas, n={len(pids)}) — NOT a user study\n"]
L.append("| Construct | Tool A median (IQR) | Tool B median (IQR) | B−A median | Wilcoxon p | Holm p | α (A / B) |")
L.append("|---|---|---|---|---|---|---|")


def q(v):
    v = sorted(v)
    qs = st.quantiles(v, n=4) if len(v) > 1 else [v[0]] * 3
    return f"{st.median(v):.2f} ({qs[0]:.2f}–{qs[2]:.2f})"


rows, ps = [], []
for name, (i, j) in CONS.items():
    a = [mean2(ans[p]["A"]["items"], i, j) for p in pids]
    b = [mean2(ans[p]["B"]["items"], i, j) for p in pids]
    pv, _ = wilcoxon_exact([y - x for x, y in zip(a, b)])
    full = [p for p in pids if None not in (ans[p]["A"]["items"][j], ans[p]["B"]["items"][j])]
    al = cronbach([[ans[p]["A"]["items"][i], ans[p]["A"]["items"][j]] for p in full]) if full else float("nan")
    bl = cronbach([[ans[p]["B"]["items"][i], ans[p]["B"]["items"][j]] for p in full]) if full else float("nan")
    rows.append([name, q(a), q(b), st.median([y - x for x, y in zip(a, b)]), pv, al, bl]); ps.append(pv)
order = sorted(range(len(ps)), key=lambda k: ps[k])
holm, run = [0] * len(ps), 0
for rank, k in enumerate(order):
    run = max(run, min(1, (len(ps) - rank) * ps[k])); holm[k] = run
for r, h in zip(rows, holm):
    L.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]:+.2f} | {r[4]:.3f} | {h:.3f} | {r[5]:.2f} / {r[6]:.2f} |")
L.append("\nDescriptive:\n")
for name, i in SINGLE.items():
    a = [ans[p]["A"]["items"][i] for p in pids]; b = [ans[p]["B"]["items"][i] for p in pids]
    L.append(f"- {name}: A {q(a)}, B {q(b)}")
pb = [(ans[p]["B"].get("pB1"), ans[p]["B"].get("pB2")) for p in pids]
L.append(f"- Taste summary accurate (Tool B): {[x[0] for x in pb]}; overconfident: {[x[1] for x in pb]}")
picks = []
for p in pids:
    key = json.loads((out / f".{p}_blind_key.json").read_text()) if (out / f".{p}_blind_key.json").exists() else None
    side = ans[p].get("blind_pick", "").lower()
    picks.append(key[side] if key and side in key else None)
kb = sum(1 for x in picks if x == "roomtrace"); nb = sum(1 for x in picks if x)
L.append(f"- Blind final-room pick: Tool B's room {kb}/{nb} (exact binomial p = {binom_two_sided(kb, nb):.3f})" if nb else "- Blind pick: none")
wu = [ans[p].get("would_use") for p in pids]
L.append(f"- Would use for another room: A {wu.count('A')}, B {wu.count('B')}, no preference {wu.count('No preference')}")

# active time = session span − generation latency, from the server logs
L.append("\n| Participant | Tool | Session span (s) | Σ generation wait (s) | Active time (s) | Generations | Errors seen |")
L.append("|---|---|---|---|---|---|---|")
for p in pids:
    for cond, tool in (("baseline", "A"), ("roomtrace", "B")):
        f = logs / f"{cond}_{p}.jsonl"
        if not f.exists():
            continue
        ev = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
        t0 = max(e["t"] for e in ev if e["event"] == "load")      # the last page load starts the real task
        ev = [e for e in ev if e["t"] >= t0]
        span = ev[-1]["t"] - t0
        lat = sum(e.get("latency_s", 0) for e in ev if e["event"] == "generate")
        gens = sum(1 for e in ev if e["event"] == "generate")
        errs = sum(1 for x in (out / p / "actions.jsonl").read_text().splitlines()
                   if json.loads(x).get("error") and json.loads(x).get("tool") == tool.lower()) \
            if (out / p / "actions.jsonl").exists() else "?"
        L.append(f"| {p} | {tool} | {span:.0f} | {lat:.0f} | {span - lat:.0f} | {gens} | {errs} |")
# objective scope: mean absolute pixel change outside / inside the participant's declared target box
L.append("\n| Participant | Tool | Target box | Δ inside target | Δ outside target (box + 25% margin) | Unasked changes noted |")
L.append("|---|---|---|---|---|---|")
import numpy as np
from PIL import Image
scope = {"A": [], "B": []}
for p in pids:
    for tool in ("A", "B"):
        for g in ans[p][tool].get("generations", []):
            box, b0, b1 = g.get("target_box"), g.get("before"), g.get("after")
            unasked = len(g.get("unasked_changes") or [])
            if not (box and b0 and b1 and Path(b0).exists() and Path(b1).exists()):
                L.append(f"| {p} | {tool} | {box} | – | – | {unasked} |"); continue
            x = np.asarray(Image.open(b0).convert("RGB").resize((1024, 576)), dtype=np.float32)
            y = np.asarray(Image.open(b1).convert("RGB").resize((1024, 576)), dtype=np.float32)
            x1, y1, x2, y2 = map(int, box); mx, my = (x2 - x1) // 4, (y2 - y1) // 4
            m = np.zeros((576, 1024), bool); m[max(0, y1 - my):y2 + my, max(0, x1 - mx):x2 + mx] = True
            d = np.abs(x - y).mean(axis=2)
            inside, outside = float(d[y1:y2, x1:x2].mean()), float(d[~m].mean())
            scope[tool].append(outside)
            L.append(f"| {p} | {tool} | {box} | {inside:.1f} | {outside:.1f} | {unasked} |")
for tool in ("A", "B"):
    if scope[tool]:
        L.append(f"\nTool {tool}: median pixel change outside the target {st.median(scope[tool]):.1f} (0–255 scale, n={len(scope[tool])})")
L.append("\nAs prescribed for n ≤ 12: Wilcoxon signed-rank on the five constructs with Holm correction; items 11–13, "
         "blind pick and active time descriptive. These are LLM-simulated participants: use only to debug the "
         "protocol, never as study evidence.")
txt = "\n".join(L)
(out / "summary.md").write_text(txt)
print(txt)
