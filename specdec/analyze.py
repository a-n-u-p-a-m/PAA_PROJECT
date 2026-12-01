#!/usr/bin/env python3
"""Turn a COGA sweep into the energy-vs-K curve.

    python analyze.py results/qwen2.5-3b-nf4-gsm8k.json
    python analyze.py results/*.json --csv curve.csv

Reports, per constant draft length K:

    accept      fraction of drafted tokens the target kept
    tok/round   block efficiency, in [1, K+1]
    tok/s       throughput
    speedup     against autoregressive decoding on the same target
    draft%      share of phase time spent in the draft model
    E/token     energy per generated token, once --energy data exists

The point of the exercise is the gap between two minima. Latency is optimised
by drafting aggressively: a larger K amortises the target's forward pass over
more tokens. Energy is not, because every rejected draft token is work that
produced nothing, and the draft model's cost grows linearly in K while the
acceptance rate falls. So E(K) is expected to turn upward well before
throughput does, and K* < K_latency. Locating that gap on real hardware is
the result; this script is where it becomes visible.

Without ``--energy`` in the sweep there is no energy column, and the script
reports the latency curve plus the per-token draft-work term that the energy
curve will be dominated by.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import statistics
import sys
from pathlib import Path
from typing import Optional


def mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.mean(xs) if xs else None


def load(paths: list[str], allow_mixed: bool = False) -> tuple[list[dict], dict]:
    rows: list[dict] = []
    meta: dict = {}
    seen_sigs: set[tuple] = set()
    for p in paths:
        with open(p) as fh:
            blob = json.load(fh)
        cur_meta = {
            k: blob.get(k)
            for k in ("model_pair", "device", "dataset", "protocol_deviations",
                      "peak_vram_gb", "offline_data", "idle_watts")
        }
        # Carried so clear_report can check that the components were measured
        # on the same model this sweep ran. run_baseline.py keeps settings in
        # a .meta.json sidecar rather than in the sweep itself, so look there
        # too -- reading {} here and a real precision from the CLEAR file
        # would make every composition look like a mismatch.
        settings = blob.get("settings") or {}
        if not settings:
            side = Path(p).with_suffix("")
            side = side.with_name(side.name + ".meta.json")
            if side.exists():
                try:
                    settings = (json.loads(side.read_text()) or {}).get("settings") or {}
                except (OSError, json.JSONDecodeError):
                    settings = {}
        if not settings and isinstance(blob.get("config"), dict):
            cfg = blob["config"]
            settings = {k: cfg[k] for k in ("config", "quant", "draft_precision",
                                            "compute_dtype", "nf4_unquantized_dtype",
                                            "dataset") if k in cfg}
        sig = (
            cur_meta.get("device"),
            (cur_meta.get("model_pair") or {}).get("key"),
            settings.get("quant"),
            cur_meta.get("dataset"),
        )
        seen_sigs.add(sig)
        if len(seen_sigs) > 1 and not allow_mixed:
            details = ", ".join(f"(device={s[0]}, pair={s[1]}, quant={s[2]}, dataset={s[3]})"
                                for s in sorted(seen_sigs, key=str))
            sys.exit(
                f"refusing to merge incompatible sweeps: {details}.\n"
                "Mixing different GPUs, precisions, or datasets in one table "
                "corrupts averages and subtracts the first file's idle_watts "
                "from the others. Pass one sweep at a time, or --allow-mixed "
                "if you really mean it."
            )
        if not meta:
            meta = cur_meta
            meta["settings"] = settings
        # Carry each file's own idle_watts onto its rows so multi-part sweeps
        # from the same GPU never borrow another session's idle floor.
        file_idle = cur_meta.get("idle_watts")
        for r in blob["rows"]:
            if file_idle is not None and "_idle_watts" not in r:
                r = dict(r)
                r["_idle_watts"] = file_idle
            rows.append(r)
    return rows, meta


def aggregate(rows: list[dict], idle_w: float | None = None) -> tuple[list[dict], dict | None]:
    """Collapse per-prompt rows into one record per strategy."""
    by_strategy: dict[str, list[dict]] = {}
    for r in rows:
        by_strategy.setdefault(r["strategy"], []).append(r)

    baseline = None
    if "autoregressive" in by_strategy:
        g = by_strategy.pop("autoregressive")
        baseline = {
            "tokens_per_s": mean(r["tokens_per_s"] for r in g),
            "energy_mj": mean(_energy(r) for r in g),
            "energy_above_idle_mj": mean(_energy_above_idle(r, idle_w) for r in g),
            "new_tokens": mean(r["new_tokens"] for r in g),
        }

    out = []
    for name, g in by_strategy.items():
        is_coga = name.startswith("coga-")
        energy = mean(_energy(r) for r in g)
        dynamic = mean(_energy_above_idle(r, idle_w) for r in g)
        tokens = mean(r["new_tokens"] for r in g)
        out.append({
            "strategy": name,
            "k": int(name.split("-")[1]) if is_coga else None,
            "constant_k": is_coga,
            "mean_draft_length": mean(r["mean_draft_length"] for r in g),
            "acceptance_rate": mean(r["acceptance_rate"] for r in g),
            "tokens_per_round": mean(r["tokens_per_round"] for r in g),
            "tokens_per_s": mean(r["tokens_per_s"] for r in g),
            "draft_share": _draft_share(g),
            "draft_tokens_per_output_token": _draft_work(g),
            "energy_mj": energy,
            "energy_per_token_mj": (energy / tokens) if energy and tokens else None,
            "dynamic_mj": dynamic,
            "dynamic_per_token_mj": (dynamic / tokens) if dynamic and tokens else None,
            "n_prompts": len(g),
        })
    out.sort(key=lambda r: (r["k"] is None, r["k"] or 0, r["strategy"]))
    return out, baseline


def _energy(row: dict):
    e = (row.get("meter") or {}).get("energy_mj")
    return sum(e.values()) if e else None


def _energy_above_idle(row: dict, idle_w: float | None):
    """Phase energy minus what the card would have drawn sitting idle.

    Raw phase energy charges the work for the GPU merely being powered on
    for that long. Since draft phases lengthen as K grows, the static term
    grows with K too and would masquerade as rising draft cost. Subtracting
    idle x elapsed leaves the part attributable to the work itself.
    """
    e = _energy(row)
    w = row.get("_idle_watts") or idle_w
    if e is None or not w:
        return None
    t_ms = sum((row.get("meter") or {}).get("time_ms", {}).values())
    return max(0.0, e - w * t_ms)  # W x ms = mJ


def _draft_share(group: list[dict]):
    d = mean((r["meter"]["time_ms"].get("draft", 0)) for r in group)
    v = mean((r["meter"]["time_ms"].get("verify", 0)) for r in group)
    return d / (d + v) * 100 if d is not None and v is not None and (d + v) else None


def _draft_work(group: list[dict]):
    """Draft forward passes per emitted token.

    The clearest latency-free proxy for wasted draft energy: it rises with K
    whenever acceptance falls, and it is what the energy curve tracks.
    """
    proposed = sum(r["proposed"] for r in group)
    emitted = sum(r["new_tokens"] for r in group)
    return proposed / emitted if emitted else None


def fmt(value, spec: str, dash: str = "   -  ") -> str:
    return dash if value is None else format(value, spec)


def report(records: list[dict], baseline: dict | None, meta: dict,
           rows: list[dict] | None = None) -> None:
    pair = meta.get("model_pair") or {}
    print(f"{pair.get('target', '?')}  <-  {pair.get('draft', '?')}")
    print(f"{meta.get('dataset', '?')} on {meta.get('device', '?')}"
          + (f", peak {meta['peak_vram_gb']:.1f} GB" if meta.get("peak_vram_gb") else ""))
    if meta.get("offline_data"):
        print("!! offline fallback data -- not reportable")
    for d in meta.get("protocol_deviations") or []:
        print(f"deviation: {d}")
    print()

    have_energy = any(r["energy_per_token_mj"] is not None for r in records)
    _sanity_check_idle(records, baseline, meta.get("idle_watts"))
    have_dyn = any(r["dynamic_per_token_mj"] is not None for r in records)
    idle_w = meta.get("idle_watts")
    head = (f"  {'K':>3}  {'accept':>7}  {'tok/round':>9}  {'tok/s':>8}  "
            f"{'speedup':>8}  {'draft%':>7}  {'draft fwd/tok':>13}")
    if have_energy:
        head += f"  {'mJ/token':>9}  {'vs AR':>7}"
    if have_dyn:
        head += f"  {'dyn mJ/tok':>11}"
    print(head)
    print("  " + "-" * (len(head) - 2))

    base_tps = baseline["tokens_per_s"] if baseline else None
    base_ept = None
    if baseline and baseline.get("energy_mj") and baseline.get("new_tokens"):
        base_ept = baseline["energy_mj"] / baseline["new_tokens"]

    if baseline:
        line = (f"  {'AR':>3}  {'-':>7}  {1.0:>9.2f}  {base_tps:>8.1f}  "
                f"{1.00:>8.2f}  {'-':>7}  {0.0:>13.2f}")
        if have_energy:
            line += f"  {fmt(base_ept, '>9.2f')}  {1.00:>7.2f}"
        if have_dyn:
            bd = (baseline.get("energy_above_idle_mj") or 0) / baseline["new_tokens"] \
                if baseline.get("energy_above_idle_mj") and baseline.get("new_tokens") else None
            line += f"  {fmt(bd, '>11.2f')}"
        print(line)

    for r in records:
        k = r["k"] if r["constant_k"] else None
        klabel = str(k) if k is not None else "~"
        speedup = r["tokens_per_s"] / base_tps if base_tps else None
        line = (f"  {klabel:>3}  {fmt(r['acceptance_rate'], '>7.1%')}  "
                f"{fmt(r['tokens_per_round'], '>9.2f')}  "
                f"{fmt(r['tokens_per_s'], '>8.1f')}  "
                f"{fmt(speedup, '>8.2f')}  {fmt(r['draft_share'], '>7.1f')}  "
                f"{fmt(r['draft_tokens_per_output_token'], '>13.2f')}")
        if have_energy:
            ept = r["energy_per_token_mj"]
            ratio = (ept / base_ept) if (ept and base_ept) else None
            line += f"  {fmt(ept, '>9.2f')}  {fmt(ratio, '>7.2f')}"
        if have_dyn:
            line += f"  {fmt(r['dynamic_per_token_mj'], '>11.2f')}"
        if not r["constant_k"]:
            line += f"   <- {r['strategy']}, mean K={r['mean_draft_length']:.1f}"
        print(line)

    # ---- the headline: where the two optima sit
    curve = [r for r in records if r["constant_k"]]
    if not curve:
        return
    print()
    _verdict(curve, rows or [], have_dyn, meta.get('idle_watts'))


def _paired(rows, a, b, key):
    """Mean per-prompt (a - b) with a 95% CI.

    Every K is run on the same prompts, so these are paired samples and
    prompt difficulty cancels. Comparing two independent means instead --
    or eyeballing whether error bars overlap -- is far less sensitive and
    will call a real difference a tie.
    """
    import statistics as _st

    A = {r["sample_index"]: r for r in rows if r["strategy"] == a}
    B = {r["sample_index"]: r for r in rows if r["strategy"] == b}
    ids = sorted(set(A) & set(B))
    diff = []
    for i in ids:
        x, y = key(A[i]), key(B[i])
        if x is None or y is None:
            continue
        diff.append(x - y)
    if len(diff) < 3:
        return None
    m = _st.mean(diff)
    half = 1.96 * _st.stdev(diff) / len(diff) ** 0.5
    return m, half, (m - half > 0 or m + half < 0)


def _verdict(curve, rows, have_dyn, idle_w=None) -> None:
    ekey = "dynamic_per_token_mj" if have_dyn else "energy_per_token_mj"
    fastest = max(curve, key=lambda r: r["tokens_per_s"] or 0)
    with_e = [r for r in curve if r[ekey]]
    if not with_e:
        print(f"  latency-optimal   K = {fastest['k']}  "
              f"({fastest['tokens_per_s']:.1f} tok/s)")
        return
    leanest = min(with_e, key=lambda r: r[ekey])

    def tps(r):
        return r["tokens_per_s"]

    def ene(r):
        # must measure the SAME quantity the verdict ranks on, or the paired
        # delta and the percentage can point in opposite directions -- they
        # genuinely do when static power and work energy rank K differently
        m = r.get("meter") or {}
        e = m.get("energy_mj")
        if not e or not r.get("new_tokens"):
            return None
        total = sum(e.values())
        w = r.get("_idle_watts") or idle_w
        if have_dyn and w:
            total = max(0.0, total - w * sum(m.get("time_ms", {}).values()))
        return total / r["new_tokens"]

    fast_set = {fastest["k"]}
    lean_set = {leanest["k"]}
    for r in curve:
        s = _paired(rows, f"coga-{fastest['k']}", f"coga-{r['k']}", tps)
        if s and not s[2]:
            fast_set.add(r["k"])
        s = _paired(rows, f"coga-{r['k']}", f"coga-{leanest['k']}", ene)
        if s and not s[2]:
            lean_set.add(r["k"])

    print(f"  latency-optimal   K = {fastest['k']}  "
          f"({fastest['tokens_per_s']:.1f} tok/s)"
          f"   statistically tied: K={sorted(fast_set)}")
    print(f"  energy-optimal    K = {leanest['k']}  ({leanest[ekey]:.0f} "
          f"mJ/token{' above idle' if have_dyn else ''})"
          f"   statistically tied: K={sorted(lean_set)}")

    ks = [r["k"] for r in curve]
    if leanest["k"] in (min(ks), max(ks)):
        print(f"\n  !! the energy minimum sits at K={leanest['k']}, the edge of the\n"
              f"     swept range. The true optimum may lie beyond it -- extend the\n"
              f"     sweep past K={max(ks)} before quoting this as K*.")

    both = sorted(fast_set & lean_set)
    if both:
        print(f"\n  No trade-off within noise: K={both} is both fastest and\n"
              f"  lowest-energy. Pick the smallest and stop.")
    else:
        s = _paired(rows, f"coga-{fastest['k']}", f"coga-{leanest['k']}", ene)
        extra = f" ({s[0]:+.0f} +/- {s[1]:.0f} mJ/token, paired)" if s else ""
        pen = (fastest[ekey] / leanest[ekey] - 1) * 100
        print(f"\n  A real trade-off: the fastest and lowest-energy K are\n"
              f"  statistically disjoint. Running at K={fastest['k']} for speed costs\n"
              f"  {pen:.1f}% more energy per token than K={leanest['k']}{extra}.")


def _sanity_check_idle(records, baseline, idle_w) -> None:
    """A GPU cannot draw more at rest than it draws working.

    If it appears to, the counter was not reading the device that did the
    work -- the classic cause being that NVML ignores CUDA_VISIBLE_DEVICES,
    so two processes pinned to different GPUs both read physical GPU 0.
    """
    if not idle_w or not baseline:
        return
    e, tps = baseline.get("energy_mj"), baseline.get("tokens_per_s")
    if not e or not tps or not baseline.get("new_tokens"):
        return
    total_w = e / baseline["new_tokens"] * tps / 1000
    if idle_w >= total_w:
        print(f"\n  !! idle draw {idle_w:.1f} W exceeds measured total power "
              f"{total_w:.1f} W.\n     That is impossible, so the energy "
              f"columns below are NOT trustworthy:\n     the counter was "
              f"almost certainly reading a different GPU. Check the\n     "
              f"'attached to physical GPU N' line in the run log.\n")


def _clear_precision(blob: dict) -> dict:
    """Precision each model ran at. Older files only have it in settings."""
    prec = blob.get("meta", {}).get("precision")
    if prec:
        return prec
    st = blob.get("settings", {})
    return {"draft": st.get("draft_precision"), "target": st.get("quant")}


def _nf4_dtype_of(settings: dict) -> Optional[str]:
    """What dtype NF4's unquantized modules ran at, for one sweep or pass.

    Only NF4 has the question: bitsandbytes leaves some modules alone, and
    unless ``from_pretrained`` is told a dtype they keep the checkpoint's.
    A file that records ``quant`` but not this one ran before the setting
    existed, so it ran that way: "checkpoint". Anything other than NF4 sets
    its dtype outright and is never ambiguous.

    Returns None when the file records no precision at all. That is not a
    mismatch, it is an absence, and the caller must not compare it with
    anything -- a sweep whose sidecar is missing would otherwise look like
    it disagreed with every CLEAR file.
    """
    quant = settings.get("quant")
    if not quant:
        return None
    if quant != "nf4":
        return quant
    return settings.get("nf4_unquantized_dtype") or "checkpoint"


def load_clear(paths: list[str]) -> dict:
    """Merge CLEAR files, e.g. a draft+target pass and a target-only pass.

    Measurements merge per model. Labels carry no precision, so two files
    may share a model's labels only when that model ran at the same
    precision in both; then a later file's label overrides an earlier one.
    When the precision differs, the later file replaces that model's
    measurements wholesale, so a key it lacks can never be filled in from
    the other precision. Energy from two files is comparable only if both
    ran on the same device.
    """
    by_role: dict[str, dict] = {}
    n_layers: dict = {}
    devices: set = set()
    pair_key = None
    for p in paths:
        with open(p) as fh:
            blob = json.load(fh)
        if blob.get("kind") != "clear":
            sys.exit(f"{p} is not a run_clear.py output")
        key = (blob["meta"].get("model_pair") or {}).get("key")
        if pair_key and key and key != pair_key:
            sys.exit(f"{p} measured {key}, the earlier CLEAR file(s) {pair_key}: "
                     f"different models cannot be merged")
        pair_key = pair_key or key
        n_layers.update(blob["meta"]["n_layers"])
        devices.add(blob["meta"].get("device"))
        prec = _clear_precision(blob)
        for m in blob["measurements"]:
            role = m["role"]
            slot = by_role.get(role)
            if slot is not None and slot["precision"] != prec.get(role):
                print(f"  CLEAR merge: {role} from {', '.join(slot['sources'])} "
                      f"({slot['precision']}) replaced by {p} ({prec.get(role)})")
                slot = None
            if slot is None:
                slot = by_role[role] = {"precision": prec.get(role), "sources": [],
                                        "measurements": {}}
            if p not in slot["sources"]:
                slot["sources"].append(p)
            slot["measurements"][m.get("label") or len(slot["measurements"])] = m
    if len(devices) > 1:
        print(f"!! CLEAR files come from different devices "
              f"{sorted(d or '?' for d in devices)}; their energies cannot share a table")
    return {
        "kind": "clear",
        "meta": {
            "n_layers": n_layers,
            "device": ", ".join(sorted(d or "?" for d in devices)),
            "precision": {r: s["precision"] for r, s in by_role.items()},
            "sources": {r: list(s["sources"]) for r, s in by_role.items()},
        },
        "measurements": [m for s in by_role.values() for m in s["measurements"].values()],
    }


def _measured_per_token(group: list[dict], metric: str, idle_w):
    """The sweep's own whole-phase number, in the same units as CLEAR's."""
    vals = []
    for r in group:
        if metric == "time_ms":
            v = sum((r.get("meter") or {}).get("time_ms", {}).values())
        elif metric == "energy_mj":
            v = _energy(r)
        else:
            v = _energy_above_idle(r, idle_w)
        if v is not None and r.get("new_tokens"):
            vals.append(v / r["new_tokens"])
    return mean(vals)


def _measured_phase_per_token(group: list[dict], phase: str, metric: str):
    """Measured per-token time (ms) or wall energy (mJ) for one phase."""
    vals = []
    for r in group:
        m = r.get("meter") or {}
        src = m.get("time_ms" if metric == "time_ms" else "energy_mj") or {}
        v = src.get(phase)
        if v is not None and r.get("new_tokens"):
            vals.append(v / r["new_tokens"])
    return mean(vals)


def _print_validation_and_waste(rows: list[dict], blob: dict, meta: dict,
                                primary_curve: list[dict], primary_metric: str,
                                validation_csv: str | None = None,
                                waste_csv: str | None = None) -> None:
    """Supervisor-requested breakdowns:
      1. Composed vs. measured table for every K (wall mJ, dyn mJ, time ms,
         power W, internal component capture %, plus draft & verify parts).
      2. Useful vs. discarded joule split per K (total + per component).
      3. Falsifiable K* prediction test (predicted K* vs measured K*).
    """
    from specdec.clear import Costs, compose

    ms_all = blob.get("measurements") or []
    has_e = bool(ms_all) and all(m.get("energy_mj") is not None for m in ms_all)
    has_d = bool(ms_all) and all(m.get("dynamic_mj") is not None for m in ms_all)
    has_t = bool(ms_all) and all(m.get("time_ms") is not None for m in ms_all)

    by: dict[str, list[dict]] = {}
    for r in rows:
        by.setdefault(r["strategy"], []).append(r)

    ce = ({c["strategy"]: c for c in primary_curve}
          if primary_metric == "energy_mj"
          else ({c["strategy"]: c for c in compose(Costs(blob, "energy_mj"), rows)}
                if has_e else {}))
    cd = ({c["strategy"]: c for c in primary_curve}
          if primary_metric == "dynamic_mj"
          else ({c["strategy"]: c for c in compose(Costs(blob, "dynamic_mj"), rows)}
                if has_d else {}))
    ct = ({c["strategy"]: c for c in primary_curve}
          if primary_metric == "time_ms"
          else ({c["strategy"]: c for c in compose(Costs(blob, "time_ms"), rows)}
                if has_t else {}))

    idle_w = meta.get("idle_watts")
    order = [c["strategy"] for c in primary_curve]

    # ---- 1. Composed vs. measured (energy, time, power) ----
    if ce and ct:
        print("\n  composed vs. measured (per emitted token: wall energy, dynamic energy, time, power)")
        print("  note: CompCap% = 1 - unattributed/CL_wall (internal additivity); "
              "E_rat = CL_wall/MS_wall (end-to-end validation)")
        hdr = (f"  {'K':>3}  {'CL_mJ':>7} {'MS_mJ':>7} {'E_rat':>5} | "
               f"{'CL_dyn':>7} {'MS_dyn':>7} {'D_rat':>5} | "
               f"{'CL_ms':>6} {'MS_ms':>6} {'T_rat':>5} | "
               f"{'CL_W':>5} {'MS_W':>5} | {'CompCap':>7}")
        print(hdr)
        print("  " + "-" * (len(hdr) - 2))

        val_rows: list[dict] = []
        part_lines: list[str] = []
        for strat in order:
            k_lbl = "AR" if strat == "autoregressive" else (
                strat.split("-")[1] if strat.startswith("coga-") else "~")
            g = by[strat]
            cl_e = ce[strat]["clear_per_token"]
            cl_t = ct[strat]["clear_per_token"]
            cl_d = cd[strat]["clear_per_token"] if strat in cd else None
            ms_e = _measured_per_token(g, "energy_mj", idle_w)
            ms_d = _measured_per_token(g, "dynamic_mj", idle_w)
            ms_t = _measured_per_token(g, "time_ms", idle_w)
            bd = ce[strat]["breakdown"]
            unattr = bd.get("draft.unattributed", 0.0) + bd.get("target.unattributed", 0.0)
            comp_cap = (1.0 - unattr / cl_e) * 100.0 if cl_e else None
            cl_w = cl_e / cl_t if cl_t else None
            ms_w = ms_e / ms_t if (ms_e and ms_t) else None
            e_rat = cl_e / ms_e if ms_e else None
            d_rat = cl_d / ms_d if (cl_d is not None and ms_d) else None
            t_rat = cl_t / ms_t if ms_t else None

            print(f"  {k_lbl:>3}  {fmt(cl_e, '>7.1f')} {fmt(ms_e, '>7.1f')} {fmt(e_rat, '>5.2f')} | "
                  f"{fmt(cl_d, '>7.1f')} {fmt(ms_d, '>7.1f')} {fmt(d_rat, '>5.2f')} | "
                  f"{fmt(cl_t, '>6.2f')} {fmt(ms_t, '>6.2f')} {fmt(t_rat, '>5.2f')} | "
                  f"{fmt(cl_w, '>5.1f')} {fmt(ms_w, '>5.1f')} | {fmt(comp_cap, '>6.1f')}%")

            # Per-part (draft vs verify) time & power
            cl_dt = ct[strat]["phase"]["draft"]
            cl_de = ce[strat]["phase"]["draft"]
            cl_vt = ct[strat]["phase"]["verify"]
            cl_ve = ce[strat]["phase"]["verify"]
            if strat == "autoregressive":
                ms_dt = ms_de = None
                ms_vt = _measured_phase_per_token(g, "autoregressive", "time_ms")
                ms_ve = _measured_phase_per_token(g, "autoregressive", "energy_mj")
            else:
                ms_dt = _measured_phase_per_token(g, "draft", "time_ms")
                ms_de = _measured_phase_per_token(g, "draft", "energy_mj")
                ms_vt = _measured_phase_per_token(g, "verify", "time_ms")
                ms_ve = _measured_phase_per_token(g, "verify", "energy_mj")
            cl_dw = cl_de / cl_dt if cl_dt else None
            ms_dw = ms_de / ms_dt if (ms_de and ms_dt) else None
            cl_vw = cl_ve / cl_vt if cl_vt else None
            ms_vw = ms_ve / ms_vt if (ms_ve and ms_vt) else None
            part_lines.append(
                f"  {k_lbl:>3}  {fmt(cl_dt, '>6.2f')} {fmt(ms_dt, '>6.2f')} "
                f"{fmt(cl_dw, '>5.1f')} {fmt(ms_dw, '>5.1f')} | "
                f"{fmt(cl_vt, '>6.2f')} {fmt(ms_vt, '>6.2f')} "
                f"{fmt(cl_vw, '>5.1f')} {fmt(ms_vw, '>5.1f')} | "
                f"{fmt(ce[strat]['phase']['prefill'], '>6.1f')}"
            )
            val_rows.append({
                "strategy": strat, "k": ce[strat]["k"],
                "cl_wall_mj": cl_e, "ms_wall_mj": ms_e, "e_ratio": e_rat,
                "cl_dyn_mj": cl_d, "ms_dyn_mj": ms_d, "d_ratio": d_rat,
                "cl_ms": cl_t, "ms_ms": ms_t, "t_ratio": t_rat,
                "cl_w": cl_w, "ms_w": ms_w, "comp_capture_pct": comp_cap,
                "cl_draft_ms": cl_dt, "ms_draft_ms": ms_dt,
                "cl_draft_w": cl_dw, "ms_draft_w": ms_dw,
                "cl_verify_ms": cl_vt, "ms_verify_ms": ms_vt,
                "cl_verify_w": cl_vw, "ms_verify_w": ms_vw,
                "cl_prefill_mj": ce[strat]["phase"]["prefill"],
            })

        print("\n  per-part time & power (draft vs. verify; prefill is round-0 prompt cost)")
        phdr = (f"  {'K':>3}  {'CL_dms':>6} {'MS_dms':>6} {'CL_dW':>5} {'MS_dW':>5} | "
                f"{'CL_vms':>6} {'MS_vms':>6} {'CL_vW':>5} {'MS_vW':>5} | {'pre_mJ':>6}")
        print(phdr)
        print("  " + "-" * (len(phdr) - 2))
        for ln in part_lines:
            print(ln)

        if validation_csv and val_rows:
            with open(validation_csv, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(val_rows[0].keys()))
                w.writeheader()
                w.writerows(val_rows)
            print(f"\nwrote {validation_csv}")

    # ---- 2. Useful vs. discarded joule split ----
    src_map = ce if ce else {c["strategy"]: c for c in primary_curve}
    w_unit = "mJ" if ce else ("mJ above idle" if primary_metric == "dynamic_mj" else "ms")
    spec_order = [s for s in order if s != "autoregressive"]
    if spec_order:
        print(f"\n  useful vs. discarded draft cost ({w_unit}/token)")
        whdr = (f"  {'K':>3}  {'total':>8} {'prefill':>8} {'verify':>8} "
                f"{'u_draft':>8} {'rej_tok':>8} {'dis_tail':>8} {'waste':>8} {'waste%':>7}")
        print(whdr)
        print("  " + "-" * (len(whdr) - 2))
        w_rows: list[dict] = []
        for strat in spec_order:
            c = src_map[strat]
            w = c["waste"]
            tot = c["clear_per_token"]
            wpct = (w["discarded_draft"] / tot * 100.0) if tot else 0.0
            k_lbl = strat.split("-")[1] if strat.startswith("coga-") else "~"
            print(f"  {k_lbl:>3}  {tot:>8.2f} {w['prefill']:>8.2f} {w['verify']:>8.2f} "
                  f"{w['useful_draft']:>8.2f} {w['rejected_draft']:>8.2f} "
                  f"{w['discarded_tail']:>8.2f} {w['discarded_draft']:>8.2f} {wpct:>6.1f}%")
            dc = w["discarded_by_component"]
            uc = w["useful_by_component"]
            w_rows.append({
                "strategy": strat, "k": c["k"], "total": tot,
                "prefill": w["prefill"], "verify": w["verify"],
                "useful_draft": w["useful_draft"],
                "rejected_draft": w["rejected_draft"],
                "discarded_tail": w["discarded_tail"],
                "discarded_draft": w["discarded_draft"],
                "waste_pct": wpct,
                "useful_draft_attn": uc.get("draft.attn", 0.0),
                "useful_draft_mlp": uc.get("draft.mlp", 0.0),
                "useful_draft_lm_head": uc.get("draft.lm_head", 0.0),
                "discarded_draft_attn": dc.get("draft.attn", 0.0),
                "discarded_draft_mlp": dc.get("draft.mlp", 0.0),
                "discarded_draft_lm_head": dc.get("draft.lm_head", 0.0),
                "discarded_draft_norms": dc.get("draft.norm_in", 0.0) + dc.get("draft.norm_post", 0.0) + dc.get("draft.norm", 0.0),
            })

        print(f"\n  discarded draft breakdown by component ({w_unit}/token)")
        chdr = f"  {'K':>3}  {'d.attn':>8} {'d.mlp':>8} {'d.lm_head':>9} {'d.norms':>8} {'d.other':>8}"
        print(chdr)
        print("  " + "-" * (len(chdr) - 2))
        for wr in w_rows:
            k_lbl = str(wr["k"]) if wr["k"] is not None else "~"
            other = (wr["discarded_draft"] - wr["discarded_draft_attn"]
                     - wr["discarded_draft_mlp"] - wr["discarded_draft_lm_head"]
                     - wr["discarded_draft_norms"])
            print(f"  {k_lbl:>3}  {wr['discarded_draft_attn']:>8.2f} {wr['discarded_draft_mlp']:>8.2f} "
                  f"{wr['discarded_draft_lm_head']:>9.2f} {wr['discarded_draft_norms']:>8.2f} {other:>8.2f}")

        if waste_csv and w_rows:
            with open(waste_csv, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(w_rows[0].keys()))
                w.writeheader()
                w.writerows(w_rows)
            print(f"\nwrote {waste_csv}")

    # ---- 3. Falsifiable K* prediction test ----
    coga_strats = [s for s in order if s.startswith("coga-")]
    if coga_strats and ce:
        print("\n  falsifiable K* prediction test (pass criterion: |K*_pred - K*_meas| <= 1)")
        for label, cl_map, m_key in (
            ("wall energy", ce, "energy_mj"),
            ("dynamic energy", cd, "dynamic_mj"),
        ):
            if not cl_map:
                continue
            meas_vals = {s: _measured_per_token(by[s], m_key, idle_w) for s in coga_strats}
            if not all(v is not None for v in meas_vals.values()):
                continue
            k_pred = cl_map[min(coga_strats, key=lambda s: cl_map[s]["clear_per_token"])]["k"]
            k_meas = int(min(coga_strats, key=lambda s: meas_vals[s]).split("-")[1])
            dk = abs(k_pred - k_meas)
            verdict = "PASS" if dk <= 1 else "FAIL"
            print(f"    {label:<16} predicted K*={k_pred}  measured K*={k_meas}  "
                  f"|delta|={dk}  [{verdict}]")


def clear_report(rows: list[dict], blob: dict, meta: dict,
                 metric: str | None = None,
                 validation_csv: str | None = None,
                 waste_csv: str | None = None) -> list[dict]:
    """E(K) composed from component costs x call counts, beside the sweep's
    own whole-phase reading of the same quantity.

    The composed total comes from whole-forward measurements; the breakdown
    is CLEAR's per-component split of it. CLEAR / measured near 1 says the
    composition accounts for the energy; well below 1 says something real
    happens outside the measured forward passes.
    """
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from specdec.clear import Costs, compose, diff_stderr

    costs = Costs(blob, metric)
    try:
        curve = compose(costs, rows)
    except KeyError as exc:
        have = sorted({m["role"] for m in blob["measurements"]})
        sys.exit(f"\nCLEAR composition impossible: {exc.args[0]}.\n"
                 f"The CLEAR file(s) hold {', '.join(have) or 'no'} measurements. "
                 f"A target-only pass composes only together with a file that has "
                 f"the draft:  --clear <draft+target.json> <target-only.json>")
    unit = costs.unit
    what = "time" if costs.metric == "time_ms" else "energy"
    by: dict[str, list[dict]] = {}
    for r in rows:
        by.setdefault(r["strategy"], []).append(r)

    print(f"\nCLEAR composition ({unit} per emitted token)")
    for role, srcs in sorted((blob["meta"].get("sources") or {}).items()):
        print(f"  {role:<6} {(blob['meta'].get('precision') or {}).get(role) or '?':<8} "
              f"from {', '.join(srcs)}")
    if blob["meta"]["device"] != meta.get("device") and costs.metric != "time_ms":
        print(f"  !! components measured on {blob['meta']['device']}, sweep ran on "
              f"{meta.get('device')}: the call counts carry over, the CLEAR/measured "
              f"column does not")
    sweep_dt, clear_dt = (_nf4_dtype_of(meta.get("settings") or {}),
                          _nf4_dtype_of(blob.get("settings") or {}))
    if sweep_dt and clear_dt and sweep_dt != clear_dt:
        print(f"  !! the sweep left NF4's unquantized modules in '{sweep_dt}' dtype "
              f"and the components\n     were measured in '{clear_dt}'. lm_head is "
              f"such a module, and bf16 vs fp16\n     changes it by 4.6x on a T4 "
              f"from two logit rows up -- so this composition\n     describes a "
              f"model that never ran. Re-measure with "
              f"--nf4-unquantized-dtype {sweep_dt}.")
    head = (f"  {'K':>3}  {'CLEAR':>9}  {'+/-':>7}  {'vs AR':>6}  {'draft%':>7}  "
            f"{'measured':>9}  {'CLEAR/meas':>10}")
    print(head)
    print("  " + "-" * (len(head) - 2))
    ar = next((c for c in curve if c["strategy"] == "autoregressive"), None)
    for c in curve:
        b = c["breakdown"]
        d = sum(v for k, v in b.items() if k.startswith("draft."))
        meas = _measured_per_token(by[c["strategy"]], costs.metric, meta.get("idle_watts"))
        c["measured_per_token"] = meas
        k = "AR" if c["strategy"] == "autoregressive" else (c["k"] or "~")
        print(f"  {k:>3}  {c['clear_per_token']:>9.3f}  {c['clear_stderr']:>7.3f}  "
              f"{fmt(c['clear_per_token'] / ar['clear_per_token'] if ar else None, '>6.2f')}  "
              f"{d / c['clear_per_token'] * 100:>6.1f}%  {fmt(meas, '>9.3f')}  "
              f"{fmt(c['clear_per_token'] / meas if meas else None, '>10.2f')}")

    ks = [c for c in curve if c["k"] is not None]
    if ks:
        best = min(ks, key=lambda c: c["clear_per_token"])
        # Totals at different K share forward measurements, so the test is on
        # the difference, where the shared part of the error cancels.
        tied = [c["k"] for c in ks
                if c["clear_per_token"] - best["clear_per_token"]
                <= 2 * diff_stderr(costs, c, best)]
        print(f"\n  CLEAR {what}-optimal K = {best['k']}   "
              f"within 2 s.e. of it: K={tied}")
        print("  +/- is one standard error from trial-to-trial repeatability of the "
              "forward\n  measurements. It leaves out systematic error (one captured "
              "input per key,\n  context interpolation) and prompt sampling, so it is "
              "a lower bound.")

    parts = sorted({k for c in curve for k in c["breakdown"]},
                   key=lambda k: (k.split(".")[0] != "draft", k))
    print(f"\n  per-component split ({unit}/token)")
    print("  " + f"{'':<22}" + "".join(
        f"{'AR' if c['strategy'] == 'autoregressive' else 'K=' + str(c['k']):>9}"
        for c in curve))
    for p in parts:
        print("  " + f"{p:<22}" + "".join(
            f"{c['breakdown'].get(p, 0.0):>9.3f}" for c in curve))

    _print_validation_and_waste(
        rows, blob, meta, curve, costs.metric,
        validation_csv=validation_csv, waste_csv=waste_csv,
    )

    if costs.approximated:
        print("\n  !! no measurement at these row counts; nearest used:")
        for tag, n in sorted(costs.approximated.items()):
            print(f"     {tag}  ({n} calls)")
    return curve


def write_csv(records: list[dict], path: str, curve: list[dict] | None = None) -> None:
    if curve:
        by = {c["strategy"]: c for c in curve}
        for r in records:
            c = by.get(r["strategy"])
            r["clear_per_token"] = c["clear_per_token"] if c else None
            r["clear_stderr"] = c["clear_stderr"] if c else None
    fields = ["strategy", "k", "constant_k", "mean_draft_length", "acceptance_rate",
              "tokens_per_round", "tokens_per_s", "draft_share",
              "draft_tokens_per_output_token", "energy_mj",
              "energy_per_token_mj", "dynamic_mj", "dynamic_per_token_mj",
              "n_prompts"] + (["clear_per_token", "clear_stderr"] if curve else [])
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows({k: r.get(k) for k in fields} for r in records)
    print(f"\nwrote {path}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("results", nargs="+", help="JSON file(s) from run_baseline.py")
    ap.add_argument("--csv", help="also write the aggregated curve as CSV")
    ap.add_argument("--validation-csv",
                    help="write composed-vs-measured (energy, time, power) table as CSV")
    ap.add_argument("--waste-csv",
                    help="write useful-vs-discarded joule breakdown as CSV")
    ap.add_argument("--allow-mixed", action="store_true",
                    help="allow merging sweeps from different GPUs/precisions/datasets")
    ap.add_argument("--clear", nargs="+", metavar="JSON",
                    help="run_clear.py output(s): compose E(K) from component "
                         "costs and this sweep's call counts")
    ap.add_argument("--clear-metric", choices=["energy_mj", "dynamic_mj", "time_ms"],
                    help="what --clear composes: total energy (default), energy "
                         "above idle, or time")
    args = ap.parse_args()

    paths: list[str] = []
    for pattern in args.results:
        matched = sorted(glob.glob(pattern))
        paths.extend(matched or [pattern])
    missing = [p for p in paths if not Path(p).is_file()]
    if missing:
        sys.exit(f"no such file: {', '.join(missing)}")
    rows, meta = load(paths, allow_mixed=args.allow_mixed)
    if not rows:
        sys.exit("no rows found")
    records, baseline = aggregate(rows, meta.get('idle_watts'))
    report(records, baseline, meta, rows)
    curve = (clear_report(rows, load_clear(args.clear), meta, args.clear_metric,
                          validation_csv=args.validation_csv,
                          waste_csv=args.waste_csv)
             if args.clear else None)
    if args.csv:
        write_csv(records, args.csv, curve)


if __name__ == "__main__":
    main()
