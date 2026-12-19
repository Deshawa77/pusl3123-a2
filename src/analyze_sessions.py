#!/usr/bin/env python3
"""
PUSL3123 Assessment 2 - Task 3 evidence: analyse the live webcam sessions logged by realtime_fer.py.

Each session folder (session_logs/<timestamp>/) holds predictions.csv. During a session the performer presses 1-7 to declare
the expression they are making, so every logged frame carries an INTENDED label next to the PREDICTED one. This script pools the
sessions and produces report-ready tables and figures:
  * live per-expression accuracy (frame level AND segment level, because consecutive frames are highly correlated)
  * live confusion matrix (counts and row-normalised)
  * per-person and per-condition breakdowns (lighting, glasses, distance ...) from an optional meta CSV
  * live recall vs sealed-test recall per class  ->  a quantified domain-shift / acted-expression gap

Usage
    python src/analyze_sessions.py --logs session_logs --test-results results/final_results.json --out results/live_analysis
    python src/analyze_sessions.py --logs session_logs --meta session_meta.csv ...

session_meta.csv (optional; one row per session folder name):
    session,person,condition
    20261220_101500,Deshawa,bright
    20261220_102200,Deshawa,dim
    20261220_103000,Priya,glasses
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]


def load_sessions(root, meta_path):
    files = sorted(glob.glob(os.path.join(root, "*", "predictions.csv")))
    if not files:
        sys.exit(f"No predictions.csv found under {root}/<session>/ - run realtime_fer.py first (and press 1-7 while performing).")
    meta = pd.read_csv(meta_path, dtype=str).set_index("session") if meta_path else None
    frames = []
    for f in files:
        sid = os.path.basename(os.path.dirname(f))
        d = pd.read_csv(f)
        d["session"] = sid
        d["person"] = meta.loc[sid, "person"] if meta is not None and sid in meta.index else sid
        d["condition"] = meta.loc[sid, "condition"] if meta is not None and sid in meta.index else "unspecified"
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df["intended"] = df["intended"].fillna("")
    return df


def make_segments(df, settle, min_frames):
    """A segment = a contiguous run of frames with the same declared expression in one session. The first `settle` frames of
    each segment are dropped (the performer needs a moment to form the expression)."""
    segs = []
    for sid, d in df[df.intended != ""].groupby("session"):
        d = d.sort_values("frame")
        run_id = ((d.intended != d.intended.shift()) | (d.frame.diff() > 15)).cumsum()
        for _, g in d.groupby(run_id):
            g = g.iloc[settle:]
            if len(g) < min_frames:
                continue
            inten = g.intended.iloc[0]
            segs.append(dict(session=sid, person=g.person.iloc[0], condition=g.condition.iloc[0], intended=inten, frames=len(g),
                             top1=float((g.predicted == inten).mean()), p_intended=float(g[f"p_{inten}"].mean()),
                             mean_conf=float(g.confidence.mean()), mode_pred=g.predicted.mode().iloc[0]))
    return pd.DataFrame(segs), pd.concat([g.iloc[settle:] for _, g in _split_frames(df, settle, min_frames)]) if len(segs) else pd.DataFrame()


def _split_frames(df, settle, min_frames):
    out = []
    for sid, d in df[df.intended != ""].groupby("session"):
        d = d.sort_values("frame")
        run_id = ((d.intended != d.intended.shift()) | (d.frame.diff() > 15)).cumsum()
        for k, g in d.groupby(run_id):
            if len(g.iloc[settle:]) >= min_frames:
                out.append((f"{sid}-{k}", g))
    return out


def md(df, index=True):
    try:
        return df.to_markdown(index=index)
    except ImportError:  # tabulate not installed
        return "```\n" + df.to_string(index=index) + "\n```"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs", default="session_logs")
    ap.add_argument("--meta", default=None, help="CSV with columns session,person,condition")
    ap.add_argument("--test-results", default=None, help="final_results.json from Task 2 (adds the live-vs-test comparison)")
    ap.add_argument("--out", default="results/live_analysis")
    ap.add_argument("--settle", type=int, default=8, help="frames discarded at the start of each declared segment")
    ap.add_argument("--min-frames", type=int, default=10, help="minimum frames for a segment to count")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    df = load_sessions(a.logs, a.meta)
    segs, kept = make_segments(df, a.settle, a.min_frames)
    if segs.empty:
        sys.exit("No usable declared-expression segments. Press 1-7 to declare the expression you are performing and hold it for at least ~2 seconds.")
    # kept = frame-level rows after discarding the settle frames of each segment
    kept = kept.reset_index(drop=True)
    kept["ok"] = kept.predicted == kept.intended

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    sns.set_theme(style="whitegrid")

    # ---- per expression
    rows = []
    for c in CLASSES:
        k, s = kept[kept.intended == c], segs[segs.intended == c]
        if len(k):
            rows.append(dict(expression=c, segments=len(s), frames=len(k), frame_top1=k.ok.mean(),
                             segment_top1_mean=s.top1.mean(), segment_top1_sd=s.top1.std(ddof=1) if len(s) > 1 else np.nan,
                             mean_prob_of_intended=s.p_intended.mean(), mean_confidence=k.confidence.mean()))
    per_expr = pd.DataFrame(rows)
    per_expr.round(3).to_csv(os.path.join(a.out, "per_expression.csv"), index=False)

    # ---- confusion matrix
    cm = pd.crosstab(kept.intended, kept.predicted).reindex(index=CLASSES, columns=CLASSES, fill_value=0)
    cm.to_csv(os.path.join(a.out, "live_confusion_counts.csv"))
    norm = cm.div(cm.sum(axis=1).replace(0, np.nan), axis=0)
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax[0], cbar=False)
    sns.heatmap(norm, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, ax=ax[1])
    for x, t in zip(ax, ["counts", "row-normalised (diagonal = live recall)"]):
        x.set(xlabel="predicted by the app", ylabel="expression performed", title=f"Live webcam confusion matrix - {t}")
    plt.tight_layout()
    plt.savefig(os.path.join(a.out, "fig_live_confusion.png"), dpi=200)
    plt.close()

    # ---- live vs test
    gap_tbl = None
    if a.test_results and os.path.exists(a.test_results):
        tr = json.load(open(a.test_results))["test_recall_pc"]
        live = {c: float(norm.loc[c, c]) for c in CLASSES if cm.loc[c].sum() > 0}
        gap_tbl = pd.DataFrame([dict(expression=c, test_recall=tr[i], live_recall=live[c], gap_pp=(live[c] - tr[i]) * 100)
                                for i, c in enumerate(CLASSES) if c in live])
        gap_tbl.round(3).to_csv(os.path.join(a.out, "live_vs_test_recall.csv"), index=False)
        fig, ax = plt.subplots(figsize=(9.5, 4.2))
        x = np.arange(len(gap_tbl))
        ax.bar(x - 0.2, gap_tbl.test_recall, 0.4, label="FER2013 test set", color="#8d99ae")
        ax.bar(x + 0.2, gap_tbl.live_recall, 0.4, label="live webcam (acted)", color="#2a9d8f")
        ax.set_xticks(x)
        ax.set_xticklabels(gap_tbl.expression)
        ax.set(ylabel="recall", title="Per-expression recall: sealed test set vs live webcam", ylim=(0, 1.05))
        ax.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(a.out, "fig_live_vs_test.png"), dpi=200)
        plt.close()

    # ---- by person / condition
    def breakdown(col):
        g = segs.groupby(col).apply(lambda s: pd.Series(dict(segments=len(s), frames=int(s.frames.sum()),
                                                              segment_top1_mean=s.top1.mean(),
                                                              segment_top1_sd=s.top1.std(ddof=1) if len(s) > 1 else np.nan)), include_groups=False)
        g["frame_top1"] = kept.groupby(col).ok.mean()
        return g.round(3)
    by_person, by_cond = breakdown("person"), breakdown("condition")
    by_person.to_csv(os.path.join(a.out, "by_person.csv"))
    by_cond.to_csv(os.path.join(a.out, "by_condition.csv"))
    pc = segs.groupby(["condition", "intended"]).top1.mean().unstack().reindex(columns=CLASSES)
    if len(pc) > 1 or pc.index[0] != "unspecified":
        fig, ax = plt.subplots(figsize=(9, 0.6 * len(pc) + 2.2))
        sns.heatmap(pc, annot=True, fmt=".2f", cmap="viridis", vmin=0, vmax=1, ax=ax)
        ax.set(title="Live top-1 agreement by condition and expression", xlabel="", ylabel="")
        plt.tight_layout()
        plt.savefig(os.path.join(a.out, "fig_by_condition.png"), dpi=200)
        plt.close()

    # ---- headline numbers + markdown summary
    overall_frame, overall_seg = float(kept.ok.mean()), float(segs.top1.mean())
    fps = []
    for f in glob.glob(os.path.join(a.logs, "*", "session_summary.json")):
        v = json.load(open(f)).get("mean_fps")
        if v:
            fps.append(v)
    lines = [f"# Live webcam evaluation summary", "",
             f"* Sessions: **{df.session.nunique()}**, people: **{df.person.nunique()}**, usable segments: **{len(segs)}**, frames: **{len(kept)}** (first {a.settle} frames of each segment discarded)",
             f"* Overall top-1 agreement: **{overall_frame * 100:.1f} %** (frame level), **{overall_seg * 100:.1f} %** (mean over segments)",
             f"* Mean application FPS across sessions: **{np.mean(fps):.1f}**" if fps else "* FPS: not available", "",
             "## Per expression", md(per_expr.round(3), index=False), "",
             "## By person", md(by_person), "", "## By condition", md(by_cond), ""]
    if gap_tbl is not None:
        lines += ["## Live vs sealed-test recall", md(gap_tbl.round(3), index=False), ""]
    lines += ["## Notes for the report",
              "* Frames within a segment are highly correlated, so quote the segment-level mean ± SD as the main uncertainty, not a frame-level interval.",
              "* Declared expressions are *acted*; FER2013 contains more spontaneous, noisy labels, so a live-vs-test gap is expected and is a domain-shift finding, not a bug.",
              "* Predictions classify visible facial expressions, not the performer's emotional state."]
    open(os.path.join(a.out, "live_summary.md"), "w").write("\n".join(lines))
    print("\n".join(lines))
    print("\nsaved to", a.out)


if __name__ == "__main__":
    main()
