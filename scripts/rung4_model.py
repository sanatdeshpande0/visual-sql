"""Rung 4b: event anticipation on the factorized state.

Question: given detections (open-vocab, yolo-world) in the last W seconds,
does a discrete action (verb onset) happen within the next H seconds?

Design choices (all inference-only, no training of the extractor):
- State = per-2s-bin features over the top-K narrated nouns (log1p detection
  counts), plus enter/exit event counts and activity totals. NO optical flow
  in v1 — presence dynamics only; flow is the obvious ablation if signal appears.
- Targets = verb onsets from narrations. Primary: "any discrete-action verb
  onsets in next 10s". Secondary: per-verb one-vs-rest for verbs with >=8
  instances in the corpus.
- Models = TabPFNClassifier (pre-trained) vs LogisticRegression floor.
- Evaluation = leave-one-video-out CV, average precision (skew-robust) +
  accuracy. Random-chance AP printed for calibration.

Honest limits (reported, not hidden): narration onsets are proxy labels with
timestamp imprecision; 12 videos is a signal check, not a benchmark.
"""
import argparse
import glob
import json
import os
import sqlite3
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from visual_sql.ground_truth import load_narrations  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
BIN_S = 2.0
WINDOW_S = 10.0
HORIZON_S = 10.0
TOP_K_NOUNS = 30
MIN_VERB_INSTANCES = 8
COUNT_VERBS = {"take", "put", "open", "close", "cut", "pour", "turn-on",
               "turn-off", "wash", "dry", "throw", "move", "add", "remove"}


def video_ids(conn):
    return conn.execute("SELECT id, path FROM videos").fetchall()


def bin_features(conn, video_id, dur_s, top_nouns, conf):
    """(n_bins, n_features) matrix + bin start times."""
    n_bins = int(dur_s // BIN_S)
    starts = np.arange(n_bins) * BIN_S
    feats = np.zeros((n_bins, len(top_nouns) + 3))
    rows = conn.execute(
        "SELECT fr.t_sec, d.label, d.confidence FROM detections d "
        "JOIN frames fr ON fr.image_id = d.image_id "
        "WHERE fr.video_id = ? AND d.confidence >= ?",
        (video_id, conf)).fetchall()
    noun_idx = {n: i for i, n in enumerate(top_nouns)}
    for t, label, conf_ in rows:
        b = min(int(t // BIN_S), n_bins - 1)
        base = label.split(":")[0]
        if base in noun_idx:
            feats[b, noun_idx[base]] += 1
        feats[b, len(top_nouns)] += 1  # total detections
    # enter/exit events = bins where a noun count rises from 0 / falls to 0
    presence = feats[:, :len(top_nouns)] > 0
    prev = np.vstack([np.zeros((1, presence.shape[1]), bool), presence[:-1]])
    feats[:, len(top_nouns) + 1] = (presence & ~prev).sum(1)   # enters
    nxt = np.vstack([presence[1:], np.zeros((1, presence.shape[1]), bool)])
    feats[:, len(top_nouns) + 2] = (~nxt & presence).sum(1)     # exits
    return np.hstack([np.log1p(feats[:, :len(top_nouns) + 1]),
                      feats[:, len(top_nouns) + 1:]]), starts


def flow_features(conn, video_id, n_bins):
    """Per-bin [mag_mean, mag_p90] means over frames in each bin."""
    feats = np.zeros((n_bins, 2))
    counts = np.zeros(n_bins)
    rows = conn.execute(
        "SELECT fr.t_sec, fs.mag_mean, fs.mag_p90 FROM flow_stats fs "
        "JOIN frames fr ON fr.frame_idx = fs.frame_idx "
        "AND fr.video_id = fs.video_id WHERE fs.video_id = ?",
        (video_id,)).fetchall()
    for t, m, p in rows:
        b = min(int(t // BIN_S), n_bins - 1)
        feats[b, 0] += m
        feats[b, 1] += p
        counts[b] += 1
    nz = counts > 0
    feats[nz] /= counts[nz, None]
    return feats


def build_dataset(dbs, conf, use_flow=False, use_tracks=False, use_hand=False):
    X, groups, nouns_counter = [], [], pd.Series(dtype=int)
    narr_all = {}
    for db in dbs:
        vid = os.path.basename(db).split(".")[0]
        conn = sqlite3.connect(db)
        v_id, path = video_ids(conn)[0]
        dur = conn.execute("SELECT MAX(t_sec) FROM frames WHERE video_id=?",
                           (v_id,)).fetchone()[0]
        dur = float(dur or 0) + BIN_S
        narr = load_narrations(vid, os.path.join(ROOT, "data", "epic-annotations",
                                                 "EPIC_100_train.csv"))
        narr_all[vid] = (narr, dur)
        nouns_counter = nouns_counter.add(
            pd.Series([n["noun"].split(":")[0] for n in narr]).value_counts(),
            fill_value=0)
        conn.close()
    top_nouns = nouns_counter.sort_values(ascending=False).head(TOP_K_NOUNS).index.tolist()
    print(f"top {TOP_K_NOUNS} nouns: {top_nouns}")

    data = {}
    for db in dbs:
        vid = os.path.basename(db).split(".")[0]
        conn = sqlite3.connect(db)
        v_id, _ = video_ids(conn)[0]
        narr, dur = narr_all[vid]
        feats, starts = bin_features(conn, v_id, dur, top_nouns, conf)
        if use_flow:
            has_flow = conn.execute(
                "SELECT COUNT(*) FROM sqlite_master WHERE name='flow_stats'").fetchone()[0]
            if has_flow:
                feats = np.hstack([feats, flow_features(conn, v_id, len(starts))])
        if use_tracks:
            has_tr = conn.execute(
                "SELECT COUNT(*) FROM sqlite_master WHERE name='det_tracks'").fetchone()[0]
            if has_tr:
                from visual_sql.tracking import track_motion_features
                tf = track_motion_features(conn, v_id, starts, conf, BIN_S)
                tf[:, 3] = np.log1p(tf[:, 3])  # displacement is heavy-tailed
                feats = np.hstack([feats, tf])
        if use_hand:
            from visual_sql.derived_rel import hand_contact_features
            feats = np.hstack([feats, hand_contact_features(
                conn, v_id, starts, conf, BIN_S, top_nouns)])
        conn.close()
        groups += [vid] * len(starts)
        data[vid] = (feats, starts, narr)
    return data, top_nouns, groups


def make_targets(starts, narr, verb):
    """Binary: does a segment with this verb start within [t, t+HORIZON]?"""
    onsets = [s["start_s"] for s in narr if s["verb"] == verb] if verb else \
             [s["start_s"] for s in narr if s["verb"] in COUNT_VERBS]
    y = np.zeros(len(starts), dtype=int)
    for i, t in enumerate(starts):
        y[i] = any(t <= o < t + HORIZON_S for o in onsets)
    return y


def lovo_eval(data, groups, make_y, model_name, seed=0):
    """Leave-one-video-out CV. Returns (AP, acc, chance_AP)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import accuracy_score, average_precision_score
    if model_name == "gbm":
        pass
    elif model_name == "tabpfn":
        from tabpfn import TabPFNClassifier
    vids = sorted(set(groups))
    aps, accs, chances = [], [], []
    for holdout in vids:
        tr_vids = [v for v in vids if v != holdout]
        Xtr = np.vstack([data[v][0] for v in tr_vids])
        ytr = np.hstack([make_y(data[v][1], data[v][2]) for v in tr_vids])
        Xte, starts, narr = data[holdout]
        yte = make_y(starts, narr)
        if len(set(ytr)) < 2 or len(set(yte)) < 2:
            continue
        if model_name == "tabpfn":
            mdl = TabPFNClassifier(device="cpu")
        elif model_name == "gbm":
            mdl = HistGradientBoostingClassifier(random_state=seed)
        else:
            mdl = LogisticRegression(max_iter=2000)
        mdl.fit(Xtr, ytr)
        proba = mdl.predict_proba(Xte)[:, 1]
        pred = (proba >= 0.5).astype(int)
        aps.append(average_precision_score(yte, proba))
        accs.append(accuracy_score(yte, pred))
        chances.append(yte.mean())
    return float(np.mean(aps)), float(np.mean(accs)), float(np.mean(chances))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conf", type=float, default=0.1)
    ap.add_argument("--quick", action="store_true", help="3 already-extracted videos")
    ap.add_argument("--models", default="logreg,gbm,tabpfn")
    ap.add_argument("--flow", action="store_true", help="append RAFT flow features")
    ap.add_argument("--tracks", action="store_true", help="append track features")
    ap.add_argument("--hand", action="store_true", help="append near-hand/contact features")
    args = ap.parse_args()
    models = args.models.split(",")

    if args.quick:
        dbs = sorted(glob.glob(os.path.join(ROOT, "data", "runs", "*.worldv3.db")))
    else:
        dbs = sorted(glob.glob(os.path.join(ROOT, "data", "runs", "*.worldv3.db")))
    print(f"{len(dbs)} video DBs, conf>={args.conf}")

    data, top_nouns, groups = build_dataset(dbs, args.conf, use_flow=args.flow,
                                            use_tracks=args.tracks,
                                            use_hand=args.hand)
    verb_counts = pd.Series([s["verb"] for d in data.values() for s in d[2]]
                            ).value_counts()
    targets = [("ANY_DISCRETE_ACTION", None)] + \
              [(v, v) for v in verb_counts[verb_counts >= MIN_VERB_INSTANCES].index]

    report = {"conf": args.conf, "n_videos": len(dbs), "flow": args.flow,
              "tracks": args.tracks, "hand": args.hand,
              "bin_s": BIN_S, "horizon_s": HORIZON_S, "results": {}}
    for name, verb in targets:
        make_y = lambda st, nr, v=verb: make_targets(st, nr, v)
        row = {}
        for mdl in models:
            ap_, acc, chance = lovo_eval(data, groups, make_y, mdl)
            row[mdl] = {"ap": round(ap_, 3), "acc": round(acc, 3)}
        row["chance_ap"] = round(chance, 3)
        row["n_positive_bins"] = int(sum(make_y(data[v][1], data[v][2]).sum()
                                         for v in data))
        report["results"][name] = row
        print(f"{name:22} {row}", flush=True)

    tag = ".flow" if args.flow else ""
    if args.tracks:
        tag += ".tracks"
    if args.hand:
        tag += ".hand"
    out = os.path.join(ROOT, "data", "runs", f"rung4.anticipation{tag}.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print("wrote", out)


if __name__ == "__main__":
    main()
