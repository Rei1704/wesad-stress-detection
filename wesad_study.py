"""
Can a cheap wrist sensor detect stress as well as a research-grade chest sensor,
for a person the model has never seen?

Dataset:  WESAD (Schmidt et al., ICMI 2018). 15 subjects (S2 to S17, no S1 or S12).
          Chest (RespiBAN, 700 Hz): ECG, EDA, EMG, respiration, temperature, accelerometer
          Wrist (Empatica E4): BVP 64 Hz, EDA 4 Hz, temperature 4 Hz, accelerometer 32 Hz
Task:     stress (label 2) vs non-stress (baseline 1 + amusement 3), 60 s windows
Sensor sets compared:  chest, wrist, both, plus single-signal ablations
Models:   logistic regression, random forest, gradient boosting
Eval:     leave-one-subject-out; accuracy and macro F1 per held-out subject
Stats:    bootstrap 95% CIs over subjects, paired Wilcoxon tests (wrist vs chest, etc.)

Usage:
  python wesad_study.py --data /path/to/WESAD            # full run
  python wesad_study.py --data /path/to/WESAD --subject-norm   # per-subject feature z-scoring
  python wesad_study.py --synthetic                      # offline smoke test
"""
import argparse
import os
import pickle

import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, sosfiltfilt
from scipy.stats import wilcoxon
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
SUBJECTS = [f"S{i}" for i in range(2, 18) if i != 12]
FS = {"chest": 700, "BVP": 64, "w_EDA": 4, "w_TEMP": 4, "w_ACC": 32, "label": 700}
WIN_S, STEP_S = 60, 5


# ---------------------------------------------------------------- signal helpers
def bandpass(x, lo, hi, fs, order=3):
    sos = butter(order, [lo / (fs / 2), hi / (fs / 2)], btype="band", output="sos")
    return sosfiltfilt(sos, x)


def lowpass(x, hi, fs, order=3):
    sos = butter(order, hi / (fs / 2), btype="low", output="sos")
    return sosfiltfilt(sos, x)


def hrv_features(x, fs, prefix, lo, hi, min_dist_s=0.33):
    """Heart rate and HRV from ECG or BVP peaks."""
    try:
        y = bandpass(x, lo, hi, fs)
    except ValueError:
        y = x
    peaks, _ = find_peaks(y, distance=int(min_dist_s * fs), prominence=np.std(y) * 0.5)
    ibi = np.diff(peaks) / fs
    ibi = ibi[(ibi > 0.3) & (ibi < 2.0)]
    if len(ibi) < 3:
        return {f"{prefix}_hr_mean": np.nan, f"{prefix}_hr_std": np.nan,
                f"{prefix}_sdnn": np.nan, f"{prefix}_rmssd": np.nan}
    hr = 60 / ibi
    return {f"{prefix}_hr_mean": hr.mean(), f"{prefix}_hr_std": hr.std(),
            f"{prefix}_sdnn": ibi.std(), f"{prefix}_rmssd": np.sqrt(np.mean(np.diff(ibi) ** 2))}


def ecg_features(x, fs, prefix):
    """Heart rate and HRV from ECG with a Pan-Tompkins style R-peak detector.

    Squaring the derivative makes the detector polarity-independent and suppresses
    T-waves, which a plain peak finder can count as extra beats.
    """
    try:
        y = bandpass(x, 5, 15, fs)
    except ValueError:
        y = x
    s = np.diff(y) ** 2
    w = max(1, int(0.15 * fs))
    integ = np.convolve(s, np.ones(w) / w, mode="same")
    thr = 0.3 * np.percentile(integ, 98)
    peaks, _ = find_peaks(integ, height=thr, distance=int(0.4 * fs))
    ibi = np.diff(peaks) / fs
    ibi = ibi[(ibi > 0.4) & (ibi < 1.5)]
    if len(ibi) < 3:
        return {f"{prefix}_hr_mean": np.nan, f"{prefix}_hr_std": np.nan,
                f"{prefix}_sdnn": np.nan, f"{prefix}_rmssd": np.nan}
    hr = 60 / ibi
    return {f"{prefix}_hr_mean": hr.mean(), f"{prefix}_hr_std": hr.std(),
            f"{prefix}_sdnn": ibi.std(), f"{prefix}_rmssd": np.sqrt(np.mean(np.diff(ibi) ** 2))}


def eda_features(x, fs, prefix):
    x = np.asarray(x, float)
    if fs > 10:
        x = lowpass(x, 1.0, fs)
    t = np.arange(len(x)) / fs
    slope = np.polyfit(t, x, 1)[0] if len(x) > 2 else np.nan
    peaks, _ = find_peaks(x, prominence=0.01 * (np.ptp(x) + 1e-9) + 0.01)
    return {f"{prefix}_mean": x.mean(), f"{prefix}_std": x.std(), f"{prefix}_min": x.min(),
            f"{prefix}_max": x.max(), f"{prefix}_slope": slope, f"{prefix}_scr_rate": len(peaks) / (len(x) / fs / 60)}


def simple_stats(x, prefix):
    x = np.asarray(x, float)
    return {f"{prefix}_mean": x.mean(), f"{prefix}_std": x.std(), f"{prefix}_min": x.min(), f"{prefix}_max": x.max()}


def acc_features(acc, prefix):
    mag = np.linalg.norm(np.asarray(acc, float), axis=1)
    return {f"{prefix}_mag_mean": mag.mean(), f"{prefix}_mag_std": mag.std()}


def resp_features(x, fs, prefix):
    try:
        y = bandpass(x, 0.1, 0.7, fs)
    except ValueError:
        y = x
    peaks, _ = find_peaks(y, distance=int(1.5 * fs))
    return {f"{prefix}_rate": len(peaks) / (len(y) / fs / 60), f"{prefix}_amp_std": y.std()}


def emg_features(x, fs, prefix):
    try:
        y = bandpass(x, 20, 250, fs)
    except ValueError:
        y = x
    return {f"{prefix}_rms": np.sqrt(np.mean(y ** 2)), f"{prefix}_mav": np.mean(np.abs(y)), f"{prefix}_std": y.std()}


# ---------------------------------------------------------------- windowing
def window_features(sig, labels):
    """Slide 60 s windows; keep windows whose labels are all baseline, stress, or amusement."""
    ch, wr = sig["chest"], sig["wrist"]
    n_label = len(labels)
    win, step = WIN_S * FS["label"], STEP_S * FS["label"]
    rows = []
    for start in range(0, n_label - win + 1, step):
        lab = labels[start:start + win]
        vals = np.unique(lab)
        if len(vals) != 1 or vals[0] not in (1, 2, 3):
            continue
        t0, t1 = start / FS["label"], (start + win) / FS["label"]
        c = slice(start, start + win)

        def ws(key, fs):
            return slice(int(t0 * fs), int(t1 * fs))

        f = {"y": int(vals[0] == 2)}
        # chest
        f.update(ecg_features(ch["ECG"][c].ravel(), 700, "c_ecg"))
        f.update(eda_features(ch["EDA"][c].ravel(), 700, "c_eda"))
        f.update(emg_features(ch["EMG"][c].ravel(), 700, "c_emg"))
        f.update(resp_features(ch["Resp"][c].ravel(), 700, "c_resp"))
        f.update(simple_stats(ch["Temp"][c].ravel(), "c_temp"))
        f.update(acc_features(ch["ACC"][c], "c_acc"))
        # wrist
        f.update(hrv_features(wr["BVP"][ws("BVP", 64)].ravel(), 64, "w_bvp", 0.7, 3.5))
        f.update(eda_features(wr["EDA"][ws("EDA", 4)].ravel(), 4, "w_eda"))
        f.update(simple_stats(wr["TEMP"][ws("TEMP", 4)].ravel(), "w_temp"))
        f.update(acc_features(wr["ACC"][ws("ACC", 32)], "w_acc"))
        rows.append(f)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- data loading
def load_subject(path):
    with open(path, "rb") as fh:
        d = pickle.load(fh, encoding="latin1")
    return d["signal"], np.asarray(d["label"]).ravel()


def load_all(data_dir, subjects):
    frames = []
    for s in subjects:
        p = os.path.join(data_dir, s, f"{s}.pkl")
        if not os.path.exists(p):
            print(f"  skipping {s}: {p} not found")
            continue
        sig, lab = load_subject(p)
        df = window_features(sig, lab)
        df["subject"] = s
        frames.append(df)
        print(f"  {s}: {len(df)} windows, {df['y'].mean():.0%} stress")
    return pd.concat(frames, ignore_index=True)


def make_synthetic(n_subjects=4, seed=SEED):
    """Fake WESAD-shaped data with a weak stress effect, for testing the pipeline offline."""
    rng = np.random.default_rng(seed)
    frames = []
    for k in range(n_subjects):
        segs = [(1, 360), (2, 240), (3, 180)]  # baseline, stress, amusement (seconds, shortened)
        chest = {key: [] for key in ["ECG", "EDA", "EMG", "Resp", "Temp", "ACC"]}
        wrist = {key: [] for key in ["BVP", "EDA", "TEMP", "ACC"]}
        labels = []
        for lab, dur in segs:
            hr = (75 if lab != 2 else 90) + rng.normal(0, 3)
            eda = (2 if lab != 2 else 4) + rng.normal(0, 0.3)
            for name, fs in [("chest", 700), ("BVP", 64), ("w4", 4), ("w32", 32)]:
                t = np.arange(dur * fs) / fs
                beat = np.sin(2 * np.pi * hr / 60 * t) ** 21
                if name == "chest":
                    chest["ECG"].append(beat + 0.05 * rng.standard_normal(len(t)))
                    chest["EDA"].append(eda + 0.1 * np.sin(0.05 * t) + 0.01 * rng.standard_normal(len(t)))
                    chest["EMG"].append((0.02 if lab != 2 else 0.04) * rng.standard_normal(len(t)))
                    chest["Resp"].append(np.sin(2 * np.pi * (0.25 if lab != 2 else 0.33) * t))
                    chest["Temp"].append(33 + 0.1 * rng.standard_normal(len(t)))
                    chest["ACC"].append(rng.standard_normal((len(t), 3)) * 0.05 + [0, 0, 1])
                    labels.append(np.full(len(t), lab))
                elif name == "BVP":
                    wrist["BVP"].append(np.sin(2 * np.pi * hr / 60 * t) + 0.2 * rng.standard_normal(len(t)))
                elif name == "w4":
                    wrist["EDA"].append(eda * 0.5 + 0.02 * rng.standard_normal(len(t)))
                    wrist["TEMP"].append(32 + 0.1 * rng.standard_normal(len(t)))
                else:
                    wrist["ACC"].append(rng.standard_normal((len(t), 3)) * 5 + [0, 0, 64])
        sig = {"chest": {k2: np.concatenate(v) for k2, v in chest.items()},
               "wrist": {k2: np.concatenate(v) for k2, v in wrist.items()}}
        df = window_features(sig, np.concatenate(labels))
        df["subject"] = f"S{k + 2}"
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------- evaluation
def feature_sets(cols):
    chest = [c for c in cols if c.startswith("c_")]
    wrist = [c for c in cols if c.startswith("w_")]
    sets = {"chest": chest, "wrist": wrist, "both": chest + wrist}
    for name, pref in [("ECG only", "c_ecg"), ("BVP only", "w_bvp"),
                       ("chest EDA only", "c_eda"), ("wrist EDA only", "w_eda")]:
        sets[name] = [c for c in cols if c.startswith(pref)]
    return sets


def models():
    return {
        "LogReg": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
        "RandomForest": lambda: RandomForestClassifier(300, class_weight="balanced", random_state=SEED, n_jobs=-1),
        "GradBoost": lambda: HistGradientBoostingClassifier(random_state=SEED),
    }


def subject_normalize(df, cols):
    out = df.copy()
    for s, g in df.groupby("subject"):
        mu, sd = g[cols].mean(), g[cols].std().replace(0, 1)
        out.loc[g.index, cols] = (g[cols] - mu) / sd
    return out


def loso(df, cols, make_model):
    rows = []
    for s in df["subject"].unique():
        tr, te = df[df.subject != s], df[df.subject == s]
        Xtr = tr[cols].replace([np.inf, -np.inf], np.nan)
        Xte = te[cols].replace([np.inf, -np.inf], np.nan)
        med = Xtr.median().fillna(0)
        Xtr, Xte = Xtr.fillna(med), Xte.fillna(med)
        pred = make_model().fit(Xtr, tr["y"]).predict(Xte)
        rows.append({"subject": s, "acc": accuracy_score(te["y"], pred),
                     "f1": f1_score(te["y"], pred, average="macro")})
    return pd.DataFrame(rows)


def boot_ci(a, n=5000):
    rng = np.random.default_rng(SEED)
    m = rng.choice(a, (n, len(a)), replace=True).mean(1)
    return np.percentile(m, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="path to the WESAD folder (contains S2, S3, ...)")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--subject-norm", action="store_true",
                    help="z-score features within each subject (label-free, but uses the test subject's data)")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    if args.synthetic:
        print("Building synthetic data...")
        df = make_synthetic()
    else:
        if not args.data:
            ap.error("--data is required unless --synthetic")
        print("Extracting features...")
        df = load_all(args.data, SUBJECTS)

    cols = [c for c in df.columns if c not in ("y", "subject")]
    if args.subject_norm:
        df = subject_normalize(df, cols)
    sets = feature_sets(cols)
    os.makedirs(args.out, exist_ok=True)
    df.to_csv(os.path.join(args.out, "features.csv"), index=False)

    per_subj, lines = [], [f"Windows: {len(df)}  Subjects: {df.subject.nunique()}  Stress share: {df.y.mean():.1%}",
                           f"Subject normalization: {args.subject_norm}"]
    results = {}
    for mname, mk in models().items():
        lines.append(f"\n=== {mname} (leave-one-subject-out) ===")
        for sname, fc in sets.items():
            r = loso(df, fc, mk)
            r["model"], r["features"] = mname, sname
            per_subj.append(r)
            results[(mname, sname)] = r
            lo, hi = boot_ci(r["f1"].values)
            lines.append(f"  {sname:16s} acc {r.acc.mean():.3f}  macro F1 {r.f1.mean():.3f}  95% CI [{lo:.3f}, {hi:.3f}]")
        for a, b in [("wrist", "chest"), ("both", "chest"), ("BVP only", "ECG only"), ("wrist EDA only", "chest EDA only")]:
            fa, fb = results[(mname, a)]["f1"].values, results[(mname, b)]["f1"].values
            if len(fa) >= 6 and np.any(fa != fb):
                p = wilcoxon(fa, fb).pvalue
                lines.append(f"  {a} vs {b}: macro F1 diff {np.mean(fa - fb):+.3f}, Wilcoxon p = {p:.4f}")

    text = "\n".join(lines)
    print(text)
    with open(os.path.join(args.out, "summary.txt"), "w") as f:
        f.write(text)
    pd.concat(per_subj).to_csv(os.path.join(args.out, "per_subject.csv"), index=False)
    print(f"\nSaved to {args.out}/ (summary.txt, per_subject.csv, features.csv)")


if __name__ == "__main__":
    main()
