# Wrist vs Chest Stress Detection on WESAD

**Question:** Can a low-cost wrist sensor (Empatica E4) detect stress as well as a research-grade chest sensor (RespiBAN) for a person the model has never seen?

**Short answer:** On WESAD, yes. Under leave-one-subject-out evaluation, wrist and chest sensors reached similar macro F1, and none of the differences were statistically significant.

## Results

15 subjects, 6,090 windows (29.8% stress), leave-one-subject-out. Macro F1 per held-out subject, averaged; p values from paired Wilcoxon tests across subjects.

| Model | Chest | Wrist | Wrist vs chest |
|---|---|---|---|
| Logistic regression | 0.837 | 0.807 | p = 0.14 |
| Random forest | 0.805 | 0.842 | p = 0.93 |
| Gradient boosting | 0.838 | 0.841 | p = 1.0 |

Full results, bootstrap 95% confidence intervals and the single-signal ablations are in `summary.txt` and `per_subject.csv`.

## A bug caught along the way

The first version of the ECG beat detector double-counted beats. A cross-sensor check caught it: heart rate from chest ECG and wrist BVP should agree, but their correlation was only r = 0.52. After replacing the detector with a Pan-Tompkins style method (5 to 15 Hz band-pass, squared derivative, 150 ms integration window, adaptive threshold, 0.4 s refractory period), the correlation rose to r = 0.78, and ECG-only macro F1 rose from about 0.63 to 0.70 up to about 0.79 to 0.80. The results above use the corrected detector.

## Context

The original WESAD paper (Schmidt et al., 2018) already compared sensor modalities, so this is a replication with stricter subject-level evaluation and paired statistical tests, not a new finding.

## 1. Get the data

Download WESAD (about 2 GB) from the University of Siegen and unzip it so you have a folder like `WESAD/S2/S2.pkl`, `WESAD/S3/S3.pkl`, and so on.

## 2. Install

```
pip install numpy pandas scipy scikit-learn
```

## 3. Run

```
python wesad_study.py --data /path/to/WESAD --out results
python wesad_study.py --data /path/to/WESAD --subject-norm --out results_subjnorm
```

Feature extraction takes a few minutes per subject. The second run z-scores features within each subject. That uses no labels, but it does use the test subject's own data, so report it separately from the first run.

## 4. What you get

- `results/summary.txt`: accuracy and macro F1 for every model and sensor set, bootstrap 95% CIs, and Wilcoxon tests (wrist vs chest, both vs chest, BVP vs ECG, wrist EDA vs chest EDA)
- `results/per_subject.csv`: one row per held-out subject, model and sensor set
- `results/features.csv`: the extracted window features (not included in this repo; regenerate by running the script)

## Design

- Task: stress (label 2) vs non-stress (baseline 1 and amusement 3); other labels dropped
- Windows: 60 s, 5 s step, only windows with a single clean label
- Features: heart rate and HRV (ECG, BVP), EDA level, slope and SCR rate (chest and wrist), EMG amplitude, breathing rate, temperature and accelerometer magnitude
- Sensor sets: chest, wrist, both, plus single-signal ablations
- Models: logistic regression, random forest and gradient boosting
- Evaluation: leave-one-subject-out over the 15 subjects; per-subject macro F1, since stress windows are the minority class
- Training-only imputation and scaling, so nothing from the test subject leaks into training (except with `--subject-norm`)

## Note

The `--synthetic` flag only checks that the code runs. Its numbers are meaningless.

## Citation

Dataset: P. Schmidt, A. Reiss, R. Duerichen, C. Marberger, and K. Van Laerhoven. "Introducing WESAD, a Multimodal Dataset for Wearable Stress and Affect Detection." ICMI 2018.
