"""Trajectory confidence score (Part 3).

Train on LaMAria windows (labels from pGT), evaluate leave-one-sequence-out (LOSO) AUROC, and
apply the frozen model to NVIDIA clips. Logistic regression on standardized shared features, so
weights x feature z-scores give per-window reason codes.

usage:
  python -m src.confidence.score train --seqs R_01_easy R_02_easy ...
  python -m src.confidence.score nvidia
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from src.confidence import features as F
from src.io import lamaria as L

RES = Path(__file__).resolve().parents[2] / 'results'
FEATS = ['fb_rot', 'fb_trans', 'xm_rot', 'xm_trans', 'conf_mean', 'conf_min', 'kf_rate', 'rot_p95']
BAD_REL = 0.05   # window is BAD if locally-Sim3-aligned RMSE > 5% of (path + 0.2 m)


def lamaria_table(seqs, fwd_m='droid_mono', bwd_m='droid_mono_rev', other_m='openvins_base'):
    rows = []
    for seq in seqs:
        fp = RES / 'traj' / fwd_m / f'{seq}_s0.txt'
        if not fp.exists():
            continue
        fwd = L.Traj.load(fp)
        bp = RES / 'traj' / bwd_m / f'{seq}_s0.txt'
        bwd = L.Traj.load(bp) if bp.exists() else None
        op = RES / 'traj' / other_m / f'{seq}_s0.txt'
        oth = L.Traj.load(op).right_mul(L.T_imu_cam0(seq)) if op.exists() else None
        w = F.window_features(fwd, bwd, oth, F.load_conf(fp), F.load_kf(fp))
        lab = F.window_labels(fwd, L.load_pgt(seq), w)
        w = pd.concat([w, lab], axis=1)
        w['seq'] = seq
        rows.append(w)
    df = pd.concat(rows, ignore_index=True)
    df['bad'] = (df.gt_rel > BAD_REL).astype(int)
    return df


def fit(df, feats):
    d = df.dropna(subset=feats + ['bad'])
    sc = StandardScaler().fit(d[feats])
    clf = LogisticRegression(C=1.0, class_weight='balanced', max_iter=1000).fit(sc.transform(d[feats]), d.bad)
    return sc, clf


def loso(df, feats):
    d = df.dropna(subset=feats + ['bad']).copy()
    d['p_bad'] = np.nan
    for s in d.seq.unique():
        tr, te = d[d.seq != s], d[d.seq == s]
        if tr.bad.nunique() < 2:
            continue
        sc, clf = fit(tr, feats)
        d.loc[te.index, 'p_bad'] = clf.predict_proba(sc.transform(te[feats]))[:, 1]
    ok = d.p_bad.notna()
    auc = roc_auc_score(d.bad[ok], d.p_bad[ok]) if d.bad[ok].nunique() == 2 else np.nan
    return d, auc


def single_feature_aucs(df):
    out = {}
    for f in FEATS:
        d = df.dropna(subset=[f, 'bad'])
        if d.bad.nunique() == 2:
            a = roc_auc_score(d.bad, d[f])
            out[f] = max(a, 1 - a) * (1 if a >= 0.5 else -1)  # sign = direction
    return out


def reason_codes(sc, clf, X, feats, k=2):
    z = sc.transform(X[feats]) * clf.coef_[0]
    idx = np.argsort(-z, axis=1)[:, :k]
    return [';'.join(feats[j] for j in row if z[i, j] > 0.5) for i, row in enumerate(idx)]


def train(seqs):
    df = lamaria_table(seqs)
    df.to_csv(RES / 'eval' / 'conf_lamaria_windows.csv', index=False)
    print('windows', len(df), 'bad rate', round(df.bad.mean(), 3), 'per seq:', df.groupby('seq').bad.mean().round(2).to_dict())
    print('single-feature AUROC (signed):', {k: round(v, 3) for k, v in single_feature_aucs(df).items()})
    feats = [f for f in FEATS if df[f].notna().mean() > 0.8]
    d, auc = loso(df, feats)
    print('features', feats, 'LOSO AUROC', round(auc, 3))
    # ablation: without the cross-method check (NVIDIA's vendor pose is a weaker reference)
    f2 = [f for f in feats if not f.startswith('xm')]
    _, auc2 = loso(df, f2)
    print('LOSO AUROC without cross-method features', round(auc2, 3))
    # primary model: WITHOUT cross-method features (the independent reference can itself fail - OpenVINS
    # diverges at night on LaMAria, and the NVIDIA vendor pose has unknown provenance). Cross-method
    # disagreement is reported as a separate reason code instead.
    for name, fs, a_ in (('conf_model.json', f2, auc2), ('conf_model_full.json', feats, auc)):
        sc, clf = fit(df, fs)
        model = dict(feats=fs, mean=sc.mean_.tolist(), scale=sc.scale_.tolist(), coef=clf.coef_[0].tolist(),
                     intercept=float(clf.intercept_[0]), loso_auc=a_, bad_rel=BAD_REL,
                     n_windows=int(df.dropna(subset=fs).shape[0]), n_bad=int(df.dropna(subset=fs).bad.sum()))
        json.dump(model, open(RES / 'eval' / name, 'w'), indent=1)
    d, _ = loso(df, f2)
    d.to_csv(RES / 'eval' / 'conf_lamaria_loso.csv', index=False)
    print('weights', dict(zip(feats, np.round(clf.coef_[0], 2))))
    return model


def apply_model(model, X):
    feats = model['feats']
    Z = (X[feats].values - np.array(model['mean'])) / np.array(model['scale'])
    Z = np.nan_to_num(Z, nan=0.0)  # missing feature -> population mean (no evidence)
    contrib = Z * np.array(model['coef'])
    p = 1 / (1 + np.exp(-(contrib.sum(1) + model['intercept'])))
    reasons = [';'.join(feats[j] for j in np.argsort(-c)[:2] if c[j] > 0.5) for c in contrib]
    return p, reasons


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['train'])
    ap.add_argument('--seqs', nargs='+')
    a = ap.parse_args()
    if a.cmd == 'train':
        train(a.seqs)
