"""P0：只修评估协议，不动模型结构与超参数。

修复点：
1. 标准化器放进折内，避免全量数据参与缩放。
2. 融合权重只在内层 CV 估计，外层只做评估（嵌套 CV）。
3. 指标加 MCC / AUC / AP / Brier，并与多数类基线对比。
4. 置换检验给出"特征无效"的零分布与 p 值。
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (accuracy_score, matthews_corrcoef, roc_auc_score,
                             average_precision_score, brier_score_loss)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier

from BackEnd import MODEL_NAMES, LABEL_NAMES, calc_weight, build_two_parent_xy, build_single_parent_xy

ROOT = Path(__file__).resolve().parents[1]


def make_model(name):
    # 与 BackEnd 完全一致，不改超参
    if name == 'KNN':
        return KNeighborsClassifier(n_neighbors=4)
    if name == '逻辑回归':
        return LogisticRegression(C=0.01, solver='lbfgs', max_iter=1000, random_state=666)
    if name == '朴素贝叶斯':
        return GaussianNB()
    return DecisionTreeClassifier(max_depth=3, random_state=666)


def default_factories():
    """原模型的四个基学习器，超参与 BackEnd 一致"""
    return [lambda n=n: make_pipeline(StandardScaler(), make_model(n)) for n in MODEL_NAMES]


def prob1(model, X):
    p = model.predict_proba(X)
    return p[:, 1] if p.shape[1] == 2 else np.zeros(len(X))


def inner_weights(X, y, n_inner, seed, factories):
    """内层 CV 估权重：mean - std，惩罚不稳定模型"""
    weights = []
    for fac in factories:
        accs = []
        for tr, te in StratifiedKFold(n_inner, shuffle=True, random_state=seed).split(X, y):
            m = fac().fit(X[tr], y[tr])
            accs.append(accuracy_score(y[te], (prob1(m, X[te]) >= 0.5).astype(int)))
        weights.append(calc_weight(float(np.mean(accs)), float(np.std(accs))))
    w = np.array(weights)
    return w / w.sum()


def outer_fold(Xtr, ytr, Xte, n_inner, seed, factories):
    w = inner_weights(Xtr, ytr, n_inner, seed, factories)
    probes = [prob1(fac().fit(Xtr, ytr), Xte) for fac in factories]
    return np.asarray(probes).T @ w


def metrics(y, p):
    pred = (p >= 0.5).astype(int)
    single = len(np.unique(y)) < 2
    return {
        'acc': accuracy_score(y, pred),
        'mcc': matthews_corrcoef(y, pred),
        'auc': np.nan if single else roc_auc_score(y, p),
        'ap': np.nan if single else average_precision_score(y, p),
        'brier': brier_score_loss(y, p),
    }


def nested_eval(X, y, repeats, n_folds, n_inner, seed, factories=None):
    """按 repeat 汇总，再跨 repeat 给出均值与 95% 区间"""
    factories = factories or default_factories()
    per_rep = []
    for r in range(repeats):
        oof = np.zeros(len(y))
        for tr, te in StratifiedKFold(n_folds, shuffle=True, random_state=seed + r).split(X, y):
            oof[te] = outer_fold(X[tr], y[tr], X[te], n_inner, seed + r, factories)
        per_rep.append(metrics(y, oof))
    df = pd.DataFrame(per_rep)
    out = {}
    for c in df.columns:
        v = df[c].dropna().values
        out[c] = np.nan if len(v) == 0 else float(np.mean(v))
        out[c + '_lo'] = np.nan if len(v) == 0 else float(np.percentile(v, 2.5))
        out[c + '_hi'] = np.nan if len(v) == 0 else float(np.percentile(v, 97.5))
    out['base_acc'] = float(max(y.mean(), 1 - y.mean()))
    out['pos_rate'] = float(y.mean())
    # 基线 Brier：只用先验预测
    p0 = float(y.mean())
    out['base_brier'] = float(p0 * (1 - p0))
    return out


def perm_test(X, y, n_perm, n_folds, n_inner, seed, factories=None):
    """置换标签重跑整套嵌套 CV，统计 MCC 与 AUC"""
    y = np.asarray(y)
    real_stat = nested_eval(X, y, 1, n_folds, n_inner, seed, factories)
    rng = np.random.default_rng(seed)
    null_mcc, null_auc = [], []
    for _ in range(n_perm):
        yp = rng.permutation(y)
        m = nested_eval(X, yp, 1, n_folds, n_inner, seed, factories)
        null_mcc.append(m['mcc'])
        null_auc.append(m['auc'])
    null_mcc = np.array(null_mcc)
    null_auc = np.array(null_auc, dtype=float)
    p_mcc = (1 + np.sum(null_mcc >= real_stat['mcc'])) / (1 + n_perm)
    if np.isnan(real_stat['auc']):
        p_auc = np.nan
    else:
        p_auc = (1 + np.nansum(null_auc >= real_stat['auc'])) / (1 + n_perm)
    return p_mcc, p_auc, float(np.nanmean(null_mcc)), float(np.nanstd(null_mcc))


def run(tag, X, y_dict, args):
    rows = []
    for label in LABEL_NAMES:
        y = np.asarray(y_dict[label])
        Xv = np.asarray(X, dtype=float)
        res = nested_eval(Xv, y, args.repeats, args.folds, args.inner, args.seed)
        p_mcc, p_auc, null_mean, null_std = perm_test(Xv, y, args.perms, args.folds, args.inner, args.seed)
        res.update({'set': tag, 'label': label, 'n': len(y),
                    'perm_p_mcc': p_mcc, 'perm_p_auc': p_auc,
                    'null_mcc_mean': null_mean, 'null_mcc_std': null_std})
        rows.append(res)
        print(f"[{tag}] {label} 完成: acc={res['acc']:.3f} mcc={res['mcc']:.3f} "
              f"perm_p_mcc={p_mcc:.3f}", flush=True)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repeats', type=int, default=10)
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--inner', type=int, default=3)
    ap.add_argument('--perms', type=int, default=100)
    ap.add_argument('--seed', type=int, default=666)
    ap.add_argument('--out', default=str(ROOT / 'reports' / 'eval_results.csv'))
    args = ap.parse_args()

    data = pd.read_csv(ROOT / 'data' / 'MBTI.csv')
    X2, y2 = build_two_parent_xy(data)
    X1, y1 = build_single_parent_xy(data)
    print(f"two_parent: n={len(X2)}, feat={X2.shape[1]} | single_parent: n={len(X1)}, feat={X1.shape[1]}")

    df = pd.concat([run('two_parent', X2, y2, args),
                    run('single_parent', X1, y1, args)], ignore_index=True)
    cols = ['set', 'label', 'n', 'pos_rate', 'base_acc', 'acc', 'acc_lo', 'acc_hi',
            'mcc', 'mcc_lo', 'mcc_hi', 'auc', 'auc_lo', 'auc_hi',
            'ap', 'brier', 'base_brier', 'perm_p_mcc', 'perm_p_auc']
    df = df[cols]
    df.to_csv(args.out, index=False)
    pd.set_option('display.width', 200)
    print(df.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
