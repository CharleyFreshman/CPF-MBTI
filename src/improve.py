"""P1：只改特征侧，模型与评估协议完全复用 evaluate.py。

基线 = 旧版 BackEnd 特征集（含共线的 常住地/常住区域/常住地经济 三列）+ 原四个基学习器 + mean-std 加权。
候选 = 去泄漏 / 合并冗余 / 衍生特征 / 折内特征选择。
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from BackEnd import LABEL_NAMES, MODEL_NAMES
from evaluate import make_model, nested_eval, perm_test

ROOT = Path(__file__).resolve().parents[1]

TGT = ['I/E', 'N/S', 'F/T', 'P/J']
LEAK = ['监A：I/E', '监A：F/T', '监B：I/E', '监B：F/T']
DROPPED = ['道德品行', '收入水平', '自我认可度']


def select_factories(k):
    """折内选择 k 个特征，选择器只在训练折上拟合"""
    return [lambda n=n, k=k: make_pipeline(SelectKBest(f_classif, k=k), StandardScaler(), make_model(n))
            for n in MODEL_NAMES]


def add_derived(d):
    d = d.copy()
    d['学历差'] = d['监护人学历'] - d['第一学历']
    d['藏书log'] = np.log1p(d['藏书总量'])
    sat = ['生活满意度', '人生意义', '他人认可度', '亲情满意度', '友情满意度', '爱情满意度']
    d['满意度离散'] = d[sat].std(axis=1)
    return d.drop(columns=['监护人学历', '第一学历', '藏书总量'])


def build(data, variant):
    """返回 (双亲 X, 双亲 y, 单亲 X, 单亲 y)"""
    if variant == 'baseline':
        two = data[data['是否单亲'] == 0].drop(columns=['是否单亲', '收入水平', '自我认可度'])
        one = data.drop(columns=['监B：I/E', '监B：F/T', '收入水平', '自我认可度'])
    else:
        drop = DROPPED[1:] + ['常住地', '常住区域'] + LEAK
        two = data[data['是否单亲'] == 0].drop(columns=['是否单亲'] + drop)
        one = data.drop(columns=drop)
    y_two, y_one = two[TGT], one[TGT]
    two = two.drop(columns=[DROPPED[0]] + TGT)
    one = one.drop(columns=[DROPPED[0]] + TGT)
    if variant == 'v2_derived':
        two, one = add_derived(two), add_derived(one)
    return two, y_two, one, y_one


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repeats', type=int, default=10)
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--inner', type=int, default=3)
    ap.add_argument('--perms', type=int, default=40)
    ap.add_argument('--seed', type=int, default=666)
    ap.add_argument('--variants', default='baseline,v1_clean,v2_derived,v3_sel6,v4_sel4')
    ap.add_argument('--out', default=str(ROOT / 'reports' / 'improve_results.csv'))
    args = ap.parse_args()

    data = pd.read_csv(ROOT / 'data' / 'MBTI.csv')
    rows = []
    for v in args.variants.split(','):
        X_two, y_two, X_one, y_one = build(data, v)
        facs = select_factories(6) if v == 'v3_sel6' else select_factories(4) if v == 'v4_sel4' else None
        print(f"--- {v}: two={X_two.shape} one={X_one.shape} ---", flush=True)
        for tag, X, ydf in [('two_parent', X_two, y_two), ('single_parent', X_one, y_one)]:
            Xv = np.asarray(X, dtype=float)
            for label in LABEL_NAMES:
                y = np.asarray(ydf[label])
                res = nested_eval(Xv, y, args.repeats, args.folds, args.inner, args.seed, facs)
                p_mcc, p_auc, _, _ = perm_test(Xv, y, args.perms, args.folds, args.inner, args.seed, facs)
                res.update({'variant': v, 'set': tag, 'label': label, 'n': len(y),
                            'feat': Xv.shape[1], 'perm_p_mcc': p_mcc, 'perm_p_auc': p_auc})
                rows.append(res)
                print(f"  [{tag}] {label}: mcc={res['mcc']:.3f} auc={res['auc']:.3f} "
                      f"p={p_mcc:.3f}", flush=True)

    df = pd.DataFrame(rows)
    cols = ['variant', 'set', 'label', 'n', 'feat', 'pos_rate', 'base_acc', 'acc', 'acc_lo', 'acc_hi',
            'mcc', 'mcc_lo', 'mcc_hi', 'auc', 'auc_lo', 'auc_hi', 'ap', 'brier', 'base_brier',
            'perm_p_mcc', 'perm_p_auc']
    df = df[cols]
    df.to_csv(args.out, index=False)

    base = df[df.variant == 'baseline'].set_index(['set', 'label'])
    df['d_mcc'] = df.apply(lambda r: r.mcc - base.loc[(r['set'], r['label']), 'mcc'], axis=1)
    pd.set_option('display.width', 220)
    show = df[['variant', 'set', 'label', 'feat', 'base_acc', 'acc', 'mcc', 'd_mcc',
               'auc', 'brier', 'perm_p_mcc']]
    print(show.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
