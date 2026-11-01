"""快速特征子集筛选：模型与评估协议完全不变，只换特征集。

按 CPF 理论（经济基础 / 文化资本 / 监护人 MBTI / 微观环境）构造可解释候选，
统一用 evaluate.nested_eval 对照；每个 (子集, 维度) 的最优者再做置换检验，
避免在多次挑选里挑出假阳性。
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from BackEnd import LABEL_NAMES, build_two_parent_xy, build_single_parent_xy
from evaluate import nested_eval, perm_test

ROOT = Path(__file__).resolve().parents[1]

GUARD = ['监A：I/E', '监A：F/T', '监B：I/E', '监B：F/T']
DEMO = ['性别', '年龄', '常住地', '常住区域']
ECON = ['常住地经济', '物质条件', '藏书总量', '监护人学历', '第一学历']
CULT = ['藏书总量', '文化知识', '生活技能', '监护人学历', '第一学历']
SAT = ['生活满意度', '人生意义', '他人认可度', '亲情满意度', '友情满意度', '爱情满意度']

# tag -> (说明, 规则)；None=保留全部特征（基线），('drop', xs)=剔除，('pick', xs)=只保留
SUBSETS = {
    'all': ('全部特征（基线）', None),
    'no_guard': ('去监护人 MBTI（去标签代理）', ('drop', GUARD)),
    'no_flag': ('去是否单亲', ('drop', ['是否单亲'])),
    'econ': ('经济核心', ('pick', ECON)),
    'culture': ('文化资本', ('pick', CULT)),
    'econ_culture': ('经济×文化', ('pick', ECON + CULT)),
    'core_sat': ('经济×文化+满意度', ('pick', ECON + CULT + SAT)),
    'guard': ('仅监护人 MBTI', ('pick', GUARD)),
    'sat': ('仅满意度', ('pick', SAT)),
    'demo': ('仅人口学', ('pick', DEMO)),
}


def cols_for(cols, spec):
    """spec None=全部；('drop', names)=剔除；('pick', names)=只保留"""
    if spec is None:
        return list(cols)
    mode, names = spec
    if mode == 'drop':
        return [c for c in cols if c not in names]
    return [c for c in cols if c in names]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repeats', type=int, default=5)
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--inner', type=int, default=3)
    ap.add_argument('--perms', type=int, default=20, help='仅对最优子集跑置换检验，0=跳过')
    ap.add_argument('--seed', type=int, default=666)
    ap.add_argument('--out', default=str(ROOT / 'reports' / 'feature_select.csv'))
    args = ap.parse_args()

    data = pd.read_csv(ROOT / 'data' / 'MBTI.csv')
    X2, y2 = build_two_parent_xy(data)
    X1, y1 = build_single_parent_xy(data)
    sets = [('two_parent', X2, y2), ('single_parent', X1, y1)]

    rows = []
    for tag, (desc, rule) in SUBSETS.items():
        for set_name, X, ydf in sets:
            cols = cols_for(X.columns, rule)
            if not cols:
                print(f"skip {tag}/{set_name}: 无可用特征", flush=True)
                continue
            Xv = np.asarray(X[cols], dtype=float)
            print(f"--- {tag} ({desc}) [{set_name}] feat={len(cols)} ---", flush=True)
            for label in LABEL_NAMES:
                y = np.asarray(ydf[label])
                res = nested_eval(Xv, y, args.repeats, args.folds, args.inner, args.seed)
                res.update({'subset': tag, 'desc': desc, 'set': set_name, 'label': label,
                            'n': len(y), 'feat': len(cols), 'features': '|'.join(cols)})
                rows.append(res)
                print(f"  {label}: mcc={res['mcc']:.3f} auc={res['auc']:.3f} "
                      f"brier={res['brier']:.3f} base={res['base_acc']:.3f}", flush=True)

    df = pd.DataFrame(rows)
    df['d_mcc'] = df.apply(
        lambda r: r['mcc'] - df[(df.subset == 'all') & (df.set == r['set']) &
                                (df.label == r['label'])]['mcc'].iloc[0], axis=1)

    # 置换检验：只验每个 (子集, 维度) 的最优者，防挑选偏差
    best = df.loc[df.groupby(['set', 'label'])['mcc'].idxmax()].copy()
    best['perm_p_mcc'], best['perm_p_auc'] = np.nan, np.nan
    if args.perms > 0:
        Xs = {'two_parent': X2, 'single_parent': X1}
        for i, r in best.iterrows():
            cols = r['features'].split('|')
            Xv = np.asarray(Xs[r['set']][cols], dtype=float)
            y = np.asarray((y2 if r['set'] == 'two_parent' else y1)[r['label']])
            p_mcc, p_auc, _, _ = perm_test(Xv, y, args.perms, args.folds, args.inner, args.seed)
            best.loc[i, 'perm_p_mcc'], best.loc[i, 'perm_p_auc'] = p_mcc, p_auc
            print(f"[perm] {r['set']} {r['label']} {r['subset']}: p_mcc={p_mcc:.3f}", flush=True)

    df = df.merge(best[['set', 'label', 'subset', 'perm_p_mcc', 'perm_p_auc']],
                  on=['set', 'label', 'subset'], how='left')
    cols = ['subset', 'desc', 'set', 'label', 'n', 'feat', 'features', 'pos_rate', 'base_acc',
            'acc', 'mcc', 'mcc_lo', 'mcc_hi', 'd_mcc', 'auc', 'brier', 'base_brier',
            'perm_p_mcc', 'perm_p_auc']
    df[cols].to_csv(args.out, index=False)

    pd.set_option('display.width', 240)
    show = df[['subset', 'set', 'label', 'feat', 'base_acc', 'mcc', 'd_mcc', 'auc',
               'brier', 'base_brier', 'perm_p_mcc']]
    print('\n' + show.round(3).to_string(index=False))

    print('\n每格最优子集：')
    for _, r in best.sort_values(['set', 'label']).iterrows():
        print(f"  {r['set']} {r['label']}: {r['subset']} ({r['desc']}) "
              f"MCC={r['mcc']:.3f} Δ={r['d_mcc']:+.3f} p={r['perm_p_mcc']:.3f} "
              f"feat={r['feat']} [{r['features']}]")

    beats = df[(df.subset != 'all') & (df.mcc >= 0.2)]
    print(f"\nMCC≥0.2 的格子：{len(beats)} 个（多数类基线的 MCC=0）")
    if len(beats):
        print(beats[['subset', 'set', 'label', 'acc', 'base_acc', 'mcc', 'perm_p_mcc']].round(3)
              .to_string(index=False))


if __name__ == '__main__':
    main()
