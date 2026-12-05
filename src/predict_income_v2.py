"""收入水平预测 v2 —— 五档分类 + 提速版。

收入语义（原始值 → 五档整数）：
  0.25 → 远低于父母 (0)
  0.50 → 略低于父母 (1)
  1.00 → 相当于父母 (2)
  2.00 → 略高于父母 (3)
  4.00 → 远高于父母 (4)

提速：
- 用 Ridge 回归，直接在连续 log2 空间训练，阈值切五档
- LOOCV 外层，不放置换检验（先跑通看结果）
- 特征只留精简集 + 最强交互项（文化知识×第一学历）
"""
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, accuracy_score
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports'

# 五档映射
INC_MAP = {0.25: 0, 0.5: 1, 1.0: 2, 2.0: 3, 4.0: 4}
LABELS_ZH = ['远低于', '略低于', '相当于', '略高于', '远高于']

# 精简特征（按探查单特征 |ρ| 排序后的 Top 12）
BASE = [
    '性别', '常住地经济', '物质条件', '监护人学历', '文化知识',
    '监A：I/E', '监A：F/T', '监B：I/E', '监B：F/T',
    'I/E', 'F/T', 'P/J',
]


def build_X(df):
    """构造 X：基础特征 + 文化知识×第一学历 交互。"""
    X = df[BASE].copy()
    X['文化×学历'] = df['文化知识'] * df['第一学历']
    return X.values.astype(float), BASE + ['文化×学历']


def loocv_predict(X, y, model_factory):
    n = len(y)
    pred = np.zeros(n)
    for i in range(n):
        tr = [j for j in range(n) if j != i]
        scaler = StandardScaler().fit(X[tr])
        Xtr = scaler.transform(X[tr])
        Xte = scaler.transform(X[i:i + 1])
        m = model_factory()
        m.fit(Xtr, y[tr])
        pred[i] = m.predict(Xte)[0]
    return pred


def ridge_to_bins(pred_cont):
    """把 Ridge 连续输出切回五档：按训练集边际分布的阈值切。"""
    # 直接用原始 y 的分位点当阈值
    # 但 LOOCV 里每个测试点对应的训练集 y 不同——简化：全局阈值
    pct = np.percentile(pred_cont, [10, 30, 70, 90])
    return np.digitize(pred_cont, pct).astype(int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--perm', type=int, default=0, help='置换检验次数，0=跳过（提速用）')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out', default=str(OUT / 'predict_income_v2.csv'))
    args = ap.parse_args()

    OUT.mkdir(exist_ok=True)
    df = pd.read_csv(ROOT / 'data' / 'MBTI.csv')
    df = df[df['是否单亲'] == 0].copy()
    print(f"双亲样本: {len(df)}")

    X, feat_names = build_X(df)
    y_raw = df['收入水平'].values  # 0.25/0.5/1.0/2.0/4.0
    y_log = np.log2(y_raw)          # 连续空间
    y_cls = np.array([INC_MAP[v] for v in y_raw])  # 五档 0-4

    print(f"\n输入特征 ({len(feat_names)}): {feat_names}")
    print(f"收入分布: 远低于={sum(y_cls==0)}, 略低于={sum(y_cls==1)}, "
          f"相当={sum(y_cls==2)}, 略高于={sum(y_cls==3)}, 远高于={sum(y_cls==4)}")

    rows = []

    # ========= 路线1：Ridge 回归 → 切分 =========
    print(f"\n{'='*50}")
    print("路线1：Ridge 回归 → 五档切分")
    print(f"{'='*50}")

    # 先在 log2 空间训练 Ridge
    pred_log = loocv_predict(X, y_log, lambda: Ridge(alpha=5.0))

    # 阈值用训练集分位点（全局近似）
    thresholds = np.percentile(pred_log, [20, 40, 70, 88])
    pred_cls_ridge = np.digitize(pred_log, thresholds).astype(int)

    rho_r, _ = spearmanr(y_cls, pred_cls_ridge)
    mae_r = mean_absolute_error(y_cls, pred_cls_ridge)
    acc_r = accuracy_score(y_cls, pred_cls_ridge)

    # 混淆矩阵（序分类的 MAE 才是重点）
    print(f"  Spearman ρ = {rho_r:+.3f}")
    print(f"  MAE = {mae_r:.3f} (0=完美, 4=最差)")
    print(f"  Acc = {acc_r:.3f}")
    print(f"\n  混淆矩阵 (行=真实, 列=预测):")
    cm = np.zeros((5, 5), dtype=int)
    for t, p in zip(y_cls, pred_cls_ridge):
        cm[int(t), int(p)] += 1
    print(f"      {'远低':>3} {'略低':>3} {'相当':>3} {'略高':>3} {'远高':>3}")
    for i, row in enumerate(cm):
        print(f"  {LABELS_ZH[i]:>3}  " + "  ".join(f"{v:>3}" for v in row))

    # 空模型（始终预测众数=相当）
    pred_base = np.full_like(y_cls, 2)
    rho_b, _ = spearmanr(y_cls, pred_base)
    mae_b = mean_absolute_error(y_cls, pred_base)
    acc_b = accuracy_score(y_cls, pred_base)
    print(f"\n  空模型（全预测'相当'）: ρ={rho_b:+.3f} MAE={mae_b:.3f} Acc={acc_b:.3f}")

    rows.append({'route': 'ridge→切分', 'rho': rho_r, 'mae': mae_r, 'acc': acc_r,
                 'base_rho': rho_b, 'base_mae': mae_b, 'base_acc': acc_b})

    # ========= 路线2：Logistic 多分类 =========
    print(f"\n{'='*50}")
    print("路线2：Logistic 五档直接分类")
    print(f"{'='*50}")

    pred_logit = loocv_predict(X, y_cls,
                               lambda: LogisticRegression(C=0.05, max_iter=3000,
                                                          random_state=args.seed))
    rho_l, _ = spearmanr(y_cls, pred_logit)
    mae_l = mean_absolute_error(y_cls, pred_logit)
    acc_l = accuracy_score(y_cls, pred_logit)

    print(f"  Spearman ρ = {rho_l:+.3f}")
    print(f"  MAE = {mae_l:.3f}")
    print(f"  Acc = {acc_l:.3f}")
    print(f"\n  混淆矩阵:")
    cm2 = np.zeros((5, 5), dtype=int)
    for t, p in zip(y_cls, pred_logit):
        cm2[int(t), int(p)] += 1
    print(f"      {'远低':>3} {'略低':>3} {'相当':>3} {'略高':>3} {'远高':>3}")
    for i, row in enumerate(cm2):
        print(f"  {LABELS_ZH[i]:>3}  " + "  ".join(f"{v:>3}" for v in row))

    rows.append({'route': 'logistic五档', 'rho': rho_l, 'mae': mae_l, 'acc': acc_l,
                 'base_rho': rho_b, 'base_mae': mae_b, 'base_acc': acc_b})

    # ========= 路线3：Ridge 用原始 y_raw 直接回归 =========
    print(f"\n{'='*50}")
    print("路线3：Ridge 直接回归原始倍数 → 切分五档")
    print(f"{'='*50}")

    pred_raw = loocv_predict(X, y_raw, lambda: Ridge(alpha=5.0))
    # 用训练集原始分位点
    thr_raw = np.percentile(pred_raw, [20, 40, 70, 88])
    pred_raw_cls = np.digitize(pred_raw, thr_raw).astype(int)

    rho_3, _ = spearmanr(y_cls, pred_raw_cls)
    mae_3 = mean_absolute_error(y_cls, pred_raw_cls)
    acc_3 = accuracy_score(y_cls, pred_raw_cls)

    print(f"  Spearman ρ = {rho_3:+.3f}")
    print(f"  MAE = {mae_3:.3f}, Acc = {acc_3:.3f}")

    rows.append({'route': 'ridge原始→切分', 'rho': rho_3, 'mae': mae_3, 'acc': acc_3,
                 'base_rho': rho_b, 'base_mae': mae_b, 'base_acc': acc_b})

    # ========= 置换检验（可选，默认跳过） =========
    if args.perm > 0:
        print(f"\n{'='*50}")
        print(f"置换检验 ({args.perm} 次)...")
        print(f"{'='*50}")
        rng = np.random.default_rng(args.seed)
        obs_best = max(r['rho'] for r in [
            {'rho': rho_r}, {'rho': rho_l}, {'rho': rho_3}])
        null = []
        for i in range(args.perm):
            yp = rng.permutation(y_cls)
            # 用最快的方法：Logistic
            p = loocv_predict(X, yp,
                              lambda: LogisticRegression(C=0.05, max_iter=3000,
                                                         random_state=args.seed))
            np_rho, _ = spearmanr(yp, p)
            null.append(np_rho)
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{args.perm}...", flush=True)
        null = np.array(null)
        p_val = (1 + np.sum(null >= obs_best)) / (1 + args.perm)
        print(f"观测 ρ = {obs_best:.3f}")
        print(f"零分布 μ = {null.mean():.3f}, σ = {null.std():.3f}")
        print(f"置换 p = {p_val:.3f}")
        rows[-1]['perm_p'] = p_val

    # ========= 汇总 =========
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"\n结果已存: {args.out}")
    pd.set_option('display.width', 200)
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    print("\n=== 结论 ===")
    for r in rows:
        beat_base = '✅ 优于基线' if r['rho'] > r['base_rho'] and r['mae'] < r['base_mae'] else '❌ 不如基线'
        print(f"  {r['route']:15s}: ρ={r['rho']:+.3f} MAE={r['mae']:.3f} {beat_base}")


if __name__ == '__main__':
    main()
