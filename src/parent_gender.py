"""研究问题2 v2：父母MBTI关联 + 性别假设检验。

核心假设：监A = 当事人的同性父母（未采集父母性别，用"同性"假设验证）。

分析路线：
A. 父母维度间关联（Fisher + Phi + 方向性，同v1）
B. 当事人MBTI与同性父母(监A)的一致性 vs 异性父母(监B)的一致性差异
C. 监A MBTI × 当事人性别 的关联（如果监A真是同性，监A:E 应该和 当事人性别=1 有相关）
D. 方向性：当事人MBTI更像监A还是监B？
"""
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports'


def phi(a, b):
    a, b = np.asarray(a, int), np.asarray(b, int)
    tab = pd.crosstab(a, b)
    num = tab.values[0, 0] * tab.values[1, 1] - tab.values[0, 1] * tab.values[1, 0]
    den = np.sqrt(tab.sum(axis=0).prod() * tab.sum(axis=1).prod())
    return float(num / den) if den > 0 else 0.0


def kappa(a, b):
    """Cohen's Kappa：衡量一致性（比简单一致率更准，消除随机一致）"""
    a, b = np.asarray(a, int), np.asarray(b, int)
    n = len(a)
    po = float((a == b).mean())
    pa = (a.mean() * b.mean()) + ((1 - a.mean()) * (1 - b.mean()))
    return (po - pa) / (1 - pa) if (1 - pa) > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(OUT / 'parent_gender.csv'))
    args = ap.parse_args()

    OUT.mkdir(exist_ok=True)
    df = pd.read_csv(ROOT / 'data' / 'MBTI.csv')
    df2 = df[df['是否单亲'] == 0].copy()
    print(f"双亲样本: {len(df2)} (男={sum(df2['性别']==1)}, 女={sum(df2['性别']==0)})")

    rows = []

    # ==============================================
    # 路线A：父母维度间关联（独立性 + 强度）
    # ==============================================
    print("\n" + "=" * 60)
    print("路线A：监A × 监B 独立性检验")
    print("=" * 60)

    for mbti, a_col, b_col in [
        ('I/E', '监A：I/E', '监B：I/E'),
        ('F/T', '监A：F/T', '监B：F/T'),
    ]:
        a = df2[a_col].astype(int)
        b = df2[b_col].astype(int)
        tab = pd.crosstab(a, b)
        or_, fisher_p = stats.fisher_exact(tab.values)
        phi_val = phi(a, b)
        # 方向性：P(B|A) vs P(A|B)
        p_b_given_a = pd.crosstab(a, b, normalize='index').loc[:, 1].values
        p_a_given_b = pd.crosstab(b, a, normalize='index').loc[:, 1].values
        delta_b = abs(p_b_given_a[1] - p_b_given_a[0])
        delta_a = abs(p_a_given_b[1] - p_a_given_b[0])
        asym = delta_b - delta_a

        print(f"\n【{mbti}】OR={or_:.3f}, Fisher p={fisher_p:.3f}, Phi={phi_val:+.3f}")
        print(f"  ΔB|A = {delta_b:.3f}, ΔA|B = {delta_a:.3f}, 不对称 = {asym:+.3f}")
        print(f"  列联表:")
        print(tab)
        rows.append({'route': 'A_独立性', 'mbti': mbti, 'or': or_, 'fisher_p': fisher_p,
                     'phi': phi_val, 'delta_b_given_a': delta_b, 'delta_a_given_b': delta_a,
                     'asymmetry': asym})

    # ==============================================
    # 路线B：当事人 vs 监A/监B 的一致性
    # ==============================================
    print("\n" + "=" * 60)
    print("路线B：当事人MBTI 与 监A/监B MBTI 的一致性")
    print("=" * 60)
    print("假设：监A = 同性父母 → 一致性更高")
    print("一致性指标：Kappa（消除随机一致）")

    for mbti in ['I/E', 'F/T', 'N/S', 'P/J']:
        person = df2[mbti].astype(int)
        a = df2[f'监A：{mbti}'].astype(int) if f'监A：{mbti}' in df2.columns else None
        b = df2[f'监B：{mbti}'].astype(int) if f'监B：{mbti}' in df2.columns else None

        if a is None or b is None:
            continue

        kap_a = kappa(person, a)
        kap_b = kappa(person, b)
        agree_a = float((person == a).mean())
        agree_b = float((person == b).mean())

        # Fisher 检验：当事人与监A一致/不一致 vs 与监B一致/不一致
        # 2x2: [A一致B一致, A一致B不一致; A不一致B一致, A不一致B不一致]
        a_agree = (person == a).astype(int)
        b_agree = (person == b).astype(int)
        table = pd.crosstab(a_agree, b_agree)
        if table.shape == (2, 2):
            _, pair_p = stats.fisher_exact(table.values)
        else:
            pair_p = np.nan

        print(f"\n【{mbti}】与监A: Kappa={kap_a:+.3f}, 一致率={agree_a:.3f}")
        print(f"         与监B: Kappa={kap_b:+.3f}, 一致率={agree_b:.3f}")
        print(f"         差值(A-B) = {kap_a - kap_b:+.3f}, 配对Fisher p={pair_p:.3f}")
        print(f"         2x2 表 (行=与监A一致, 列=与监B一致):")
        print(table)

        # 分性别看
        for g in [0, 1]:
            mask = df2['性别'] == g
            k_a = kappa(person[mask], a[mask])
            k_b = kappa(person[mask], b[mask])
            print(f"         性别={g} (n={mask.sum()}): Kappa A={k_a:+.3f} B={k_b:+.3f} Δ={k_a-k_b:+.3f}")

        rows.append({'route': 'B_一致性', 'mbti': mbti,
                     'kappa_A': kap_a, 'kappa_B': kap_b, 'delta': kap_a - kap_b,
                     'pair_fisher_p': pair_p,
                     'agree_A': agree_a, 'agree_B': agree_b})

    # ==============================================
    # 路线C：监A/监B MBTI 与 当事人性别 的关联
    # ==============================================
    print("\n" + "=" * 60)
    print("路线C：监A/监B MBTI × 当事人性别 的关联")
    print("=" * 60)
    print("如果监A真是同性父母，监A:E 应该显著关联 当事人性别=1(男)")

    for mbti in ['I/E', 'F/T']:
        for parent, col in [('监A', f'监A：{mbti}'), ('监B', f'监B：{mbti}')]:
            tab = pd.crosstab(df2[col].astype(int), df2['性别'].astype(int))
            or_, fisher_p = stats.fisher_exact(tab.values)
            phi_v = phi(df2[col].astype(int), df2['性别'].astype(int))
            print(f"  {parent} {mbti} × 性别: OR={or_:.3f}, Fisher p={fisher_p:.3f}, Phi={phi_v:+.3f}")
            if fisher_p < 0.05:
                print(f"    ⚠️ 显著！支持{parent}与性别有关（同性假设）")
            rows.append({'route': 'C_性别关联', 'mbti': mbti, 'parent': parent,
                         'or': or_, 'fisher_p': fisher_p, 'phi': phi_v})

    # ==============================================
    # 路线D：监A 自己的 MBTI 维度 和 自己的 另一个维度 与 当事人性别 的交叉
    # ==============================================
    print("\n" + "=" * 60)
    print("路线D：当事人性别 与 自己的MBTI 交互 — 反向验证")
    print("=" * 60)
    for mbti in ['I/E', 'F/T', 'N/S', 'P/J']:
        rho, p = stats.spearmanr(df2[mbti].astype(int), df2['性别'].astype(int))
        print(f"  当事人 {mbti} × 性别: Spearman ρ={rho:+.3f}, p={p:.3f}")
        rows.append({'route': 'D_反向验证', 'mbti': mbti, 'rho': rho, 'p': p})

    # ==============================================
    # 汇总
    # ==============================================
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"\n结果已存: {args.out}")

    print("\n" + "=" * 60)
    print("总览")
    print("=" * 60)
    pd.set_option('display.width', 240)
    all_df = pd.DataFrame(rows)

    print("\n【路线A】父母独立性:")
    print(all_df[all_df['route'] == 'A_独立性'].round(3).to_string(index=False))

    print("\n【路线B】与当事人一致性:")
    print(all_df[all_df['route'] == 'B_一致性'].round(3).to_string(index=False))

    print("\n【路线C】父母MBTI × 当事人性别:")
    show = all_df[all_df['route'] == 'C_性别关联'].round(3)
    print(show.to_string(index=False))

    sig = show[show['fisher_p'] < 0.05]
    if len(sig) > 0:
        print(f"\n⚠️ 发现性别关联显著: {sig[['parent','mbti','fisher_p']].to_string(index=False)}")
    else:
        print("\n未发现显著的性别关联（同性假设未被数据支持）")


if __name__ == '__main__':
    main()
