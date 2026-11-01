"""MBTI 四维预测后端。

v2 改动（集成思想不变：4 个基模型 + mean-std 加权）：
1. 训练时的验证改成重复分层 CV，标准化器折内拟合，折间权重才是可信的。
2. 额外产出 metrics.csv（MCC/AUC/Brier/基线），推理时随结果返回，避免把先验当信号。
3. 结果新增 explanation：逻辑回归线性贡献、模型投票、阈值裕度。
"""
import os
import sys
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Union
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, matthews_corrcoef, roc_auc_score, brier_score_loss

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = str(ROOT / 'models') + '/'
LABEL_NAMES = ['I/E', 'N/S', 'F/T', 'P/J']
MODEL_NAMES = ['KNN', '逻辑回归', '朴素贝叶斯', '决策树']
TYPE_LETTERS = {'I/E': ('I', 'E'), 'N/S': ('N', 'S'), 'F/T': ('F', 'T'), 'P/J': ('P', 'J')}
N_SPLITS, N_REPEATS, INNER_SPLITS, SEED = 5, 5, 3, 666


def safer(label: str) -> str:
    return label.replace('/', '_')


def calc_weight(mean: float, std: float, eps: float = 1e-3) -> float:
    """风险调整加权：score = mean - std，惩罚折间不稳定的模型"""
    return max(mean - std, eps)


def make_models() -> Dict[str, object]:
    return {
        'KNN': KNeighborsClassifier(n_neighbors=4),
        '逻辑回归': LogisticRegression(C=0.01, solver='lbfgs', max_iter=1000, random_state=666),
        '朴素贝叶斯': GaussianNB(),
        '决策树': DecisionTreeClassifier(max_depth=3, random_state=666),
    }


def proba1(model, X) -> np.ndarray:
    p = model.predict_proba(X)
    return p[:, 1] if p.shape[1] == 2 else np.zeros(len(X))


def fit_predict(model, Xtr, ytr, Xte) -> np.ndarray:
    scaler = StandardScaler().fit(Xtr)
    model.fit(scaler.transform(Xtr), ytr)
    return proba1(model, scaler.transform(Xte))


def inner_weights(Xtr, ytr) -> np.ndarray:
    """内层 CV 估融合权重，避免用外层评估折调权重"""
    w = []
    for name in MODEL_NAMES:
        accs = []
        for tr, te in StratifiedKFold(INNER_SPLITS, shuffle=True, random_state=SEED).split(Xtr, ytr):
            p = fit_predict(make_models()[name], Xtr[tr], ytr[tr], Xtr[te])
            accs.append(accuracy_score(ytr[te], (p >= 0.5).astype(int)))
        w.append(calc_weight(float(np.mean(accs)), float(np.std(accs))))
    w = np.array(w)
    return w / w.sum()


def nested_oof(X, y, repeats=2) -> np.ndarray:
    """外层评估 + 内层选权重，得到的才是可对外报告的性能"""
    oof = np.zeros(len(y))
    for r in range(repeats):
        for tr, te in StratifiedKFold(N_SPLITS, shuffle=True, random_state=SEED + r).split(X, y):
            w = inner_weights(X[tr], y[tr])
            ps = np.array([fit_predict(make_models()[n], X[tr], y[tr], X[te]) for n in MODEL_NAMES])
            oof[te] = ps.T @ w
    return oof


def cv_oof(X, y):
    """重复分层 CV：折内标准化，返回各模型 OOF 概率与逐折准确率"""
    oof = np.zeros((len(y), len(MODEL_NAMES)))
    accs = np.zeros((len(MODEL_NAMES), N_SPLITS * N_REPEATS))
    k = 0
    for r in range(N_REPEATS):
        for tr, te in StratifiedKFold(N_SPLITS, shuffle=True, random_state=SEED + r).split(X, y):
            scaler = StandardScaler().fit(X[tr])
            Xtr, Xte = scaler.transform(X[tr]), scaler.transform(X[te])
            for j, model in enumerate(make_models().values()):
                model.fit(Xtr, y[tr])
                p = proba1(model, Xte)
                oof[te, j] = p
                accs[j, k] = accuracy_score(y[te], (p >= 0.5).astype(int))
            k += 1
    return oof, accs


def train_all_models(X, y_dict, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    feature_names = X.columns.tolist() if hasattr(X, 'columns') else [f'feature_{i}' for i in range(X.shape[1])]
    joblib.dump(feature_names, f'{save_dir}/feature_names.pkl')

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    joblib.dump(scaler, f'{save_dir}/scaler.pkl')

    cv_results, model_info, metrics, tag = pd.DataFrame(), {}, [], os.path.basename(save_dir.rstrip('/'))

    for label, y in y_dict.items():
        y = np.asarray(y)
        print(f"{'='*5} [{tag}] 训练标签: {label}{'='*5}")
        model_info[label] = {}
        _, accs = cv_oof(np.asarray(X, dtype=float), y)
        fold_acc = {name: accs[j] for j, name in enumerate(MODEL_NAMES)}

        for name in MODEL_NAMES:
            mean, std = fold_acc[name].mean(), fold_acc[name].std()
            cv_results.loc[name, f'{label}_acc'] = mean
            cv_results.loc[name, f'{label}_std'] = std
            model_info[label][name] = {'cv_mean': mean, 'cv_std': std}
            print(f"{name} 折间准确率: {mean:.4f} (±{std:.4f})")

        prob = nested_oof(np.asarray(X, dtype=float), y)
        pred = (prob >= 0.5).astype(int)
        p0 = float(y.mean())
        auc = float(roc_auc_score(y, prob))
        mcc = float(matthews_corrcoef(y, pred))
        row = {
            'set': tag, 'label': label, 'n': len(y), 'pos_rate': p0,
            'acc': float(accuracy_score(y, pred)), 'mcc': mcc, 'auc': auc,
            'brier': float(brier_score_loss(y, prob)),
            'base_acc': float(max(p0, 1 - p0)), 'base_brier': float(p0 * (1 - p0)),
            'reliable': bool(auc >= 0.60 and mcc >= 0.05),
        }
        metrics.append(row)
        print(f"嵌套 OOF: mcc={mcc:.3f} auc={auc:.3f} "
              f"brier={row['brier']:.3f}(基线 {row['base_brier']:.3f}) 可信={row['reliable']}")

        for name, model in make_models().items():
            model.fit(X_scaled, y)
            joblib.dump(model, f'{save_dir}/{name}_{safer(label)}.pkl')

    cv_results.to_csv(f'{save_dir}/cv_scores.csv')
    pd.DataFrame(metrics).to_csv(f'{save_dir}/metrics.csv', index=False)
    joblib.dump(model_info, f'{save_dir}/model_info.pkl')
    print(f"[{tag}] 训练结果：\n{cv_results}")
    return cv_results, model_info


class _ModelSet:
    """单个模型集（双亲 or 单亲）"""

    def __init__(self, model_dir):
        self.model_dir = model_dir
        self.models: Dict[str, Dict] = {}
        self.weights: Dict[str, Dict] = {}
        self.feature_names = None
        self.scaler = None
        self.metrics: Dict[str, dict] = {}
        self._load()

    def _load(self):
        print(f"加载模型: {self.model_dir}")
        p = lambda name: os.path.join(self.model_dir, name)
        self.feature_names = joblib.load(p('feature_names.pkl'))
        self.scaler = joblib.load(p('scaler.pkl'))
        cv_scores = pd.read_csv(p('cv_scores.csv'), index_col=0)
        mpath = p('metrics.csv')
        if os.path.exists(mpath):
            for _, r in pd.read_csv(mpath).iterrows():
                self.metrics[r['label']] = {
                    'acc': float(r['acc']), 'mcc': float(r['mcc']), 'auc': float(r['auc']),
                    'brier': float(r['brier']), 'base_acc': float(r['base_acc']),
                    'reliable': bool(r['reliable']),
                }
        for label in LABEL_NAMES:
            self.models[label], self.weights[label] = {}, {}
            for model_name in MODEL_NAMES:
                path = p(f'{model_name}_{safer(label)}.pkl')
                if os.path.exists(path):
                    self.models[label][model_name] = joblib.load(path)
                    w = calc_weight(float(cv_scores.loc[model_name, f'{label}_acc']),
                                    float(cv_scores.loc[model_name, f'{label}_std']))
                    self.weights[label][model_name] = w
                else:
                    print(f" 警告: {path} 不存在")
            total = sum(self.weights[label].values())
            if total > 0:
                for m_n in self.weights[label]:
                    self.weights[label][m_n] /= total
                    print(f" {label}-{m_n}权重: {self.weights[label][m_n]:.4f}")

    def preprocess_input(self, user_data: Union[List, np.ndarray]) -> np.ndarray:
        X = np.asarray(user_data, dtype=float).reshape(1, -1)
        if X.shape[1] != len(self.feature_names):
            raise ValueError(f"特征数量不匹配: 期望 {len(self.feature_names)}, 得到 {X.shape[1]}")
        return self.scaler.transform(X)

    def predict_label(self, X_scaled: np.ndarray, label: str) -> Dict:
        probas, weights = [], []
        for model_name, model in self.models[label].items():
            probas.append(float(proba1(model, X_scaled)[0]))
            weights.append(self.weights[label][model_name])
        weights = np.array(weights)
        weighted_prob = float(np.sum(np.array(probas) * weights))
        m_name = list(self.models[label].keys())
        return {
            'prediction': int(weighted_prob >= 0.5),
            'probability': weighted_prob,
            'all_probas': {m_name[i]: probas[i] for i in range(len(m_name))},
            'weights': {m_name[i]: float(weights[i]) for i in range(len(m_name))},
        }

    def explain_label(self, X_scaled: np.ndarray, label: str, raw: List[float], res: Dict) -> Dict:
        """线性模型给出方向与幅度，投票与裕度给出可信边界"""
        lr = self.models[label].get('逻辑回归')
        prob = res['probability']
        probs = res['all_probas']
        item = {
            'probability': round(prob, 4),
            'threshold_margin': round(abs(prob - 0.5), 4),
            'model_votes': f"{sum(1 for p in probs.values() if p >= 0.5)}/{len(probs)}",
            'model_spread': round(max(probs.values()) - min(probs.values()), 4),
            'insufficient_evidence': abs(prob - 0.5) < 0.10,
        }
        if lr is not None:
            contrib = np.asarray(lr.coef_[0]) * X_scaled[0]
            top = np.argsort(-np.abs(contrib))[:3]
            item['top_contributions'] = [{
                'feature': self.feature_names[i],
                'input': float(raw[i]),
                'contribution': round(float(contrib[i]), 3),
                'toward': TYPE_LETTERS[label][1] if contrib[i] > 0 else TYPE_LETTERS[label][0],
            } for i in top]
        return item

    def predict_all(self, user_data: Union[List, np.ndarray]) -> Dict:
        X_scaled = self.preprocess_input(user_data)
        return {label: self.predict_label(X_scaled, label) for label in LABEL_NAMES}


class MBTIPredictor:
    """MBTI 评估预测器：按是否单亲路由到双亲/单亲模型"""

    def __init__(self, model_dir=MODEL_DIR):
        self.two_parent = _ModelSet(os.path.join(model_dir, 'two_parent'))
        self.single_parent = _ModelSet(os.path.join(model_dir, 'single_parent'))

    def get_formatted_result(self, user_data, single_parent=False) -> Dict:
        ms = self.single_parent if single_parent else self.two_parent
        raw = np.asarray(user_data, dtype=float).reshape(-1)
        X_scaled = ms.preprocess_input(raw)
        formatted = {'status': 'success', 'predictions': {}, 'detailed': {}, 'explanation': {}}
        for label in LABEL_NAMES:
            res = ms.predict_label(X_scaled, label)
            letters = TYPE_LETTERS[label]
            prob = res['probability']
            formatted['predictions'][label] = {
                'label': res['prediction'],
                'type': letters[res['prediction']],
                'probability': prob,
                'confidence': round(max(prob, 1 - prob), 4),
            }
            formatted['detailed'][label] = {
                'ensemble_prediction': res['prediction'],
                'ensemble_probability': prob,
                'model_predictions': res['all_probas'],
                'model_weights': res['weights'],
            }
            formatted['explanation'][label] = ms.explain_label(X_scaled, label, raw, res)
        formatted['mbti_type'] = ''.join(formatted['predictions'][l]['type'] for l in LABEL_NAMES)
        formatted['confidence'] = round(
            float(np.mean([formatted['predictions'][l]['confidence'] for l in LABEL_NAMES])), 4)
        formatted['model'] = 'single_parent' if single_parent else 'two_parent'
        formatted['evidence'] = ms.metrics or None
        return formatted


# 双亲模型：仅 是否单亲==0 样本，保留监A+监B，删除 是否单亲（19 特征）
# 常住地/常住区域与 常住地经济 完全共线（经济=乘积，残差恒为 0），只留乘积
def build_two_parent_xy(data):
    d = data[data['是否单亲'] == 0].drop(columns=['收入水平', '自我认可度', '是否单亲'])
    X = d.drop(columns=['道德品行', '常住地', '常住区域', 'I/E', 'N/S', 'F/T', 'P/J'])
    y = d.loc[:, 'I/E':'P/J'].copy()
    return X, y


# 单亲模型：全部样本，删除监B，保留 是否单亲（18 特征）
def build_single_parent_xy(data):
    d = data.drop(columns=['收入水平', '自我认可度', '监B：I/E', '监B：F/T'])
    X = d.drop(columns=['道德品行', '常住地', '常住区域', 'I/E', 'N/S', 'F/T', 'P/J'])
    y = d.loc[:, 'I/E':'P/J'].copy()
    return X, y


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else 'train'
    if mode == 'train':
        data = pd.read_csv(ROOT / 'data' / 'MBTI.csv')
        X2, y2 = build_two_parent_xy(data)
        train_all_models(X2, y2, f'{MODEL_DIR}two_parent')
        X1, y1 = build_single_parent_xy(data)
        train_all_models(X1, y1, f'{MODEL_DIR}single_parent')
    elif mode == 'predict':
        p = MBTIPredictor(MODEL_DIR)
        for sp, name in [(False, '双亲'), (True, '单亲')]:
            ms = p.single_parent if sp else p.two_parent
            feat = [int(np.random.randint(0, 4)) for _ in range(len(ms.feature_names))]
            r = p.get_formatted_result(feat, single_parent=sp)
            print(f"[{name}] MBTI: {r['mbti_type']}  置信度: {r['confidence']:.4f}  特征数: {len(ms.feature_names)}")
            print(f"  N/S 贡献: {r['explanation']['N/S'].get('top_contributions')}")
    else:
        print("用法: python BackEnd.py [train|predict]")
