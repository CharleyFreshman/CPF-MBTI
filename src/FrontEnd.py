"""CPF 前端服务：按模型特征名对齐输入，返回可解释结果。

相对旧版的改动：
1. 输入按特征名映射，不再靠位置拼接（旧版少构造 常住地/常住区域 两列，且藏书量档位未换算，与模型完全错位）。
2. 沿用训练时的编码：常住地经济 = 常住地 * 常住区域，藏书总量 = 0/50/100/200/400 本。
3. 增加解释层：逻辑回归线性贡献、模型一致性、阈值裕度、CPF 象限画像、嵌套 CV 证据强度。
"""
import os
from pathlib import Path
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Dict, List, Optional
import uvicorn

from BackEnd import MBTIPredictor

ROOT = Path(__file__).resolve().parents[1]

app = FastAPI(title="MBTI CPF 评估API", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BOOKS_COUNTS = [0, 50, 100, 200, 400]  # 档位 → 训练用本数
predictor = None
evidence: Dict[tuple, dict] = {}


def load_evidence(path=None):
    """读取嵌套 CV 结果：哪一维在统计上站得住，哪一维只是先验"""
    path = path or ROOT / 'reports' / 'eval_results.csv'
    if not os.path.exists(path):
        return {}
    df = pd.read_csv(path)
    out = {}
    for _, r in df.iterrows():
        out[f"{r['set']}:{r['label']}"] = {
            'mcc': round(float(r['mcc']), 3),
            'auc': round(float(r['auc']), 3),
            'baseline_acc': round(float(r['base_acc']), 3),
            'perm_p': round(float(r['perm_p_mcc']), 3),
            'reliable': bool(r['auc'] >= 0.60 and r['perm_p_mcc'] <= 0.05),
        }
    return out


@app.on_event("startup")
async def startup_event():
    global predictor, evidence
    predictor = MBTIPredictor(str(ROOT / 'models'))
    evidence = load_evidence()


class CPFRequest(BaseModel):
    gender: int = Field(..., ge=0, le=1, description="0=女, 1=男")
    age: int = Field(..., ge=16, le=65)
    city_tier: int = Field(..., ge=1, le=5, description="18岁前常住地 1-5")
    area_type: int = Field(..., ge=1, le=3, description="1=农村/偏远, 2=县城/乡镇, 3=市区")
    material: int = Field(..., ge=1, le=5, description="18岁前物质生活条件")
    books: int = Field(..., ge=0, le=4, description="藏书量档位 0-4")
    guardian_edu: int = Field(..., ge=1, le=7, description="监护人最高学历")
    life_skill_req: int = Field(..., ge=1, le=5, description="监护人对生活技能的要求")
    culture_req: int = Field(..., ge=1, le=5, description="监护人对文化知识的要求")
    single_parent: int = Field(..., ge=0, le=1, description="0=双亲, 1=单亲")
    guardian_a_ie: int = Field(..., ge=0, le=1, description="监A 0=内向,1=外向")
    guardian_a_ft: int = Field(..., ge=0, le=1, description="监A 0=感性,1=理性")
    guardian_b_ie: Optional[int] = Field(0, ge=0, le=1, description="监B 0=内向,1=外向")
    guardian_b_ft: Optional[int] = Field(0, ge=0, le=1, description="监B 0=感性,1=理性")
    education: int = Field(..., ge=1, le=7, description="第一学历")
    life_satisfaction: int = Field(..., ge=1, le=5)
    life_meaning: int = Field(..., ge=1, le=5)
    peer_recognition: int = Field(..., ge=1, le=5, description="他人认可度")
    family_satisfaction: int = Field(..., ge=1, le=5)
    friendship_satisfaction: int = Field(..., ge=1, le=5)
    love_satisfaction: int = Field(..., ge=1, le=5)


class PredictionResponse(BaseModel):
    status: str
    mbti_type: Optional[str] = None
    confidence: float
    model: Optional[str] = None
    predictions: dict
    detailed: Optional[dict] = None
    explanation: Optional[dict] = None
    cpf_profile: Optional[dict] = None
    evidence: Optional[dict] = None


class RawRequest(BaseModel):
    data: List[float]
    single_parent: bool = False


def build_feature_map(r: CPFRequest) -> Dict[str, float]:
    # 与训练数据同口径：经济为乘积，藏书为原始本数；常住地/常住区域只作为乘积来源，不入模型
    return {
        '性别': r.gender,
        '年龄': r.age,
        '常住地经济': r.city_tier * r.area_type,
        '物质条件': r.material,
        '藏书总量': BOOKS_COUNTS[r.books],
        '监护人学历': r.guardian_edu,
        '文化知识': r.culture_req,
        '生活技能': r.life_skill_req,
        '是否单亲': r.single_parent,
        '监A：I/E': r.guardian_a_ie,
        '监A：F/T': r.guardian_a_ft,
        '监B：I/E': r.guardian_b_ie or 0,
        '监B：F/T': r.guardian_b_ft or 0,
        '第一学历': r.education,
        '生活满意度': r.life_satisfaction,
        '人生意义': r.life_meaning,
        '他人认可度': r.peer_recognition,
        '亲情满意度': r.family_satisfaction,
        '友情满意度': r.friendship_satisfaction,
        '爱情满意度': r.love_satisfaction,
    }


def align(fm: Dict[str, float], feature_names: List[str]) -> List[float]:
    missing = [n for n in feature_names if n not in fm]
    if missing:
        raise ValueError(f"缺少特征: {missing}")
    return [float(fm[n]) for n in feature_names]


def cpf_profile(r: CPFRequest) -> dict:
    """CPF 理论：经济 × 文化 两维决定成长环境，再由环境塑造性格"""
    econ = r.city_tier * r.area_type
    econ_high = econ >= 10 or r.material >= 4
    culture_high = (r.guardian_edu >= 5 and r.books >= 2) or r.culture_req >= 4
    quad = {
        (True, True): ('高经济+高文化', '高认知刺激、高回应、低强制', '自主探索型'),
        (True, False): ('高经济+低文化', '物质奖励为主、认知刺激偏低', '规则型或享乐型'),
        (False, True): ('低经济+高文化', '精神投入高、物质安全低', '内在满足优先'),
        (False, False): ('低经济+低文化', '高压力、低回应、规则不稳定', '生存导向'),
    }[(econ_high, culture_high)]
    return {
        'economy_score': econ,
        'economy_level': '高' if econ_high else '低',
        'culture_level': '高' if culture_high else '低',
        'quadrant': quad[0],
        'environment_hint': quad[1],
        'theory_path': quad[2],
        'guardian_mbti': {
            'A': f"{'E' if r.guardian_a_ie else 'I'}/{'T' if r.guardian_a_ft else 'F'}",
            'B': None if r.single_parent == 1 else
            f"{'E' if r.guardian_b_ie else 'I'}/{'T' if r.guardian_b_ft else 'F'}",
        },
    }


@app.get("/")
async def root():
    return {"message": "MBTI CPF 评估API", "version": "2.0"}


@app.get("/health")
async def health_check():
    if predictor is None:
        return {"status": "loading"}
    return {
        "status": "healthy",
        "feature_counts": {
            'two_parent': len(predictor.two_parent.feature_names),
            'single_parent': len(predictor.single_parent.feature_names),
        },
        "evidence_loaded": len(evidence),
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(req: CPFRequest):
    try:
        ms = predictor.single_parent if req.single_parent else predictor.two_parent
        fm = build_feature_map(req)
        vec = align(fm, ms.feature_names)
        result = predictor.get_formatted_result(vec, single_parent=bool(req.single_parent))
        result['cpf_profile'] = cpf_profile(req)
        result['evidence'] = evidence or None
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict_raw")
async def predict_raw(req: RawRequest):
    ms = predictor.single_parent if req.single_parent else predictor.two_parent
    if len(req.data) != len(ms.feature_names):
        raise HTTPException(status_code=400, detail=f"需要 {len(ms.feature_names)} 个特征值")
    return predictor.get_formatted_result(req.data, single_parent=req.single_parent)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
