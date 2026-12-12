# run_baseline3_truncated.py
# Baseline 3 재측정 스크립트 (500자 절삭 조건)
#
# 목적: Claude와 동일한 조건으로 맥락 길이 통제
# - Baseline 3: 500자로 절삭한 전체 요약 주입
# - 기존 체크포인트 보존 (새 이름으로 저장)
# - Baseline 1, 2, PA-RAG 계열은 재실행하지 않음 (비용 절감)

import json
import random
import time
import os
import numpy as np
import google.generativeai as genai
from google.generativeai.types import HarmCategory, HarmBlockThreshold
from datasets import load_dataset
from sklearn.metrics import (
    accuracy_score, f1_score,
    precision_score, recall_score
)
from sentence_transformers import SentenceTransformer
import faiss
from tqdm import tqdm
from collections import defaultdict

# ── 0. 전역 설정 ───────────────────────────────────────
SEED        = 42
MAX_SAMPLE  = 300
N_BOOT      = 1000
CI          = 95
MODEL       = "gemini-2.5-flash"
MAX_RETRY   = 3
RETRY_WAIT  = 60
CKPT_DIR    = "checkpoints"

# Rate Limit sleep 설정
SLEEP_B3 = 2.0  # 500자 절삭으로 토큰 수 감소하여 짧게 설정

# 절삭 길이 (Claude 조건과 동일)
MAX_CHARS = 500

random.seed(SEED)
np.random.seed(SEED)
os.makedirs(CKPT_DIR, exist_ok=True)

# ── 1. 전역 모델 로드 및 Gemini API 설정 ───────────────
print("=" * 65)
print("API 설정 및 임베딩 모델 로딩 중...")

if "GEMINI_API_KEY" not in os.environ:
    raise ValueError("GEMINI_API_KEY 환경 변수가 설정되지 않았습니다.")
genai.configure(
    api_key=os.environ["GEMINI_API_KEY"],
    transport="rest"
)

SAFETY_SETTINGS = [
    {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"}
]

genai_model = genai.GenerativeModel(MODEL)
embedder = SentenceTransformer("all-MiniLM-L6-v2")

# ── 2. 데이터 로드 ─────────────────────────────────────
print("데이터 로딩 중...")
ds = load_dataset("bobotran/spoiler-matching")

with open("data/summaries.json") as f:
    raw_summaries = json.load(f)

summaries = {}
for show, ep, text in raw_summaries:
    summaries[(show, ep)] = text
print(f"요약 로드: {len(summaries)}개")

# ── 3. 쇼별 임베딩 사전 계산 ──────────────────────────
print("요약 임베딩 사전 계산 중...")
show_summary_embeddings = {}
show_eps_map = defaultdict(list)
for (show, ep) in sorted(summaries.keys()):
    show_eps_map[show].append(ep)

for show, eps in show_eps_map.items():
    texts = [summaries[(show, ep)] for ep in eps]
    embs  = embedder.encode(
        texts, normalize_embeddings=True
    ).astype("float32")
    show_summary_embeddings[show] = {
        "episodes": eps, "texts": texts, "embeddings": embs
    }
print(f"임베딩 완료: {len(show_summary_embeddings)}개 쇼")


# ── 4. 데이터셋 생성 ───────────────────────────────────
def create_dataset(hf_split, max_samples=MAX_SAMPLE, seed=SEED):
    """전체 순회 후 pos/neg 균형 샘플링 (데이터 편향 방지)"""
    random.seed(seed)
    records = []

    for item in hf_split:
        show, ep, comment = item["text"]
        if show not in show_summary_embeddings:
            continue
        show_eps = show_summary_embeddings[show]["episodes"]
        if ep not in show_eps:
            continue

        total_eps      = max(show_eps)
        p              = random.randint(1, total_eps)
        label          = 1 if p < ep else 0
        filtered_eps   = [e for e in show_eps if e <= p]
        filtered_texts = [summaries[(show, e)] for e in filtered_eps]
        all_texts      = [summaries[(show, e)] for e in show_eps]

        records.append({
            "show":               show,
            "comment":            comment,
            "true_episode":       ep,
            "progress":           p,
            "label":              label,
            "episode_distance":   abs(ep - p),
            "filtered_episodes":  filtered_eps,
            "filtered_summaries": filtered_texts,
            "all_summaries":      all_texts,
        })

    pos = [r for r in records if r["label"] == 1]
    neg = [r for r in records if r["label"] == 0]
    n   = min(len(pos), len(neg), max_samples // 2)
    print(f"  pos: {len(pos)}개, neg: {len(neg)}개 → 균형 {n*2}개 사용")

    random.seed(seed)
    balanced = random.sample(pos, n) + random.sample(neg, n)
    random.shuffle(balanced)
    return balanced


# ── 5. Gemini API (temperature=0 + sleep + 재시도) ─────
def judge(prompt: str, sleep_sec: float = SLEEP_B3) -> int:
    """
    temperature=0:  재현성 확보
    sleep_sec:      Rate Limit 방어
    재시도 로직:    rate limit / 네트워크 에러 대응
    파싱 강화:      정확 매칭 + 마크다운 대응
    """
    time.sleep(sleep_sec)

    for attempt in range(MAX_RETRY):
        try:
            response = genai_model.generate_content(
                prompt,
                generation_config=genai.types.GenerationConfig(
                    max_output_tokens=100,
                    temperature=0.0
                ),
                safety_settings=SAFETY_SETTINGS
            )

            # 응답 후보가 없는 경우 (API 자체 차단)
            if not response.candidates:
                print(f"  [WARN] 빈 응답 (API 차단) → 0으로 처리")
                return 0

            candidate = response.candidates[0]

            # 비정상 종료 (STOP, MAX_TOKENS 외)
            if candidate.finish_reason.name not in ["STOP", "MAX_TOKENS"]:
                print(f"  [WARN] 비정상 종료 "
                      f"({candidate.finish_reason.name}) → 0으로 처리")
                return 0

            # parts가 비어있는 경우
            if not candidate.content.parts:
                print(f"  [WARN] 응답 텍스트 없음 → 0으로 처리")
                return 0

            answer = candidate.content.parts[0].text.strip().lower()

            # 마크다운(**yes**) 등을 대비해 첫 30글자에서 판단
            prefix = answer[:30]
            if "yes" in prefix:
                return 1
            elif "no" in prefix:
                return 0
            else:
                print(f"  [WARN] 파싱 불가: "
                      f"'{answer[:50]}...' → 0으로 처리")
                return 0

        except Exception as e:
            if attempt < MAX_RETRY - 1:
                wait = RETRY_WAIT * (attempt + 1)
                print(f"  [RETRY {attempt+1}/{MAX_RETRY}] "
                      f"{wait}초 대기 후 재시도... ({e})")
                time.sleep(wait)
            else:
                print(f"  [ERROR] API 실패 → 0으로 처리: {e}")
                return 0


# ── 6. Baseline 3 (500자 절삭) ────────────────────────
def baseline_static_context_truncated(record):
    """
    Baseline 3 (500자 절삭): 전체 에피소드 요약을 500자로 절삭하여 주입
    - Claude 버전과 동일 조건으로 맥락 길이 통제
    - 두 모델 간 공정한 비교를 위한 설정
    """
    truncated = [s[:MAX_CHARS] for s in record["all_summaries"]]
    context = "\n\n".join(truncated)
    prompt  = f"""Here are summaries of all episodes from {record['show']}:

{context}

Does the following comment contain a spoiler?
Answer only YES or NO.

Comment: {record['comment']}"""
    return judge(prompt, sleep_sec=SLEEP_B3)


# ── 7. 중간 저장 / 불러오기 (메타데이터 검증) ─────────
def save_checkpoint(name, preds, labels, expected_n):
    path = os.path.join(CKPT_DIR, f"{name.replace(' ', '_')}.json")
    with open(path, "w") as f:
        json.dump({
            "seed":       SEED,
            "expected_n": expected_n,
            "model":      MODEL,
            "preds":      preds,
            "labels":     labels,
        }, f)

def load_checkpoint(name, expected_n):
    path = os.path.join(CKPT_DIR, f"{name.replace(' ', '_')}.json")
    if not os.path.exists(path):
        return None, None
    with open(path) as f:
        data = json.load(f)
    if (data.get("seed")       != SEED
            or data.get("expected_n") != expected_n
            or data.get("model")      != MODEL):
        print(f"  [CKPT] '{name}' 설정 불일치 → 무시")
        return None, None
    if len(data["preds"]) < expected_n:
        print(f"  [CKPT] '{name}' 부분 복구 "
              f"({len(data['preds'])}/{expected_n})")
        return data["preds"], data["labels"]
    print(f"  [CKPT] '{name}' 로드 완료 ({len(data['preds'])}개)")
    return data["preds"], data["labels"]


# ── 8. Bootstrap CI ────────────────────────────────────
def bootstrap_ci(labels, preds, metric_fn,
                 n_boot=N_BOOT, ci=CI, seed=SEED):
    np.random.seed(seed)
    scores = []
    n = len(labels)
    for _ in range(n_boot):
        idx = np.random.choice(n, n, replace=True)
        l = [labels[i] for i in idx]
        p = [preds[i]  for i in idx]
        try:
            scores.append(metric_fn(l, p))
        except Exception:
            pass
    lo = np.percentile(scores, (100 - ci) / 2)
    hi = np.percentile(scores, 100 - (100 - ci) / 2)
    return lo, hi


# ── 9. 평가 함수 ──────────────────────────────────────
def evaluate(name, fn, dataset):
    expected_n = len(dataset)
    preds, labels = load_checkpoint(name, expected_n)

    if preds is None:
        preds, labels = [], []

    # 부분 복구: 중단된 지점부터 이어서 실행
    start_idx = len(preds)
    if start_idx < expected_n:
        for i in tqdm(range(start_idx, expected_n),
                      desc=name, initial=start_idx, total=expected_n):
            record = dataset[i]
            pred = fn(record)
            preds.append(pred)
            labels.append(record["label"])
            if (i + 1) % 50 == 0:
                save_checkpoint(name, preds, labels, expected_n)
        save_checkpoint(name, preds, labels, expected_n)

    # 쇼별 / 거리별 분석
    show_preds = defaultdict(lambda: {"preds": [], "labels": []})
    dist_preds = defaultdict(lambda: {"preds": [], "labels": []})
    for i, record in enumerate(dataset):
        if i >= len(preds):
            break
        show_preds[record["show"]]["preds"].append(preds[i])
        show_preds[record["show"]]["labels"].append(labels[i])
        d      = record["episode_distance"]
        bucket = "0-2" if d <= 2 else ("3-5" if d <= 5 else "6+")
        dist_preds[bucket]["preds"].append(preds[i])
        dist_preds[bucket]["labels"].append(labels[i])

    acc  = accuracy_score(labels, preds)
    prec = precision_score(labels, preds, zero_division=0)
    rec  = recall_score(labels, preds, zero_division=0)
    f1   = f1_score(labels, preds, zero_division=0)

    acc_lo, acc_hi = bootstrap_ci(labels, preds, accuracy_score)
    f1_lo,  f1_hi  = bootstrap_ci(
        labels, preds,
        lambda l, p: f1_score(l, p, zero_division=0)
    )

    print(f"\n[{name}]")
    print(f"  Accuracy:  {acc:.4f} "
          f"(95% CI: {acc_lo:.4f}–{acc_hi:.4f})")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall:    {rec:.4f}")
    print(f"  F1:        {f1:.4f} "
          f"(95% CI: {f1_lo:.4f}–{f1_hi:.4f})")

    print("  쇼별 Accuracy:")
    show_results = {}
    for show, data in show_preds.items():
        if data["labels"]:
            a = accuracy_score(data["labels"], data["preds"])
            show_results[show] = round(a, 4)
            print(f"    {show:<42}: {a:.4f} "
                  f"(n={len(data['labels'])})")

    print("  에피소드 거리별 Accuracy:")
    dist_results = {}
    for bucket in ["0-2", "3-5", "6+"]:
        data = dist_preds[bucket]
        if data["labels"]:
            a = accuracy_score(data["labels"], data["preds"])
            dist_results[bucket] = round(a, 4)
            print(f"    거리 {bucket}: {a:.4f} "
                  f"(n={len(data['labels'])})")

    result = {
        "name":             name,
        "accuracy":         acc,  "acc_ci":  [acc_lo, acc_hi],
        "precision":        prec,
        "recall":           rec,
        "f1":               f1,   "f1_ci":   [f1_lo,  f1_hi],
        "n":                len(labels),
        "show_results":     show_results,
        "distance_results": dist_results,
        "preds":            preds,
        "labels":           labels,
    }
    return result


# ── 10. 메인 실행 ──────────────────────────────────────
if __name__ == "__main__":

    print(f"\n{'='*65}")
    print("[Baseline 3 재측정] 500자 절삭 조건")
    print(f"{'='*65}")
    print(f"예상 소요 시간: 300 × {SLEEP_B3}초 = "
          f"{300*SLEEP_B3/60:.0f}분")
    print(f"{'='*65}")

    print(f"\n데이터셋 생성 중 (seed={SEED}, max={MAX_SAMPLE})...")
    dataset = create_dataset(ds["validation"])
    print(f"최종 실험 데이터: {len(dataset)}개 "
          f"(스포일러 {sum(r['label'] for r in dataset)}개)\n")

    # Baseline 3 재측정 (500자 절삭)
    print("=" * 65)
    print("Baseline 3 (500자 절삭) 실험 시작")
    print("=" * 65)
    r_b3_trunc = evaluate(
        "Baseline3_StaticContext_Truncated",
        baseline_static_context_truncated,
        dataset
    )

    # 결과 저장
    def clean(r):
        return {k: v for k, v in r.items()
                if k not in ("preds", "labels")}

    result_data = {
        "config": {
            "seed":         SEED,
            "max_samples":  MAX_SAMPLE,
            "temperature":  0,
            "model":        MODEL,
            "n_bootstrap":  N_BOOT,
            "ci":           CI,
            "max_chars":    MAX_CHARS,
            "note":         "Baseline3 재측정: 500자 절삭 조건. "
                            "Claude와 동일 조건으로 맥락 길이 통제."
        },
        "baseline3_truncated": clean(r_b3_trunc),
    }

    with open("results_baseline3_truncated.json", "w", encoding="utf-8") as f:
        json.dump(result_data, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*65}")
    print("✅ Baseline 3 재측정 완료")
    print(f"   결과 저장 → results_baseline3_truncated.json")
    print(f"   체크포인트 → {CKPT_DIR}/Baseline3_StaticContext_Truncated.json")
    print(f"   설정: 500자 절삭, temperature=0, seed={SEED}, n={len(dataset)}")
    print(f"{'='*65}")