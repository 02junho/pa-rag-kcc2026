# run_all_experiments_gemini.py
# 통합 실험 스크립트 (최종본 - Gemini API / Claude 동일 조건)
#
# Claude 버전과 동일한 실험 조건:
# - Baseline 3: 전체 요약 사용 (truncation 없음)
# - PA-RAG: FAISS top-3 전체 길이
# - temperature=0, seed=42, n=300
#
# Gemini 적응 사항:
# - Paid Tier ($300 크레딧) 기준 sleep 설정
# - Safety Settings 차단 해제
# - 빈 응답(Safety Block) / 마크다운 응답 대응
# - 부분 복구 지원 (중단 후 이어서 실행)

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

# Rate Limit sleep 설정 (Paid Tier $300 크레딧 기준)
SLEEP_B1_B2  = 1.0
SLEEP_B3     = 5.0    # 전체 요약 사용 → 토큰 많으므로 여유 확보
SLEEP_PA_RAG = 1.0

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
def judge(prompt: str, sleep_sec: float = SLEEP_PA_RAG) -> int:
    """
    temperature=0:  재현성 확보
    sleep_sec:      Rate Limit 방어 (함수별 차등)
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


# ── 6. FAISS 검색 공통 함수 ────────────────────────────
def retrieve_top_k(record, top_k=3):
    """진행도 hard filter + FAISS 의미 검색"""
    filtered_eps   = record["filtered_episodes"]
    filtered_texts = record["filtered_summaries"]
    if not filtered_texts:
        return None

    show      = record["show"]
    show_data = show_summary_embeddings[show]
    ep_to_idx = {ep: i for i, ep in enumerate(show_data["episodes"])}
    valid_idx = [ep_to_idx[ep] for ep in filtered_eps if ep in ep_to_idx]
    if not valid_idx:
        return None

    filtered_embs = show_data["embeddings"][valid_idx].copy()
    com_emb = embedder.encode(
        [record["comment"]], normalize_embeddings=True
    ).astype("float32")

    index = faiss.IndexFlatIP(filtered_embs.shape[1])
    index.add(filtered_embs)
    k = min(top_k, len(filtered_texts))
    _, indices = index.search(com_emb, k)
    return [filtered_texts[i] for i in indices[0]]


# ── 7. 모델 함수 정의 ─────────────────────────────────

def baseline_text_only(record):
    """Baseline 1: 텍스트만 (진행도 없음)"""
    prompt = f"""Does the following comment contain a spoiler?
Answer only YES or NO.

Comment: {record['comment']}"""
    return judge(prompt, sleep_sec=SLEEP_B1_B2)


def baseline_progress_meta(record):
    """Baseline 2: 진행도 숫자만"""
    prompt = f"""The viewer has watched up to episode {record['progress']} of {record['show']}.
Does the following comment contain a spoiler for this viewer?
Answer only YES or NO.

Comment: {record['comment']}"""
    return judge(prompt, sleep_sec=SLEEP_B1_B2)


def baseline_static_context(record):
    """
    Baseline 3: 전체 에피소드 요약 주입 (진행도 무관)
    - Claude 버전과 동일: truncation 없이 전체 요약 사용
    - Gemini 2.5 Flash의 1M 토큰 컨텍스트로 충분
    """
    context = "\n\n".join(record["all_summaries"])  # 전체 사용
    prompt  = f"""Here are summaries of all episodes from {record['show']}:

{context}

Does the following comment contain a spoiler?
Answer only YES or NO.

Comment: {record['comment']}"""
    return judge(prompt, sleep_sec=SLEEP_B3)


def pa_rag_default(record):
    """PA-RAG Default (보수적)"""
    retrieved = retrieve_top_k(record)
    if retrieved is None:
        return judge(
            f"""Does the following comment contain a spoiler?
Answer only YES or NO.

Comment: {record['comment']}""",
            sleep_sec=SLEEP_PA_RAG
        )

    context = "\n\n".join(retrieved)
    prompt  = f"""The viewer has watched up to episode {record['progress']} of {record['show']}.
Here are the most relevant episode summaries from what they have seen:

{context}

Does the following comment reveal plot information beyond what the viewer has seen?
Answer only YES or NO.

Comment: {record['comment']}"""
    return judge(prompt, sleep_sec=SLEEP_PA_RAG)


def pa_rag_sensitive(record):
    """PA-RAG Sensitive (적극적) [Ablation 1]"""
    retrieved = retrieve_top_k(record)
    if retrieved is None:
        return judge(
            f"""Does the following comment contain a spoiler?
When uncertain, lean toward YES.
Answer only YES or NO.

Comment: {record['comment']}""",
            sleep_sec=SLEEP_PA_RAG
        )

    context = "\n\n".join(retrieved)
    prompt  = f"""The viewer has watched up to episode {record['progress']} of {record['show']}.
Here are summaries of the episodes they have seen so far:

{context}

Based on the summaries above, the viewer knows the story up to episode {record['progress']}.
If the comment discusses ANY event, character development, or plot point
that is NOT covered in the summaries above, classify it as a spoiler.
When uncertain, lean toward YES.
Answer only YES or NO.

Comment: {record['comment']}"""
    return judge(prompt, sleep_sec=SLEEP_PA_RAG)


FEW_SHOT = """Example 1 (SPOILER):
Comment: "I can't believe Senku finally figured out the de-petrification formula!"
Viewer progress: Episode 5
Answer: YES
Reason: The formula is revealed in a later episode, beyond episode 5.

Example 2 (NOT SPOILER):
Comment: "The animation in this episode was absolutely stunning."
Viewer progress: Episode 5
Answer: NO
Reason: This comment discusses visual quality, not plot details."""


def pa_rag_fewshot(record):
    """PA-RAG + Few-shot [Ablation 2]"""
    retrieved = retrieve_top_k(record)
    if retrieved is None:
        return judge(
            f"""{FEW_SHOT}

Now classify the following:
The viewer has watched up to episode {record['progress']}.
Does the following comment contain a spoiler?
When uncertain, lean toward YES.
Answer only YES or NO.

Comment: {record['comment']}""",
            sleep_sec=SLEEP_PA_RAG
        )

    context = "\n\n".join(retrieved)
    prompt  = f"""{FEW_SHOT}

Now classify the following:
The viewer has watched up to episode {record['progress']} of {record['show']}.
Here are summaries of the episodes they have seen so far:

{context}

Based on the summaries above, the viewer knows the story up to episode {record['progress']}.
If the comment discusses ANY event, character development, or plot point
that is NOT covered in the summaries above, classify it as a spoiler.
When uncertain, lean toward YES.
Answer only YES or NO.

Comment: {record['comment']}"""
    return judge(prompt, sleep_sec=SLEEP_PA_RAG)


# ── 8. 중간 저장 / 불러오기 (메타데이터 검증) ─────────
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
    # 메타데이터 검증: seed, 데이터 크기, 모델이 일치해야 사용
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


# ── 9. Bootstrap CI ────────────────────────────────────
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


# ── 10. 평가 함수 (캐시 + 부분 복구) ──────────────────
_result_cache = {}

def evaluate(name, fn, dataset, use_cache=True):
    global _result_cache

    if use_cache and name in _result_cache:
        print(f"\n[{name}] ← 캐시 재사용 (API 호출 없음)")
        return _result_cache[name]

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
    _result_cache[name] = result
    return result


# ── 11. 결과 출력 ──────────────────────────────────────
def print_summary(title, results):
    print(f"\n{'='*85}")
    print(f"▶ {title}")
    print(f"{'='*85}")
    print(f"{'모델':<30} {'Acc':>8} {'95% CI':>18} "
          f"{'Prec':>8} {'Rec':>8} {'F1':>8}")
    print("-" * 85)
    for r in results:
        lo, hi = r["acc_ci"]
        print(f"{r['name']:<30} {r['accuracy']:>8.4f} "
              f"[{lo:.4f}–{hi:.4f}] "
              f"{r['precision']:>8.4f} {r['recall']:>8.4f} "
              f"{r['f1']:>8.4f}")


# ── 12. 메인 실행 ──────────────────────────────────────
if __name__ == "__main__":

    print(f"\n{'='*65}")
    print("예상 소요 시간 (Paid Tier 기준):")
    print(f"  Baseline 1, 2: 300 × {SLEEP_B1_B2}초 = "
          f"{300*SLEEP_B1_B2/60:.0f}분 each")
    print(f"  Baseline 3:    300 × {SLEEP_B3}초 = "
          f"{300*SLEEP_B3/60:.0f}분 (전체 요약 사용)")
    print(f"  PA-RAG 계열:   300 × {SLEEP_PA_RAG}초 = "
          f"{300*SLEEP_PA_RAG/60:.0f}분 each")
    total = (300*SLEEP_B1_B2*2 + 300*SLEEP_B3 + 300*SLEEP_PA_RAG*3) / 60
    print(f"  총: 약 {total:.0f}분 ({total/60:.1f}시간)")
    print(f"{'='*65}")

    print(f"\n데이터셋 생성 중 (seed={SEED}, max={MAX_SAMPLE})...")
    dataset = create_dataset(ds["validation"])
    print(f"최종 실험 데이터: {len(dataset)}개 "
          f"(스포일러 {sum(r['label'] for r in dataset)}개)\n")

    # ── 메인 실험 ──────────────────────────────────────
    print("=" * 65)
    print("[메인 실험] Baseline 1~3 vs PA-RAG Default")
    print("=" * 65)
    r_b1  = evaluate("Baseline1_TextOnly",
                      baseline_text_only,      dataset)
    r_b2  = evaluate("Baseline2_ProgressMeta",
                      baseline_progress_meta,  dataset)
    r_b3  = evaluate("Baseline3_StaticContext",
                      baseline_static_context, dataset)
    r_def = evaluate("PA-RAG_Default",
                      pa_rag_default,          dataset)

    # ── Ablation 1: 프롬프트 변형 ──────────────────────
    print("\n" + "=" * 65)
    print("[Ablation 1] 프롬프트 변형 (Default vs Sensitive)")
    print("=" * 65)
    r_sen = evaluate("PA-RAG_Sensitive",
                      pa_rag_sensitive, dataset)

    # ── Ablation 2: Few-shot ───────────────────────────
    print("\n" + "=" * 65)
    print("[Ablation 2] Few-shot 추가 (Sensitive vs FewShot)")
    print("=" * 65)
    r_few = evaluate("PA-RAG_FewShot",
                      pa_rag_fewshot, dataset)

    # ── 최종 결과 출력 ─────────────────────────────────
    print_summary("메인 실험",            [r_b1, r_b2, r_b3, r_def])
    print_summary("Ablation 1: 프롬프트", [r_def, r_sen])
    print_summary("Ablation 2: Few-shot", [r_sen, r_few])

    # ── 결과 저장 ──────────────────────────────────────
    def clean(r):
        return {k: v for k, v in r.items()
                if k not in ("preds", "labels")}

    all_results = {
        "config": {
            "seed":         SEED,
            "max_samples":  MAX_SAMPLE,
            "temperature":  0,
            "model":        MODEL,
            "n_bootstrap":  N_BOOT,
            "ci":           CI,
            "sleep_b1_b2":  SLEEP_B1_B2,
            "sleep_b3":     SLEEP_B3,
            "sleep_pa_rag": SLEEP_PA_RAG,
            "note": "Baseline3 uses full summaries (no truncation). "
                    "Identical conditions to Claude version. "
                    "Gemini 2.5 Flash 1M token context is sufficient."
        },
        "main":      [clean(r) for r in [r_b1, r_b2, r_b3, r_def]],
        "ablation1": [clean(r) for r in [r_def, r_sen]],
        "ablation2": [clean(r) for r in [r_sen, r_few]],
    }

    with open("results_final_gemini.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*65}")
    print("✅ 실험 완료")
    print(f"   결과 저장 → results_final_gemini.json")
    print(f"   체크포인트 → {CKPT_DIR}/")
    print(f"   설정: temperature=0, seed={SEED}, "
          f"n={len(dataset)}, bootstrap={N_BOOT}")