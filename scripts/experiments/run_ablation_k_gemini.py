# run_ablation_k_gemini.py
# [Ablation] FAISS 검색의 k 값 민감도 분석 (Gemini 버전)
#
# 목적:
# - PA-RAG Default의 k=3 설정에 대한 실험적 근거 확보
# - k=1, 3, 5 비교를 통해 k=3이 최적 균형점임을 검증
#
# 설계:
# - 기존 run_all_experiments_gemini.py의 설정/함수 재사용
# - FAISS top_k 값만 변경, 나머지 조건은 PA-RAG Default와 완전 동일
# - 체크포인트는 checkpoints_gemini/ 디렉토리에 저장 (Claude와 분리)
# - 기존 PA-RAG_Default는 k=3 결과로 재사용 (재실행 없음)
#
# 예상 소요 시간:
#   k=1: 300 × 1.0초 = 5분
#   k=5: 300 × 1.0초 = 5분
#   총: 약 10분 (k=3은 재사용)

import json
import os

# ⭐ CKPT_DIR 오버라이드: Claude와 분리된 디렉토리 사용
import run_all_experiments_gemini
run_all_experiments_gemini.CKPT_DIR = "checkpoints_gemini"
os.makedirs("checkpoints_gemini", exist_ok=True)

# 기존 스크립트의 설정/함수/create_dataset/ds를 import
from run_all_experiments_gemini import (
    # 설정
    SEED, MAX_SAMPLE, N_BOOT, CI, MODEL,
    SLEEP_PA_RAG,
    # 함수
    judge, retrieve_top_k, evaluate, print_summary,
    create_dataset,
    # 데이터 소스
    ds,
    # 모델 함수 (k=3 기준 비교용)
    pa_rag_default,
)


# ── k 값별 PA-RAG 함수 정의 ────────────────────────────
def make_pa_rag_k(k: int):
    """
    k 값을 파라미터로 받아 PA-RAG 함수를 생성하는 팩토리
    """
    def pa_rag_k(record):
        retrieved = retrieve_top_k(record, top_k=k)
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

    pa_rag_k.__name__ = f"pa_rag_k{k}"
    return pa_rag_k


# ── 메인 실행 ──────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 65)
    print("[Ablation] FAISS k 값 민감도 분석 (Gemini)")
    print(f"체크포인트 디렉토리: {run_all_experiments_gemini.CKPT_DIR}")
    print("=" * 65)

    # 데이터셋 생성
    print(f"\n데이터셋 생성 중 (seed={SEED}, max={MAX_SAMPLE})...")
    dataset = create_dataset(ds["validation"])
    print(f"최종 실험 데이터: {len(dataset)}개 "
          f"(스포일러 {sum(r['label'] for r in dataset)}개)")
    print(f"모델: {MODEL}")
    print("=" * 65)

    # k=1 실행
    print("\n" + "=" * 65)
    print("[k=1] 최소 컨텍스트")
    print("=" * 65)
    r_k1 = evaluate("PA-RAG_k1",
                    make_pa_rag_k(1), dataset)

    # k=3: 기존 PA-RAG_Default 결과 재사용 (checkpoints_gemini/에 있음)
    print("\n" + "=" * 65)
    print("[k=3] 기준점 (기존 PA-RAG_Default 재사용)")
    print("=" * 65)
    r_k3 = evaluate("PA-RAG_Default",
                    pa_rag_default, dataset)

    # k=5 실행
    print("\n" + "=" * 65)
    print("[k=5] 확장 컨텍스트")
    print("=" * 65)
    r_k5 = evaluate("PA-RAG_k5",
                    make_pa_rag_k(5), dataset)

    # ── 최종 결과 ──────────────────────────────────────
    print_summary("k 민감도 분석 (Gemini)", [r_k1, r_k3, r_k5])

    # ── 결과 저장 ──────────────────────────────────────
    def clean(r):
        return {k: v for k, v in r.items()
                if k not in ("preds", "labels")}

    output = {
        "config": {
            "seed":        SEED,
            "max_samples": MAX_SAMPLE,
            "temperature": 0,
            "model":       MODEL,
            "n_bootstrap": N_BOOT,
            "ci":          CI,
            "sleep_pa_rag": SLEEP_PA_RAG,
            "ckpt_dir":    run_all_experiments_gemini.CKPT_DIR,
            "note": "k sensitivity analysis. All conditions identical "
                    "to PA-RAG Default except FAISS top_k value. "
                    "Checkpoints separated from Claude to avoid collision."
        },
        "k_sensitivity": [clean(r) for r in [r_k1, r_k3, r_k5]],
    }

    with open("results_ablation_k_gemini.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*65}")
    print("✅ k 민감도 실험 완료 (Gemini)")
    print(f"   결과 저장 → results_ablation_k_gemini.json")
    print(f"   체크포인트 → {run_all_experiments_gemini.CKPT_DIR}/")