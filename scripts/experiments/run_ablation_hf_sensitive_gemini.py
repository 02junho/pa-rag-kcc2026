# run_ablation_hf_sensitive_gemini.py
# [Ablation] Hard Filter Only + Sensitive 프롬프트 (Gemini)
#
# 목적: FAISS 순수 기여도 측정 (프롬프트 변수 통제)
# 비교 매트릭스:
#   Hard Filter Only (Default)   vs Hard Filter + Sensitive  ← 프롬프트 효과
#   PA-RAG Default (FAISS)       vs PA-RAG Sensitive         ← 프롬프트 효과 (기존)
#   Hard Filter + Sensitive      vs PA-RAG Sensitive         ← ⭐ FAISS 기여 측정
#
# 설계:
# - Hard Filter 적용, FAISS 선별 없음
# - Sensitive 프롬프트 적용 (pa_rag_sensitive와 동일 구조)
# - Gemini는 1M 컨텍스트라 truncation 없음
# - sleep_sec = SLEEP_B3 (5초)
#
# 예상 소요 시간: 300 × 5초 = 25분
# 예상 비용: 약 $1.5 (2,000원)

import json
import os

# CKPT_DIR 오버라이드
import run_all_experiments_gemini
run_all_experiments_gemini.CKPT_DIR = "checkpoints_gemini"
os.makedirs("checkpoints_gemini", exist_ok=True)

from run_all_experiments_gemini import (
    SEED, MAX_SAMPLE, N_BOOT, CI, MODEL, SLEEP_B3,
    judge, evaluate, print_summary,
    create_dataset, ds,
)


# ── Hard Filter Only + Sensitive 프롬프트 ─────────────
def hard_filter_sensitive(record):
    """
    Hard Filter만 적용 (FAISS 없음) + Sensitive 프롬프트
    Gemini 2.5 Flash는 1M 컨텍스트라 truncation 없이 전체 사용
    """
    filtered_summaries = record["filtered_summaries"]
    
    if not filtered_summaries:
        return judge(
            f"""Does the following comment contain a spoiler?
When uncertain, lean toward YES.
Answer only YES or NO.

Comment: {record['comment']}""",
            sleep_sec=SLEEP_B3
        )
    
    # 전체 요약 사용 (truncation 없음)
    context = "\n\n".join(filtered_summaries)
    
    # Sensitive 프롬프트 (pa_rag_sensitive와 동일 구조)
    prompt = f"""The viewer has watched up to episode {record['progress']} of {record['show']}.
Here are summaries of the episodes they have seen so far:

{context}

Based on the summaries above, the viewer knows the story up to episode {record['progress']}.
If the comment discusses ANY event, character development, or plot point
that is NOT covered in the summaries above, classify it as a spoiler.
When uncertain, lean toward YES.
Answer only YES or NO.

Comment: {record['comment']}"""
    return judge(prompt, sleep_sec=SLEEP_B3)


# ── 메인 실행 ──────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 65)
    print("[Ablation] Hard Filter + Sensitive 프롬프트 - Gemini")
    print(f"체크포인트 디렉토리: {run_all_experiments_gemini.CKPT_DIR}")
    print("=" * 65)

    print(f"\n데이터셋 생성 중 (seed={SEED}, max={MAX_SAMPLE})...")
    dataset = create_dataset(ds["validation"])
    print(f"최종 실험 데이터: {len(dataset)}개 "
          f"(스포일러 {sum(r['label'] for r in dataset)}개)")
    print(f"모델: {MODEL}")
    print(f"sleep: {SLEEP_B3}초")
    print(f"요약 길이: 전체 사용 (1M 컨텍스트)")
    print(f"예상 소요: 약 {300 * SLEEP_B3 / 60:.0f}분")
    print("=" * 65)

    # Hard Filter + Sensitive 실행
    print("\n" + "=" * 65)
    print("[Hard Filter + Sensitive] FAISS 없이 Sensitive 프롬프트 적용")
    print("=" * 65)
    r_hf_sen = evaluate("HardFilter_Sensitive",
                        hard_filter_sensitive, dataset)

    # ── 결과 출력 ──────────────────────────────────────
    print_summary("Hard Filter + Sensitive (Gemini)", [r_hf_sen])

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
            "sleep":       SLEEP_B3,
            "ckpt_dir":    run_all_experiments_gemini.CKPT_DIR,
            "note": "Hard Filter + Sensitive prompt. No FAISS retrieval. "
                    "Prompt identical to pa_rag_sensitive. Full summaries "
                    "used (1M context). Comparison vs PA-RAG Sensitive "
                    "isolates FAISS contribution with prompt variable "
                    "controlled."
        },
        "results": [clean(r_hf_sen)],
    }

    with open("results_ablation_hf_sensitive_gemini.json", "w",
              encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*65}")
    print("✅ Hard Filter + Sensitive 실험 완료 (Gemini)")
    print(f"   결과 저장 → results_ablation_hf_sensitive_gemini.json")
    print(f"   체크포인트 → {run_all_experiments_gemini.CKPT_DIR}/HardFilter_Sensitive.json")