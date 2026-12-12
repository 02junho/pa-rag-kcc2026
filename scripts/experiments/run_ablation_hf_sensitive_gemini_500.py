# run_ablation_hf_sensitive_gemini_500.py
# [Ablation] Hard Filter + Sensitive 프롬프트 (Gemini, 500자 절삭)
#
# 목적: FAISS 순수 기여도 측정 (프롬프트 변수 통제)
# 비교 매트릭스:
#   Hard Filter Only (Default)   vs Hard Filter + Sensitive  ← 프롬프트 효과
#   PA-RAG Default (FAISS)       vs PA-RAG Sensitive         ← 프롬프트 효과 (기존)
#   Hard Filter + Sensitive      vs PA-RAG Sensitive         ← ⭐ FAISS 기여 측정
#
# 기존 버전(run_ablation_hf_sensitive_gemini.py)과의 차이:
# - 전체 요약 사용 → 500자 절삭으로 변경
# - 체크포인트: HardFilter_Sensitive_500.json (기존과 공존)
# - 결과 파일: results_ablation_hf_sensitive_gemini_500.json
#
# 설계:
# - Hard Filter 적용, FAISS 선별 없음
# - Sensitive 프롬프트 적용 (pa_rag_sensitive와 동일 구조)
# - 500자 절삭 (Baseline 3, Claude와 동일 조건)
# - sleep_sec = SLEEP_B3 (5초)
#
# 예상 소요 시간: 300 × 5초 = 25분
# 예상 비용: 약 $1 (1,500원)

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

# Baseline 3과 동일하게 500자 절삭 적용
MAX_SUMMARY_CHARS = 500


# ── Hard Filter + Sensitive (500자 절삭) ──────────────
def hard_filter_sensitive_500(record):
    """
    Hard Filter만 적용 (FAISS 없음) + Sensitive 프롬프트
    공정한 비교를 위해 Baseline 3과 동일하게 500자 절삭 조건 적용
    (기존 버전은 전체 요약 사용)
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
    
    # 500자 절삭 (Baseline 3 및 Claude와 동일 조건으로 공정 비교 확보)
    truncated = [s[:MAX_SUMMARY_CHARS] for s in filtered_summaries]
    context = "\n\n".join(truncated)
    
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
    print("[Ablation] Hard Filter + Sensitive 500자 절삭 - Gemini")
    print(f"체크포인트 디렉토리: {run_all_experiments_gemini.CKPT_DIR}")
    print(f"체크포인트 이름: HardFilter_Sensitive_500 (기존 버전과 공존)")
    print("=" * 65)

    print(f"\n데이터셋 생성 중 (seed={SEED}, max={MAX_SAMPLE})...")
    dataset = create_dataset(ds["validation"])
    print(f"최종 실험 데이터: {len(dataset)}개 "
          f"(스포일러 {sum(r['label'] for r in dataset)}개)")
    print(f"모델: {MODEL}")
    print(f"sleep: {SLEEP_B3}초")
    print(f"요약 길이: {MAX_SUMMARY_CHARS}자 절삭 (Baseline 3과 동일 조건)")
    print(f"예상 소요: 약 {300 * SLEEP_B3 / 60:.0f}분")
    print("=" * 65)

    # Hard Filter + Sensitive (500자 절삭) 실행
    print("\n" + "=" * 65)
    print("[Hard Filter + Sensitive 500자] FAISS 없이 Sensitive 프롬프트")
    print("=" * 65)
    r_hf_sen = evaluate("HardFilter_Sensitive_500",
                        hard_filter_sensitive_500, dataset)

    # ── 결과 출력 ──────────────────────────────────────
    print_summary("Hard Filter + Sensitive 500자 (Gemini)", [r_hf_sen])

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
            "max_summary_chars": MAX_SUMMARY_CHARS,
            "ckpt_dir":    run_all_experiments_gemini.CKPT_DIR,
            "note": "Hard Filter + Sensitive prompt, 500-char truncation. "
                    "No FAISS retrieval. Prompt identical to pa_rag_sensitive. "
                    "Summaries truncated to 500 chars to match Baseline 3 "
                    "condition, ensuring fair comparison across models "
                    "(Claude and Gemini) and against Baseline 3. "
                    "Comparison vs PA-RAG Sensitive isolates FAISS "
                    "contribution with prompt variable controlled. "
                    "Coexists with original full-text version."
        },
        "results": [clean(r_hf_sen)],
    }

    with open("results_ablation_hf_sensitive_gemini_500.json", "w",
              encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*65}")
    print("✅ Hard Filter + Sensitive 500자 실험 완료 (Gemini)")
    print(f"   결과 저장 → results_ablation_hf_sensitive_gemini_500.json")
    print(f"   체크포인트 → {run_all_experiments_gemini.CKPT_DIR}/HardFilter_Sensitive_500.json")
    print(f"   (기존 HardFilter_Sensitive.json은 그대로 보존됨)")