# run_ablation_hardfilter_gemini.py
# [Ablation] Hard Filter Only (FAISS 없음) - Gemini 버전
#
# 목적:
# - 교수님 핵심 의심 해소: "FAISS가 진짜 기여하는가?"
# - Baseline 3 → Hard Filter Only → PA-RAG Default 비교
#
# 설계:
# - Hard Filter 적용, FAISS 선별 없음
# - 필터된 모든 요약을 LLM에 전달
# - Gemini는 1M 컨텍스트라 truncation 없이 전체 사용
# - sleep_sec = SLEEP_B3 (5초, Baseline 3과 동일)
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


# ── Hard Filter Only 함수 ─────────────────────────────
def hard_filter_only(record):
    """
    진행도 기반 Hard Filter만 적용 (FAISS 없음)
    필터된 전체 요약을 LLM에 전달
    
    Baseline 3과의 차이점:
    - Baseline 3: 진행도 무시, 전체 에피소드 요약
    - Hard Filter Only: 진행도 <= p 인 에피소드만 요약 제공
    
    PA-RAG Default와의 차이점:
    - PA-RAG Default: Hard Filter + FAISS top-3 선별
    - Hard Filter Only: Hard Filter만, FAISS 선별 없음
    
    Gemini 2.5 Flash는 1M 컨텍스트라 truncation 없이 전체 요약 사용
    """
    filtered_summaries = record["filtered_summaries"]
    
    if not filtered_summaries:
        return judge(
            f"""Does the following comment contain a spoiler?
Answer only YES or NO.

Comment: {record['comment']}""",
            sleep_sec=SLEEP_B3
        )
    
    # 전체 요약 사용 (Baseline 3과 동일 조건)
    context = "\n\n".join(filtered_summaries)
    
    prompt = f"""The viewer has watched up to episode {record['progress']} of {record['show']}.
Here are summaries of the episodes they have seen so far:

{context}

Does the following comment reveal plot information beyond what the viewer has seen?
Answer only YES or NO.

Comment: {record['comment']}"""
    return judge(prompt, sleep_sec=SLEEP_B3)


# ── 메인 실행 ──────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 65)
    print("[Ablation] Hard Filter Only (FAISS 제거) - Gemini")
    print(f"체크포인트 디렉토리: {run_all_experiments_gemini.CKPT_DIR}")
    print("=" * 65)

    print(f"\n데이터셋 생성 중 (seed={SEED}, max={MAX_SAMPLE})...")
    dataset = create_dataset(ds["validation"])
    print(f"최종 실험 데이터: {len(dataset)}개 "
          f"(스포일러 {sum(r['label'] for r in dataset)}개)")
    print(f"모델: {MODEL}")
    print(f"sleep: {SLEEP_B3}초 (Baseline 3과 동일)")
    print(f"요약 길이: 전체 사용 (1M 컨텍스트)")
    print(f"예상 소요: 약 {300 * SLEEP_B3 / 60:.0f}분")
    print("=" * 65)

    # Hard Filter Only 실행
    print("\n" + "=" * 65)
    print("[Hard Filter Only] 진행도 필터만 적용, FAISS 없음")
    print("=" * 65)
    r_hf = evaluate("HardFilterOnly", hard_filter_only, dataset)

    # ── 결과 출력 ──────────────────────────────────────
    print_summary("Hard Filter Only (Gemini)", [r_hf])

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
            "note": "Hard Filter only (no FAISS). Identical to Baseline 3 "
                    "except Progress-based filtering applied to episode "
                    "summaries. Full summaries used (1M context)."
        },
        "results": [clean(r_hf)],
    }

    with open("results_ablation_hardfilter_gemini.json", "w",
              encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*65}")
    print("✅ Hard Filter Only 실험 완료 (Gemini)")
    print(f"   결과 저장 → results_ablation_hardfilter_gemini.json")
    print(f"   체크포인트 → {run_all_experiments_gemini.CKPT_DIR}/HardFilterOnly.json")