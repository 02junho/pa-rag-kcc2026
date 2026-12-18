# PA-RAG: 진행도 인식 RAG 기반 조건부 스포일러 판별

> KCC 2026 (한국정보과학회 한국컴퓨터종합학술대회) 제1저자 논문 실험 코드
> 논문: [DBpia](https://www.dbpia.co.kr/journal/articleDetail?nodeId=NODE12929919)  
> 연구실: 한성대학교 [IRIS 연구실](https://hansung.science/)

같은 댓글이라도 사용자가 어디까지 봤는지에 따라 스포일러일 수도, 아닐 수도 있습니다.
LLM에게 프롬프트로 "본 회차 이후 정보는 쓰지 말라"고 지시하는 대신, **검색 단계에서 사용자가 본 회차까지의 줄거리만 남기도록** 구조를 바꿔 판별 정확도를 높였습니다.

## 구조

```
댓글 + 사용자 진행도(본 회차)
   │
   ▼
① 진행도 필터: 진행도 이하 회차의 줄거리만 남김 (회차 요약 1개 = 문서 1개)
   │
   ▼
② 의미 검색: all-MiniLM-L6-v2 임베딩 + FAISS IndexFlatIP(코사인), top-k = 3
   │
   ▼
③ LLM 판정: 검색된 줄거리를 근거로 스포일러 여부를 YES / NO로만 답함 (temperature 0)
```

## 데이터

- 댓글: Hugging Face [`bobotran/spoiler-matching`](https://huggingface.co/datasets/bobotran/spoiler-matching) (Tran et al., 2023)에서 4개 시리즈(Dr. Stone, Spy x Family, Mob Psycho 100, Demon Slayer) 댓글 300개를 seed 42로 샘플링
- 회차별 줄거리: 위 4개 시리즈 173화를 Fandom 위키에서 수집 (`scripts/data/`)
- 수집한 데이터는 저장소에 포함하지 않았습니다. 아래 실행 방법으로 다시 만들 수 있습니다.

## 실험 조건

| 조건 | 설명 |
| --- | --- |
| Baseline 1 | 댓글만 보고 판정 |
| Baseline 2 | 댓글 + 진행도(숫자)만 제공 |
| Baseline 3 | 진행도와 상관없이 전체 회차 요약 제공 (요약 500자 절삭) |
| PA-RAG (Default) | 진행도 필터 + FAISS top-3 + 기본 프롬프트 |
| PA-RAG (Sensitive) | 위와 같음 + 요약에 없는 사건이면 스포일러로, 애매하면 YES로 기울게 한 프롬프트 |

모두 n = 300, temperature 0, seed 42, Bootstrap 1,000회로 95% 신뢰구간을 계산했습니다.

Baseline 3의 500자 절삭: Claude API 요청 한도(Tier 1 분당 토큰) 때문에 Claude 실험에서 요약을 500자로 잘랐고, Gemini도 같은 조건으로 다시 측정해(`run_baseline3_truncated.py`) 맥락 길이를 맞췄습니다.

## 결과 (정확도)

| 조건 | Gemini 2.5 Flash | Claude Haiku 4.5 |
| --- | --- | --- |
| Baseline 1 | 0.480 | 0.480 |
| Baseline 2 | 0.563 | 0.547 |
| Baseline 3 (500자) | 0.527 | 0.550 |
| PA-RAG (Default) | 0.680 | 0.663 |
| **PA-RAG (Sensitive)** | **0.753 (+22.6%p)** | **0.697 (+14.7%p)** |

괄호 안은 Baseline 3 대비 향상폭입니다.

### 구성 요소 분석 (Gemini, 요약 500자)

| 조건 | 정확도 |
| --- | --- |
| 진행도 필터만 (검색 없음) | 0.650 |
| 진행도 필터 + Sensitive 프롬프트 (검색 없음) | 0.740 |
| PA-RAG (Sensitive) | 0.753 |

향상의 대부분은 진행도 필터에서 나왔습니다.

### top-k 비교

| k | Gemini | Claude |
| --- | --- | --- |
| 1 | 0.650 | 0.647 |
| **3** | **0.680** | **0.663** |
| 5 | 0.670 | 0.660 |

## 실행 방법

```bash
pip install -r requirements.txt
export GEMINI_API_KEY=...            # .env.example 참고

# 1. 회차별 줄거리 수집 → data/summaries.json
python scripts/data/scrape_fandom_api.py
python scripts/data/fix_spy_x_family.py

# 2. 메인 실험 (Baseline 1~3, PA-RAG)
python scripts/experiments/run_all_experiments_gemini.py

# 3. 추가 실험
python scripts/experiments/run_baseline3_truncated.py
python scripts/experiments/run_ablation_k_gemini.py
python scripts/experiments/run_ablation_hardfilter_gemini_500.py
python scripts/experiments/run_ablation_hf_sensitive_gemini_500.py
```

저장소 루트에서 실행합니다. 결과 JSON은 루트에 저장되며, 논문에 쓴 결과는 `results/`에 정리해 두었습니다.

## 논문 이후 확장 방향

논문 이후 이어서 진행한 실험입니다. 확장 방향만 정리했고, 코드는 이 저장소에 포함하지 않았습니다.

- **검색 방식 고도화**: TF-IDF, BM25, SPLADE를 의미 검색(Dense)과 비교해 보니 작품마다 잘 맞는 방식이 달랐습니다. 돌려 말하는 스포일러는 의미 검색이, 인물 이름을 직접 말하는 스포일러는 BM25가 잘 찾아서, 두 결과를 RRF로 합친 하이브리드 검색을 시도했습니다. F1이 0.761에서 0.770으로 올랐지만 신뢰구간이 겹쳐, 성능을 크게 올렸다기보다 서로 놓치는 유형을 보완한 것으로 봅니다. (Gemini, Sensitive 프롬프트 고정)
- **로컬 오픈 모델**: 같은 300개를 Ollama의 Llama 3 8B로 돌려 보니 대부분 NO로 답해 판정이 한쪽으로 쏠렸습니다 (PA-RAG Default F1 0.089). 외부 API 없이 쓰려면 프롬프트와 모델 선택을 더 다듬어야 한다는 과제를 확인했습니다.
- **데이터 확장**: 4개 시리즈에서 13개 시리즈로 넓혀 시리즈별로 고르게 다시 샘플링했고, PA-RAG(Default) 0.678, Baseline 3 0.507로 같은 경향을 확인했습니다. (Claude)
- **가까운 회차 구분**: 1~2화 차이처럼 가까운 회차는 의미 검색만으로 구분이 어렵다는 한계가 남아, 인물과 사건이 처음 등장하는 회차를 담은 서사 그래프와 비교하는 실험을 하고 있습니다.
- **한국어 데이터**: 한국어 작품 데이터로 넓혀 검색 방식을 다시 비교하고 있습니다.

## 참고

- Claude 결과(`results/results_final.json`, `results_ablation_*_claude.json`)는 JSON만 포함했습니다. Claude 메인 실험 스크립트는 논문 이후 확장 실험용으로 바뀌어, 논문 당시 코드는 Gemini 버전(`run_all_experiments_gemini.py`, 같은 실험 조건)으로 대신합니다.
- 댓글 데이터와 데이터셋 구성은 [bobotran/spoiler-matching](https://github.com/bobotran/spoiler-matching) (MIT License)을 따릅니다. 줄거리는 Fandom 위키(CC BY-SA)에서 수집했습니다.
