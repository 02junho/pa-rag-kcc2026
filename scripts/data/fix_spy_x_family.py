# fix_spy_x_family.py
import json
import time
import requests
import re
import os
from tqdm import tqdm

def clean_wikitext(text):
    text = re.sub(r'\{\{[^}]*\}\}', '', text)
    text = re.sub(r'\[\[(?:[^|\]]*\|)?([^\]]*)\]\]', r'\1', text)
    text = re.sub(r'\[https?://\S+\s*([^\]]*)\]', r'\1', text)
    text = re.sub(r"'{2,}", '', text)
    text = re.sub(r'<ref[^>]*>.*?</ref>', '', text, flags=re.DOTALL)
    text = re.sub(r'<[^>]+>', '', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()

def extract_plot_section(wikitext):
    """
    수정된 추출 로직:
    - 서브섹션(===)까지 포함하여 추출
    - 공백 있는 헤딩도 처리
    """
    patterns = [
        r'==\s*Plot\s*==\s*(.*?)(?=\n==[^=]|\Z)',
        r'==\s*Summary\s*==\s*(.*?)(?=\n==[^=]|\Z)',
        r'==\s*Synopsis\s*==\s*(.*?)(?=\n==[^=]|\Z)',
        r'==\s*Story\s*==\s*(.*?)(?=\n==[^=]|\Z)',
    ]
    for pat in patterns:
        match = re.search(pat, wikitext, re.DOTALL | re.IGNORECASE)
        if match:
            section = match.group(1).strip()
            # 서브섹션 헤딩(===) 제거하고 내용만 추출
            section = re.sub(r'={3,}[^=]+={3,}', '', section)
            cleaned = clean_wikitext(section)
            if len(cleaned) > 50:
                return cleaned
    return None

def get_wikitext(api_url, title):
    params = {
        "action": "query",
        "titles": title,
        "prop": "revisions",
        "rvprop": "content",
        "format": "json",
        "formatversion": "2",
    }
    headers = {"User-Agent": "SpoilerMatchingResearch/1.0"}
    try:
        resp = requests.get(api_url, params=params, headers=headers, timeout=15)
        if resp.status_code != 200:
            return None
        data = resp.json()
        pages = data.get("query", {}).get("pages", [])
        if not pages or pages[0].get("missing"):
            return None
        return pages[0]["revisions"][0]["content"]
    except Exception as e:
        print(f"  ERROR: {e}")
        return None

# 기존 summaries 로드
with open("data/summaries.json") as f:
    summaries = json.load(f)

existing = {(s, e) for s, e, _ in summaries}
missing_eps = [ep for ep in range(1, 38)
               if ("spy_x_family", ep) not in existing]

print(f"누락된 화수 {len(missing_eps)}개: {missing_eps}")

api = "https://spy-x-family.fandom.com/api.php"
success = 0

for ep in tqdm(missing_eps):
    wikitext = get_wikitext(api, f"Episode_{ep}")
    if not wikitext:
        print(f"  ep{ep}: 위키텍스트 없음")
        continue

    plot = extract_plot_section(wikitext)
    if plot:
        summaries.append(["spy_x_family", ep, plot])
        success += 1
        print(f"  ep{ep}: 성공 ({len(plot)}자)")
    else:
        # 헤딩 출력해서 확인
        headings = re.findall(r'={2,}([^=]+)={2,}', wikitext)
        print(f"  ep{ep}: 실패 (헤딩: {headings[:5]})")
    time.sleep(0.5)

print(f"\n→ {success}/{len(missing_eps)}개 보완 성공")

# 에피소드 번호 순으로 정렬해서 저장
summaries.sort(key=lambda x: (x[0], x[1]))
with open("data/summaries.json", "w", encoding="utf-8") as f:
    json.dump(summaries, f, ensure_ascii=False, indent=2)

print(f"총 {len(summaries)}개 저장 완료")

# 최종 통계
from collections import Counter
shows = Counter(s for s, _, _ in summaries)
for show, cnt in sorted(shows.items()):
    print(f"  {show}: {cnt}개")