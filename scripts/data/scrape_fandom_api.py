# scrape_fandom_api.py
import json
import time
import requests
import re
import os
from tqdm import tqdm

# Fandom MediaWiki API 엔드포인트
SHOWS = {
    "dr_stone": {
        "api": "https://dr-stone.fandom.com/api.php",
        "episodes": list(range(1, 45)),
        "title_pattern": "Episode_{ep}",
    },
    "mob_psycho_100": {
        "api": "https://mob-psycho-100.fandom.com/api.php",
        "episodes": list(range(1, 38)),
        "title_pattern": "Episode_{ep}",
    },
    "demon_slayer_kimetsu_no_yaiba": {
        "api": "https://kimetsu-no-yaiba.fandom.com/api.php",
        "episodes": list(range(1, 56)),
        "title_pattern": "Episode_{ep}",
    },
    "spy_x_family": {
        "api": "https://spyfamily.fandom.com/api.php",
        "episodes": list(range(1, 38)),
        "title_pattern": "Episode_{ep}",
    },
}

def clean_wikitext(text):
    """위키텍스트 마크업 제거"""
    # 템플릿 제거 {{...}}
    text = re.sub(r'\{\{[^}]*\}\}', '', text)
    # 링크 처리 [[링크|표시텍스트]] → 표시텍스트
    text = re.sub(r'\[\[(?:[^|\]]*\|)?([^\]]*)\]\]', r'\1', text)
    # 외부 링크 제거
    text = re.sub(r'\[https?://\S+\s*([^\]]*)\]', r'\1', text)
    # 헤딩 제거
    text = re.sub(r'={2,}[^=]+=={2,}', '', text)
    # 볼드/이탤릭 제거
    text = re.sub(r"'{2,}", '', text)
    # ref 태그 제거
    text = re.sub(r'<ref[^>]*>.*?</ref>', '', text, flags=re.DOTALL)
    text = re.sub(r'<[^>]+>', '', text)
    # 빈 줄 정리
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()

def extract_plot_section(wikitext):
    """위키텍스트에서 Plot/Summary 섹션 추출"""
    # 섹션 패턴 후보
    patterns = [
        r'==\s*Plot\s*==\s*(.*?)(?====|\Z)',
        r'==\s*Summary\s*==\s*(.*?)(?====|\Z)',
        r'==\s*Synopsis\s*==\s*(.*?)(?====|\Z)',
        r'==\s*Plot Details\s*==\s*(.*?)(?====|\Z)',
        r'==\s*Story\s*==\s*(.*?)(?====|\Z)',
    ]
    for pat in patterns:
        match = re.search(pat, wikitext, re.DOTALL | re.IGNORECASE)
        if match:
            section = match.group(1).strip()
            cleaned = clean_wikitext(section)
            if len(cleaned) > 50:
                return cleaned
    return None

def get_wikitext(api_url, title):
    """MediaWiki API로 위키텍스트 가져오기"""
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

def scrape_all():
    summaries = []
    os.makedirs("data", exist_ok=True)

    # 테스트: dr_stone ep1 먼저
    print("=== 테스트: dr_stone ep1 ===")
    api = SHOWS["dr_stone"]["api"]
    wikitext = get_wikitext(api, "Episode_1")
    if wikitext:
        print(f"위키텍스트 길이: {len(wikitext)}")
        print("=== 위키텍스트 앞부분 ===")
        print(wikitext[:500])
        plot = extract_plot_section(wikitext)
        if plot:
            print(f"\n=== Plot 섹션 추출 성공 ({len(plot)}자) ===")
            print(plot[:300])
        else:
            print("\nPlot 섹션 없음 - 섹션 헤딩 확인:")
            headings = re.findall(r'={2,}([^=]+)={2,}', wikitext)
            print(f"  헤딩 목록: {headings}")
    else:
        print("API 응답 없음")
        return

    print("\n전체 스크레이핑 시작하시겠습니까? (y/n)")
    ans = input().strip().lower()
    if ans != 'y':
        return

    for show_name, info in SHOWS.items():
        print(f"\n=== {show_name} ===")
        success = 0
        for ep in tqdm(info["episodes"]):
            title = info["title_pattern"].format(ep=ep)
            wikitext = get_wikitext(info["api"], title)
            if wikitext:
                plot = extract_plot_section(wikitext)
                if plot:
                    summaries.append([show_name, ep, plot])
                    success += 1
                else:
                    print(f"\n  MISS ep{ep}: Plot 섹션 없음")
            else:
                print(f"\n  MISS ep{ep}: API 응답 없음")
            time.sleep(0.5)
        print(f"  → {success}/{len(info['episodes'])}개 성공")

    with open("data/summaries.json", "w", encoding="utf-8") as f:
        json.dump(summaries, f, ensure_ascii=False, indent=2)
    print(f"\n총 {len(summaries)}개 요약 저장 → data/summaries.json")

if __name__ == "__main__":
    scrape_all()