"""
Roman Urdu YouTube Comment Collector v5 (2021-2024)  -  EXPANDED HYBRID
===============================================================
Why v4: the official API's search endpoint silently returns empty
results for historical channel+date queries (what broke v3). So:

  DISCOVERY  -> yt-dlp searches YouTube like a browser (no API, no
                quota) using month-by-month queries, and verifies
                each video's exact upload date.
  COMMENTS   -> official API commentThreads (still reliable, exact
                timestamps, ~1 quota unit per 100 comments).

SETUP:
  pip install yt-dlp google-api-python-client pandas tqdm
  paste your API key below

RUN:
  python collect_youtube_comments.py     (resumable; re-run any time)
"""

import csv
import json
import os
import re
import time
from datetime import datetime, timezone

import pandas as pd
import yt_dlp
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from tqdm import tqdm

API_KEY = "PASTE_YOUR_KEY_HERE"

# ---- discovery queries (v5 EXPANDED: ~236 total; previously done ones are skipped via state) ----
MONTHS = ["january", "february", "march", "april", "may", "june", "july",
          "august", "september", "october", "november", "december"]
TEMPLATES = [
    "pakistan protest {m} {y}",
    "pakistan politics news {m} {y}",
    "imran khan news {m} {y}",
    "pakistan hartal dharna {m} {y}",
]
EVENT_QUERIES = [
    # original 15
    "PDM jalsa 2021", "TLP dharna 2021", "azadi march islamabad",
    "no confidence vote imran khan 2022", "imran khan long march 2022",
    "wazirabad attack imran khan", "9 may 2023 pakistan",
    "imran khan arrest 2023", "pakistan election february 2024",
    "pakistan protest 2024", "PTI islamabad protest november 2024",
    "jaranwala incident 2023", "pakistan inflation protest 2022",
    "gwadar dharna haq do tehreek", "peshawar mosque blast 2022",
    # v5 additions
    "TLP march lahore november 2021", "sialkot lynching sri lankan 2021",
    "karachi university blast 2022", "PTI jail bharo tehreek 2023",
    "zaman park operation lahore 2023", "toshakhana case imran khan",
    "cipher case imran khan", "audio leaks pakistan 2022",
    "election rigging protest form 47", "PTI protest february 2024 rawalpindi",
    "azad kashmir protest may 2024", "bajaur blast july 2023",
    "mastung blast september 2023", "chaman border protest",
    "kurram violence november 2024", "d chowk islamabad protest 26 november",
    "baloch yakjehti committee gwadar 2024", "PTM jirga 2024",
    "bahawalnagar police army 2024", "wheat farmers protest punjab 2024",
    "mehngai protest pakistan 2023", "bijli bill protest pakistan 2023",
    "jaffar express attack", "shangla blast chinese engineers 2024",
    "besham attack 2024",
]
RESULTS_PER_QUERY = 25

DATE_START = datetime(2021, 1, 1, tzinfo=timezone.utc)
DATE_END = datetime(2024, 12, 31, 23, 59, 59, tzinfo=timezone.utc)
MAX_COMMENT_PAGES_PER_VIDEO = 4      # v5: up to 400 comments per video
QUOTA_BUDGET = 9500
OUT_CSV = "roman_urdu_comments_2021_2024.csv"
STATE_FILE = "collector_state.json"

RU_MARKERS = re.compile(
    r"\b(hai|hain|nahi|nahin|kya|aur|magar|lekin|hum|tum|aap|yeh|woh|"
    r"kyun|kaise|acha|bura|mulk|awam|hukumat|siyasat|jhoot|sach|zulm|"
    r"inqilab|tabdeeli|bhai|log|logo|karo|karein|hoga|hogi|gaya|gayi|"
    r"raha|rahi|wala|wale|se|ka|ki|ke|ko|mein|par)\b",
    re.IGNORECASE,
)
URDU_SCRIPT = re.compile(r"[\u0600-\u06FF]")


def looks_roman_urdu(text: str) -> bool:
    if URDU_SCRIPT.search(text):
        return False
    hits = len(RU_MARKERS.findall(text))
    words = max(len(text.split()), 1)
    return hits >= 2 and hits / words >= 0.15


def build_queries():
    qs = list(EVENT_QUERIES)
    for y in (2021, 2022, 2023, 2024):
        for m in MONTHS:
            for t in TEMPLATES:
                qs.append(t.format(m=m, y=y))
    return qs  # 15 + 96 = 111 queries


def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE) as f:
            return json.load(f)
    return {"done_queries": [], "checked_videos": {}, "done_videos": [],
            "quota_day": "", "quota_used": 0}


def save_state(state, out=None):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f)
    if out:
        out.flush()


class QuotaExhausted(Exception):
    pass


def quota_spend(state, units):
    today = datetime.now(timezone.utc).date().isoformat()
    if state["quota_day"] != today:
        state["quota_day"] = today
        state["quota_used"] = 0
    if state["quota_used"] + units > QUOTA_BUDGET:
        raise QuotaExhausted()
    state["quota_used"] += units


# ---------- Phase A: discovery via yt-dlp ------------------------------

def discover_ids(query):
    """Search YouTube (flat) and return candidate video ids."""
    opts = {"quiet": True, "no_warnings": True, "extract_flat": True,
            "skip_download": True}
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(
                f"ytsearch{RESULTS_PER_QUERY}:{query}", download=False)
        return [e["id"] for e in info.get("entries", []) if e.get("id")]
    except Exception:
        return []


def video_in_window(video_id, cache):
    """Fetch exact upload date via yt-dlp; cache verdicts."""
    if video_id in cache:
        return cache[video_id]
    opts = {"quiet": True, "no_warnings": True, "skip_download": True}
    verdict = None
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(
                f"https://www.youtube.com/watch?v={video_id}", download=False)
        ud = info.get("upload_date")  # YYYYMMDD
        if ud:
            dt = datetime.strptime(ud, "%Y%m%d").replace(tzinfo=timezone.utc)
            if DATE_START <= dt <= DATE_END:
                verdict = {"upload_date": ud,
                           "channel": info.get("channel", "")}
    except Exception:
        verdict = None
    cache[video_id] = verdict
    time.sleep(0.5)  # be polite to YouTube
    return verdict


# ---------- Phase B: comments via official API -------------------------

def fetch_comments(yt, state, video_id):
    token, pages = None, 0
    while pages < MAX_COMMENT_PAGES_PER_VIDEO:
        quota_spend(state, 1)
        try:
            resp = yt.commentThreads().list(
                part="snippet", videoId=video_id, maxResults=100,
                pageToken=token, textFormat="plainText",
            ).execute()
        except HttpError as e:
            if e.resp.status in (403, 404):
                return
            raise
        for it in resp.get("items", []):
            s = it["snippet"]["topLevelComment"]["snippet"]
            yield {
                "comment_id": it["id"],
                "video_id": video_id,
                "published_at": s["publishedAt"],
                "text": s.get("textDisplay", "").replace("\n", " ").strip(),
                "like_count": s.get("likeCount", 0),
            }
        token = resp.get("nextPageToken")
        pages += 1
        if not token:
            return


def summarize():
    if not os.path.exists(OUT_CSV):
        return
    df = pd.read_csv(OUT_CSV)
    if not len(df):
        return
    df["published_at"] = pd.to_datetime(df["published_at"], errors="coerce")
    print(f"\nTotal rows in file: {len(df)}")
    print("Comments per year:")
    print(df.groupby(df["published_at"].dt.year).size())
    weekly = df.set_index("published_at").resample("W").size()
    print(f"Weeks with >=1 comment: {(weekly > 0).sum()} / {len(weekly)}")


def main():
    assert API_KEY != "PASTE_YOUR_KEY_HERE", "Set your API key first."
    yt = build("youtube", "v3", developerKey=API_KEY)
    state = load_state()
    done_videos = set(state["done_videos"])

    new_file = not os.path.exists(OUT_CSV)
    out = open(OUT_CSV, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(out, fieldnames=[
        "comment_id", "video_id", "channel", "video_upload_date",
        "published_at", "text", "like_count",
    ])
    if new_file:
        writer.writeheader()

    kept = 0
    queries = build_queries()
    try:
        for q in queries:
            if q in state["done_queries"]:
                continue
            ids = discover_ids(q)
            in_window = 0
            for vid in tqdm(ids, desc=f"  {q[:38]:38s}", unit="vid",
                            leave=False):
                if vid in done_videos:
                    continue
                meta = video_in_window(vid, state["checked_videos"])
                if not meta:
                    done_videos.add(vid)
                    continue
                in_window += 1
                for c in fetch_comments(yt, state, vid):
                    cdt = datetime.fromisoformat(
                        c["published_at"].replace("Z", "+00:00"))
                    if (DATE_START <= cdt <= DATE_END
                            and looks_roman_urdu(c["text"])):
                        c["channel"] = meta["channel"]
                        c["video_upload_date"] = meta["upload_date"]
                        writer.writerow(c)
                        kept += 1
                done_videos.add(vid)
            state["done_queries"].append(q)
            state["done_videos"] = list(done_videos)
            save_state(state, out)
            print(f"[{len(state['done_queries'])}/{len(queries)}] {q}"
                  f"  -> {in_window} in-window videos, {kept} comments kept,"
                  f" quota used {state['quota_used']}")
    except QuotaExhausted:
        print("\nComment-quota budget reached - re-run tomorrow to resume.")
    except HttpError as e:
        if "quota" in str(e).lower():
            print("\nAPI quota exhausted - re-run tomorrow to resume.")
        else:
            raise
    except KeyboardInterrupt:
        print("\nStopped by user - progress saved; re-run to resume.")
    finally:
        state["done_videos"] = list(done_videos)
        save_state(state, out)
        out.close()

    print(f"\nKept {kept} new Roman Urdu comments this run -> {OUT_CSV}")
    summarize()


if __name__ == "__main__":
    main()
