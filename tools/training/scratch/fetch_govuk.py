#!/usr/bin/env python3
"""Fetch plain British-English text from GOV.UK (Open Government Licence v3.0) for obuntu-enc. CPU/network only.

    nice -n 19 /root/obuntu-models/venv/bin/python -I tools/training/scratch/fetch_govuk.py \
        --out /root/obuntu-models/scratch/raw_uk/govuk.jsonl [--formats guide,answer,detailed_guide,transaction,news_story]

Uses the public GOV.UK Search API (list of pages per format) and Content API (page body), both
unauthenticated, at <= 4 requests in flight. Content on GOV.UK is UK government copyright published under the
OGL v3.0 unless marked otherwise (https://www.gov.uk/help/terms-conditions). Required attribution:
"Contains public sector information licensed under the Open Government Licence v3.0."
Writes one JSON line per page: {"url", "format", "text"}. Pages whose body is empty are skipped.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import html
import json
import pathlib
import re
import sys
import time
import urllib.error
import urllib.request

API = "https://www.gov.uk/api"
UA = {"User-Agent": "obuntu-corpus-builder/1.0 (open-source research; low rate)"}


def get(url: str, tries: int = 4):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code in (404, 410):
                return None
            time.sleep(2 ** k)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            time.sleep(2 ** k)
    return None


def to_text(h: str) -> str:
    h = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", h, flags=re.S)
    h = re.sub(r"</(p|li|h[1-6]|tr|div)>|<br\s*/?>", "\n", h)
    t = html.unescape(re.sub(r"<[^>]+>", " ", h))
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in t.splitlines()]
    return "\n".join(ln for ln in lines if len(ln) > 2)


def body_of(item: dict) -> str:
    d = item.get("details") or {}
    parts = [item.get("title", ""), item.get("description") or ""]

    def add(b):
        if isinstance(b, str):
            parts.append(to_text(b))
        elif isinstance(b, list):
            parts.extend(to_text(x.get("content", "")) for x in b if isinstance(x, dict) and x.get("content_type") == "text/html")

    add(d.get("body"))
    for p in d.get("parts") or []:
        parts.append(p.get("title", ""))
        add(p.get("body"))
    add(d.get("introductory_paragraph"))
    add(d.get("more_information"))
    return "\n".join(x for x in parts if x).strip()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--formats", default="guide,answer,detailed_guide,transaction,simple_smart_answer,news_story")
    ap.add_argument("--max_per_format", type=int, default=15000)
    a = ap.parse_args(argv)
    links: list[tuple[str, str]] = []
    for f in a.formats.split(","):
        start = 0
        while start < a.max_per_format:
            r = get(f"{API}/search.json?filter_format={f}&count=1000&start={start}&fields=link")
            res = (r or {}).get("results") or []
            links += [(f, x["link"]) for x in res if x.get("link", "").startswith("/")]
            if len(res) < 1000:
                break
            start += 1000
        print(f, len(links), flush=True)
    seen = set()
    n = 0
    with a.out.open("w", encoding="utf-8") as out, cf.ThreadPoolExecutor(4) as ex:
        futs = {ex.submit(get, f"{API}/content{link}"): (f, link) for f, link in dict.fromkeys(links)}
        for fu in cf.as_completed(futs):
            f, link = futs[fu]
            item = fu.result()
            if not item or link in seen:
                continue
            seen.add(link)
            text = body_of(item)
            if len(text) > 200:
                out.write(json.dumps({"url": "https://www.gov.uk" + link, "format": f, "text": text}) + "\n")
                n += 1
                if n % 1000 == 0:
                    print("pages", n, flush=True)
    print("done", n, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
