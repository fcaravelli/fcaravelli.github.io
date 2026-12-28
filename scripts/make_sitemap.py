#!/usr/bin/env python3
"""Regenerate sitemap.xml: the main pages plus every blog post in blog/posts.json.

Run from anywhere:  python3 scripts/make_sitemap.py
"""
import datetime
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = "https://fcaravelli.github.io/"
TODAY = datetime.date.today().isoformat()

# Main pages: (path, lastmod). None means "today" (pages whose lists change with every post).
PAGES = [
    ("", None),
    ("about.html", "2026-04-12"),
    ("blog.html", None),
    ("news.html", None),
    ("publications.html", "2026-04-12"),
    ("projects.html", "2026-04-12"),
    ("books.html", "2026-12-28"),
    ("practical-statistical-mechanics.html", "2026-12-28"),
    ("codes.html", "2026-04-12"),
    ("workshops.html", "2026-04-12"),
    ("ecv.html", "2026-04-12"),
    ("scribo.html", "2026-06-27"),
    ("vonneuro.html", "2026-10-24"),
]


def main():
    urls = []
    for path, lastmod in PAGES:
        if path and not os.path.exists(os.path.join(ROOT, path)):
            print("skipping missing page:", path)
            continue
        urls.append((BASE + path, lastmod or TODAY))

    with open(os.path.join(ROOT, "blog", "posts.json")) as f:
        posts = json.load(f)
    for p in posts:
        if not os.path.exists(os.path.join(ROOT, "blog", p["file"])):
            print("skipping missing post:", p["file"])
            continue
        urls.append((BASE + "blog/" + p["file"], p["date"]))

    lines = ['<?xml version="1.0" encoding="UTF-8"?>',
             '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">']
    for loc, lastmod in urls:
        lines += ["  <url>", f"    <loc>{loc}</loc>", f"    <lastmod>{lastmod}</lastmod>", "  </url>"]
    lines.append("</urlset>")
    with open(os.path.join(ROOT, "sitemap.xml"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote sitemap.xml with {len(urls)} URLs")


if __name__ == "__main__":
    main()
