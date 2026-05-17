import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional

import requests


GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "llama-3.1-8b-instant"
TIMEOUT = 10


def configure_stdout() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def clean_text(value: Any) -> str:
    if not value:
        return ""
    text = re.sub(r"<[^>]+>", " ", str(value))
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def topic_from_task(task: str) -> str:
    cleaned = task.strip()
    cleaned = re.sub(r"(?i)^write\s+(a\s+)?(blog\s+post|article)\s+about\s+", "", cleaned)
    cleaned = re.sub(r"(?i)\s+for\s+.+$", "", cleaned)
    return cleaned.strip(" .") or task


def request_json(url: str, *, params: Optional[Dict[str, Any]] = None, headers: Optional[Dict[str, str]] = None) -> Any:
    response = requests.get(url, params=params, headers=headers, timeout=TIMEOUT)
    response.raise_for_status()
    return response.json()


def fetch_hackernews(topic: str) -> Dict[str, Any]:
    try:
        data = request_json(
            "https://hn.algolia.com/api/v1/search_by_date",
            params={"query": topic, "tags": "story", "hitsPerPage": 12},
        )
        items = []
        for hit in data.get("hits", [])[:12]:
            title = clean_text(hit.get("title") or hit.get("story_title") or "Untitled Hacker News story")
            url = hit.get("url") or f"https://news.ycombinator.com/item?id={hit.get('objectID')}"
            points = hit.get("points", 0) or 0
            comments = hit.get("num_comments", 0) or 0
            date = hit.get("created_at", "")[:10]
            items.append(
                {
                    "source": "Hacker News",
                    "title": title,
                    "url": url,
                    "date": date,
                    "engagement": points + comments,
                    "text": f"{title} ({points} points, {comments} comments, posted {date})",
                }
            )
        return {"name": "Hacker News", "items": items, "error": None}
    except Exception as exc:
        return {"name": "Hacker News", "items": [], "error": f"{type(exc).__name__}: {exc}"}


def fetch_reddit(topic: str) -> Dict[str, Any]:
    try:
        data = request_json(
            "https://www.reddit.com/search.json",
            params={"q": topic, "limit": 12, "sort": "new", "t": "month"},
            headers={"User-Agent": "agent-executive-briefer/1.0"},
        )
        items = []
        for child in data.get("data", {}).get("children", [])[:12]:
            post = child.get("data", {})
            title = clean_text(post.get("title") or "Untitled Reddit post")
            body = clean_text(post.get("selftext"))
            subreddit = post.get("subreddit_name_prefixed", "Reddit")
            permalink = post.get("permalink", "")
            url = f"https://www.reddit.com{permalink}" if permalink else post.get("url", "")
            score = post.get("score", 0) or 0
            comments = post.get("num_comments", 0) or 0
            text = title if not body else f"{title}. {body[:500]}"
            text += f" ({subreddit}, {score} score, {comments} comments)"
            items.append(
                {
                    "source": "Reddit",
                    "title": f"{title} ({subreddit})",
                    "url": url,
                    "date": "",
                    "engagement": score + comments,
                    "text": text,
                }
            )
        return {"name": "Reddit", "items": items, "error": None}
    except Exception as exc:
        return {"name": "Reddit", "items": [], "error": f"{type(exc).__name__}: {exc}"}


def fetch_latest(topic: str) -> List[Dict[str, Any]]:
    results = []
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(fetch_hackernews, topic), executor.submit(fetch_reddit, topic)]
        for future in as_completed(futures):
            results.append(future.result())
    return results


def number_items(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    numbered = []
    item_id = 1
    for result in results:
        for item in result["items"]:
            row = dict(item)
            row["id"] = item_id
            numbered.append(row)
            item_id += 1
    return numbered


def groq_brief(task: str, topic: str, items: List[Dict[str, Any]], failures: List[str]) -> Optional[str]:
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key or not items:
        return None

    source_lines = "\n".join(
        f"[{item['id']}] {item['source']}: {item['title']} | {item['url']} | {item['text'][:700]}"
        for item in items
    )
    prompt = f"""
Original task: {task}
Topic: {topic}

Latest HN and Reddit data:
{source_lines}

Failures:
{failures or "None"}

Write a McKinsey-style executive briefing. One page max. Bullet points. Actionable. No fluff.
Use only the fetched data and cite source ids like [1].

Required headings exactly:
Situation
Key Developments
Business Impact
Recommended Actions

Key Developments must contain exactly 3 bullets.
"""
    try:
        response = requests.post(
            GROQ_API_URL,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": GROQ_MODEL,
                "messages": [
                    {"role": "system", "content": "You write concise executive briefings with clear actions and no fluff."},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.2,
                "max_tokens": 900,
            },
            timeout=TIMEOUT,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"].strip()
    except Exception as exc:
        failures.append(f"Groq API failed: {type(exc).__name__}: {exc}")
        return None


def compact(text: str, limit: int = 180) -> str:
    text = clean_text(text)
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def fallback_brief(task: str, topic: str, items: List[Dict[str, Any]], failures: List[str]) -> str:
    ranked = sorted(items, key=lambda row: row.get("engagement", 0), reverse=True)
    top = ranked[:3]
    source_mix = {}
    for item in items:
        source_mix[item["source"]] = source_mix.get(item["source"], 0) + 1
    mix_text = ", ".join(f"{source}: {count}" for source, count in sorted(source_mix.items())) or "none"

    lines = [
        "Situation",
        f"- Topic: {topic}",
        f"- Latest scan retrieved {len(items)} item(s) across {mix_text}.",
        "- Treat this as a directional executive signal from public technical and social discussion, not a complete market study.",
        "",
        "Key Developments",
    ]

    if top:
        for item in top:
            lines.append(f"- {compact(item['text'])} [{item['id']}]")
        while len(top) < 3:
            lines.append("- Insufficient additional source volume for a third distinct development.")
            top.append({})
    else:
        lines.extend(
            [
                "- No Hacker News or Reddit items were retrieved.",
                "- Source availability is the primary constraint.",
                "- Re-run when API access is available or broaden the topic.",
            ]
        )

    lines.extend(
        [
            "",
            "Business Impact",
            "- External attention indicates where executive questions may emerge: adoption readiness, operating-model change, governance, and risk ownership.",
            "- High-engagement technical discussion should be converted into internal decision criteria before committing budget or public messaging.",
            "- Missing or thin source coverage lowers confidence and should trigger more primary research.",
            "",
            "Recommended Actions",
            "- Assign an owner to validate the top public claims against internal priorities and customer needs.",
            "- Run a short decision sprint: define use case, business metric, risk control, and approval path.",
            "- Monitor the same sources weekly for acceleration, controversy, or competitor movement.",
        ]
    )

    if failures:
        lines.append("")
        lines.extend(f"- {failure}" for failure in failures)

    return "\n".join(lines)


def main() -> None:
    configure_stdout()
    task = os.environ.get("TASK", "").strip()
    if not task:
        print(
            "Situation\n"
            "- No TASK environment variable was provided.\n\n"
            "Key Developments\n"
            "- Set TASK to a topic and rerun.\n"
            "- No latest data was fetched.\n"
            "- No executive briefing can be produced yet.\n\n"
            "Business Impact\n"
            "- Unknown.\n\n"
            "Recommended Actions\n"
            "- Provide TASK and rerun the agent."
        )
        return

    topic = topic_from_task(task)
    results = fetch_latest(topic)
    items = number_items(results)
    failures = [f"{result['name']} failed: {result['error']}" for result in results if result.get("error")]
    brief = groq_brief(task, topic, items, failures) or fallback_brief(task, topic, items, failures)
    print(brief)


if __name__ == "__main__":
    main()
