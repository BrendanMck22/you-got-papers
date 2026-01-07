#!/usr/bin/env python3
import argparse
import sys
import urllib.parse
import urllib.request
from dotenv import load_dotenv
import feedparser

import os
import smtplib
from email.message import EmailMessage


from openai import OpenAI

load_dotenv()  # loads .env into environment variables
EMAIL_ADDRESS = os.getenv("EMAIL_ADDRESS")
EMAIL_PASSWORD = os.getenv("EMAIL_PASSWORD")

SYSTEM_PROMPT = """You convert a user's research intent into a single concise research-database search query.

Rules:
- Output ONLY the query string (no quotes, no punctuation-only lines, no explanations).
- Keep it concise (max ~12 words).
- Prefer key terms, acronyms, and canonical phrasing used in papers.
- If the user compares two things, include both with comparison terms (e.g., "vs", "comparison", "benchmark").
- Avoid filler words like "I want", "learn", "about".
"""

def build_query_from_intent(client: OpenAI, user_intent: str) -> str:
    resp = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_intent.strip()},
        ],
        temperature=0.1,
        max_tokens=50,
    )
    query = (resp.choices[0].message.content or "").strip()
    if not query:
        raise RuntimeError("Model returned an empty query.")
    # Safety: enforce single-line output
    query = query.splitlines()[0].strip()
    return query


def query_arxiv(search_query: str, start: int = 0, max_results: int = 1) -> str:
    # arXiv API expects URL-encoded search_query
    encoded = urllib.parse.quote(search_query)
    url = f"http://export.arxiv.org/api/query?search_query=all:{encoded}&start={start}&max_results={max_results}"
    with urllib.request.urlopen(url) as r:
        return r.read().decode("utf-8")

def get_pdf_url(entry):
    # entry.links is a list of dict-like objects
    return next(
        (l.get("href") for l in entry.get("links", []) if l.get("type") == "application/pdf"),
        None
    )

def main():
    parser = argparse.ArgumentParser(
        description="Turn a natural-language research request into a paper DB query, then fetch results from arXiv."
    )
    parser.add_argument(
        "-q", "--query",
        help='Your research request, e.g. "I want to learn more about LSTM vs RNN in NLP". If omitted, you will be prompted.'
    )
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--max-results", type=int, default=1)
    args = parser.parse_args()

    user_intent = args.query
    if not user_intent:
        user_intent = input("Describe what you want papers about:\n> ").strip()

    if not user_intent:
        print("No query provided.", file=sys.stderr)
        sys.exit(1)

    client = OpenAI()

    # 1) Convert intent -> concise DB query
    recommended_query = build_query_from_intent(client, user_intent)
    print(f"\nRecommended search query:\n{recommended_query}\n")

    # 2) Fetch from arXiv
    xml = query_arxiv(recommended_query, start=args.start, max_results=args.max_results)

    # 3) Print API result (raw XML)
    print("arXiv API response (XML):")
    feed = feedparser.parse(xml)
    if not feed.entries:
        print("No results from arXiv.")
        return

    sections = []

    for i, entry in enumerate(feed.entries, start=1):
        pdf_url = get_pdf_url(entry)

        title = entry.get("title", "").strip()
        authors = ", ".join(a.get("name") for a in entry.get("authors", []) if a.get("name"))
        published = entry.get("published", "")
        summary = " ".join((entry.get("summary", "")).split())
        abs_url = entry.get("link", "")

        sections.append(
            f"{i}. {title}\n"
            f"Authors: {authors}\n"
            f"Published: {published}\n"
            f"Abstract: {abs_url}\n"
            f"PDF: {pdf_url or 'N/A'}\n"
            f"Summary:\n{summary}\n"
        )

    email_body = "\n" + ("-" * 60 + "\n").join(sections)

    msg = EmailMessage()
    msg["From"] = EMAIL_ADDRESS
    msg["To"] = EMAIL_ADDRESS
    msg["Subject"] = f"{len(feed.entries)} Research Papers for: {recommended_query}"

    msg.set_content(email_body)

    # msg.set_content(
    #     f"Title: {title}\n"
    #     f"Authors: {authors}\n"
    #     f"Published: {published}\n\n"
    #     f"Abstract page: {abs_url}\n"
    #     f"PDF: {pdf_url or 'N/A'}\n\n"
    #     f"Summary:\n{summary}\n"
    # )

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
        smtp.login(EMAIL_ADDRESS, EMAIL_PASSWORD)
        smtp.send_message(msg)

    print("Email sent!")


if __name__ == "__main__":
    main()