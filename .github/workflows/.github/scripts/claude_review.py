import os
import sys
import json
import requests
from anthropic import Anthropic

MAX_DIFF_CHARS = 100_000  # keep prompt sane/cheap; truncate huge diffs

REVIEW_SYSTEM_PROMPT = """You are a senior code reviewer for a small indie SaaS team (Nightlogue LLC).
The stack across repos is: TypeScript/JavaScript, React, Supabase (Postgres + Edge Functions + RLS),
and Vite-based frontends. The team is a solo/near-solo developer, so be direct, concrete, and skip
generic praise or filler.

Review the provided PR diff and return findings in exactly this structure:

## Critical
Security issues, broken auth/RLS policies, secrets or keys committed, data loss risks, or bugs that
would break production. If none, write "None found."

## Warnings
Bugs, edge cases, missing error handling, performance issues, or Supabase/RLS patterns that look off.

## Suggestions
Style, readability, minor refactors, naming. Keep this section brief — don't nitpick excessively.

Rules:
- Be specific: reference file names and line context from the diff.
- Do not invent issues to fill sections. Short sections are fine.
- No praise paragraphs, no "great job" filler, no restating what the PR does.
- If the diff is too large/truncated, focus on what's visible and say so once at the top.
"""


def get_diff():
    with open("pr.diff", "r", errors="ignore") as f:
        diff = f.read()
    truncated = False
    if len(diff) > MAX_DIFF_CHARS:
        diff = diff[:MAX_DIFF_CHARS]
        truncated = True
    return diff, truncated


def run_review(diff, truncated):
    client = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

    user_content = diff
    if truncated:
        user_content = (
            "NOTE: This diff was truncated due to size. Review what's shown.\n\n" + diff
        )

    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=2000,
        system=REVIEW_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_content}],
    )

    text = "".join(block.text for block in response.content if block.type == "text")
    return text


def post_comment(body):
    repo = os.environ["REPO"]
    pr_number = os.environ["PR_NUMBER"]
    token = os.environ["GITHUB_TOKEN"]

    url = f"https://api.github.com/repos/{repo}/issues/{pr_number}/comments"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
    }
    resp = requests.post(url, headers=headers, json={"body": body})
    resp.raise_for_status()


def main():
    diff, truncated = get_diff()

    if not diff.strip():
        post_comment("**Claude Code Review**\n\nNo diff detected — nothing to review.")
        return

    review_text = run_review(diff, truncated)

    comment_body = f"## 🤖 Claude Code Review\n\n{review_text}"
    post_comment(comment_body)

    # Fail the check if Critical section has real findings
    critical_section = ""
    if "## Critical" in review_text:
        after = review_text.split("## Critical", 1)[1]
        critical_section = after.split("## Warnings")[0] if "## Warnings" in after else after

    if critical_section and "none found" not in critical_section.lower():
        print("Critical issues found — failing check.")
        sys.exit(1)

    print("Review complete. No critical issues.")


if __name__ == "__main__":
    main()
  
