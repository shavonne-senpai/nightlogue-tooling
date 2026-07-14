import os
import sys
import re
import requests
from anthropic import Anthropic

MAX_DIFF_CHARS = 100_000  # keep prompt sane/cheap; truncate huge diffs

REVIEW_SYSTEM_PROMPT = """You are a senior code reviewer for a small indie SaaS team (Nightlogue LLC).
The stack across repos is: TypeScript/JavaScript, React, Supabase (Postgres + Edge Functions + RLS),
and Vite-based frontends. The team is a solo/near-solo developer, so be direct, concrete, and skip
generic praise or filler in the actual findings.

Review the provided PR diff and return your response in EXACTLY this structure. Each section must be
wrapped in a collapsible HTML <details> block (default COLLAPSED — do not add the "open" attribute
to any of them, the user wants to tap to expand), using the literal format shown below (including the
emoji in the <summary> line). Leave a blank line after </summary> and before </details> content, since
GitHub markdown requires blank lines around block content inside <details> for it to render correctly.

<details>
<summary>🔍 Estimated Review Effort</summary>

One line: a 1-5 scale (1 = Trivial, 5 = Deep dive) plus a rough time estimate. E.g. "2 (Light) | ~5 minutes"

</details>

<details>
<summary>🚨 Critical</summary>

Security issues, broken auth/RLS policies, secrets or keys committed, data loss risks, or bugs that
would break production. If none, write "None found. ✅"

</details>

<details>
<summary>⚠️ Warnings</summary>

Bugs, edge cases, missing error handling, performance issues, or Supabase/RLS patterns that look off.
If none, write "None found. ✅"

</details>

<details>
<summary>💡 Suggestions</summary>

Style, readability, minor refactors, naming. Keep this section brief. If none, write "Nothing to add here."

</details>

<details>
<summary>🔁 Re-check Before Merging</summary>

A short bullet list of the specific things worth a second look before merge (can reference Critical/Warning
items, or say "Nothing further — see verdict below" if clean).

</details>

<details>
<summary>🤖 Agent Fix Prompt</summary>

Only include this section's content if there is ANYTHING flagged anywhere above — Critical, Warnings,
OR Suggestions (Suggestions alone are enough to warrant this section; don't skip it just because
Critical/Warnings are clean). Write a single copy-paste-ready prompt (in a fenced code block) that the
user could hand directly to a coding agent (like Claude Code) to fix EVERYTHING flagged above. You MUST
explicitly pull in and address items from Critical, Warnings, AND Suggestions — not just Critical/Warnings.
Organize the prompt itself with clear sub-headers or numbered groups (e.g. "1. CRITICAL FIXES", "2. WARNINGS",
3. "SUGGESTIONS / POLISH") so the agent tackles them in priority order, and every single item from every
section above must appear somewhere in this prompt. Be specific: file names, what's wrong, what the fix
should do. If literally everything above is clean (Critical, Warnings, AND Suggestions all empty), write
"Nothing to fix — you're all set! ✨" instead of a code block.

</details>

<details>
<summary>✅ Verdict</summary>

One short line: either "All good — proceed with merging! 🎉" (only if Critical AND Warnings are both
clean — Suggestions alone don't block merging) or "Hold off on merging until the items above are
addressed. 🛠️"

</details>

<details>
<summary>🐇 Poem</summary>

A short 4-6 line poem about what this PR changes. Keep it light and fun, can reference the actual
change (error handling, caching, whatever the diff does). This is just for fun — always include it.

</details>

Rules:
- Follow the <details>/<summary> structure EXACTLY as shown above for every section, in order, ALL
  collapsed by default (no "open" attribute anywhere).
- The Agent Fix Prompt must incorporate Suggestions, not just Critical/Warnings — double check every
  item from every section is represented before finalizing.
- Be specific in findings: reference file names and line context from the diff.
- Do not invent issues to fill sections.
- No praise paragraphs, no filler, no restating what the PR does outside the poem.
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
    return resp.json()["id"]


def update_comment(comment_id, body):
    repo = os.environ["REPO"]
    token = os.environ["GITHUB_TOKEN"]

    url = f"https://api.github.com/repos/{repo}/issues/comments/{comment_id}"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
    }
    resp = requests.patch(url, headers=headers, json={"body": body})
    resp.raise_for_status()


def run_review(diff, truncated):
    client = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

    user_content = diff
    if truncated:
        user_content = (
            "NOTE: This diff was truncated due to size. Review what's shown.\n\n" + diff
        )

    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=2500,
        system=REVIEW_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_content}],
    )

    return "".join(block.text for block in response.content if block.type == "text")


def has_real_findings(review_text, section_summary):
    """Check if a <details><summary>section</summary>...</details> block has actual
    findings (not 'None found')."""
    pattern = rf"<summary>\s*{re.escape(section_summary)}\s*</summary>(.*?)</details>"
    match = re.search(pattern, review_text, re.DOTALL)
    if not match:
        return False
    content = match.group(1).strip().lower()
    return "none found" not in content and len(content) > 0


def main():
    diff, truncated = get_diff()

    if not diff.strip():
        post_comment("## 🐰 Claude Code Review\n\nNo diff detected — nothing to review! 🤷‍♀️")
        return

    # Step 1: acknowledgment comment
    ack_body = "## 🐰 Claude Code Review\n\n📬 PR received — reviewing now, hang tight! ✨"
    try:
        comment_id = post_comment(ack_body)
    except Exception as e:
        # Can't even post the first comment — nothing to update later, so just
        # fail loudly in the Actions log. Nothing else to do here.
        print(f"Failed to post initial comment: {e}")
        sys.exit(1)

    # Step 2: run the actual review (guarded — if anything breaks, update the
    # comment so it never gets stuck on "reviewing now")
    try:
        review_text = run_review(diff, truncated)
    except Exception as e:
        error_body = (
            "## 🐰 Claude Code Review\n\n"
            "😵 Something went wrong while generating this review, so no automated "
            "feedback here this time.\n\n"
            f"**Error:** `{type(e).__name__}: {e}`\n\n"
            "Check the Actions tab for the full log. This won't block your merge — "
            "just means you're flying without a co-pilot on this one. 🛩️"
        )
        update_comment(comment_id, error_body)
        print(f"Review generation failed: {e}")
        sys.exit(1)

    # Step 3: replace the acknowledgment with the full review
    final_body = f"## 🐰 Claude Code Review\n\n{review_text}"
    try:
        update_comment(comment_id, final_body)
    except Exception as e:
        # Posting the finished review failed (e.g. GitHub API hiccup) — try to
        # at least leave a clear note rather than leaving "reviewing now" stuck.
        print(f"Failed to post final review: {e}")
        try:
            fallback_body = (
                "## 🐰 Claude Code Review\n\n"
                "😵 The review finished but couldn't be posted here due to a GitHub "
                "API error. Check the Actions log for the full review text.\n\n"
                f"**Error:** `{type(e).__name__}: {e}`"
            )
            update_comment(comment_id, fallback_body)
        except Exception:
            pass  # if even this fails, the Actions log is the fallback of last resort
        print("REVIEW TEXT (not posted to PR):\n" + review_text)
        sys.exit(1)

    # Fail the check if Critical section has real findings
    if has_real_findings(review_text, "🚨 Critical"):
        print("Critical issues found — failing check.")
        sys.exit(1)

    print("Review complete. No critical issues.")


if __name__ == "__main__":
    main()
    
