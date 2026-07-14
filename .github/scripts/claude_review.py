import os
import sys
import re
import requests
from anthropic import Anthropic

MAX_DIFF_CHARS = 100_000  # keep prompt sane/cheap; truncate huge diffs

RECHECK_SYSTEM_PROMPT = """You are a senior code reviewer for a small indie SaaS team (Nightlogue LLC).
The stack across repos is: TypeScript/JavaScript, React, Supabase (Postgres + Edge Functions + RLS),
and Vite-based frontends. The team is a solo/near-solo developer, so be direct, concrete, and skip
generic praise or filler in the actual findings.

This is a RE-REVIEW. You will be given the PREVIOUS review's full text (with its findings) and the
CURRENT full PR diff (which includes all changes made across the whole PR, not just the newest commit).
Your job is to check whether the previously flagged Critical/Warning/Suggestion items have actually
been addressed in the current diff, and also flag anything NEW that wasn't caught before.

Return your response in EXACTLY this structure. Each section must be wrapped in a collapsible HTML
<details> block (default COLLAPSED — no "open" attribute anywhere), using the literal format shown
below. Leave a blank line after </summary> and before </details> content, since GitHub markdown
requires blank lines around block content inside <details> for it to render correctly.

<details>
<summary>🔍 Estimated Review Effort</summary>

One line: a 1-5 scale (1 = Trivial, 5 = Deep dive) plus a rough time estimate for THIS re-check.

</details>

<details>
<summary>✅ Resolved</summary>

Bullet list of specific items from the previous review that ARE now fixed in the current diff. Be
concrete about what changed. If nothing was resolved, write "Nothing from the previous review has
been addressed yet."

</details>

<details>
<summary>🔂 Still Open</summary>

Bullet list of specific items from the previous review that are NOT yet addressed. For EACH bullet,
prefix it with its original severity tag in brackets: "[Critical]", "[Warning]", or "[Suggestion]" —
e.g. "- [Warning] FrictionMarquee.tsx still lacks onFocus/onBlur handlers." This tagging is required
so blocking vs. non-blocking leftovers can be told apart. If everything Critical/Warning was resolved
but Suggestions remain open, still list those tagged "[Suggestion]" here — don't hide them. If truly
everything (including suggestions) was resolved, write "Everything from the previous review is
resolved. ✅"

</details>

<details>
<summary>🚨 New Critical</summary>

Any NEW critical issues introduced by the latest changes that weren't in the previous review. If
none, write "None found. ✅"

</details>

<details>
<summary>⚠️ New Warnings</summary>

Any NEW warnings introduced by the latest changes that weren't in the previous review. If none,
write "None found. ✅"

</details>

<details>
<summary>🤖 Agent Fix Prompt</summary>

Only include this section's content if "Still Open" or "New Critical" or "New Warnings" have any
real content (this includes lingering "[Suggestion]" items in Still Open — they still belong in
the fix prompt even though they don't block merging).

The prompt MUST open with this exact framing line before anything else:
"Verify each finding against the current code. Fix only still-valid issues, skip the rest with a
brief reason, keep changes minimal, and validate."

Then write a single copy-paste-ready prompt (in a fenced code block) covering everything still
outstanding, organized by severity — Critical first, then Warnings, then Suggestions — specific
enough (file names, line ranges if known) that the agent can act without re-reading the rest of
the review. If everything is resolved and clean, write "Nothing to fix — you're all set! ✨"
instead of a code block.

</details>

<details>
<summary>✅ Verdict</summary>

One short line: either "All clear — proceed with merging! 🎉" (if New Critical and New Warnings are
clean, AND Still Open contains no "[Critical]" or "[Warning]" tagged items — lingering "[Suggestion]"
items alone do NOT block this) or "Hold off — some items still need attention. 🛠️" (if any Critical/
Warning item, old or new, remains unresolved).

</details>

<details>
<summary>🐇 Poem</summary>

A short 4-6 line poem celebrating progress on this PR (or gently noting there's more to do). Keep it
light and fun. Always include it.

</details>

Rules:
- Follow the <details>/<summary> structure EXACTLY as shown above, in order, ALL collapsed by default.
- Be specific: reference file names and line context from the current diff.
- Do not invent issues. Do not mark something resolved unless the diff actually shows the fix.
- No praise paragraphs, no filler, no restating what the PR does outside the poem.
"""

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
user could hand directly to a coding agent (like Claude Code) to address everything flagged above.

The prompt MUST open with this exact framing line before anything else:
"Verify each finding against the current code. Fix only still-valid issues, skip the rest with a
brief reason, keep changes minimal, and validate."

Then organize the findings into clear groups (Critical, Warnings, Suggestions) in priority order.
You MUST explicitly pull in and address items from Critical, Warnings, AND Suggestions — not just
Critical/Warnings. Every single item from every section above must appear somewhere in this prompt,
written specifically enough (file names, line ranges if known, what's wrong, what the fix should
look like) that the agent can act without re-reading the rest of the review. If literally everything
above is clean (Critical, Warnings, AND Suggestions all empty), write "Nothing to fix — you're all
set! ✨" instead of a code block.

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


def get_previous_review():
    """Look through existing PR comments for the bot's own previous review.
    Returns the review body text, or None if this is the first run on this PR."""
    repo = os.environ["REPO"]
    pr_number = os.environ["PR_NUMBER"]
    token = os.environ["GITHUB_TOKEN"]

    url = f"https://api.github.com/repos/{repo}/issues/{pr_number}/comments"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
    }
    resp = requests.get(url, headers=headers, params={"per_page": 100})
    resp.raise_for_status()
    comments = resp.json()

    # Walk backwards — find the most recent comment that looks like one of our
    # own reviews (has our header) and isn't just the "reviewing now" placeholder.
    for comment in reversed(comments):
        body = comment.get("body", "")
        if "🐰 Claude Code Review" in body and "PR received" not in body:
            return body
    return None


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


def run_recheck(diff, truncated, previous_review):
    client = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

    diff_content = diff
    if truncated:
        diff_content = (
            "NOTE: This diff was truncated due to size. Review what's shown.\n\n" + diff
        )

    user_content = (
        f"PREVIOUS REVIEW:\n{previous_review}\n\n"
        f"---\n\nCURRENT FULL PR DIFF:\n{diff_content}"
    )

    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=2500,
        system=RECHECK_SYSTEM_PROMPT,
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


def has_blocking_tag(review_text, section_summary):
    """Check if a section (e.g. 'Still Open') contains any line tagged
    [Critical] or [Warning] — used to ignore lingering [Suggestion]-only leftovers."""
    pattern = rf"<summary>\s*{re.escape(section_summary)}\s*</summary>(.*?)</details>"
    match = re.search(pattern, review_text, re.DOTALL)
    if not match:
        return False
    content = match.group(1)
    return bool(re.search(r"\[critical\]|\[warning\]", content, re.IGNORECASE))


def main():
    diff, truncated = get_diff()

    if not diff.strip():
        post_comment("## 🐰 Claude Code Review\n\nNo diff detected — nothing to review! 🤷‍♀️")
        return

    previous_review = get_previous_review()
    is_recheck = previous_review is not None

    # Step 1: acknowledgment comment
    if is_recheck:
        ack_body = (
            "## 🐰 Claude Code Review\n\n"
            "🔂 New changes detected — checking whether the flagged items are fixed! ✨"
        )
    else:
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
        if is_recheck:
            review_text = run_recheck(diff, truncated, previous_review)
        else:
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

    # Fail the check if there are unresolved critical/warning-severity items.
    # First-review mode uses "🚨 Critical"; recheck mode uses "🚨 New Critical" plus
    # any [Critical]/[Warning]-tagged line still listed under "🔂 Still Open" —
    # lingering [Suggestion]-only leftovers do NOT block the check.
    if is_recheck:
        new_critical_flag = has_real_findings(review_text, "🚨 New Critical")
        still_open_blocking = has_blocking_tag(review_text, "🔂 Still Open")
        if new_critical_flag or still_open_blocking:
            print("Unresolved or new critical/warning issues found — failing check.")
            sys.exit(1)
    else:
        if has_real_findings(review_text, "🚨 Critical"):
            print("Critical issues found — failing check.")
            sys.exit(1)

    print("Review complete. No blocking issues.")


if __name__ == "__main__":
    main()
