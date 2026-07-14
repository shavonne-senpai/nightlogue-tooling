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

After all of the above sections, append ONE more block: a fenced code block labeled
```json_inline_findings that contains a JSON array of EVERY still-open or new finding (Critical,
Warning, or Suggestion) that can be pinned to a specific line in the CURRENT diff. Each array item
must have exactly these keys:
- "file": the file path exactly as it appears in the diff
- "line": the line number in the NEW version of the file (integer, the RIGHT/added side of the diff)
- "severity": one of "Critical", "Warning", "Suggestion"
- "comment": a short, specific comment for that exact line (1-3 sentences)

Do NOT include already-resolved items here. Only include findings you're confident about the exact
line number for. If there are none, output an empty array: ```json_inline_findings
[]
```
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

After all of the above sections, on their own, append ONE more block: a fenced code block labeled
```json_inline_findings that contains a JSON array of EVERY Critical, Warning, and Suggestion finding
that can be pinned to a specific line in the diff. Each array item must have exactly these keys:
- "file": the file path exactly as it appears in the diff (e.g. "src/components/FrictionMarquee.tsx")
- "line": the line number in the NEW version of the file (integer, the RIGHT/added side of the diff)
- "severity": one of "Critical", "Warning", "Suggestion"
- "comment": a short, specific comment for that exact line (1-3 sentences)

Only include findings where you are confident about the exact line number from the diff hunks shown.
If a finding is more about the file/PR as a whole and doesn't anchor to one line, leave it OUT of this
array (it should already be covered in the prose sections above). If there are no line-anchorable
findings, output an empty array: ```json_inline_findings
[]
```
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
    """Look through existing PR reviews for the bot's own previous review body.
    Returns the review body text, or None if this is the first run on this PR.
    (Findings now live in PR Reviews, not issue comments, since that's what's
    needed to attach inline comments — the ack/status messages are still plain
    issue comments, which is why we check the Reviews API here instead.)"""
    repo = os.environ["REPO"]
    pr_number = os.environ["PR_NUMBER"]
    token = os.environ["GITHUB_TOKEN"]

    url = f"https://api.github.com/repos/{repo}/pulls/{pr_number}/reviews"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
    }
    resp = requests.get(url, headers=headers, params={"per_page": 100})
    resp.raise_for_status()
    reviews = resp.json()

    # Walk backwards — find the most recent review that looks like one of our own.
    for review in reversed(reviews):
        body = review.get("body", "") or ""
        if "🐰 Claude Code Review" in body:
            return body
    return None


def parse_diff_addable_lines(diff_text):
    """Parse a unified diff and return a dict of {filepath: set(valid_line_numbers)}
    representing lines that GitHub will accept an inline review comment on — i.e.
    lines that appear in the new (RIGHT-side) version within a diff hunk."""
    addable = {}
    current_file = None
    new_line_num = None

    file_header_re = re.compile(r"^\+\+\+ b/(.+)$")
    hunk_header_re = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")

    for raw_line in diff_text.splitlines():
        file_match = file_header_re.match(raw_line)
        if file_match:
            current_file = file_match.group(1)
            addable.setdefault(current_file, set())
            new_line_num = None
            continue

        hunk_match = hunk_header_re.match(raw_line)
        if hunk_match:
            new_line_num = int(hunk_match.group(1))
            continue

        if current_file is None or new_line_num is None:
            continue

        if raw_line.startswith("+"):
            addable[current_file].add(new_line_num)
            new_line_num += 1
        elif raw_line.startswith("-"):
            pass  # removed line — doesn't exist on the RIGHT side, don't advance
        elif raw_line.startswith("\\"):
            pass  # "\ No newline at end of file" marker
        else:
            # context line (unchanged) — still addable and still advances the counter
            addable[current_file].add(new_line_num)
            new_line_num += 1

    return addable


def get_latest_commit_sha():
    """Fetch the PR's current head commit SHA — required by the Reviews API
    when submitting inline comments."""
    repo = os.environ["REPO"]
    pr_number = os.environ["PR_NUMBER"]
    token = os.environ["GITHUB_TOKEN"]

    url = f"https://api.github.com/repos/{repo}/pulls/{pr_number}"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
    }
    resp = requests.get(url, headers=headers)
    resp.raise_for_status()
    return resp.json()["head"]["sha"]


def post_review_with_inline_comments(summary_body, inline_findings, addable_lines):
    """Post a single PR review (event=COMMENT, never approves/requests changes)
    with inline comments for findings that land on valid diff lines. Findings
    that don't validate get folded back into the summary body instead of dropped.

    GitHub rejects the ENTIRE review if even one inline comment points to a line
    outside the diff, so this also retries once with all inline comments dropped
    (folded into the summary instead) if the first attempt 422s — better to post
    a comment-only review than fail silently."""
    repo = os.environ["REPO"]
    pr_number = os.environ["PR_NUMBER"]
    token = os.environ["GITHUB_TOKEN"]

    valid_comments = []
    invalid_findings = []

    for finding in inline_findings:
        path = finding.get("file", "").strip()
        line = finding.get("line")
        severity = finding.get("severity", "Note")
        comment_text = finding.get("comment", "").strip()

        if not path or not comment_text or not isinstance(line, int):
            invalid_findings.append(finding)
            continue

        if path in addable_lines and line in addable_lines[path]:
            emoji = {
                "Critical": "🚨",
                "Warning": "⚠️",
                "Suggestion": "💡",
            }.get(severity, "📝")
            valid_comments.append({
                "path": path,
                "line": line,
                "side": "RIGHT",
                "body": f"{emoji} **{severity}:** {comment_text}",
            })
        else:
            invalid_findings.append(finding)

    def build_fallback_body(base_body, extra_findings):
        if not extra_findings:
            return base_body
        fallback_lines = ["\n<details>\n<summary>📌 Additional findings (couldn't anchor to a diff line)</summary>\n"]
        for finding in extra_findings:
            path = finding.get("file", "unknown file")
            line = finding.get("line", "unknown line")
            severity = finding.get("severity", "Note")
            comment_text = finding.get("comment", "")
            fallback_lines.append(f"- **[{severity}]** `{path}` (line {line}): {comment_text}")
        fallback_lines.append("\n</details>")
        return base_body + "\n" + "\n".join(fallback_lines)

    summary_body = build_fallback_body(summary_body, invalid_findings)

    url = f"https://api.github.com/repos/{repo}/pulls/{pr_number}/reviews"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
    }

    commit_id = get_latest_commit_sha()

    payload = {
        "commit_id": commit_id,
        "body": summary_body,
        "event": "COMMENT",
    }
    if valid_comments:
        payload["comments"] = valid_comments

    resp = requests.post(url, headers=headers, json=payload)

    if resp.status_code == 422 and valid_comments:
        # GitHub rejected the batch (commonly: a line it disagrees is part of
        # the diff, despite our own parsing saying otherwise — hunk numbering
        # edge cases happen). Retry once with ALL inline comments folded into
        # the summary body instead, so the review still posts.
        print(f"Inline comment batch rejected (422): {resp.text[:500]}")
        print("Retrying with all inline findings folded into the summary body instead.")
        summary_body_fallback = build_fallback_body(summary_body, inline_findings)
        retry_payload = {
            "commit_id": commit_id,
            "body": summary_body_fallback,
            "event": "COMMENT",
        }
        resp = requests.post(url, headers=headers, json=retry_payload)

    resp.raise_for_status()
    return resp.json()


def split_summary_and_findings(review_text):
    """Split Claude's raw response into (summary_markdown, inline_findings_list).
    The inline findings come from a trailing ```json_inline_findings fenced block.
    If parsing fails for any reason, falls back to (full text, empty list) so the
    review still posts even if the JSON block is malformed."""
    pattern = r"```json_inline_findings\s*(.*?)\s*```"
    match = re.search(pattern, review_text, re.DOTALL)

    if not match:
        return review_text.strip(), []

    json_str = match.group(1).strip()
    summary_markdown = review_text[:match.start()].strip()

    try:
        import json
        findings = json.loads(json_str)
        if not isinstance(findings, list):
            findings = []
    except Exception as e:
        print(f"Warning: failed to parse inline findings JSON ({e}) — continuing without inline comments.")
        findings = []

    return summary_markdown, findings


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

    response = client.messages.crea