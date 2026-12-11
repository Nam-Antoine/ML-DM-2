"""Create the labels wp0..wp6 and one GitHub issue per task of README §5 (T0.1).

Needs the GitHub CLI (`gh auth login` once) and write access to the repo.

    python -m src.create_issues              # dry run: prints what would be created
    python -m src.create_issues --create     # creates the labels and issues
    python -m src.create_issues --create --assignees configs/github_users.csv

The optional CSV has two columns, `member,github_login` (e.g. `Joseph,JoeLEmbrouille`); each
issue is then assigned to its WP owner. Issues whose title already exists are skipped, so the
script can be run again safely.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys

from src.config import ROOT

LABEL_COLORS = ["5319e7", "1d76db", "0e8a16", "fbca04", "d93f0b", "b60205", "006b75"]
WP_RE = re.compile(r"^### (WP(\d)): (.+?) \(owner (\w+)")
TASK_RE = re.compile(r"^- \[[ x]\] \*\*(T\d\.\d+) (.+?)\*\*(.*)$")


def parse_tasks(readme: str) -> list[dict]:
    section = readme.split("## 5. Work packages and tasks", 1)[1].split("\n## 6.", 1)[0]
    tasks, wp, cur = [], None, None
    for line in section.splitlines():
        m = WP_RE.match(line)
        if m:
            wp = {"id": m.group(1), "num": int(m.group(2)), "title": m.group(3), "owner": m.group(4)}
            cur = None
            continue
        m = TASK_RE.match(line)
        if m and wp:
            cur = {"task": m.group(1), "title": m.group(2).rstrip("."), "wp": wp,
                   "body": [m.group(3).strip()]}
            tasks.append(cur)
        elif cur is not None and (line.startswith("  ") or not line.strip()):
            cur["body"].append(line[2:] if line.startswith("  ") else "")
        else:
            cur = None
    return tasks


def gh(*args: str) -> str:
    return subprocess.run(["gh", *args], check=True, capture_output=True, text=True).stdout


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--create", action="store_true", help="really create (default: dry run)")
    ap.add_argument("--assignees", help="CSV member,github_login")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # task titles contain arrows; the Windows console is cp1252

    tasks = parse_tasks((ROOT / "README.md").read_text(encoding="utf-8"))
    logins = {}
    if args.assignees:
        with open(args.assignees, newline="", encoding="utf-8") as f:
            logins = {r["member"]: r["github_login"] for r in csv.DictReader(f)}

    existing = set()
    if args.create:
        for k in range(7):
            subprocess.run(["gh", "label", "create", f"wp{k}", "--color", LABEL_COLORS[k], "--force"],
                           check=True, capture_output=True)
        existing = {i["title"] for i in json.loads(gh("issue", "list", "--state", "all", "--limit", "500",
                                                      "--json", "title"))}

    for t in tasks:
        title = f"{t['task']} {t['title']}"
        body = "\n".join(t["body"]).strip()
        body = (f"**Work package:** {t['wp']['id']} {t['wp']['title']} (owner {t['wp']['owner']})\n\n"
                f"{body}\n\nTick the box in README §5 when the *Done when* condition is met.")
        label = f"wp{t['wp']['num']}"
        owner = logins.get(t["wp"]["owner"])
        if not args.create:
            print(f"[{label}] {title}  -> {owner or t['wp']['owner']}")
            continue
        if title in existing:
            print("skip (exists):", title)
            continue
        cmd = ["issue", "create", "--title", title, "--body", body, "--label", label]
        if owner:
            cmd += ["--assignee", owner]
        print(gh(*cmd).strip())
    print(f"{len(tasks)} tasks" + ("" if args.create else " (dry run, add --create to create them)"))


if __name__ == "__main__":
    main()
