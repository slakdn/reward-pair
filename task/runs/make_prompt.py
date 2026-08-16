#!/usr/bin/env python3
"""Print the exact message one agent run is given.

    python make_prompt.py opus5-1
    python make_prompt.py opus5-1 --prompt ../docs/PROMPT-v5.md

The prompt file keeps its own preamble -- who reads it, what is deliberately
left out of it -- above a horizontal rule. Everything below the rule is the
message, with `{WORKDIR}` replaced by the absolute path of the checkout.

Handing the message over is still manual: these runs are agent sessions, not
subprocesses, and this script exists so that the wording is not retyped and
the workdir is not mistyped. What it cannot do is record what the session then
did; `run_manifest.json` carries what is known about that, and says what is
missing.
"""

from __future__ import annotations

import argparse
from pathlib import Path


HERE = Path(__file__).resolve().parent
DEFAULT_PROMPT = HERE.parent / "docs" / "PROMPT-v7.md"
DEFAULT_CANDIDATES = HERE / "candidates-v7"


def message(prompt_file: Path, workdir: Path) -> str:
    """The prompt text, below its preamble, with the workdir filled in."""
    text = prompt_file.read_text(encoding="utf-8")
    marker = "\n---\n"
    if marker in text:
        text = text.split(marker, 1)[1]
    return text.strip().replace("{WORKDIR}", str(workdir)) + "\n"


def main() -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", help="candidate directory name, e.g. opus5-1")
    parser.add_argument("--prompt", type=Path, default=DEFAULT_PROMPT)
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    args = parser.parse_args()

    workdir = (args.candidates / args.name).resolve()
    if not workdir.exists():
        raise SystemExit(
            f"{workdir} does not exist; run setup_candidates_v7.py first"
        )
    print(message(args.prompt.resolve(), workdir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
