"""Prompt templates and code-extraction helpers."""
from __future__ import annotations

import re

SYSTEM = "You are an expert Python programmer. Reply with a single complete Python code block."

FIRST_ATTEMPT = """Complete the following Python function. Return the full function in one ```python code block, no explanation.

{prompt}"""

BASELINE = FIRST_ATTEMPT

# Standard Cascade: the full failed trajectory is forwarded (task + failed code + raw traceback).
STANDARD_ESCALATION = """A previous attempt to solve this task failed.

### Task
{prompt}

### Previous attempt
```python
{failed_code}
```

### Full error traceback
```
{traceback}
```

Write a corrected, complete implementation of the function in one ```python code block."""

# Smart Cascade, step 1: cheap model compresses the failure into a short diagnosis.
SUMMARY = """Code for a task failed. In ONE short sentence, state the most likely root cause and how to fix it. Do not write code.

Error: {error}
Failed code:
```python
{failed_code}
```"""

# Smart Cascade, step 2: expensive model receives only task + compressed diagnosis.
SMART_ESCALATION = """### Task
{prompt}

### Diagnosis of a previous failed attempt
{summary}

Write a correct, complete implementation of the function in one ```python code block."""


_BLOCK = re.compile(r"```(?:python|py)?\s*\n(.*?)(?:```|$)", re.DOTALL)


def extract_code(text: str, prompt: str, entry_point: str) -> str:
    """Pull the code out of a model reply and make sure it defines ``entry_point``.

    If the model returned only a function body (common for small models with
    tight budgets), the original prompt (signature + docstring) is prepended.
    """
    blocks = _BLOCK.findall(text or "")
    code = max(blocks, key=len).strip("\n") if blocks else (text or "").strip("\n")
    if re.search(rf"def\s+{re.escape(entry_point)}\s*\(", code):
        # keep imports/helpers from the prompt that the model may have dropped
        have = {l.strip() for l in code.splitlines()}
        header = "\n".join(l for l in prompt.splitlines()
                           if l.startswith(("import ", "from ")) and l.strip() not in have)
        return f"{header}\n{code}" if header else code
    # body only -> stitch onto the prompt
    body = "\n".join(("    " + l if l.strip() and not l.startswith((" ", "\t")) else l)
                     for l in code.splitlines())
    return prompt + body
