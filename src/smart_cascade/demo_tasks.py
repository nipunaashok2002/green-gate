"""Built-in tasks for the Streamlit demo and the offline simulator.

The use-case is a *budget-aware coding assistant for university programming
labs*: an instructor/student supplies a function spec plus hidden tests, and the
assistant returns verified code while spending as little GPU compute as possible.

``make_mock_backends()`` returns a cheap/expensive pair of ``MockBackend``s with
canned replies for these tasks. They exist so the pipeline, UI and tests can run
without a GPU. They are a simulation, not model results.
"""
from __future__ import annotations

from .backends import MockBackend
from .policies import Task

DEMO_TASKS: dict[str, dict] = {
    "moving_average": {
        "title": "Moving average (time-series lab)",
        "prompt": '''from typing import List


def moving_average(xs: List[float], k: int) -> List[float]:
    """Return the simple moving averages of window size k over xs.
    The result has len(xs) - k + 1 elements. Return [] if k > len(xs) or k <= 0.
    >>> moving_average([1, 2, 3, 4], 2)
    [1.5, 2.5, 3.5]
    """
''',
        "test": '''def check(candidate):
    assert candidate([1, 2, 3, 4], 2) == [1.5, 2.5, 3.5]
    assert candidate([5, 5, 5], 3) == [5.0]
    assert candidate([1, 2], 3) == []
    assert candidate([1, 2, 3], 0) == []
    assert candidate([2, 4, 6, 8, 10], 1) == [2, 4, 6, 8, 10]
''',
        "cheap": '''```python
def moving_average(xs, k):
    if k > len(xs) or k <= 0:
        return []
    return [sum(xs[i:i + k]) / k for i in range(len(xs) - k)]
```''',
        "summary": "Off-by-one: range should be len(xs) - k + 1 so the last window is included.",
        "fixed": '''```python
from typing import List


def moving_average(xs: List[float], k: int) -> List[float]:
    if k <= 0 or k > len(xs):
        return []
    return [sum(xs[i:i + k]) / k for i in range(len(xs) - k + 1)]
```''',
    },
    "is_palindrome": {
        "title": "Palindrome check (string lab)",
        "prompt": '''def is_palindrome(s: str) -> bool:
    """Return True if s is a palindrome considering only alphanumeric characters
    and ignoring case.
    >>> is_palindrome("A man, a plan, a canal: Panama")
    True
    """
''',
        "test": '''def check(candidate):
    assert candidate("A man, a plan, a canal: Panama") is True
    assert candidate("race a car") is False
    assert candidate("") is True
    assert candidate("No 'x' in Nixon") is True
''',
        "cheap": '''```python
def is_palindrome(s):
    cleaned = [c.lower() for c in s if c.isalnum()]
    return cleaned == cleand[::-1]
```''',
        "summary": "NameError from a typo: 'cleand' should be 'cleaned' in the comparison.",
        "fixed": '''```python
def is_palindrome(s: str) -> bool:
    cleaned = [c.lower() for c in s if c.isalnum()]
    return cleaned == cleaned[::-1]
```''',
    },
    "word_frequency": {
        "title": "Word frequency (NLP lab)",
        "prompt": '''from typing import Dict


def word_frequency(text: str) -> Dict[str, int]:
    """Count lowercase word frequencies. Words are split on whitespace and
    leading/trailing punctuation .,!?;: is stripped. Empty tokens are ignored.
    >>> word_frequency("Hi hi, there!")
    {'hi': 2, 'there': 1}
    """
''',
        "test": '''def check(candidate):
    assert candidate("Hi hi, there!") == {"hi": 2, "there": 1}
    assert candidate("") == {}
    assert candidate("a a a b") == {"a": 3, "b": 1}
    assert candidate("Data, data; DATA!") == {"data": 3}
''',
        "cheap": '''```python
def word_frequency(text)
    counts = {}
    for w in text.split():
        w = w.strip(".,!?;:").lower()
        if w:
            counts[w] = counts.get(w, 0) + 1
    return counts
```''',
        "summary": "SyntaxError: the def line is missing its trailing colon; logic is otherwise fine.",
        "fixed": '''```python
from typing import Dict


def word_frequency(text: str) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for w in text.split():
        w = w.strip(".,!?;:").lower()
        if w:
            counts[w] = counts.get(w, 0) + 1
    return counts
```''',
    },
    "second_largest": {
        "title": "Second largest distinct value (arrays lab)",
        "prompt": '''from typing import List, Optional


def second_largest(nums: List[int]) -> Optional[int]:
    """Return the second largest DISTINCT value in nums, or None if it does not exist.
    >>> second_largest([4, 1, 4, 3])
    3
    """
''',
        "test": '''def check(candidate):
    assert candidate([4, 1, 4, 3]) == 3
    assert candidate([7, 7, 7]) is None
    assert candidate([1]) is None
    assert candidate([-2, -5, -1]) == -2
''',
        "cheap": '''```python
def second_largest(nums):
    if len(nums) < 2:
        return None
    return sorted(nums)[-2]
```''',
        "summary": "Duplicates are not removed; use sorted(set(nums)) and return None if fewer than 2.",
        "fixed": '''```python
from typing import List, Optional


def second_largest(nums: List[int]) -> Optional[int]:
    uniq = sorted(set(nums))
    return uniq[-2] if len(uniq) >= 2 else None
```''',
    },
    "running_max": {
        "title": "Running maximum (solved by the cheap model)",
        "prompt": '''from typing import List


def running_max(xs: List[int]) -> List[int]:
    """Return a list where element i is max(xs[:i+1]).
    >>> running_max([1, 3, 2, 5, 4])
    [1, 3, 3, 5, 5]
    """
''',
        "test": '''def check(candidate):
    assert candidate([1, 3, 2, 5, 4]) == [1, 3, 3, 5, 5]
    assert candidate([]) == []
    assert candidate([-1, -2]) == [-1, -1]
''',
        "cheap": '''```python
def running_max(xs):
    out, cur = [], None
    for x in xs:
        cur = x if cur is None or x > cur else cur
        out.append(cur)
    return out
```''',
        "summary": "No failure.",
        "fixed": '''```python
def running_max(xs):
    out, cur = [], None
    for x in xs:
        cur = x if cur is None or x > cur else cur
        out.append(cur)
    return out
```''',
    },
}


def demo_task(key: str) -> Task:
    d = DEMO_TASKS[key]
    return Task(task_id=f"demo/{key}", prompt=d["prompt"], test=d["test"], entry_point=key)


def _which(prompt: str) -> dict | None:
    for k, d in DEMO_TASKS.items():
        if f"def {k}(" in prompt:
            return d
    return None


# Verbose preamble the expensive model tends to produce when fed a raw traceback
_RAMBLE = ("Let me analyse the traceback step by step. The error is raised inside the "
           "candidate function when the hidden check runs. Looking at the previous attempt "
           "line by line, the control flow, the loop bounds, variable names and the return "
           "value all need to be verified against the specification and docstring example. "
           "After reviewing every line, here is the corrected implementation:\n\n")
_SHORT = "Applying the diagnosis:\n\n"


def _cheap_responder(prompt: str, budget: int) -> str:
    d = _which(prompt)
    if d is None:
        return "```python\npass\n```"
    if "In ONE short sentence" in prompt:
        return d["summary"]
    return d["cheap"]


def _expensive_responder(prompt: str, budget: int) -> str:
    d = _which(prompt)
    if d is None:
        return "```python\npass\n```"
    if "Full error traceback" in prompt:            # Standard Cascade escalation
        return _RAMBLE + d["fixed"] + "\n\nThis version fixes the issue shown in the traceback."
    if "Diagnosis of a previous failed attempt" in prompt:  # Smart Cascade escalation
        return _SHORT + d["fixed"]
    return "Here is an implementation:\n\n" + d["fixed"]   # Baseline single pass


def make_mock_backends():
    cheap = MockBackend("mock-qwen2.5-coder-1.5b", 1.5, _cheap_responder, tokens_per_s=45)
    exp = MockBackend("mock-mistral-7b-instruct", 7.0, _expensive_responder, tokens_per_s=18)
    return cheap, exp
