"""Deterministic Countdown-4 RLVR task with <0.1 ms safe AST verifier."""

from __future__ import annotations

import ast
import operator
import random
import re
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction

_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


@dataclass(frozen=True)
class CountdownPuzzle:
    """One solvable 4-number Countdown puzzle."""

    puzzle_id: int
    numbers: tuple[int, int, int, int]
    target: int
    solution: str


@dataclass(frozen=True)
class CountdownResult:
    """Structured verification output for one model completion."""

    reward: float
    exact_match: bool
    valid_format: bool
    reason: str


def format_countdown_prompt(puzzle: CountdownPuzzle) -> str:
    """Format a concise Countdown-4 prompt expecting <answer>expr</answer>."""
    nums = ", ".join(str(n) for n in puzzle.numbers)
    return (
        f"Using each of the numbers [{nums}] exactly once with +, -, *, / and "
        f"parentheses, write an expression that equals {puzzle.target}.\n"
        f"Put only the final arithmetic expression inside <answer>...</answer>."
    )


def generate_countdown_split(
    split: str,
    count: int,
    seed: int = 0,
) -> list[CountdownPuzzle]:
    """Generate disjoint deterministic train or val Countdown-4 puzzles."""
    offset = 0 if split == "train" else 100_000
    rng = random.Random(seed * 1_000_003 + offset)
    puzzles: list[CountdownPuzzle] = []
    seen: set[tuple[tuple[int, ...], int]] = set()
    while len(puzzles) < count:
        puzzle = _sample_solvable_puzzle(len(puzzles), rng)
        key = (tuple(sorted(puzzle.numbers)), puzzle.target)
        if key in seen:
            continue
        seen.add(key)
        puzzles.append(puzzle)
    return puzzles


def _sample_solvable_puzzle(puzzle_id: int, rng: random.Random) -> CountdownPuzzle:
    """Construct a guaranteed-solvable 4-number puzzle by forward combination."""
    while True:
        nums = [rng.randint(1, 25) for _ in range(4)]
        items = [(Fraction(n), str(n)) for n in nums]
        result = _reduce_randomly(items, rng)
        if result is None:
            continue
        val, expr = result
        if val.denominator == 1 and 10 <= int(val) <= 100:
            return CountdownPuzzle(puzzle_id, tuple(nums), int(val), expr)


def _reduce_randomly(
    items: list[tuple[Fraction, str]], rng: random.Random
) -> tuple[Fraction, str] | None:
    """Randomly combine 4 terms into 1 expression using +, -, *, exact /."""
    pool = list(items)
    while len(pool) > 1:
        i, j = rng.sample(range(len(pool)), 2)
        if i > j:
            i, j = j, i
        v2, e2 = pool.pop(j)
        v1, e1 = pool.pop(i)
        combined = _apply_random_op(v1, e1, v2, e2, rng)
        if combined is None:
            return None
        pool.append(combined)
    return pool[0]


def _apply_random_op(
    v1: Fraction, e1: str, v2: Fraction, e2: str, rng: random.Random
) -> tuple[Fraction, str] | None:
    """Combine two values with a random valid arithmetic operator."""
    op = rng.choice(("+", "-", "*", "/"))
    if op == "+":
        return v1 + v2, f"({e1} + {e2})"
    if op == "-":
        if v1 < v2:
            v1, e1, v2, e2 = v2, e2, v1, e1
        return v1 - v2, f"({e1} - {e2})"
    if op == "*":
        return v1 * v2, f"({e1} * {e2})"
    if v2 == 0 or (v1 / v2).denominator != 1:
        return None
    return v1 / v2, f"({e1} / {e2})"


def verify_countdown(
    response: str,
    puzzle: CountdownPuzzle,
    format_bonus: float = 0.1,
) -> CountdownResult:
    """Deterministically verify a Countdown-4 response in <0.1 ms (no eval)."""
    matches = _ANSWER_RE.findall(response)
    if not matches:
        return CountdownResult(0.0, False, False, "missing_answer_tag")
    expr = matches[-1].strip()
    if not expr or len(expr) > 128:
        return CountdownResult(0.0, False, False, "empty_or_too_long")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return CountdownResult(0.0, False, False, "syntax_error")
    used: list[int] = []
    val = _eval_ast(tree.body, used)
    if val is None:
        return CountdownResult(0.0, False, False, "invalid_operation")
    if Counter(used) != Counter(puzzle.numbers):
        return CountdownResult(format_bonus, False, True, "wrong_numbers")
    if val == Fraction(puzzle.target):
        return CountdownResult(1.0, True, True, "exact")
    return CountdownResult(format_bonus, False, True, "wrong_value")


def _eval_ast(node: ast.AST, used: list[int]) -> Fraction | None:
    """Evaluate restricted arithmetic AST using exact Fractions."""
    if isinstance(node, ast.Constant) and type(node.value) is int and node.value >= 0:
        used.append(node.value)
        return Fraction(node.value)
    if not isinstance(node, ast.BinOp) or type(node.op) not in _BIN_OPS:
        return None
    left = _eval_ast(node.left, used)
    right = _eval_ast(node.right, used)
    if left is None or right is None:
        return None
    if isinstance(node.op, ast.Div) and right == 0:
        return None
    return _BIN_OPS[type(node.op)](left, right)
