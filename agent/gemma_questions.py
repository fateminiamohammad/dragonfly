"""Independent code tracing probes and distractors for the original math suite."""

from gemma_tasks import MATH, evaluation
from runtime import require

# The correct result always comes first, before counterbalancing answer positions.
TRACES = [
    (
        "alias",
        "a = [[1]] * 3\na[1].append(2)\nreturn sum(map(len, a))",
        ["6", "4", "3", "5"],
    ),
    (
        "closure",
        "f = [lambda: i for i in range(4)]\nreturn sum(fn() for fn in f)",
        ["12", "6", "9", "0"],
    ),
    (
        "negative-slice",
        "return list(range(10))[8:1:-3]",
        ["[8, 5, 2]", "[8, 5]", "[7, 4, 1]", "[]"],
    ),
    ("short-circuit", "return (0 or 7) and (3 or 5)", ["3", "True", "7", "5"]),
    (
        "dictionary",
        "d = {1: 'a', True: 'b', 1.0: 'c'}\nreturn [len(d), d[1]]",
        ["[1, 'c']", "[3, 'a']", "[2, 'b']", "[1, 'a']"],
    ),
    (
        "iterator",
        "it = iter(range(6))\nnext(it)\nreturn sum(a * b for a, b in zip(it, it))",
        ["14", "10", "22", "20"],
    ),
    (
        "floor",
        "return [-17 // 5, -17 % 5]",
        ["[-4, 3]", "[-3, -2]", "[-4, -2]", "[-3, 3]"],
    ),
    (
        "recursion",
        "def g(n):\n    return 1 if n < 2 else n + g(n // 2)\nreturn g(13)",
        ["23", "22", "24", "28"],
    ),
    (
        "finally",
        "x = [2]\ntry:\n    return x\nfinally:\n    x += [4]",
        ["[2, 4]", "[2]", "[4]", "None"],
    ),
    (
        "heap",
        "import heapq\nh = [2, 5, 3]\nx = heapq.heappushpop(h, 1)\nreturn x + h[0]",
        ["3", "4", "2", "6"],
    ),
]
DISTRACTORS = [
    ["3/4", "3", "2/3"],
    ["90", "72", "91"],
    ["285", "324", "288"],
    ["1/12", "1/4", "5/36"],
    ["1536", "1023", "1530"],
    ["80", "72", "66"],
    ["17", "12", "23"],
    ["648", "595", "612"],
    ["75", "70", "80"],
    ["1/3", "11/36", "5/11"],
]


def questions():
    cases = []
    for name, body, options in TRACES:
        source = "def probe():\n    " + body.replace("\n", "\n    ") + "\n"
        cases.append(
            (name, "code", "What does probe() return in Python 3?\n" + source, options)
        )
    math = [case for case in evaluation() if case[1] == MATH]
    for (name, _, q, result), other in zip(math, DISTRACTORS, strict=True):
        cases.append((name, "math", q, [result, *other]))
    require(len({c[0] for c in cases}) == len(cases), "duplicate_case")
    return cases
