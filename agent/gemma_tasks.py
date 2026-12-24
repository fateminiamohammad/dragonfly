"""Original synthetic lessons. No user files, web data or model traces."""

import json
from fractions import Fraction
from math import comb
from random import Random

from holdout import CASES, reserved
from runtime import require, sandbox
from worker import digest, patch

# Signature, specification, faulty expression or body, reference, independent examples.
LESSONS = [
    (
        "ceiling(a, b)",
        "Divide integers and round toward positive infinity for nonzero b.",
        "return a // b",
        "return -(-a // b)",
        [([8, 3], 3), ([-8, 3], -2), ([8, -3], -2)],
    ),
    (
        "clamp(x, lo, hi)",
        "Constrain x to the closed interval from lo to hi.",
        "return max(x, hi)",
        "return max(lo, min(x, hi))",
        [([2, 3, 7], 3), ([5, 3, 7], 5), ([12, 3, 7], 7)],
    ),
    (
        "bit_count(n)",
        "Count set bits in a nonnegative integer.",
        "return n.bit_length()",
        "return n.bit_count()",
        [([8], 1), ([0], 0), ([7], 3)],
    ),
    (
        "power_two(n)",
        "Check whether an integer is a positive power of two.",
        "return n % 2 == 0",
        "return n > 0 and (n & (n - 1)) == 0",
        [([1], True), ([0], False), ([6], False), ([16], True)],
    ),
    (
        "sign(x)",
        "Return -1, 0 or 1 according to the sign of x.",
        "return 1 if x >= 0 else -1",
        "return (x > 0) - (x < 0)",
        [([-5], -1), ([0], 0), ([8], 1)],
    ),
    (
        "midpoint(a, b)",
        "Return the arithmetic mean of two numbers without truncation.",
        "return (a + b) // 2",
        "return (a + b) / 2",
        [([2, 3], 2.5), ([-3, 2], -0.5)],
    ),
    (
        "inside(x, y, r)",
        "Test whether a point is inside or on a disk of radius r centered at zero.",
        "return x*x + y*y <= r",
        "return x*x + y*y <= r*r",
        [([3, 4, 5], True), ([2, 3, 3], False), ([0, 0, 0], True)],
    ),
    (
        "triangle(a, b, c)",
        "Test whether three lengths form a nondegenerate triangle.",
        "return a + b > c",
        "x, y, z = sorted((a, b, c))\n    return x > 0 and x + y > z",
        [([10, 1, 1], False), ([3, 4, 5], True), ([1, 1, 2], False)],
    ),
    (
        "positive_root(n)",
        "Return the largest integer k with k squared at most nonnegative n. Avoid floating point.",
        "return round(n ** 0.5)",
        "from math import isqrt\n    return isqrt(n)",
        [([8], 2), ([9], 3), ([0], 0), ([999999999999999999], 999999999)],
    ),
    (
        "choose(n, k)",
        "Count unordered selections of k from n distinct objects for nonnegative integers.",
        "return n ** k",
        "from math import comb\n    return comb(n, k)",
        [([5, 2], 10), ([0, 0], 1), ([3, 4], 0)],
    ),
    (
        "squares(n)",
        "Sum the squares of the first n positive integers in constant time.",
        "return n * n",
        "return n * (n + 1) * (2 * n + 1) // 6",
        [([4], 30), ([0], 0), ([10], 385)],
    ),
    (
        "diagonals(n)",
        "Count the diagonals in a convex polygon with n vertices.",
        "return n * (n - 1) // 2",
        "return n * (n - 3) // 2",
        [([3], 0), ([4], 2), ([8], 20)],
    ),
    (
        "grid_paths(rows, cols)",
        "Count paths from top left to bottom right of a positive grid moving right or down.",
        "return rows * cols",
        "from math import comb\n    return comb(rows + cols - 2, rows - 1)",
        [([2, 2], 2), ([1, 4], 1), ([3, 4], 10)],
    ),
    (
        "fib(n)",
        "Compute Fibonacci number n iteratively for n >= 0 with F(0)=0 and F(1)=1.",
        "return n",
        "a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a",
        [([0], 0), ([1], 1), ([8], 21), ([20], 6765)],
    ),
    (
        "stairs(n)",
        "Count ways to climb n steps taking one or two at once. Count the empty walk.",
        "return 2 ** n",
        "a, b = 1, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a",
        [([0], 1), ([3], 3), ([5], 8)],
    ),
    (
        "decimal_sum(n)",
        "Sum decimal digits ignoring the sign.",
        "return abs(n) % 10",
        "return sum(int(c) for c in str(abs(n)))",
        [([-123], 6), ([100], 1), ([0], 0)],
    ),
    (
        "trailing(n)",
        "Count trailing zeroes of n factorial for a nonnegative integer.",
        "return n // 5",
        "total = 0\n    while n:\n        n //= 5\n        total += n\n    return total",
        [([25], 6), ([0], 0), ([100], 24)],
    ),
    (
        "is_leap(year)",
        "Check leap years using the Gregorian calendar rules.",
        "return year % 4 == 0",
        "return year % 400 == 0 or (year % 4 == 0 and year % 100 != 0)",
        [([1900], False), ([2000], True), ([2024], True), ([2025], False)],
    ),
    (
        "lower_bound(xs, x)",
        "Find the leftmost insertion index for x in a sorted list in logarithmic time.",
        "return len(xs)",
        "from bisect import bisect_left\n    return bisect_left(xs, x)",
        [([[2, 3, 3, 5], 3], 1), ([[], 1], 0), ([[2, 3], 4], 2)],
    ),
    (
        "poly(coeffs, x)",
        "Evaluate polynomial coefficients in descending degree using Horner's rule.",
        "return sum(coeffs)",
        "value = 0\n    for c in coeffs:\n        value = value * x + c\n    return value",
        [([[2, 3, 1], 4], 45), ([[], 0], 0), ([[3, 4], -2], -2)],
    ),
    (
        "dot(a, b)",
        "Compute the dot product of two equal-length numeric vectors.",
        "return sum(a) * sum(b)",
        "return sum(x * y for x, y in zip(a, b))",
        [([[1, 2], [3, 4]], 11), ([[], []], 0), ([[-1, 2], [3, 0]], -3)],
    ),
    (
        "det(a, b, c, d)",
        "Compute the determinant of a two by two matrix in row-major order.",
        "return a*d + b*c",
        "return a*d - b*c",
        [([2, 3, 4, 5], -2), ([1, 0, 0, 1], 1), ([2, 2, 2, 2], 0)],
    ),
    (
        "manhattan(p, q)",
        "Return the Manhattan distance of two equal-dimensional points.",
        "return abs(sum(p) - sum(q))",
        "return sum(abs(a-b) for a, b in zip(p, q))",
        [([[1, 2], [2, 1]], 2), ([[0, 0], [-2, 3]], 5)],
    ),
    (
        "max_gain(prices)",
        "Return the best nonnegative gain from buying then selling once, or zero for no trade.",
        "return max(prices) - min(prices)",
        "best = 0\n    low = float('inf')\n    for p in prices:\n        low = min(low, p)\n        best = max(best, p - low)\n    return best",
        [
            (
                [
                    [8, 1, 5, 2, 9],
                ],
                8,
            ),
            ([[9, 5, 1]], 0),
            ([[]], 0),
        ],
    ),
    (
        "best_sum(xs)",
        "Find the maximum contiguous sum of a nonempty array, including all-negative inputs.",
        "return sum(xs)",
        "end = best = xs[0]\n    for x in xs[1:]:\n        end = max(x, end + x)\n        best = max(best, end)\n    return best",
        [([[-2, 3, -1, 4, -9]], 6), ([[-8, -3]], -3), ([[5]], 5)],
    ),
    (
        "brackets(s)",
        "Check balance of round parentheses, ignoring non-parenthesis characters.",
        "return s.count('(') == s.count(')')",
        "depth = 0\n    for c in s:\n        depth += (c == '(') - (c == ')')\n        if depth < 0:\n            return False\n    return depth == 0",
        [([")("], False), (["(x())"], True), (["("], False), ([""], True)],
    ),
    (
        "change(amount, coins)",
        "Count combinations of unlimited distinct positive coin denominations for a nonnegative amount.",
        "return amount",
        "ways = [1] + [0] * amount\n    for coin in coins:\n        for n in range(coin, amount + 1):\n            ways[n] += ways[n-coin]\n    return ways[amount]",
        [([5, [1, 2, 5]], 4), ([0, [1]], 1), ([3, [2]], 0)],
    ),
    (
        "hamming(x, y)",
        "Count differing bits of nonnegative integers x and y.",
        "return abs(x-y)",
        "return (x ^ y).bit_count()",
        [([7, 8], 4), ([5, 5], 0), ([1, 3], 1)],
    ),
    (
        "span(a, b, step)",
        "Return the number of integers in Python range(a, b, step), with nonzero step.",
        "return abs(b - a)",
        "return len(range(a, b, step))",
        [([1, 8, 2], 4), ([8, 1, -3], 3), ([0, -2, 1], 0)],
    ),
    (
        "project(x, y, dx, dy)",
        "Return the scalar coefficient of projection onto a nonzero direction vector.",
        "return x*dx + y*dy",
        "return (x*dx + y*dy) / (dx*dx + dy*dy)",
        [([3, 4, 0, 2], 2.0), ([1, 1, 1, 1], 1.0), ([-2, 1, 2, 0], -1.0)],
    ),
]

EDIT = "Fix the Python source. Return only JSON with string fields plan, old and new. The old text must occur exactly once in source."
CODE = "Return only a correct Python function without markdown. Preserve the signature and handle boundary cases."
MATH = "Give a concise calculation, then write Final = followed by the exact numeric answer on a new line. Use a reduced fraction for non-integers."


def edit_prompt(instruction, source):
    return json.dumps({"instruction": instruction, "source": source, "preferences": []})


def math_rows():
    rng = Random(312)
    for i in range(10):
        a, b, c, d = (
            rng.randint(7, 58),
            rng.randint(3, 15),
            rng.randint(2, 8),
            rng.randint(11, 37),
        )
        x = (i - 5) * 3 + 1
        yield (
            f"Solve for x given {b}x + {a} = {b * x + a}.",
            f"x = ({b * x + a} - {a}) / {b} = {b * x}/{b}",
            x,
        )
        yield (
            f"Simplify {a}/{b} + {c}/{d}.",
            f"({a * d} + {b * c})/{b * d} = {a * d + b * c}/{b * d}",
            Fraction(a, b) + Fraction(c, d),
        )
        yield (
            f"Evaluate ({a} - {b}) * {c} + {d}.",
            f"{a - b} * {c} + {d} = {(a - b) * c} + {d}",
            (a - b) * c + d,
        )
        yield (
            f"A price of {a * 20} drops by {b * 5} percent. What is the new price?",
            f"{a * 20} * (100 - {b * 5}) / 100 = {a * 20} - {a * b}",
            a * (20 - b),
        )
        yield (
            f"How many ways can you select {c} people from {d} people, ignoring order?",
            f"C({d}, {c}) = {d}! / ({c}! * {d - c}!)",
            comb(d, c),
        )
        yield (
            f"Find the sum of the first {d} terms of the arithmetic sequence starting at {a} with difference {c}.",
            f"Last term = {a} + {d - 1} * {c} = {a + (d - 1) * c}\nSum = {d} * ({a} + {a + (d - 1) * c}) / 2",
            d * (2 * a + (d - 1) * c) // 2,
        )
        yield (
            f"Find the coefficient of x squared in ({b}x + {c})({a}x - {d}).",
            f"({b}x)({a}x) = {b * a}x^2",
            b * a,
        )
        yield (
            f"A box has {a} green and {b} blue balls. Find the probability of drawing two blue balls without replacement.",
            f"{b}/{a + b} * {b - 1}/{a + b - 1} = {b * (b - 1)}/{(a + b) * (a + b - 1)}",
            Fraction(b * (b - 1), (a + b) * (a + b - 1)),
        )
        yield (
            f"Two pumps can fill a tank separately in {d} and {b} hours. How many hours together?",
            f"Rate = 1/{d} + 1/{b} = {b + d}/{b * d}\nTime = {b * d}/{b + d}",
            Fraction(b * d, b + d),
        )
        yield (
            f"Find the derivative of {a}x^3 - {b}x at x = {c}.",
            f"f'(x) = {3 * a}x^2 - {b}\nf'({c}) = {3 * a * c * c} - {b}",
            3 * a * c * c - b,
        )


def training():
    rows = []
    for signature, task, old, new, _ in LESSONS:
        source = f"def {signature}:\n    {old}\n"
        answer = {"plan": task, "old": old, "new": new}
        corrected, _ = patch("solution.py", source, answer)
        require(not reserved(source, corrected, task), "reserved")
        rows.extend(
            [
                (EDIT, edit_prompt(task, source), json.dumps(answer)),
                (CODE, f"Implement {signature}. {task}", corrected),
            ]
        )
    seen = {}
    for question, calculation, result in math_rows():
        answer_text = f"{calculation}\nFinal = {result}"
        require(seen.get(question, answer_text) == answer_text, "ambiguous_label")
        seen[question] = answer_text
    rows.extend((MATH, q, r) for q, r in seen.items())
    return rows


def verify(image):
    # Use a single module per group of independent examples, twice in fresh containers.
    for start in range(0, len(LESSONS), 8):
        solutions = []
        checks = []
        for signature, task, old, new, tests in LESSONS[start : start + 8]:
            name = signature.split("(")[0]
            solutions.append(f"def {signature}:\n    {new}\n")
            checks.extend(
                {"function": name, "args": args, "expected": expected}
                for args, expected in tests
            )
        for _ in range(2):
            require(
                sandbox(image, "\n".join(solutions), checks),
                f"reference_failed_{start}",
            )
    return digest(json.dumps(training(), sort_keys=True))


def evaluation():
    tasks = [
        (c["id"], EDIT, edit_prompt(c["instruction"], c["source"]), c) for c in CASES
    ]
    for name, question, tests in [
        (
            "median",
            "Implement median(values). Return the median of an unsorted nonempty numeric list, averaging the two middle values for even lengths.",
            [([[9, 1, 3, 4]], 3.5), ([[-1]], -1), ([[3, 1, 1]], 1)],
        ),
        (
            "overlap",
            "Implement overlap(a, b, c, d). Return the length of intersection of intervals [a,b] and [c,d]. Return zero for disjoint intervals.",
            [([0, 5, 3, 8], 2), ([3, 5, 6, 8], 0), ([-3, 2, -2, 1], 3)],
        ),
        (
            "windows",
            "Implement windows(xs, k). For k positive return a list of sums of consecutive blocks of k elements with stride one. Return an empty list if k exceeds the length.",
            [
                ([[1, 2, 3, 4], 2], [3, 5, 7]),
                ([[1], 2], []),
                ([[-2, 1, 3], 1], [-2, 1, 3]),
            ],
        ),
        (
            "rotation",
            "Implement rotation(xs, k). Return a list rotated right by k places. Support negative k and empty lists.",
            [([[1, 2, 3], 4], [3, 1, 2]), ([[], -1], []), ([[1, 2, 3], -1], [2, 3, 1])],
        ),
        (
            "runs_of_ones",
            "Implement runs_of_ones(bits). Return length of the longest contiguous run of ones in a list of zeros and ones. Return zero for empty input.",
            [([[1, 1, 0, 1, 1, 1]], 3), ([[]], 0), ([[0, 0]], 0), ([[1]], 1)],
        ),
    ]:
        tasks.append(
            (
                name,
                CODE,
                question,
                {
                    "tests": [
                        {"function": name, "args": args, "expected": result}
                        for args, result in tests
                    ]
                },
            )
        )
    for index, (q, result) in enumerate(
        [
            ("Find the positive solution of 3x^2 + 5x - 12 = 0.", "4/3"),
            ("What is the area of a triangle with sides 13, 14 and 15?", "84"),
            (
                "A sum grows by 20 percent then drops by 25 percent. If the final value is 270, find the initial sum.",
                "300",
            ),
            (
                "A fair die is rolled twice. Find the probability that the sum is at least 10.",
                "1/6",
            ),
            ("Find the sum of the geometric series 3 + 6 + 12 + ... + 768.", "1533"),
            ("Evaluate the definite integral of 3x^2 + 2x from 1 to 4.", "78"),
            ("What is the remainder when 987654 is divided by 37?", "13"),
            ("Two numbers have sum 53 and difference 17. Find their product.", "630"),
            (
                "A train covers 180 km at 60 km/h and returns at 90 km/h. Find its overall average speed in km/h.",
                "72",
            ),
            ("Evaluate (7/12 - 5/18) / (11/15).", "5/12"),
        ]
    ):
        tasks.append((f"math-{index + 1}", MATH, q, result))
    require(
        not {q for _, q, _ in training()}.intersection(q for _, _, q, _ in tasks),
        "overlap",
    )
    return tasks
