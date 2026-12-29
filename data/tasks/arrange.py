"""Arrange: the one seating of people in a row that follows rules on order, distance and seats."""
from .common import blocks, check_range, label, layout, number_of

CLASSES = ("order", "distance", "position")
CLASS_OF = {"left": "order", "next": "distance", "apart": "distance", "gap": "distance",
            "seat": "position"}
MIX = (("left", 2), ("next", 1), ("apart", 2), ("gap", 1), ("seat", 2))
WORDS = {"left": "left of", "next": "next to", "apart": "not next to"}
ATTEMPTS = 60

RULES_A = [
    "The people P01, P02, and so on sit in a row of seats. There are as many seats as people, the seats are numbered 1, 2, 3, ... from left to right, and each seat holds one person.",
    '"X is left of Y" means that the seat number of X is smaller than the seat number of Y; they need not be neighbours.',
    '"X is next to Y" means that the seat numbers of X and Y differ by exactly 1.',
    '"X is not next to Y" means that the seat numbers of X and Y differ by 2 or more.',
    '"X is not in seat k" means that the seat number of X is not k.',
    '"X is exactly d seats from Y" means that the seat numbers of X and Y differ by exactly d; either of them may be the one further left.',
    "Exactly one seating follows all the rules below. Find it.",
]
RULES_B = [
    "A row has as many seats as there are people, and every seat is taken by exactly one of the people P01, P02, and so on. Seat 1 is at the left end and the seat numbers go up by one towards the right.",
    'A line "X is left of Y" says that X has a lower seat number than Y; other people may sit between them.',
    'A line "X is next to Y" says that X and Y sit in neighbouring seats, so their seat numbers are 1 apart.',
    'A line "X is not next to Y" says that X and Y do not sit in neighbouring seats, so their seat numbers are at least 2 apart.',
    'A line "X is not in seat k" says that X sits in some seat other than seat k.',
    'A line "X is exactly d seats from Y" says that the seat numbers of X and Y are d apart, with X on either side of Y.',
    "The lines below are all true of one seating and of no other. Work that seating out.",
]


def settings(knobs):
    out = {"people": knobs["people"]}
    check_range("people", out["people"], 4, 12)
    return out


# A rule is [x, y, "left"], [x, y, "next"], [x, y, "apart"], [x, y, "gap", d] or
# [x, k, "seat"]; x and y are people, with x < y in the three kinds that read the same
# both ways round.

def seatings(inst, drop=(), limit=1):
    """Up to limit seatings that follow the rules, found by filling seats from left to right.

    People are tried in label order, so the seatings come in the order of their seat
    sequences compared label by label from seat 1.
    """
    n = inst["people"]
    before = [[] for _ in range(n + 1)]      # before[p]: people who sit left of p
    exact = [[] for _ in range(n + 1)]       # exact[p]: (other person, distance in seats)
    apart = [set() for _ in range(n + 1)]
    barred = [set() for _ in range(n + 1)]   # barred[p]: seats p does not sit in
    for rule in inst["rules"]:
        x, y, kind = rule[:3]
        if CLASS_OF[kind] in drop:
            continue
        if kind == "left":
            before[y].append(x)
        elif kind == "apart":
            apart[x].add(y)
            apart[y].add(x)
        elif kind == "seat":
            barred[x].add(y)
        else:
            d = 1 if kind == "next" else rule[3]
            exact[x].append((y, d))
            exact[y].append((x, d))
    seat = [0] * (n + 1)      # seat[p], 0 while p has no seat
    row = [0] * (n + 1)       # row[s]: the person in seat s
    due = [0] * (n + 1)       # due[p]: the seat an exact distance to a seated person leaves p
    owner = [0] * (n + 1)     # owner[s]: the person due in seat s
    found = []
    # States (who has a seat, the person seated last, who is due where) found to lead to
    # no seating. Without this list the search can repeat one dead end very many times.
    dead = set()

    def fill(s, seated):
        if s > n:
            found.append(row[1:])
            return
        state = (seated, row[s - 1], tuple(owner[s:]))
        if state in dead:
            return
        count = len(found)
        for p in ([owner[s]] if owner[s] else range(1, n + 1)):
            if seat[p] or due[p] not in (0, s) or s in barred[p] or row[s - 1] in apart[p]:
                continue
            if not all(seat[x] for x in before[p]):
                continue
            # Everybody at an exact distance from p who has no seat yet sits to the right.
            claimed = []
            for q, d in exact[p]:
                if seat[q]:
                    continue
                t = s + d
                if t > n or owner[t] not in (0, q) or due[q] not in (0, t):
                    break
                if not due[q]:
                    due[q], owner[t] = t, q
                    claimed.append(q)
            else:
                seat[p], row[s] = s, p
                fill(s + 1, seated | 1 << p)
                seat[p] = 0
            for q in claimed:
                owner[due[q]] = 0
                due[q] = 0
            if len(found) >= limit:
                return
        if len(found) == count:
            dead.add(state)

    fill(1, 0)
    return found


def value(row, ask):
    """The answer read from a seating given from seat 1 on."""
    return 100 * (row.index(ask[0]) + 1) + row.index(ask[1]) + 1


def solve(inst, drop=()):
    """The answer and the first seating from seat 1 to seat n; None if no seating follows."""
    found = seatings(inst, drop)
    if not found:
        return None
    return value(found[0], inst["ask"]), found[0]


def draw_rule(rng, row, kind):
    """A drawn rule of one kind that is true of the seating row (seat 1 first)."""
    n = len(row)
    if kind == "seat":
        s = rng.between(1, n)
        return [row[s - 1], rng.choice([t for t in range(1, n + 1) if t != s]), "seat"]
    if kind == "next":
        a = rng.between(1, n - 1)
        b = a + 1
    else:
        least = 1 if kind == "left" else 2
        while True:
            a, b = sorted((rng.between(1, n), rng.between(1, n)))
            if b - a >= least:
                break
    if kind == "left":
        return [row[a - 1], row[b - 1], "left"]
    return sorted((row[a - 1], row[b - 1])) + ([kind, b - a] if kind == "gap" else [kind])


def one_seating(n, rules):
    return len(seatings({"people": n, "rules": rules}, limit=2)) == 1


def draw_rules(rng, row):
    """True rules drawn until one seating is left, then thinned so that each is needed."""
    n = len(row)
    rules = []
    seat_lines = 0
    while not rules or not one_seating(n, rules):
        rule = None
        # At most a third of the lines drawn are "not in seat" lines.
        while rule is None or rule in rules or (
                rule[2] == "seat" and 3 * (seat_lines + 1) > len(rules) + 1):
            rule = draw_rule(rng, row, rng.weighted(MIX))
        rules.append(rule)
        seat_lines += rule[2] == "seat"
    for rule in rng.shuffled(rules):
        rest = [r for r in rules if r != rule]
        if one_seating(n, rest):
            rules = rest
    return sorted(rules)


def generate(rng, knobs):
    """Returns the instance, its answer, no tempting answer and the ablations."""
    n = settings(knobs)["people"]
    best = None
    for _ in range(ATTEMPTS):
        row = rng.shuffled(range(1, n + 1))      # the hidden seating, seat 1 first
        inst = {"people": n, "rules": draw_rules(rng, row), "ask": None}
        firsts = {c: seatings(inst, (c,))[0] for c in CLASSES}

        def active(ask):
            return sum(value(firsts[c], ask) != value(row, ask) for c in CLASSES)

        # The two people asked for: the first drawn pair that the most classes move.
        pairs = rng.shuffled([[a, b] for a in range(1, n + 1) for b in range(1, n + 1) if a != b])
        inst["ask"] = max(pairs, key=active)
        seat_lines = sum(rule[2] == "seat" for rule in inst["rules"])
        # Wanted: each class changes the answer and at most a third of the lines name a seat.
        good = active(inst["ask"]) + (3 * seat_lines <= len(inst["rules"]))
        if best is None or good > best[0]:
            parts = {c: value(firsts[c], inst["ask"]) for c in CLASSES}
            best = (good, inst, value(row, inst["ask"]), parts)
        if good == len(CLASSES) + 1:
            break
    return best[1], best[2], None, best[3]


def render(inst, rng=None):
    """The task text; with rng, the second rendering."""
    rows = []
    for rule in inst["rules"]:
        x, y, kind = rule[:3]
        if kind == "seat":
            rows.append(f"{label('P', x)} is not in seat {y}")
            continue
        if rng and kind != "left" and rng.below(2):
            x, y = y, x
        words = WORDS.get(kind) or f"exactly {rule[3]} seats from"
        rows.append(f"{label('P', x)} is {words} {label('P', y)}")
    if rng:
        rows = rng.reordered(rows)
    a, b = inst["ask"]
    answer = f"100 times the seat number of {label('P', a)} plus the seat number of {label('P', b)}"
    return layout("arrange", RULES_B if rng else RULES_A, [("People", inst["people"])],
                  [("Rules", rows)], answer)


def parse(text):
    """The instance described by either rendering."""
    b = blocks(text)
    rules = []
    for row in b["Rules"]:
        cells = row.split()
        x, last = number_of(cells[0]), number_of(cells[-1])
        words = " ".join(cells[2:-1])
        if words == "not in seat":
            rules.append([x, last, "seat"])
        elif words == "left of":
            rules.append([x, last, "left"])
        elif words == "next to":
            rules.append(sorted((x, last)) + ["next"])
        elif words == "not next to":
            rules.append(sorted((x, last)) + ["apart"])
        else:
            rules.append(sorted((x, last)) + ["gap", int(cells[3])])
    ask = [number_of(word) for word in b["Answer"].split() if word.startswith("P")]
    return {"people": int(b["People"]), "rules": sorted(rules), "ask": ask}
