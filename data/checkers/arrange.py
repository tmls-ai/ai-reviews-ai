"""Arrange: the people are given their seats one at a time, P01 first.

A person is tried in every free seat. A seat is kept when it is not ruled out
for the person, when it fits every row that links the person to somebody
seated before, and when everybody still without a seat is left with a free
seat that fits their own rows to the people seated so far. The search goes on
after the first full seating, so a second seating is found if there is one.
"""
from .reader import label, number, row

LEFT, RIGHT, NEXT, APART, EXACT, SEAT = "left", "right", "next", "apart", "exact", "seat"

# the words of each kind of row, None where a name or a number stands
SHAPES = [
    (LEFT, [None, "is", "left", "of", None]),
    (NEXT, [None, "is", "next", "to", None]),
    (APART, [None, "is", "not", "next", "to", None]),
    (SEAT, [None, "is", "not", "in", "seat", None]),
    (EXACT, [None, "is", "exactly", None, "seats", "from", None]),
]

# the kinds of row that each constraint class takes out
CLASSES = {"order": (LEFT,), "distance": (NEXT, APART, EXACT), "position": (SEAT,)}

ANSWER = ["one", "integer,", "100", "times", "the", "seat", "number", "of", None,
          "plus", "the", "seat", "number", "of", None]


def read_row(words, people):
    """A row as (kind, person, other person or seat, distance)."""
    for kind, shape in SHAPES:
        if len(words) == len(shape) and all(
            fixed in (None, word) for word, fixed in zip(words, shape)
        ):
            break
    else:
        raise ValueError(f"bad row in Rules: {' '.join(words)!r}")
    free = [word for word, fixed in zip(words, shape) if fixed is None]
    x = label(free[0], "P")
    y = number(free[1]) if kind == SEAT else label(free[-1], "P")
    d = number(free[1]) if kind == EXACT else 1
    good = 1 <= x <= people and 1 <= y <= people
    if kind != SEAT and x == y:
        good = False
    if kind == EXACT and not 2 <= d <= people - 1:
        good = False
    if not good:
        raise ValueError(f"bad row in Rules: {' '.join(words)!r}")
    if kind in (NEXT, APART, EXACT) and x > y:
        # these rows say the same with the two names swapped
        x, y = y, x
    return kind, x, y, d


def parse(fields, tables):
    """Return (number of people, rows, the two people of the answer line)."""
    people = number(fields["People"])
    rows = []
    for words in tables["Rules"]:
        found = read_row(words, people)
        if found in rows:
            raise ValueError(f"row appears twice: {' '.join(words)!r}")
        rows.append(found)
    text = fields["Answer"]
    if not text.endswith("."):
        raise ValueError("the answer line does not end with a full stop")
    words = row(text[:-1].split(), ANSWER, "Answer")
    a, b = label(words[8], "P"), label(words[14], "P")
    if a == b or not 1 <= a <= people or not 1 <= b <= people:
        raise ValueError("the answer line does not name two of the people")
    return people, rows, (a, b)


def without(rows, name):
    """The rows with one constraint class taken out."""
    return [found for found in rows if found[0] not in CLASSES[name]]


def seatings(people, rows, fixed=None, limit=2):
    """Up to `limit` seatings that follow the rows, each as {person: seat}.

    fixed holds people who have their seat before the search starts.
    """
    everyone = range(1, people + 1)
    banned = {person: set() for person in everyone}
    links = {person: [] for person in everyone}   # (kind, other person, distance)
    for kind, x, y, d in rows:
        if kind == SEAT:
            banned[x].add(y)
        elif kind == LEFT:
            links[x].append((LEFT, y, d))
            links[y].append((RIGHT, x, d))
        else:
            links[x].append((kind, y, d))
            links[y].append((kind, x, d))
    seat = {}
    taken = set()
    found = []

    def fits(person, s):
        if s in taken or s in banned[person]:
            return False
        for kind, other, d in links[person]:
            if other not in seat:
                continue
            gap = s - seat[other]
            if kind == LEFT:
                good = gap < 0
            elif kind == RIGHT:
                good = gap > 0
            elif kind == APART:
                good = abs(gap) >= 2
            else:
                good = abs(gap) == d
            if not good:
                return False
        return True

    def rest_can_sit():
        return all(any(fits(person, s) for s in everyone)
                   for person in everyone if person not in seat)

    def place(person):
        while person in seat:
            person += 1
        if person > people:
            found.append(dict(seat))
            return
        for s in everyone:
            if not fits(person, s):
                continue
            seat[person] = s
            taken.add(s)
            if rest_can_sit():
                place(person + 1)
            del seat[person]
            taken.remove(s)
            if len(found) >= limit:
                return

    for person, s in sorted((fixed or {}).items()):
        if not fits(person, s):
            return []
        seat[person] = s
        taken.add(s)
    if rest_can_sit():
        place(1)
    return found


def first_seating(people, rows):
    """The seating with the lowest person number in seat 1, among those the
    lowest in seat 2, and so on. The seats are settled one by one: a person
    stays in a seat when some full seating keeps everybody settled so far."""
    fixed = {}
    for s in range(1, people + 1):
        for person in range(1, people + 1):
            if person in fixed:
                continue
            fixed[person] = s
            if seatings(people, rows, fixed, limit=1):
                break
            del fixed[person]
        else:
            raise ValueError("no seating follows the rows")
    return fixed


def solve(fields, tables):
    people, rows, (a, b) = parse(fields, tables)
    found = seatings(people, rows)
    if not found:
        raise ValueError("no seating follows the rows")
    if len(found) > 1:
        raise ValueError("more than one seating follows the rows")
    return 100 * found[0][a] + found[0][b]
