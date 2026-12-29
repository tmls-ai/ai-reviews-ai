"""Splits a rendered task into its family name, field lines and tables."""

TITLE = "Task type: "


def read(text):
    """Return (family, fields, tables).

    fields maps a field name to its text. tables maps a table name to its rows,
    each row a list of words. The rule lines are not read.
    """
    parts = text.split("\n\n")
    first = parts[0].split("\n")[0]
    if not first.startswith(TITLE):
        raise ValueError("the first line is not a task type line")
    family = first[len(TITLE):].strip()
    fields = {}
    tables = {}
    for part in parts[1:]:
        lines = part.split("\n")
        head = lines[0]
        if head.endswith(":"):
            name = head[:-1].split(" (")[0]
            if name in tables:
                raise ValueError(f"table {name!r} appears twice")
            rows = [line.split() for line in lines[1:]]
            if rows == [["none"]]:
                rows = []
            if any(not row for row in rows):
                raise ValueError(f"empty row in table {name!r}")
            tables[name] = rows
        else:
            for line in lines:
                name, colon, value = line.partition(": ")
                if not colon or name in fields:
                    raise ValueError(f"bad field line {line!r}")
                fields[name] = value
    return family, fields, tables


def number(word):
    """A non-negative whole number written in plain digits."""
    if not word.isdigit():
        raise ValueError(f"not a number: {word!r}")
    return int(word)


def label(word, letter):
    """The number in a label such as I07, W12, A3 or #4."""
    if not word.startswith(letter):
        raise ValueError(f"expected a label starting with {letter}: {word!r}")
    return number(word[len(letter):])


def row(words, shape, table):
    """Check that a row has the given number of words and fixed words.

    shape is a list with None for a free word and the text for a fixed word.
    """
    if len(words) != len(shape) or any(
        fixed is not None and fixed != word for word, fixed in zip(words, shape)
    ):
        raise ValueError(f"bad row in {table}: {' '.join(words)!r}")
    return words
