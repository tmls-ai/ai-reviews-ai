"""Shared helpers: the random stream, labels and the text layout."""
import hashlib


class Rng:
    """Random numbers from SHA-256 in counter mode, the same in every process."""

    def __init__(self, name):
        self.key = hashlib.sha256(name.encode("utf-8")).digest()
        self.count = 0
        self.pool = []

    def bits64(self):
        if not self.pool:
            block = hashlib.sha256(self.key + self.count.to_bytes(8, "big")).digest()
            self.count += 1
            self.pool = [int.from_bytes(block[i:i + 8], "big") for i in range(0, 32, 8)]
        return self.pool.pop()

    def below(self, n):
        """Uniform whole number in 0..n-1."""
        limit = (1 << 64) - (1 << 64) % n
        while True:
            x = self.bits64()
            if x < limit:
                return x % n

    def between(self, low, high):
        """Uniform whole number in low..high, both included."""
        return low + self.below(high - low + 1)

    def choice(self, seq):
        return seq[self.below(len(seq))]

    def shuffled(self, seq):
        out = list(seq)
        for i in range(len(out) - 1, 0, -1):
            j = self.below(i + 1)
            out[i], out[j] = out[j], out[i]
        return out

    def reordered(self, seq):
        """A shuffle that is not in the order of seq, when seq has two different rows."""
        rows = list(seq)
        out = self.shuffled(rows)
        while out == rows and any(row != rows[0] for row in rows):
            out = self.shuffled(rows)
        return out

    def weighted(self, pairs):
        """Pick a name from (name, weight) pairs."""
        x = self.below(sum(weight for _, weight in pairs))
        for name, weight in pairs:
            if x < weight:
                return name
            x -= weight


def label(letter, number):
    return f"{letter}{number:02d}"


def number_of(label_text):
    """The number in a label such as I07, A2, H13, #4 or '12.'."""
    return int("".join(ch for ch in label_text if ch.isdigit()))


def check_range(name, value, low, high):
    if not isinstance(value, int) or isinstance(value, bool) or not low <= value <= high:
        raise ValueError(f"knob {name}={value!r} is outside {low}..{high}")


def layout(family, rules, fields, tables, answer):
    """Join the parts of a task text. tables is a list of (header, rows)."""
    parts = ["\n".join([f"Task type: {family}"] + list(rules))]
    if fields:
        parts.append("\n".join(f"{name}: {value}" for name, value in fields))
    for header, rows in tables:
        parts.append("\n".join([header + ":"] + (list(rows) or ["none"])))
    parts.append(f"Answer: one integer, {answer}.")
    return "\n\n".join(parts)


def blocks(text):
    """Fields and tables of a task text: {"Budget": "512", "Items": [rows], ...}."""
    out = {}
    for part in text.split("\n\n")[1:]:
        lines = part.split("\n")
        if lines[0].endswith(":"):
            name = lines[0][:-1].split(" (")[0]
            out[name] = [row for row in lines[1:] if row != "none"]
        else:
            for line in lines:
                name, _, value = line.partition(": ")
                out[name] = value
    return out
