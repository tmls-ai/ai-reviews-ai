"""Second solvers. They read the rendered task text only, never the generators."""
from . import arrange, assignment, count, paths, routing, schedule, selection
from .reader import read

SOLVERS = {
    "selection": selection.solve,
    "assignment": assignment.solve,
    "routing": routing.solve,
    "schedule": schedule.solve,
    "arrange": arrange.solve,
    "paths": paths.solve,
    "count": count.solve,
}


def solve(task_text):
    """The answer of a rendered task, as an integer."""
    family, fields, tables = read(task_text)
    if family not in SOLVERS:
        raise ValueError(f"unknown task type {family!r}")
    return SOLVERS[family](fields, tables)
