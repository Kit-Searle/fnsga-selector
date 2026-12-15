"""Read the original model presets from the installed distribution."""

import csv
from importlib.resources import files
from numbers import Integral, Real


def normalize_sense(value):
    if isinstance(value, str):
        value = value.strip().lower()
        if value in ("max", "maximize", "maximise"):
            return "max"
        if value in ("min", "minimize", "minimise"):
            return "min"
    raise ValueError("sense must be 'max' (maximize) or 'min' (minimize).")


def integer(name, value, minimum):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return int(value)


def fraction(name, value, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be a number between 0 and 1.")
    if positive and value == 0:
        raise ValueError(f"{name} must be positive.")
    return float(value)


def parameters(preset, population_size, generations, options):
    with (
        files("fnsga_selector.presets")
        .joinpath("tuned_parameters.csv")
        .open(encoding="utf-8") as stream
    ):
        rows = {row.pop(""): row for row in csv.DictReader(stream)}
    if preset not in rows:
        raise ValueError(f"Unknown preset {preset!r}. Choose one of {', '.join(rows)}.")
    params = rows[preset]
    for key, value in params.items():
        params[key] = float(value)
    params["population_size"] = integer("population_size", population_size, 2)
    params["generations"] = integer("generations", generations, 1)
    allowed = set(params) - {"population_size", "generations"}
    if options is not None:
        if not isinstance(options, dict) or not options.keys() <= allowed:
            raise ValueError(f"search_options may contain {sorted(allowed)}.")
        for key, value in options.items():
            params[key] = fraction(key, value, positive=key in {"ls_start", "ls_end"})
    if params["ls_start"] > params["ls_end"]:
        raise ValueError("ls_start must be <= ls_end.")
    return params
