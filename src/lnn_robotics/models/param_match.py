"""Match memory-core parameter counts across variants (CLAUDE.md §8.2, §13).

    python -m lnn_robotics.models.param_match --input-size 46 --target-from gru:128
"""

from __future__ import annotations

import argparse

from lnn_robotics.models.memory import build_core, count_params

# Which spec key to search for each memory type, and its search range.
SIZE_KEY = {"gru": "hidden_size", "lstm": "hidden_size", "cfc": "units", "ncp_cfc": "units"}


def match(spec: dict, input_size: int, target: int, lo: int = 8, hi: int = 1024, tol: float = 0.05) -> tuple[dict, int]:
    """Return (spec with the size key set, param count) closest to ``target``. Raises if outside ``tol``."""
    key = SIZE_KEY[spec["type"]]
    best = None
    for size in range(lo, hi + 1):
        s = dict(spec, **{key: size})
        if spec["type"] == "ncp_cfc" and size <= s.get("motor_neurons", 0) + 2:
            continue
        try:
            n = count_params(build_core(s, input_size))
        except (ValueError, AssertionError):
            continue
        if best is None or abs(n - target) < abs(best[1] - target):
            best = (s, n)
        if n > target * (1 + tol) and best[1] <= target:
            break
    assert best is not None
    rel = abs(best[1] - target) / target
    if rel > tol:
        raise ValueError(f"could not match {spec} within {tol:.0%} of {target}: best {best[1]} ({rel:.1%})")
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-size", type=int, required=True, help="feature dim INCLUDING the Δt channel")
    ap.add_argument("--target-from", default="gru:128", help="reference 'type:size' defining the target count")
    args = ap.parse_args()
    ref_type, ref_size = args.target_from.split(":")
    ref = {"type": ref_type, SIZE_KEY[ref_type]: int(ref_size)}
    if ref_type in ("gru", "lstm"):
        ref["dt_mode"] = "drop"
    target = count_params(build_core(ref, args.input_size))
    print(f"target = {target} params ({args.target_from})")
    variants = {
        "M2 gru": {"type": "gru", "dt_mode": "drop"},
        "M3 gru+dt": {"type": "gru", "dt_mode": "feature"},
        "M4 lstm+dt": {"type": "lstm", "dt_mode": "feature"},
        "M5 cfc": {"type": "cfc", "dt_mode": "timespan"},
        "M6 ncp_cfc": {"type": "ncp_cfc", "motor_neurons": 32, "dt_mode": "timespan"},
        "M7 cfc_const": {"type": "cfc", "dt_mode": "const"},
    }
    for name, spec in variants.items():
        try:
            s, n = match(spec, args.input_size, target)
            print(f"{name:14s} {SIZE_KEY[spec['type']]}={s[SIZE_KEY[spec['type']]]:4d}  params={n:7d} "
                  f"({(n - target) / target:+.1%})")
        except ValueError as e:
            print(f"{name:14s} FAILED: {e}")


if __name__ == "__main__":
    main()
