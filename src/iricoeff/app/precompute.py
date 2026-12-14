"""Build the global-map cache for the featured periods, so the viewer opens
them instantly (about 10 s each, once).

    python -m iricoeff.app.precompute
"""
import time

from . import core


def main() -> None:
    for p in core.available_featured():
        t = time.time()
        core.global_grid(p)
        print(f"{p.label}: {time.time() - t:.1f} s")
    print(f"cache: {core.paths['cache']}")


if __name__ == "__main__":
    main()
