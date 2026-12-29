"""Check p95 for two automatic-dispatch workloads under normal scheduling."""
if __package__:
    from . import width_tails
else:
    import width_tails


# Median p95 of the three v1.0-tail99-confirm matrices, plus the 10% allowance.
TARGETS = (
    (1, 512, "auto", "p95", 4_800 * 110 // 100),
    (64, 128, "auto", "p95", 8_800 * 110 // 100),
)


def report(paths, confirmation=(), *, enforce=False, require_all=False):
    return width_tails.report(paths, confirmation, enforce=enforce, require_all=require_all, targets=TARGETS)


def main(argv=None):
    width_tails.main(argv, targets=TARGETS, description=__doc__)


if __name__ == "__main__":
    main()
