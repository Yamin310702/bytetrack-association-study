"""GT-free two-sided IoU margin filter, used only for EXTRA lost-low recovery."""
import numpy as np


def recovery_mask(overlap, minimum, margin):
    """An edge must beat ALL other IoUs in its row AND column by margin.

    Competitors below the IoU gate still count, avoiding artificial certainty at
    the gate boundary. A missing competitor has IoU zero. None disables filtering.
    No GT, future frames, appearance or learned parameters are used.
    """
    ov = np.asarray(overlap, dtype=float)
    if ov.ndim != 2 or not np.isfinite(ov).all() or np.any((ov < 0) | (ov > 1)):
        raise ValueError('Expected finite IoUs in [0,1]')
    if margin is not None and not 0 < margin <= 1:
        raise ValueError('Margin must be in (0,1] or None')
    allowed = ov >= minimum
    details = []
    for i, j in zip(*np.nonzero(allowed)):
        row_other = max(np.delete(ov[i], j), default=0.)
        col_other = max(np.delete(ov[:, j], i), default=0.)
        row_margin = float(ov[i, j] - row_other)
        col_margin = float(ov[i, j] - col_other)
        passed = margin is None or min(row_margin, col_margin) >= margin
        allowed[i, j] = passed
        details.append(dict(row=int(i), col=int(j), IoU=float(ov[i, j]),
                            row_margin=row_margin, col_margin=col_margin,
                            allowed=bool(passed)))
    return allowed, details
