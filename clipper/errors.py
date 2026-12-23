"""Errors that stop a run on purpose.

This is deliberately separate from the per-stage errors (``IngestError``,
``RenderError``). Those mean "this step broke". ``BriefViolation`` means the
step worked fine and the run must stop anyway, because the output could not be
submitted.

Why that distinction earns its own module
-----------------------------------------
A campaign brief is a contract, and a clip that breaks it is unusable. An early
job was rendered in full and only then found to break its brief: Gemini returned
503 three times, selection silently dropped to the offline heuristic, and the
heuristic has never heard of the brief.

Nothing failed. That is the failure mode this module exists to convert into a
loud stop before any rendering happens.
"""

from __future__ import annotations


class BriefViolation(RuntimeError):
    """The run cannot prove it is following the campaign brief.

    Raised *before* rendering wherever possible, so the cost of being wrong is
    a printed message rather than minutes of GPU time and hundreds of MB.
    """
