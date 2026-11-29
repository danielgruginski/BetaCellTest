"""Provenance tags (SPEC 0), the standing disclaimer (SPEC 1.3) and default prior widths per tag (SPEC 7.7).

Epistemic rule (SPEC 0): no number may be presented as sourced unless its tag says so. Every registry parameter,
catalog effect and acceptance range carries a :class:`Provenance`; loaders reject entries without one.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping

__all__ = [
    "EQUATIONS_VERSION",
    "STANDING_DISCLAIMER",
    "LIMITATIONS",
    "Tag",
    "Provenance",
    "ProvenanceError",
    "DEFAULT_GSD",
    "default_gsd",
]

#: Version string of the model equations (SPEC 4 after the Appendix B.1 changes; "+R1": the transporter balance (R1)
#: is solved to convergence instead of by two fixed-point passes, SPEC 8.4.1). Bump it whenever an equation
#: module changes behaviour; it enters ``betacell.MODEL_VERSION`` and therefore every row key and cache key.
EQUATIONS_VERSION = "spec-1.0+B1+R1"

#: SPEC 1.3 - printed at the top of every report.
STANDING_DISCLAIMER = (
    "Model-generated hypotheses. Gene-to-parameter mappings are assumptions with stated confidence. Margins are in "
    "model units of tolerated insulin resistance and have no validated relation to any clinical index. Absence of a "
    "predicted interaction is not evidence of absence: the screen can only find interactions among mechanisms that "
    "were put in."
)

#: SPEC 11.2 - limitations to print in every report.
LIMITATIONS: tuple[str, ...] = (
    "Not a clinical predictor; margins have no validated relation to any measurable index.",
    "No literature number was checked against a full text; the strongest provenance is author model code.",
    "Only mechanisms that were put in can interact. IAPP amyloid (off), senescence, immune feedback, development, "
    "alpha / delta cells, islet coupling are absent.",
    "Common-variant effects are imposed by calibration to odds ratios; the model does not predict them.",
    "Mouse-calibrated mechanisms are transferred to the human profile with inflated uncertainty, not with evidence.",
    "Time-to-diabetes depends on the assumed demand trajectory and is reported only alongside margins.",
)


class ProvenanceError(ValueError):
    """A provenance block is missing or carries an unknown tag."""


class Tag(str, Enum):
    """Provenance tags of SPEC 0. The value is the spelling used in YAML files."""

    SRC_FILE = "SRC-FILE"          # read in an author-distributed model file (sweep transcription)
    SRC_FILE_PLUS = "SRC-FILE+"    # same, and the spec author re-read the line
    HPO = "HPO"                    # gene -> disease -> inheritance from the HPO release; nothing about mechanism
    SNIPPET = "SNIPPET"            # web-search digest only; weak
    RECALLED = "RECALLED"          # model memory, not verified
    DERIVED = "DERIVED"            # arithmetic from tagged inputs
    RUN_P = "RUN-P"                # produced by a design prototype
    RUN_S = "RUN-S"                # produced by the spec author's check prototype (pre-validation defaults)
    RUN_V = "RUN-V"                # produced by the independent validation prototype (Appendix B)
    CAL = "CAL"                    # free constant; ref = acceptance-test ids allowed to set it
    CALIBRATED = "CALIBRATED"      # changed by the validation prototype; ref = reason / test id
    ASSUMED = "ASSUMED"            # modelling or engineering choice

    @classmethod
    def parse(cls, text: str) -> "Tag":
        """Return the tag spelled ``text`` (exact SPEC spelling, surrounding blanks ignored)."""
        try:
            return cls(str(text).strip())
        except ValueError:
            known = ", ".join(t.value for t in cls)
            raise ProvenanceError(f"unknown provenance tag {text!r}; known tags: {known}") from None

    @property
    def is_free_constant(self) -> bool:
        """True for tags that mark a constant as never literature-derived (CAL, CALIBRATED, ASSUMED)."""
        return self in (Tag.CAL, Tag.CALIBRATED, Tag.ASSUMED)


@dataclass(frozen=True)
class Provenance:
    """One provenance block: ``{tag: CAL, ref: "S12,S13,G09", note: "..."}`` (SPEC 8.2, 6.2).

    ``ref`` names the source: a file / digest for sourced tags, the acceptance-test ids for ``CAL``, the reason for
    ``CALIBRATED``. ``note`` is free text.
    """

    tag: Tag
    ref: str = ""
    note: str = ""

    @classmethod
    def from_obj(cls, obj: Any, *, where: str = "") -> "Provenance":
        """Build from a YAML value: a mapping ``{tag, ref?, note?}`` or a string ``"TAG"`` / ``"TAG: ref"``.

        Raises :class:`ProvenanceError` if the block is missing, has unknown keys or an unknown tag.
        """
        ctx = f" ({where})" if where else ""
        if obj is None:
            raise ProvenanceError(f"missing provenance{ctx}")
        if isinstance(obj, Provenance):
            return obj
        if isinstance(obj, str):
            head, _, rest = obj.partition(":")
            try:
                return cls(Tag.parse(head), rest.strip())
            except ProvenanceError as err:
                raise ProvenanceError(f"{err}{ctx}") from None
        if isinstance(obj, Mapping):
            extra = set(obj) - {"tag", "ref", "note"}
            if extra:
                raise ProvenanceError(f"unknown provenance keys {sorted(extra)}{ctx}")
            if "tag" not in obj or obj["tag"] in (None, ""):
                raise ProvenanceError(f"provenance without a tag{ctx}")
            try:
                tag = Tag.parse(obj["tag"])
            except ProvenanceError as err:
                raise ProvenanceError(f"{err}{ctx}") from None
            return cls(tag, str(obj.get("ref") or ""), str(obj.get("note") or ""))
        raise ProvenanceError(f"provenance must be a mapping or a string, got {type(obj).__name__}{ctx}")

    def to_dict(self) -> dict[str, str]:
        """YAML-ready mapping (empty ``ref`` / ``note`` omitted)."""
        out = {"tag": self.tag.value}
        if self.ref:
            out["ref"] = self.ref
        if self.note:
            out["note"] = self.note
        return out

    def __str__(self) -> str:
        return f"{self.tag.value}: {self.ref}" if self.ref else self.tag.value


#: Geometric standard deviation of the lognormal background prior by tag (SPEC 7.7 item 1). The four values named
#: there are SRC-FILE 1.15, SNIPPET 1.3, RECALLED 1.5, ASSUMED / CAL 1.5; the others are ASSUMED here: SRC-FILE+ as
#: SRC-FILE, CALIBRATED as CAL, DERIVED and RUN-* as SNIPPET. HPO never tags a magnitude and has no entry.
DEFAULT_GSD: dict[Tag, float] = {
    Tag.SRC_FILE: 1.15,
    Tag.SRC_FILE_PLUS: 1.15,
    Tag.SNIPPET: 1.3,
    Tag.DERIVED: 1.3,
    Tag.RUN_P: 1.3,
    Tag.RUN_S: 1.3,
    Tag.RUN_V: 1.3,
    Tag.RECALLED: 1.5,
    Tag.ASSUMED: 1.5,
    Tag.CAL: 1.5,
    Tag.CALIBRATED: 1.5,
}


def default_gsd(tag: Tag) -> float:
    """Default geometric SD of the background prior for ``tag`` (SPEC 7.7); raises for ``HPO``."""
    try:
        return DEFAULT_GSD[tag]
    except KeyError:
        raise ProvenanceError(f"tag {tag.value} does not describe a magnitude and has no default GSD") from None
