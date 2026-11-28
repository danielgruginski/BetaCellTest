"""Genotypes and their text form (SPEC 3.2, 6.3).

``Genotype = {gene: (allele_id | "+", allele_id | "+")}``; ``"+"`` is the reference allele. Text form::

    "GCK:GCK_lof/+ | WFS1:WFS1_lof/WFS1_lof"

One non-reference allele = heterozygous (uses the ``het`` magnitudes of the catalog), the same allele twice =
homozygous (``hom``), two different non-reference alleles = compound heterozygous (both ``het`` effects apply).
A genotype knows nothing about the catalog; :func:`betacell.genes.compose.compose` checks it against one.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Iterable, Iterator

__all__ = ["REF_ALLELE", "REFERENCE_ID", "GenotypeError", "Genotype", "parse_genotype", "is_symbol"]

#: The reference allele in genotype strings.
REF_ALLELE = "+"
#: Canonical id of the reference genotype (no non-reference allele at any gene).
REFERENCE_ID = "wt"

_SYMBOL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]*$")
_REFERENCE_SPELLINGS = frozenset({"", REFERENCE_ID, REF_ALLELE})


class GenotypeError(ValueError):
    """A genotype string or mapping is malformed."""


def is_symbol(text: object) -> bool:
    """True if ``text`` can be a gene name or allele id in a genotype string (letters, digits, ``_ . -``)."""
    return isinstance(text, str) and bool(_SYMBOL_RE.match(text))


def _canonical_pair(gene: str, pair: object) -> tuple[str, str]:
    if isinstance(pair, str) or not isinstance(pair, Iterable):
        raise GenotypeError(f"{gene}: alleles must be a pair (allele | '+', allele | '+'), got {pair!r}")
    alleles = tuple(pair)
    if len(alleles) != 2:
        raise GenotypeError(f"{gene}: a genotype has exactly two alleles per gene, got {len(alleles)}")
    for allele in alleles:
        if allele != REF_ALLELE and not is_symbol(allele):
            raise GenotypeError(f"{gene}: {allele!r} is not an allele id")
    a, b = alleles
    if a == REF_ALLELE or (b != REF_ALLELE and b < a):
        a, b = b, a                                     # non-reference first; two alleles in alphabetical order
    return a, b


class Genotype(Mapping):
    """Immutable, hashable genotype ``{gene: (allele, allele)}`` in canonical form (SPEC 6.3).

    Canonical form: genes carrying only reference alleles are dropped, genes are sorted alphabetically, a
    heterozygous pair is written ``(allele, "+")`` and a compound heterozygous pair in alphabetical order. Two
    genotypes are equal iff their canonical forms are; :attr:`id` is the canonical string of SPEC 3.2.
    """

    __slots__ = ("_loci", "_map", "_id")

    def __init__(self, loci: Mapping[str, Iterable[str]] | Iterable[tuple[str, Iterable[str]]] = ()) -> None:
        items = loci.items() if isinstance(loci, Mapping) else loci
        found: dict[str, tuple[str, str]] = {}
        for gene, pair in items:
            if not is_symbol(gene):
                raise GenotypeError(f"{gene!r} is not a gene name")
            if gene in found:
                raise GenotypeError(f"gene {gene} is listed twice")
            canon = _canonical_pair(gene, pair)
            if canon != (REF_ALLELE, REF_ALLELE):
                found[gene] = canon
        self._loci: tuple[tuple[str, str, str], ...] = tuple((g, *found[g]) for g in sorted(found))
        self._map: dict[str, tuple[str, str]] = {g: (a, b) for g, a, b in self._loci}
        self._id: str = " | ".join(f"{g}:{a}/{b}" for g, a, b in self._loci) or REFERENCE_ID

    # ---- construction helpers
    @classmethod
    def single(cls, gene: str, allele: str, zygosity: str = "het") -> "Genotype":
        """One gene carrying ``allele`` heterozygous (``"het"``) or homozygous (``"hom"``)."""
        if zygosity not in ("het", "hom"):
            raise GenotypeError(f"zygosity must be 'het' or 'hom', got {zygosity!r}")
        return cls({gene: (allele, allele if zygosity == "hom" else REF_ALLELE)})

    def combine(self, *others: "Genotype") -> "Genotype":
        """Union of several genotypes. A gene present in two of them raises (alleles of one gene are mutually
        exclusive in a screen, SPEC 7.1; write a compound heterozygote explicitly)."""
        merged = dict(self._map)
        for other in others:
            for gene, pair in other.items():
                if gene in merged:
                    raise GenotypeError(f"gene {gene} occurs in more than one of the combined genotypes")
                merged[gene] = pair
        return Genotype(merged)

    # ---- mapping protocol
    def __getitem__(self, gene: str) -> tuple[str, str]:
        return self._map[gene]

    def __iter__(self) -> Iterator[str]:
        return iter(self._map)

    def __len__(self) -> int:
        return len(self._loci)

    def __hash__(self) -> int:
        return hash(self._loci)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Genotype):
            return self._loci == other._loci
        return NotImplemented

    def __repr__(self) -> str:
        return f"Genotype({self._id!r})"

    def __str__(self) -> str:
        return self._id

    def __reduce__(self):
        return (Genotype, (self._map,))

    # ---- views
    @property
    def id(self) -> str:
        """Canonical id: ``"GENE:a/b | GENE2:c/+"`` with genes in alphabetical order; ``"wt"`` for the reference."""
        return self._id

    @property
    def loci(self) -> tuple[tuple[str, str, str], ...]:
        """``(gene, allele1, allele2)`` per non-reference gene, in canonical order."""
        return self._loci

    @property
    def genes(self) -> tuple[str, ...]:
        return tuple(g for g, _, _ in self._loci)

    @property
    def alleles(self) -> tuple[str, ...]:
        """Distinct non-reference allele ids, in canonical order."""
        seen: dict[str, None] = {}
        for _, a, b in self._loci:
            for allele in (a, b):
                if allele != REF_ALLELE:
                    seen[allele] = None
        return tuple(seen)

    @property
    def order(self) -> int:
        """Number of genes with a non-reference allele."""
        return len(self._loci)

    @property
    def is_reference(self) -> bool:
        return not self._loci

    def zygosity(self, gene: str) -> str:
        """``"het"``, ``"hom"`` or ``"compound"`` for a gene of the genotype; ``"ref"`` for any other gene."""
        pair = self._map.get(gene)
        if pair is None:
            return "ref"
        a, b = pair
        if b == REF_ALLELE:
            return "het"
        return "hom" if a == b else "compound"


def parse_genotype(text: str) -> Genotype:
    """Parse ``"GCK:GCK_lof/+ | WFS1:WFS1_lof/WFS1_lof"`` (SPEC 3.2). ``""``, ``"wt"`` (any case) and ``"+"`` are
    the reference genotype. Raises :class:`GenotypeError` on malformed input."""
    if isinstance(text, Genotype):
        return text
    if not isinstance(text, str):
        raise GenotypeError(f"a genotype string is required, got {type(text).__name__}")
    stripped = text.strip()
    if stripped.lower() in _REFERENCE_SPELLINGS:
        return Genotype()
    loci: list[tuple[str, tuple[str, ...]]] = []
    for term in stripped.split("|"):
        term = term.strip()
        gene, sep, alleles = term.partition(":")
        if not sep or not gene.strip() or alleles.count("/") != 1:
            raise GenotypeError(f"cannot parse {term!r}: expected 'GENE:allele/allele' ('+' = reference allele)")
        loci.append((gene.strip(), tuple(a.strip() for a in alleles.split("/"))))
    return Genotype(loci)
