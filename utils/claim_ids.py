"""Read and assign optional manuscript claim IDs used for revision matching."""

from collections import defaultdict
from uuid import uuid4


def read_claim_ids(claims: list) -> tuple[list[str | None], list[str]]:
    """Return usable IDs by position and explain any IDs excluded from matching."""
    ids = [None] * len(claims)
    positions = defaultdict(list)
    warnings = []
    for i, claim in enumerate(claims):
        value = claim.get("claim_id") if isinstance(claim, dict) else None
        if value is None:
            continue
        if (
            not isinstance(value, str)
            or not value.isprintable()
            or not value
            or value != value.strip()
        ):
            warnings.append(
                f"Claim {i + 1} has an invalid claim_id. Use a nonempty printable "
                "string without surrounding whitespace."
            )
            continue
        positions[value].append(i)
    for value, indices in positions.items():
        if len(indices) == 1:
            ids[indices[0]] = value
        else:
            numbers = ", ".join(str(i + 1) for i in indices)
            warnings.append(f"Claims {numbers} share claim_id {value!r}. Assign each a unique ID.")
    return ids, warnings


def assign_claim_ids(paper: dict) -> dict:
    """Return a manuscript copy with a unique ID for each previously unlabelled claim."""
    claims = paper.get("claims")
    if not isinstance(claims, list) or not claims:
        raise ValueError("The manuscript needs at least one registered claim.")
    for number, claim in enumerate(claims, 1):
        if not isinstance(claim, dict):
            raise ValueError(f"Claim {number} must be an object to receive a claim_id.")
    ids, warnings = read_claim_ids(claims)
    if warnings:
        raise ValueError(" ".join(warnings))
    used = set(ids)
    assigned = []
    for claim, value in zip(claims, ids, strict=True):
        if value is None:
            value = str(uuid4())
            while value in used:
                value = str(uuid4())
            used.add(value)
        assigned.append({**claim, "claim_id": value})
    return {**paper, "claims": assigned}
