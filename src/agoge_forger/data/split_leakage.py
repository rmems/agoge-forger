"""Track ownership of split identities during materialization and release verification."""

from __future__ import annotations

from dataclasses import dataclass, field

from .split_schema import LeakageAudit, SplitMember, SplitName


@dataclass
class LeakageAuditBuilder:
    """Incrementally compute the canonical deterministic leakage audit."""

    owners: dict[str, dict[str, SplitName]] = field(
        default_factory=lambda: {
            "content": {},
            "canonical": {},
            "coordinate": {},
            "lineage": {},
            "group": {},
        }
    )
    collisions: dict[str, set[str]] = field(
        default_factory=lambda: {
            "content": set(),
            "canonical": set(),
            "coordinate": set(),
            "lineage": set(),
            "group": set(),
        }
    )

    def observe(self, split: SplitName, member: SplitMember) -> None:
        values = {
            "content": member.content_sha256,
            "canonical": member.canonical_id,
            "coordinate": member.source_coordinate,
            "lineage": member.lineage_id,
            "group": member.group_id,
        }
        for kind, value in values.items():
            if value is None:
                continue
            previous = self.owners[kind].setdefault(value, split)
            if previous != split:
                self.collisions[kind].add(value)

    def result(self) -> LeakageAudit:
        counts = {
            "exact_content_cross_split": len(self.collisions["content"]),
            "canonical_id_cross_split": len(self.collisions["canonical"]),
            "source_coordinate_cross_split": len(self.collisions["coordinate"]),
            "lineage_cross_split": len(self.collisions["lineage"]),
            "declared_group_cross_split": len(self.collisions["group"]),
        }
        if any(counts.values()):
            raise ValueError(f"deterministic leakage audit failed: {counts}")
        return LeakageAudit(
            exact_content_cross_split=counts["exact_content_cross_split"],
            canonical_id_cross_split=counts["canonical_id_cross_split"],
            source_coordinate_cross_split=counts["source_coordinate_cross_split"],
            lineage_cross_split=counts["lineage_cross_split"],
            declared_group_cross_split=counts["declared_group_cross_split"],
            deterministic_guarantees=(
                "canonical JSON content hashes do not cross splits",
                "canonical IDs do not cross splits",
                "source coordinates do not cross splits",
                "lineage IDs do not cross splits",
                "declared group IDs do not cross splits",
            ),
        )
