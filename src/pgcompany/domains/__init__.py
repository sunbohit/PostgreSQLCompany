"""Pluggable DomainPack implementations (must depend only on contracts and kernel) [core]."""

from pgcompany.domains.knowledge_collab import KnowledgeCollabPack
from pgcompany.domains.software_eng import SoftwareEngPack
from pgcompany.domains.supply_chain import SupplyChainPack
from pgcompany.kernel.domain_pack import DomainPackRegistry


def build_default_registry() -> DomainPackRegistry:
    """Create a ``DomainPackRegistry`` populated with all built-in domain packs."""
    registry = DomainPackRegistry()
    registry.register(KnowledgeCollabPack())
    registry.register(SoftwareEngPack())
    registry.register(SupplyChainPack())
    return registry


__all__ = [
    "KnowledgeCollabPack",
    "SoftwareEngPack",
    "SupplyChainPack",
    "build_default_registry",
]
