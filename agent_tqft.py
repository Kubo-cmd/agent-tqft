#!/usr/bin/env python3
"""
Agent TQFT — Topological Quantum Field Theory for agent process theory.

In TQFT, spacetime is a cobordism: a manifold with boundary.
The theory assigns:
  - Vector spaces to (n-1)-manifolds (state spaces)
  - Linear maps to n-manifolds (processes / cobordisms)

For agents:
  - Agent states live in vector spaces
  - Agent transformations are cobordisms
  - Composition is gluing of cobordisms
  - Invariants are preserved under topological deformation

This is the mathematics of process theories — how things transform.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np


# =============================================================================
# Cobordisms: The morphisms of TQFT
# =============================================================================

@dataclass(frozen=True)
class Manifold:
    """An (n-1)-dimensional manifold (boundary / state space)."""
    name: str
    dimension: int
    components: int = 1  # Number of connected components
    
    def __repr__(self) -> str:
        return f"M{self.dimension}({self.name}, c={self.components})"
    
    def disjoint_union(self, other: 'Manifold') -> 'Manifold':
        """Disjoint union of manifolds."""
        if self.dimension != other.dimension:
            raise ValueError("Cannot union manifolds of different dimensions")
        name = f"{self.name}⊔{other.name}"
        return Manifold(name, self.dimension, self.components + other.components)


@dataclass
class Cobordism:
    """
    An n-dimensional cobordism from source to target.
    
    A cobordism W: M → N is an n-manifold W with ∂W = M* ⊔ N
    (incoming boundary M reversed, outgoing boundary N).
    """
    name: str
    source: Manifold
    target: Manifold
    genus: int = 0  # Topological complexity
    dimension: int = 2  # Dimension of the cobordism itself
    
    def __repr__(self) -> str:
        return f"Cob({self.source} → {self.target}, g={self.genus})"
    
    def compose(self, other: 'Cobordism') -> 'Cobordism':
        """
        Glue two cobordisms: self.target must match other.source.
        
        Composition is gluing along the common boundary.
        """
        if self.target != other.source:
            raise ValueError(
                f"Cannot compose: {self.target} ≠ {other.source}"
            )
        
        name = f"{self.name}∘{other.name}"
        genus = self.genus + other.genus
        dim = max(self.dimension, other.dimension)
        
        return Cobordism(name, self.source, other.target, genus, dim)
    
    def reverse(self) -> 'Cobordism':
        """Reverse the cobordism (flip orientation)."""
        return Cobordism(
            f"{self.name}*",
            self.target,
            self.source,
            self.genus,
            self.dimension
        )
    
    def tensor(self, other: 'Cobordism') -> 'Cobordism':
        """
        Monoidal product: place cobordisms side by side.
        
        This is the parallel composition of processes.
        """
        name = f"{self.name}⊗{other.name}"
        source = self.source.disjoint_union(other.source)
        target = self.target.disjoint_union(other.target)
        genus = self.genus + other.genus
        dim = max(self.dimension, other.dimension)
        
        return Cobordism(name, source, target, genus, dim)


# =============================================================================
# Special cobordisms: cup, cap, identity
# =============================================================================

def identity_cobordism(manifold: Manifold) -> Cobordism:
    """Identity cobordism: cylinder M × [0,1]."""
    return Cobordism(f"id_{manifold.name}", manifold, manifold, 0, manifold.dimension + 1)


def cup(dimension: int = 1) -> Cobordism:
    """
    Cup: creates a pair from nothing (∅ → S⁰).
    
    In 2D TQFT, this is a pair of pants with one outgoing boundary.
    """
    empty = Manifold("∅", dimension - 1, 0)
    pair = Manifold("S⁰", dimension - 1, 2)
    return Cobordism("cup", empty, pair, 0, dimension)


def cap(dimension: int = 1) -> Cobordism:
    """
    Cap: annihilates a pair (S⁰ → ∅).
    
    Reverse of cup.
    """
    empty = Manifold("∅", dimension - 1, 0)
    pair = Manifold("S⁰", dimension - 1, 2)
    return Cobordism("cap", pair, empty, 0, dimension)


# =============================================================================
# TQFT Functor: Assigns algebra to topology
# =============================================================================

class TQFT:
    """
    A Topological Quantum Field Theory.
    
    A TQFT is a symmetric monoidal functor:
        Z: nCob → Vect
    
    It assigns:
    - To each (n-1)-manifold M: a vector space Z(M)
    - To each n-cobordism W: M → N: a linear map Z(W): Z(M) → Z(N)
    
    Preserving:
    - Composition: Z(W₁ ∘ W₂) = Z(W₁) ∘ Z(W₂)
    - Tensor: Z(M₁ ⊔ M₂) = Z(M₁) ⊗ Z(M₂)
    - Identity: Z(id_M) = id_{Z(M)}
    """
    
    def __init__(self, name: str, state_dim: int = 2):
        self.name = name
        self.state_dim = state_dim
        self._state_spaces: Dict[bytes, np.ndarray] = {}
        self._linear_maps: Dict[bytes, np.ndarray] = {}

    @staticmethod
    def _canonical_descriptor(descriptor: Dict[str, Any]) -> bytes:
        """Serialize a versioned descriptor without process-local state."""
        return json.dumps(
            descriptor,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")

    @staticmethod
    def _manifold_descriptor(manifold: Manifold) -> Dict[str, Any]:
        """Return the complete structural identity of a manifold."""
        return {
            "components": manifold.components,
            "dimension": manifold.dimension,
            "name": manifold.name,
        }

    @staticmethod
    def _descriptor_digest(descriptor: Dict[str, Any]) -> bytes:
        """Hash a canonical descriptor into stable seed material."""
        return hashlib.sha256(TQFT._canonical_descriptor(descriptor)).digest()

    def _state_space_descriptor(self, manifold: Manifold) -> Dict[str, Any]:
        return {
            "domain": "agent-tqft.state-space.v1",
            "manifold": self._manifold_descriptor(manifold),
            "state_dim": self.state_dim,
        }

    def _linear_map_descriptor(self, cobordism: Cobordism) -> Dict[str, Any]:
        return {
            "cobordism": {
                "dimension": cobordism.dimension,
                "genus": cobordism.genus,
                "name": cobordism.name,
                "source": self._manifold_descriptor(cobordism.source),
                "target": self._manifold_descriptor(cobordism.target),
            },
            "domain": "agent-tqft.linear-map.v1",
            "state_dim": self.state_dim,
        }

    def _state_space_key(self, manifold: Manifold) -> bytes:
        return self._canonical_descriptor(self._state_space_descriptor(manifold))

    def _linear_map_key(self, cobordism: Cobordism) -> bytes:
        return self._canonical_descriptor(self._linear_map_descriptor(cobordism))

    def _linear_map_seed(self, cobordism: Cobordism) -> int:
        digest = self._descriptor_digest(self._linear_map_descriptor(cobordism))
        return int.from_bytes(digest[:16], "big")
    
    def assign_state_space(self, manifold: Manifold) -> np.ndarray:
        """
        Assign a vector space to a manifold.
        
        Z(M) = V^{⊗c} where c = number of components.
        """
        cache_key = self._state_space_key(manifold)
        if cache_key in self._state_spaces:
            return self._state_spaces[cache_key]
        
        # Each component gets a state_dim-dimensional space
        dim = self.state_dim ** manifold.components
        space = np.eye(dim)  # Represent as identity (basis)
        self._state_spaces[cache_key] = space
        return space
    
    def assign_linear_map(
        self,
        cobordism: Cobordism,
        matrix: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Assign a linear map to a cobordism.
        
        Z(W): Z(source) → Z(target)
        """
        cache_key = self._linear_map_key(cobordism)
        if cache_key in self._linear_maps:
            return self._linear_maps[cache_key]
        
        src_dim = self.state_dim ** cobordism.source.components
        tgt_dim = self.state_dim ** cobordism.target.components
        
        if matrix is not None:
            lin_map = matrix
        else:
            # Stable demo map: descriptor-bound and replayable across processes.
            rng = np.random.Generator(np.random.PCG64(self._linear_map_seed(cobordism)))
            lin_map = rng.standard_normal((tgt_dim, src_dim))
        
        self._linear_maps[cache_key] = lin_map
        return lin_map
    
    def evaluate(self, cobordism: Cobordism, state: np.ndarray) -> np.ndarray:
        """Apply a cobordism (process) to a state."""
        lin_map = self.assign_linear_map(cobordism)
        return lin_map @ state
    
    def invariant(self, closed_manifold: Manifold) -> float:
        """
        Compute a topological invariant of a closed manifold.
        
        In TQFT, closed manifolds map to numbers (0-manifolds → scalars).
        """
        if closed_manifold.components == 0:
            return 1.0  # Empty manifold → 1
        
        # For a closed manifold, the invariant is the trace of Z(M)
        space = self.assign_state_space(closed_manifold)
        return float(np.trace(space))
    
    def check_functoriality(
        self,
        w1: Cobordism,
        w2: Cobordism
    ) -> bool:
        """
        Check that Z preserves composition: Z(W₁ ∘ W₂) = Z(W₁) ∘ Z(W₂).
        """
        composed = w1.compose(w2)
        
        # Get linear maps
        z_w1 = self.assign_linear_map(w1)
        z_w2 = self.assign_linear_map(w2)
        
        # Z(W₁) ∘ Z(W₂)
        composed_map = z_w1 @ z_w2
        
        # Z(W₁ ∘ W₂)
        z_composed = self.assign_linear_map(composed)
        
        # Check dimensions match
        if composed_map.shape != z_composed.shape:
            return False
        
        return np.allclose(composed_map, z_composed)


# =============================================================================
# Agent TQFT: Concrete application
# =============================================================================

class AgentTQFT(TQFT):
    """
    TQFT applied to agent processes.
    
    Agent states are vectors in a state space.
    Agent transformations are cobordisms.
    Multi-agent systems are tensor products.
    """
    
    def __init__(self, name: str = "AgentTQFT", state_dim: int = 4):
        super().__init__(name, state_dim)
        self._setup_agent_manifolds()
    
    def _setup_agent_manifolds(self):
        """Setup standard agent manifolds."""
        # Single agent state
        self.agent_state = Manifold("Agent", 1, 1)
        
        # Pair of agents
        self.agent_pair = Manifold("AgentPair", 1, 2)
        
        # Empty (no agents)
        self.empty = Manifold("∅", 1, 0)
        
        # Environment
        self.environment = Manifold("Env", 1, 1)
    
    def sense(self) -> Cobordism:
        """Sensing: Env → Agent (environment imprints on agent)."""
        return Cobordism("sense", self.environment, self.agent_state, 0, 2)
    
    def think(self) -> Cobordism:
        """Thinking: Agent → Agent (internal processing)."""
        return Cobordism("think", self.agent_state, self.agent_state, 0, 2)
    
    def act(self) -> Cobordism:
        """Acting: Agent → Env (agent affects environment)."""
        return Cobordism("act", self.agent_state, self.environment, 0, 2)
    
    def communicate(self) -> Cobordism:
        """Communication: AgentPair → AgentPair (information exchange)."""
        return Cobordism("communicate", self.agent_pair, self.agent_pair, 0, 2)
    
    def merge_agents(self) -> Cobordism:
        """Merge: AgentPair → Agent (combine two agents)."""
        return Cobordism("merge", self.agent_pair, self.agent_state, 0, 2)
    
    def split_agent(self) -> Cobordism:
        """Split: Agent → AgentPair (fork an agent)."""
        return Cobordism("split", self.agent_state, self.agent_pair, 0, 2)
    
    def agent_loop(self) -> Cobordism:
        """Complete sense-think-act loop."""
        s = self.sense()
        t = self.think()
        a = self.act()
        
        # This only composes if boundaries match
        # For a proper loop, we need Env → Agent → Agent → Env
        return a.compose(t)  # Partial: Agent → Env (via think first)
    
    def parallel_agents(self, n: int) -> Cobordism:
        """Create n parallel agents (tensor product)."""
        if n <= 0:
            return identity_cobordism(self.empty)
        
        result = self.think()
        for _ in range(n - 1):
            result = result.tensor(self.think())
        
        return result


# =============================================================================
# Demo
# =============================================================================

def main():
    """Demonstrate TQFT for agent process theory."""
    print("=" * 70)
    print("Agent TQFT — Topological Quantum Field Theory")
    print("=" * 70)
    print()
    
    # Create agent TQFT
    tqft = AgentTQFT("AgentProcessTheory", state_dim=4)
    
    print("Manifolds (agent state spaces):")
    print(f"  {tqft.empty} → dim = {tqft.state_dim ** 0}")
    print(f"  {tqft.agent_state} → dim = {tqft.state_dim ** 1}")
    print(f"  {tqft.agent_pair} → dim = {tqft.state_dim ** 2}")
    print(f"  {tqft.environment} → dim = {tqft.state_dim ** 1}")
    print()
    
    # Cobordisms (agent processes)
    print("Cobordisms (agent processes):")
    sense = tqft.sense()
    think = tqft.think()
    act = tqft.act()
    comm = tqft.communicate()
    merge = tqft.merge_agents()
    split = tqft.split_agent()
    
    for cob in [sense, think, act, comm, merge, split]:
        print(f"  {cob}")
    print()
    
    # Composition
    print("Composing processes:")
    
    # Think twice
    think2 = think.compose(think)
    print(f"  think ∘ think = {think2}")
    
    # Tensor product (parallel)
    parallel = think.tensor(think)
    print(f"  think ⊗ think = {parallel}")
    print()
    
    # Evaluate on states
    print("Evaluating processes on states:")
    state_space = tqft.assign_state_space(tqft.agent_state)
    print(f"  State space dimension: {state_space.shape}")
    
    # Assign concrete linear maps
    rng = np.random.default_rng(42)
    think_matrix = rng.standard_normal((4, 4))
    tqft.assign_linear_map(think, think_matrix)
    
    initial_state = rng.standard_normal(4)
    result = tqft.evaluate(think, initial_state)
    print(f"  think(|ψ⟩) = {result[:3]}... (dim={len(result)})")
    print()
    
    # Topological invariants
    print("Topological invariants:")
    inv_empty = tqft.invariant(tqft.empty)
    inv_agent = tqft.invariant(tqft.agent_state)
    print(f"  Z(∅) = {inv_empty}")
    print(f"  Z(Agent) = {inv_agent:.4f}")
    print()
    
    # Reverse cobordism
    print("Reversing processes:")
    think_rev = think.reverse()
    print(f"  think* = {think_rev}")
    print(f"  Source: {think_rev.source}, Target: {think_rev.target}")
    print()
    
    # Parallel agents
    print("Parallel agent processes:")
    par3 = tqft.parallel_agents(3)
    print(f"  3 parallel thinks: {par3}")
    print(f"  Components: source={par3.source.components}, target={par3.target.components}")
    print()
    
    print("=" * 70)
    print("TQFT provides:")
    print("  • Processes as topology (cobordisms)")
    print("  • States as vector spaces")
    print("  • Composition as gluing")
    print("  • Parallel as tensor product")
    print("  • Invariants under topological deformation")
    print("  • Dual processes (reversal)")
    print("=" * 70)


if __name__ == "__main__":
    main()
