# Agent TQFT — Topological Quantum Field Theory

Processes as topology. Agent transformations as cobordisms. Multi-agent systems as tensor products.

## The Core Insight

In Topological Quantum Field Theory (TQFT), spacetime is a **cobordism** — a manifold with boundary. The theory assigns:
- **Vector spaces** to (n-1)-manifolds (state spaces)
- **Linear maps** to n-manifolds (processes)

For agents:
- Agent states live in vector spaces
- Agent transformations ARE cobordisms
- Composition is gluing of cobordisms
- Multi-agent = tensor product
- Topological invariants are preserved under deformation

## Why TQFT?

Traditional process calculi (π-calculus, CSP) treat processes as syntactic. TQFT treats them as **topology**. This gives:

1. **Geometric intuition** — processes have shape
2. **Compositionality** — gluing is well-defined
3. **Invariants** — properties preserved under deformation
4. **Duality** — every process has a reverse
5. **Parallel composition** — tensor product is natural

## Installation

```bash
pip install numpy
```

## Usage

```python
from agent_tqft import AgentTQFT

# Create agent TQFT
tqft = AgentTQFT(state_dim=4)

# Define processes
sense = tqft.sense()      # Env → Agent
think = tqft.think()      # Agent → Agent
act = tqft.act()          # Agent → Env
comm = tqft.communicate() # AgentPair → AgentPair

# Compose processes
think_twice = think.compose(think)

# Parallel processes
parallel_think = think.tensor(think)

# Evaluate on states
state = np.array([1, 2, 3, 4])
result = tqft.evaluate(think, state)

# Topological invariants
inv = tqft.invariant(tqft.agent_state)
```

## Core Concepts

### Manifolds (State Spaces)
```python
agent = Manifold("Agent", dimension=1, components=1)
pair = Manifold("AgentPair", dimension=1, components=2)
```

### Cobordisms (Processes)
```python
# A process from source to target
think = Cobordism("think", agent, agent, genus=0, dimension=2)
```

### Composition (Gluing)
```python
# Glue processes along common boundary
process = think.compose(think)
```

### Tensor Product (Parallel)
```python
# Place processes side-by-side
parallel = think.tensor(think)
```

### TQFT Functor
```python
# Assign algebra to topology
tqft = TQFT(name="AgentTheory", state_dim=4)
state_space = tqft.assign_state_space(agent)  # Vector space
linear_map = tqft.assign_linear_map(think)    # Linear transformation
```

## Agent Processes

Built-in processes:
- `sense()` — Environment imprints on agent
- `think()` — Internal processing
- `act()` — Agent affects environment
- `communicate()` — Information exchange between agents
- `merge_agents()` — Combine two agents
- `split_agent()` — Fork an agent

## Mathematical Foundation

A TQFT is a **symmetric monoidal functor**:

```
Z: nCob → Vect
```

Preserving:
- Composition: Z(W₁ ∘ W₂) = Z(W₁) ∘ Z(W₂)
- Tensor: Z(M₁ ⊔ M₂) = Z(M₁) ⊗ Z(M₂)
- Identity: Z(id_M) = id_{Z(M)}

## Testing

```bash
python3 -m pytest test_tqft.py -v
```

The full test suite passes.

## Files

- `agent_tqft.py` — Core implementation
- `test_tqft.py` — Comprehensive test suite
- `README.md` — This file
- `LICENSE` — MIT license
- `pyproject.toml` — Package configuration
- `requirements.txt` — Dependencies
- `.gitignore` — Git ignore rules

## License

MIT

## Agent Math Series

Part of a 12-repo series applying advanced mathematics to agent systems:

- [agent-category-theory](https://github.com/Kubo-cmd/agent-category-theory) - Composition algebra
- [agent-lie-groups](https://github.com/Kubo-cmd/agent-lie-groups) - Continuous symmetry
- [agent-knot-theory](https://github.com/Kubo-cmd/agent-knot-theory) - Entanglement invariants
- [agent-tqft](https://github.com/Kubo-cmd/agent-tqft) - Topological QFT
- [agent-operad-theory](https://github.com/Kubo-cmd/agent-operad-theory) - Multi-input composition
- [agent-homotopy-type-theory](https://github.com/Kubo-cmd/agent-homotopy-type-theory) - Identity types
- [agent-topos-theory](https://github.com/Kubo-cmd/agent-topos-theory) - Logic and geometry
- [agent-sheaf-theory](https://github.com/Kubo-cmd/agent-sheaf-theory) - Local-to-global data
- [agent-representation-theory](https://github.com/Kubo-cmd/agent-representation-theory) - Symmetry representations
- [agent-information-geometry](https://github.com/Kubo-cmd/agent-information-geometry) - Fisher information
- [agent-wasserstein-geometry](https://github.com/Kubo-cmd/agent-wasserstein-geometry) - Optimal transport
- [agent-memory-topology](https://github.com/Kubo-cmd/agent-memory-topology) - Persistent homology

