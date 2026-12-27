"""Tests for Agent TQFT."""

import json
import os
import subprocess
import sys

import pytest
import numpy as np
from agent_tqft import (
    Manifold,
    Cobordism,
    TQFT,
    AgentTQFT,
    identity_cobordism,
    cup,
    cap,
)


# =============================================================================
# Manifold Tests
# =============================================================================

class TestManifold:
    def test_create_manifold(self):
        m = Manifold("test", 2, 1)
        assert m.name == "test"
        assert m.dimension == 2
        assert m.components == 1
    
    def test_manifold_equality(self):
        m1 = Manifold("test", 2, 1)
        m2 = Manifold("test", 2, 1)
        assert m1 == m2
    
    def test_manifold_inequality(self):
        m1 = Manifold("test1", 2, 1)
        m2 = Manifold("test2", 2, 1)
        assert m1 != m2
    
    def test_disjoint_union(self):
        m1 = Manifold("A", 2, 1)
        m2 = Manifold("B", 2, 1)
        union = m1.disjoint_union(m2)
        assert union.components == 2
        assert union.dimension == 2
        assert "A" in union.name and "B" in union.name
    
    def test_disjoint_union_dimension_mismatch(self):
        m1 = Manifold("A", 2, 1)
        m2 = Manifold("B", 3, 1)
        with pytest.raises(ValueError, match="different dimensions"):
            m1.disjoint_union(m2)


# =============================================================================
# Cobordism Tests
# =============================================================================

class TestCobordism:
    def test_create_cobordism(self):
        src = Manifold("A", 1, 1)
        tgt = Manifold("B", 1, 1)
        cob = Cobordism("test", src, tgt, 0, 2)
        assert cob.name == "test"
        assert cob.source == src
        assert cob.target == tgt
        assert cob.genus == 0
        assert cob.dimension == 2
    
    def test_compose_cobordisms(self):
        m1 = Manifold("A", 1, 1)
        m2 = Manifold("B", 1, 1)
        m3 = Manifold("C", 1, 1)
        
        cob1 = Cobordism("f", m1, m2, 0, 2)
        cob2 = Cobordism("g", m2, m3, 0, 2)
        
        composed = cob1.compose(cob2)
        assert composed.source == m1
        assert composed.target == m3
        assert composed.genus == 0
    
    def test_compose_mismatch(self):
        m1 = Manifold("A", 1, 1)
        m2 = Manifold("B", 1, 1)
        m3 = Manifold("C", 1, 1)
        
        cob1 = Cobordism("f", m1, m2, 0, 2)
        cob2 = Cobordism("g", m3, m2, 0, 2)
        
        with pytest.raises(ValueError, match="Cannot compose"):
            cob1.compose(cob2)
    
    def test_reverse_cobordism(self):
        m1 = Manifold("A", 1, 1)
        m2 = Manifold("B", 1, 1)
        cob = Cobordism("f", m1, m2, 0, 2)
        
        rev = cob.reverse()
        assert rev.source == m2
        assert rev.target == m1
        assert rev.genus == cob.genus
    
    def test_tensor_cobordisms(self):
        m1 = Manifold("A", 1, 1)
        m2 = Manifold("B", 1, 1)
        m3 = Manifold("C", 1, 1)
        m4 = Manifold("D", 1, 1)
        
        cob1 = Cobordism("f", m1, m2, 0, 2)
        cob2 = Cobordism("g", m3, m4, 0, 2)
        
        tensor = cob1.tensor(cob2)
        assert tensor.source.components == 2
        assert tensor.target.components == 2
        assert tensor.genus == 0


# =============================================================================
# Special Cobordisms Tests
# =============================================================================

class TestSpecialCobordisms:
    def test_identity_cobordism(self):
        m = Manifold("test", 1, 1)
        id_cob = identity_cobordism(m)
        assert id_cob.source == m
        assert id_cob.target == m
        assert id_cob.genus == 0
    
    def test_cup(self):
        c = cup(2)
        assert c.source.components == 0
        assert c.target.components == 2
    
    def test_cap(self):
        c = cap(2)
        assert c.source.components == 2
        assert c.target.components == 0


# =============================================================================
# TQFT Tests
# =============================================================================

class TestTQFT:
    def test_create_tqft(self):
        tqft = TQFT("test", state_dim=2)
        assert tqft.name == "test"
        assert tqft.state_dim == 2
    
    def test_assign_state_space(self):
        tqft = TQFT("test", state_dim=2)
        m = Manifold("test", 1, 1)
        space = tqft.assign_state_space(m)
        assert space.shape == (2, 2)
    
    def test_assign_state_space_multiple_components(self):
        tqft = TQFT("test", state_dim=2)
        m = Manifold("test", 1, 2)
        space = tqft.assign_state_space(m)
        assert space.shape == (4, 4)  # 2^2
    
    def test_assign_linear_map(self):
        tqft = TQFT("test", state_dim=2)
        src = Manifold("A", 1, 1)
        tgt = Manifold("B", 1, 1)
        cob = Cobordism("f", src, tgt, 0, 2)
        
        lin_map = tqft.assign_linear_map(cob)
        assert lin_map.shape == (2, 2)
    
    def test_assign_linear_map_custom(self):
        tqft = TQFT("test", state_dim=2)
        src = Manifold("A", 1, 1)
        tgt = Manifold("B", 1, 1)
        cob = Cobordism("f", src, tgt, 0, 2)
        
        custom = np.array([[1, 2], [3, 4]])
        lin_map = tqft.assign_linear_map(cob, custom)
        assert np.array_equal(lin_map, custom)

    def test_linear_map_descriptor_has_frozen_canonical_form(self):
        tqft = TQFT("test", state_dim=2)
        cob = Cobordism(
            "f",
            Manifold("A", 1, 1),
            Manifold("B", 1, 1),
            0,
            2,
        )

        payload = tqft._canonical_descriptor(tqft._linear_map_descriptor(cob))

        assert payload == (
            b'{"cobordism":{"dimension":2,"genus":0,"name":"f",'
            b'"source":{"components":1,"dimension":1,"name":"A"},'
            b'"target":{"components":1,"dimension":1,"name":"B"}},'
            b'"domain":"agent-tqft.linear-map.v1","state_dim":2}'
        )

    def test_linear_map_seed_and_matrix_have_frozen_golden_values(self):
        tqft = TQFT("test", state_dim=2)
        cob = Cobordism("f", Manifold("A", 1), Manifold("B", 1))

        assert tqft._linear_map_seed(cob) == 235802068698548455172773939146819716017
        assert tqft.assign_linear_map(cob).tolist() == [
            [-0.537291092513956, 1.59076542627736],
            [-0.05349121739243086, -0.8234901346277108],
        ]

    def test_fallback_map_replays_across_hash_salts(self):
        script = """
import json
from agent_tqft import Cobordism, Manifold, TQFT
tqft = TQFT("test", 2)
cob = Cobordism("f", Manifold("A", 1), Manifold("B", 1))
print(json.dumps(tqft.assign_linear_map(cob).tolist(), separators=(",", ":")))
"""
        outputs = []
        for hash_seed in ("1", "2"):
            env = os.environ.copy()
            env["PYTHONHASHSEED"] = hash_seed
            outputs.append(
                subprocess.check_output(
                    [sys.executable, "-B", "-c", script],
                    cwd=os.path.dirname(__file__),
                    env=env,
                    text=True,
                ).strip()
            )

        assert json.loads(outputs[0]) == json.loads(outputs[1])

    def test_same_name_linear_maps_do_not_collide(self):
        tqft = TQFT("test", state_dim=2)
        small = Cobordism("f", Manifold("A", 1, 1), Manifold("B", 1, 1))
        wide = Cobordism("f", Manifold("A", 1, 2), Manifold("B", 1, 1))

        small_map = tqft.assign_linear_map(small)
        wide_map = tqft.assign_linear_map(wide)

        assert small_map.shape == (2, 2)
        assert wide_map.shape == (2, 4)
        assert tqft._linear_map_key(small) != tqft._linear_map_key(wide)

    def test_same_shape_explicit_maps_are_descriptor_bound(self):
        tqft = TQFT("test", state_dim=2)
        flat = Cobordism("f", Manifold("A", 1), Manifold("B", 1), genus=0)
        handled = Cobordism("f", Manifold("A", 1), Manifold("B", 1), genus=1)
        zeros = np.zeros((2, 2))
        ones = np.ones((2, 2))

        assert tqft.assign_linear_map(flat, zeros) is zeros
        assert tqft.assign_linear_map(handled, ones) is ones
        assert tqft.assign_linear_map(flat) is zeros
        assert tqft.assign_linear_map(handled) is ones

    @pytest.mark.parametrize("reverse_order", [False, True])
    def test_same_name_linear_map_cache_is_order_independent(self, reverse_order):
        small = Cobordism("f", Manifold("A", 1, 1), Manifold("B", 1, 1))
        wide = Cobordism("f", Manifold("A", 1, 2), Manifold("B", 1, 1))
        ordered = [wide, small] if reverse_order else [small, wide]
        tqft = TQFT("test", state_dim=2)

        maps = {cob.source.components: tqft.assign_linear_map(cob) for cob in ordered}

        assert maps[1].shape == (2, 2)
        assert maps[2].shape == (2, 4)

    def test_same_name_state_spaces_do_not_collide(self):
        tqft = TQFT("test", state_dim=2)
        connected = Manifold("A", 1, 1)
        split = Manifold("A", 1, 2)

        connected_space = tqft.assign_state_space(connected)
        split_space = tqft.assign_state_space(split)

        assert connected_space.shape == (2, 2)
        assert split_space.shape == (4, 4)
        assert tqft._state_space_key(connected) != tqft._state_space_key(split)

    def test_state_space_cache_tracks_changed_state_dimension(self):
        tqft = TQFT("test", state_dim=2)
        manifold = Manifold("A", 1, 1)
        original = tqft.assign_state_space(manifold)

        tqft.state_dim = 3
        resized = tqft.assign_state_space(manifold)

        assert original.shape == (2, 2)
        assert resized.shape == (3, 3)
        assert resized is not original

    def test_linear_map_cache_tracks_changed_state_dimension(self):
        tqft = TQFT("test", state_dim=2)
        cob = Cobordism("f", Manifold("A", 1), Manifold("B", 1))
        original = tqft.assign_linear_map(cob)

        tqft.state_dim = 3
        resized = tqft.assign_linear_map(cob)

        assert original.shape == (2, 2)
        assert resized.shape == (3, 3)
        assert resized is not original

    def test_linear_map_descriptor_separates_metadata(self):
        tqft = TQFT("test", state_dim=2)
        base = Cobordism("f", Manifold("A", 1, 1), Manifold("B", 1, 1), 0, 2)
        variants = [
            Cobordism("g", base.source, base.target, 0, 2),
            Cobordism("f", Manifold("X", 1, 1), base.target, 0, 2),
            Cobordism("f", base.source, Manifold("Y", 1, 1), 0, 2),
            Cobordism("f", base.source, base.target, 1, 2),
            Cobordism("f", base.source, base.target, 0, 3),
        ]

        base_key = tqft._linear_map_key(base)
        assert all(tqft._linear_map_key(variant) != base_key for variant in variants)

    def test_descriptor_names_are_structured_not_delimiter_joined(self):
        tqft = TQFT("test", state_dim=2)
        first = Cobordism(
            "f|source=A",
            Manifold("A|target=B", 1),
            Manifold("B\u0000gold", 1),
        )
        second = Cobordism(
            "f",
            Manifold("source=A|A", 1),
            Manifold("target=B|B\u0000gold", 1),
        )

        assert tqft._linear_map_key(first) != tqft._linear_map_key(second)
    
    def test_evaluate(self):
        tqft = TQFT("test", state_dim=2)
        src = Manifold("A", 1, 1)
        tgt = Manifold("B", 1, 1)
        cob = Cobordism("f", src, tgt, 0, 2)
        
        matrix = np.array([[1, 0], [0, 1]])
        tqft.assign_linear_map(cob, matrix)
        
        state = np.array([1, 2])
        result = tqft.evaluate(cob, state)
        assert np.array_equal(result, state)
    
    def test_invariant_empty(self):
        tqft = TQFT("test", state_dim=2)
        m = Manifold("empty", 1, 0)
        inv = tqft.invariant(m)
        assert inv == 1.0
    
    def test_invariant_closed(self):
        tqft = TQFT("test", state_dim=2)
        m = Manifold("closed", 1, 1)
        inv = tqft.invariant(m)
        assert inv == 2.0  # trace of 2x2 identity


# =============================================================================
# AgentTQFT Tests
# =============================================================================

class TestAgentTQFT:
    def test_create_agent_tqft(self):
        atqft = AgentTQFT("test", state_dim=4)
        assert atqft.name == "test"
        assert atqft.state_dim == 4
    
    def test_agent_manifolds_exist(self):
        atqft = AgentTQFT()
        assert atqft.agent_state is not None
        assert atqft.agent_pair is not None
        assert atqft.empty is not None
        assert atqft.environment is not None
    
    def test_sense(self):
        atqft = AgentTQFT()
        sense = atqft.sense()
        assert sense.source == atqft.environment
        assert sense.target == atqft.agent_state
    
    def test_think(self):
        atqft = AgentTQFT()
        think = atqft.think()
        assert think.source == atqft.agent_state
        assert think.target == atqft.agent_state
    
    def test_act(self):
        atqft = AgentTQFT()
        act = atqft.act()
        assert act.source == atqft.agent_state
        assert act.target == atqft.environment
    
    def test_communicate(self):
        atqft = AgentTQFT()
        comm = atqft.communicate()
        assert comm.source == atqft.agent_pair
        assert comm.target == atqft.agent_pair
    
    def test_merge_agents(self):
        atqft = AgentTQFT()
        merge = atqft.merge_agents()
        assert merge.source == atqft.agent_pair
        assert merge.target == atqft.agent_state
    
    def test_split_agent(self):
        atqft = AgentTQFT()
        split = atqft.split_agent()
        assert split.source == atqft.agent_state
        assert split.target == atqft.agent_pair
    
    def test_parallel_agents(self):
        atqft = AgentTQFT()
        par = atqft.parallel_agents(3)
        assert par.source.components == 3
        assert par.target.components == 3
    
    def test_parallel_agents_zero(self):
        atqft = AgentTQFT()
        par = atqft.parallel_agents(0)
        assert par.source.components == 0
        assert par.target.components == 0


# =============================================================================
# Integration Tests
# =============================================================================

class TestIntegration:
    def test_compose_think_twice(self):
        atqft = AgentTQFT()
        think = atqft.think()
        think2 = think.compose(think)
        assert think2.source == atqft.agent_state
        assert think2.target == atqft.agent_state
    
    def test_tensor_parallel_think(self):
        atqft = AgentTQFT()
        think = atqft.think()
        par = think.tensor(think)
        assert par.source.components == 2
        assert par.target.components == 2
    
    def test_evaluate_think(self):
        atqft = AgentTQFT(state_dim=4)
        think = atqft.think()
        
        # Assign identity matrix
        matrix = np.eye(4)
        atqft.assign_linear_map(think, matrix)
        
        state = np.array([1, 2, 3, 4])
        result = atqft.evaluate(think, state)
        assert np.allclose(result, state)
    
    def test_state_space_dimensions(self):
        atqft = AgentTQFT(state_dim=4)
        
        empty_space = atqft.assign_state_space(atqft.empty)
        assert empty_space.shape == (1, 1)
        
        agent_space = atqft.assign_state_space(atqft.agent_state)
        assert agent_space.shape == (4, 4)
        
        pair_space = atqft.assign_state_space(atqft.agent_pair)
        assert pair_space.shape == (16, 16)
    
    def test_reverse_and_compose(self):
        atqft = AgentTQFT()
        think = atqft.think()
        think_rev = think.reverse()
        
        # Should be able to compose think with its reverse
        composed = think.compose(think_rev)
        assert composed.source == atqft.agent_state
        assert composed.target == atqft.agent_state
    
    def test_complex_process(self):
        atqft = AgentTQFT()
        
        # Create a complex process: split, communicate, merge
        split = atqft.split_agent()
        comm = atqft.communicate()
        merge = atqft.merge_agents()
        
        # Split agent into pair, communicate, merge back
        composed = split.compose(comm).compose(merge)
        
        assert composed.source == atqft.agent_state
        assert composed.target == atqft.agent_state
