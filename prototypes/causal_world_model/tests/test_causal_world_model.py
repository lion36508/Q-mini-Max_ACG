# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace
import unittest

from counterfactual import intervene, state_difference
from dataset import collect_reachable_transitions
from dynamics_model import (
    InconsistentTransitionError,
    TabularWorldModel,
    TransitionRecord,
    UnknownTransitionError,
)
from planner import plan_to_goal
from run_demo import make_demo_world
from world import Action, GridWorld, WorldConfig


class CausalWorldModelTests(unittest.TestCase):
    def setUp(self):
        self.world = make_demo_world()
        self.records = collect_reachable_transitions(self.world)
        self.model = TabularWorldModel().fit(self.records)

    def test_wall_collision_keeps_position_and_costs_energy(self):
        state = self.world.reset()
        result = self.world.transition(state, Action.MOVE_WEST)
        self.assertEqual(result.state.position, state.position)
        self.assertTrue(result.blocked)
        self.assertEqual(result.state.energy, state.energy - 1)
        self.assertLess(result.reward, 0.0)

    def test_key_and_door_require_separate_actions(self):
        state = self.world.reset()
        state = self.world.transition(state, Action.MOVE_EAST).state
        self.assertFalse(state.has_key)
        state = self.world.transition(state, Action.PICK).state
        self.assertTrue(state.has_key)
        state = self.world.transition(state, Action.OPEN).state
        self.assertTrue(state.door_open)
        state = self.world.transition(state, Action.MOVE_EAST).state
        self.assertEqual(state.position, (2, 1))

    def test_push_moves_crate_and_player_into_previous_cell(self):
        world = GridWorld(WorldConfig(
            width=4, height=3, start=(0, 1), crate_start=(1, 1),
            key_position=(0, 0), door_position=(3, 1), goal=(3, 2), energy_limit=5,
        ))
        result = world.transition(world.reset(), Action.PUSH_EAST)
        self.assertEqual(result.state.position, (1, 1))
        self.assertEqual(result.state.crate_position, (2, 1))
        self.assertFalse(result.blocked)

    def test_model_predicts_observed_outcome_and_abstains_on_unknown(self):
        state = self.world.reset()
        prediction = self.model.predict(state, Action.MOVE_EAST)
        self.assertIsNotNone(prediction)
        self.assertEqual(prediction.result, self.world.transition(state, Action.MOVE_EAST))
        unseen = replace(state, position=(0, 0))
        self.assertIsNone(self.model.predict(unseen, Action.MOVE_EAST))
        with self.assertRaises(UnknownTransitionError):
            self.model.predict_required(unseen, Action.MOVE_EAST)

    def test_conflicting_deterministic_observation_is_rejected(self):
        record = self.records[0]
        self.model.observe(record)
        contradictory_state = replace(record.result.state, energy=max(0, record.result.state.energy - 1))
        contradictory = TransitionRecord(
            record.state,
            record.action,
            replace(record.result, state=contradictory_state),
        )
        with self.assertRaises(InconsistentTransitionError):
            self.model.observe(contradictory)

    def test_counterfactual_branches_share_same_start_and_diverge(self):
        initial = self.world.reset()
        outcomes = intervene(self.model, initial, (Action.MOVE_EAST, Action.MOVE_NORTH))
        self.assertEqual(len(outcomes), 2)
        self.assertNotEqual(outcomes[Action.MOVE_EAST].result.state, outcomes[Action.MOVE_NORTH].result.state)
        differences = state_difference(
            outcomes[Action.MOVE_EAST].result.state,
            outcomes[Action.MOVE_NORTH].result.state,
        )
        self.assertIn("position", differences)
        self.assertEqual(initial, self.world.reset())  # source snapshot was not mutated

    def test_planner_uses_learned_edges_and_plan_reaches_goal(self):
        initial = self.world.reset()
        plan = plan_to_goal(self.model, initial, self.world.config.goal)
        self.assertTrue(plan.found)
        self.assertEqual(len(plan.actions), 6)
        self.assertEqual(plan.actions[0], Action.MOVE_EAST)
        # Re-run only after planning, as an independent environment check.
        state = initial
        for action in plan.actions:
            state = self.world.transition(state, action).state
        self.assertTrue(state.done)
        self.assertEqual(state.position, self.world.config.goal)

    def test_layout_identity_prevents_cross_map_lookup(self):
        other = GridWorld(WorldConfig(
            width=5, height=3, start=(0, 1), crate_start=(4, 2),
            key_position=(1, 1), door_position=(2, 1), goal=(4, 1),
            walls=frozenset({(1, 0), (2, 0), (3, 0), (1, 2), (2, 2)}),
            energy_limit=10,
        ))
        self.assertNotEqual(self.world.reset().world_id, other.reset().world_id)
        self.assertIsNone(self.model.predict(other.reset(), Action.MOVE_EAST))

    def test_state_space_collection_is_bounded(self):
        from dataset import StateSpaceLimitError
        with self.assertRaises(StateSpaceLimitError):
            collect_reachable_transitions(self.world, max_states=1)

    def test_repeated_observations_increase_support_count(self):
        state = self.world.reset()
        record = next(r for r in self.records if r.state == state and r.action is Action.MOVE_EAST)
        fresh = TabularWorldModel().fit((record, record, record))
        self.assertEqual(fresh.predict(state, Action.MOVE_EAST).support_count, 3)
        self.assertEqual(fresh.observation_count, 3)
        self.assertEqual(fresh.known_transition_count, 1)


if __name__ == "__main__":
    unittest.main()
