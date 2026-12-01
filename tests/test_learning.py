import pytest
from PIL import Image

from r10a.learning import EdgeLearner
from r10a.schema import ArgumentBinding, Edge, Node
from r10a.store import Store


@pytest.fixture
def graph(tmp_path):
    image = tmp_path / "screen.png"
    Image.new("RGB", (32, 32), "white").save(image)
    with Store(tmp_path / "memory.sqlite3") as store:
        nodes = [store.add_node(Node("wait", {"seconds": ArgumentBinding.fixed(0)}, embedding=[1, 0]), image) for _ in range(4)]
        edges = [store.add_edge(Edge(nodes[0].id, node.id)) for node in nodes[1:]]
        yield store, EdgeLearner(store), nodes, edges


def test_explicit_correction_overrides_bad_habit_only_in_matching_context(graph):
    store, learner, nodes, edges = graph
    wrong, right, _ = edges
    wrong.weight = 12
    store.save_edge(wrong)
    learner.feedback(wrong.id, "wrong", context="save draft", preferred_edge_id=right.id)
    probabilities = learner.probabilities(store.outgoing(nodes[0].id), context="save draft")
    assert probabilities[right.id] == 1
    assert probabilities[wrong.id] == 0
    unrelated = learner.probabilities(store.outgoing(nodes[0].id), context="publish final")
    assert unrelated[wrong.id] > .99
    assert all(store.get_node(node.id).embedding == [1, 0] for node in nodes)


def test_close_has_smaller_penalty_than_wrong(graph):
    store, learner, _, edges = graph
    learner.feedback(edges[0].id, "close")
    learner.feedback(edges[1].id, "wrong")
    probabilities=learner.probabilities(edges)
    assert probabilities[edges[1].id]<probabilities[edges[0].id]<probabilities[edges[2].id]
    assert all(store.get_edge(edge.id).weight==0 for edge in edges)


def test_correcting_again_replaces_prior_preference(graph):
    store, learner, nodes, edges = graph
    learner.feedback(edges[0].id, "wrong", context="goal", preferred_edge_id=edges[1].id)
    learner.feedback(edges[1].id, "wrong", context="goal", preferred_edge_id=edges[2].id)
    probabilities = learner.probabilities(store.outgoing(nodes[0].id), "goal")
    assert probabilities[edges[2].id] == 1
    assert probabilities[edges[1].id] == 0
    feedback = store.list_events(kind="feedback")
    assert len(feedback) == 2
    assert feedback[0]["payload"]["before"][edges[1].id]["preferred"] is True


def test_stop_and_undo_are_control_signals_without_negative_learning(graph):
    store, learner, _, edges = graph
    learner.feedback(edges[0].id, "stop")
    learner.feedback(edges[0].id, "undo")
    assert store.get_edge(edges[0].id).weight == 0
    assert store.get_edge(edges[0].id).stats["feedback"] == {"stop": 1, "undo": 1}


def test_environment_failure_does_not_punish_action_choice(graph):
    store, learner, _, edges = graph
    learner.record_result(edges[0].id, False, cause="environment")
    unchanged = store.get_edge(edges[0].id)
    assert unchanged.weight == 0
    assert unchanged.stats["results"]["failure"] == 1
    learner.record_result(edges[0].id, False, cause="selection")
    assert store.get_edge(edges[0].id).weight < 0


def test_pinned_unavailable_route_does_not_leak_into_eligible_distribution(graph):
    store, learner, _, edges = graph
    learner.feedback(edges[0].id, "wrong", context="goal", preferred_edge_id=edges[1].id)
    probabilities = learner.probabilities([store.get_edge(edges[0].id), store.get_edge(edges[2].id)], "goal")
    assert set(probabilities) == {edges[0].id, edges[2].id}
    assert sum(probabilities.values()) == pytest.approx(1)


def test_correction_cannot_invent_an_unconnected_transition(graph):
    store, learner, nodes, edges = graph
    other_source = store.add_edge(Edge(nodes[1].id, nodes[2].id))
    with pytest.raises(ValueError, match="same source"):
        learner.feedback(edges[0].id, "wrong", preferred_edge_id=other_source.id)
    assert store.get_edge(edges[0].id).weight == 0
    assert store.list_events(kind="feedback") == []


def test_learning_survives_restart(graph):
    store, learner, nodes, edges = graph
    learner.feedback(edges[0].id, "wrong", context="resume", preferred_edge_id=edges[2].id)
    with Store(store.path) as reopened:
        probabilities = EdgeLearner(reopened).probabilities(reopened.outgoing(nodes[0].id), "resume")
        assert probabilities[edges[2].id] == 1
