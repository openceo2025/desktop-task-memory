from pathlib import Path

from PIL import Image

from r10a.dream import Dreamer
from r10a.schema import ArgumentBinding, Edge, Node
from r10a.store import Store


def test_offline_dream_preserves_evidence_and_isolates_without_deletion(tmp_path):
    image = tmp_path / "screen.png"
    Image.new("RGB", (64, 48), "navy").save(image)
    with Store(tmp_path / "graph.sqlite3") as store:
        first = store.add_node(Node("wait", {"seconds": ArgumentBinding.fixed(1)}), image, raw_event={"source": 1})
        second = store.add_node(Node("wait", {"seconds": ArgumentBinding.fixed(1)}), image, raw_event={"source": 2})
        other = store.add_node(Node("wait", {"seconds": ArgumentBinding.fixed(2)}), image)
        report = Dreamer(store).run()
        assert report["counts"]["merged"] == 1
        assert report["counts"]["soft_deleted"] == 1
        assert set(report["isolated_node_ids"]) == {first.id, other.id}
        assert report["replay_performed"] is False
        assert report["effectiveness_verified"] is False
        evidence = store.observations(first.id, include_deleted=True)
        assert {item.node_id for item in evidence} == {first.id, second.id}
        assert all(Path(item.screenshot_path).exists() for item in evidence)
        assert len(store.observations(first.id)) == 1
        assert report["variable_candidates"][0]["applied"] is False
        assert store.get_node(other.id).args["seconds"].value == 2
        restored = Dreamer(store).restore(report["soft_deleted"][0])
        assert restored.retention == 0
        assert len(store.observations(first.id)) == 2


def test_nightly_merge_preserves_deliberate_sequential_repetitions(tmp_path):
    image = tmp_path / "screen.png"
    Image.new("RGB", (32, 32), "white").save(image)
    with Store(tmp_path / "graph.sqlite3") as store:
        first = store.add_node(Node("wait", {"seconds": ArgumentBinding.fixed(1)}), image)
        second = store.add_node(Node("wait", {"seconds": ArgumentBinding.fixed(1)}), image)
        edge = store.add_edge(Edge(first.id, second.id))
        report = Dreamer(store).run()
        assert report["counts"]["merged"] == 0
        assert store.get_edge(edge.id).source != store.get_edge(edge.id).target
        assert len(store.list_nodes()) == 2


def test_nightly_merge_does_not_turn_nonadjacent_repetition_into_loop(tmp_path):
    image = tmp_path / "screen.png"
    Image.new("RGB", (32, 32), "white").save(image)
    with Store(tmp_path / "graph.sqlite3") as store:
        first = store.add_node(Node("wait", {"seconds": ArgumentBinding.fixed(1)}), image)
        middle = store.add_node(Node("wait", {"seconds": ArgumentBinding.fixed(2)}), image)
        last = store.add_node(Node("wait", {"seconds": ArgumentBinding.fixed(1)}), image)
        store.add_edge(Edge(first.id, middle.id))
        store.add_edge(Edge(middle.id, last.id))
        report = Dreamer(store).run()
        assert report["counts"]["merged"] == 0
        assert len(store.list_nodes()) == 3
