from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from PIL import Image

from r10a.schema import ArgumentBinding, BindingKind, Edge, Node, Primitive, ValueType
from r10a.store import Store


@pytest.fixture
def image_path(tmp_path):
    path = tmp_path / "screen.png"
    Image.new("RGB", (64, 48), "navy").save(path)
    return path


@pytest.fixture
def store(tmp_path):
    with Store(tmp_path / "graph.sqlite3") as result:
        yield result


def click(label="click", **kwargs):
    return Node(Primitive.CLICK_LEFT, {"target": ArgumentBinding.fixed([10, 20], ValueType.POINT)}, label=label, **kwargs)


def test_owned_evidence_and_graph_survive_restart(tmp_path, image_path):
    path = tmp_path / "persistent.sqlite3"
    original = image_path.read_bytes()
    with Store(path) as db:
        source = db.add_node(click(embedding=[1, 0], embedding_model="test"), image_path, raw_event={"button": "left", "timestamp": 42})
        target = db.add_node(Node("key_chord", {"keys": ArgumentBinding.fixed(["ctrl", "v"])}), image_path)
        edge = db.add_edge(Edge(source.id, target.id, kind="return"))
        obs = db.observations(source.id)[0]
        assert Path(obs.screenshot_path).parent == db.asset_dir
        image_path.unlink()
    with Store(path) as db:
        assert db.get_node(source.id).embedding == [1, 0]
        assert db.outgoing(source.id)[0].id == edge.id
        assert db.get_node(target.id).primitive == "key_chord"
        restored = db.observations(source.id)[0]
        assert Path(restored.screenshot_path).read_bytes() == original
        assert restored.raw_event == {"button": "left", "timestamp": 42}


def test_failed_evidence_does_not_create_node(store, tmp_path):
    with pytest.raises(FileNotFoundError):
        store.add_node(click(), tmp_path / "missing.png")
    assert store.counts()["nodes"] == 0


def test_graph_display_preserves_latest_visible_images_and_excludes_vectors(store, image_path, tmp_path):
    node = store.add_node(click(embedding=[1, 0], embedding_model='test'), image_path)
    first = store.observations(node.id)[0]
    result = tmp_path/'result.png'
    Image.new('RGB',(64,48),'green').save(result)
    store.attach_outcome(first.id,result)
    second = store.record_observation(node.id,result)
    deleted = store.record_observation(node.id,image_path)
    store.soft_delete_observation(deleted.id)
    nodes, edges, archived = store.graph_view(embeddings=False)
    assert 'embedding' not in nodes[0] and not edges
    assert nodes[0]['observation_image'] == second.screenshot_path
    assert nodes[0]['observation_after'] == store.get_observation(first.id).raw_event['outcomes'][-1]['screenshot_path']
    assert [entry['id'] for entry in archived] == [deleted.id]
    assert store.graph_view()[0][0]['embedding'] == [1,0]


def test_transaction_rolls_back_graph_and_log(store, image_path):
    with pytest.raises(RuntimeError):
        with store.transaction():
            store.add_node(click(), image_path)
            store.log_event("trial", {"candidate": 1})
            raise RuntimeError("cancel transaction")
    assert store.counts()["nodes"] == 0
    assert store.counts()["observations"] == 0
    assert store.counts()["events"] == 0


def test_embedding_is_fixed_while_metadata_can_change(store, image_path):
    node = store.add_node(click(embedding=[1, 0], embedding_model="fixed"), image_path)
    node.metadata["important"] = True
    store.save_node(node)
    node.embedding = [0, 1]
    with pytest.raises(ValueError, match="immutable"):
        store.save_node(node)
    assert store.get_node(node.id).embedding == [1, 0]
    assert store.get_node(node.id).metadata["important"] is True


def test_cosine_search_uses_graph_node_identity_and_model(store, image_path):
    near = store.add_node(click(embedding=[1, 0], embedding_model="fixed"), image_path)
    store.add_node(click(embedding=[0, 1], embedding_model="fixed"), image_path)
    store.add_node(click(embedding=[1, 0], embedding_model="other"), image_path)
    matches = store.search([1, 0], model="fixed")
    assert len(matches) == 2
    assert matches[0][0].id == near.id
    assert matches[0][1] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="Multiple embedding spaces"):
        store.search([1, 0])


def test_soft_delete_restores_original_evidence_and_retention(store, image_path):
    node = store.add_node(click(), image_path, raw_event={"event": "first"})
    original = store.observations(node.id)[0]
    with pytest.raises(ValueError, match="last"):
        store.soft_delete_observation(original.id)
    store.record_observation(node.id, image_path, raw_event={"event": "second"})
    store.soft_delete_observation(original.id)
    assert len(store.observations(node.id)) == 1
    assert len(store.observations(node.id, include_deleted=True)) == 2
    assert Path(original.screenshot_path).is_file()
    restored = store.restore_observation(original.id, effective=True)
    assert restored.raw_event == {"event": "first"}
    assert restored.retention == 1
    assert len(store.observations(node.id)) == 2


def test_restore_without_trial_does_not_claim_effectiveness(store, image_path):
    node = store.add_node(click(), image_path)
    original = store.observations(node.id)[0]
    store.record_observation(node.id, image_path)
    store.soft_delete_observation(original.id)
    assert store.restore_observation(original.id).retention == 0


def test_same_coordinates_on_different_screen_are_not_same_target(store, image_path, tmp_path):
    other_image = tmp_path / "other.png"
    Image.new("RGB", (64, 48), "red").save(other_image)
    first = store.add_node(click(), image_path)
    second = store.add_node(click(), other_image)
    with pytest.raises(ValueError, match="evidence"):
        store.merge_nodes(first.id, second.id)


def test_merge_keeps_all_origins_and_redirects_directed_edges(store, image_path):
    first = store.add_node(click(), image_path, raw_event={"original": 1})
    second = store.add_node(click(), image_path, raw_event={"original": 2})
    other = store.add_node(Node("wait", {"seconds": ArgumentBinding.fixed(.1)}), image_path)
    incoming = store.add_edge(Edge(other.id, second.id, kind="normal"))
    returning = store.add_edge(Edge(second.id, other.id, kind="return"))
    store.merge_nodes(first.id, second.id)
    assert len(store.list_nodes()) == 2
    assert len(store.list_nodes(include_merged=True)) == 3
    observations = store.observations(first.id, include_deleted=True)
    assert {item.node_id for item in observations} == {first.id, second.id}
    assert {item.raw_event["original"] for item in observations} == {1, 2}
    assert store.get_edge(incoming.id).target == first.id
    assert store.get_edge(returning.id).source == first.id
    assert store.get_edge(returning.id).kind == "return"
    assert store.get_node(second.id).merged_into == first.id


def test_merge_rejects_different_input_method_or_context(store, image_path):
    left = store.add_node(click(), image_path)
    right = store.add_node(Node("click_right", {"target": ArgumentBinding.fixed([10, 20])}), image_path)
    other_context = store.add_node(click(metadata={"context": "send final"}), image_path)
    for other in (right, other_context):
        with pytest.raises(ValueError, match="identical"):
            store.merge_nodes(left.id, other.id)
    assert store.counts()["nodes"] == 3


def test_parallel_capture_keeps_every_observation(store, image_path):
    node = store.add_node(click(), image_path)
    def capture(index):
        observation = store.record_observation(node.id, image_path, raw_event={"index": index})
        store.log_event("capture", {"observation_id": observation.id}, session_id="parallel")
    with ThreadPoolExecutor(max_workers=6) as workers:
        list(workers.map(capture, range(24)))
    assert len(store.observations(node.id)) == 25
    assert len(store.list_events(limit=100, session_id="parallel")) == 24
    assert len(store.list_events(limit=3, kind="capture")) == 3


def test_primitive_contracts_reject_combined_and_invalid_actions():
    with pytest.raises(ValueError):
        Node("click_and_type", {})
    with pytest.raises(ValueError, match="unknown"):
        Node("click_left", {"target": ArgumentBinding.fixed([1, 2]), "text": ArgumentBinding.fixed("secret")})
    with pytest.raises(ValueError):
        Node("wait", {"seconds": ArgumentBinding.fixed(-1)})
    with pytest.raises(ValueError):
        Node("key_chord", {"keys": ArgumentBinding.fixed([])})
    binding = ArgumentBinding(BindingKind.SLOT, "cursor", ValueType.POINT)
    assert Node("click_left", {"target": binding}).args["target"].value == "cursor"


def test_exact_signature_index_tracks_updates_merge_and_existing_databases(store, image_path):
    first = store.add_node(click(metadata={"signature": "a"}), image_path)
    second = store.add_node(click(metadata={"signature": "b"}), image_path)
    assert [node.id for node in store.find_nodes_by_signature("a")] == [first.id]
    second.metadata["signature"] = "a"
    store.save_node(second)
    assert store.find_nodes_by_signature("b") == []
    assert len(store.find_nodes_by_signature("a")) == 2
    store.merge_nodes(first.id, second.id)
    assert [node.id for node in store.find_nodes_by_signature("a")] == [first.id]
    # Simulate a database created before the independent index table existed.
    with store.transaction():
        store._conn.execute("DELETE FROM node_signatures")
    with Store(store.path) as reopened:
        assert [node.id for node in reopened.find_nodes_by_signature("a")] == [first.id]


def test_signature_lookup_uses_sqlite_index(store):
    plan = store._conn.execute("EXPLAIN QUERY PLAN SELECT n.data FROM node_signatures s JOIN nodes n ON n.id=s.node_id WHERE s.signature=? AND n.merged_into IS NULL", ("target",)).fetchall()
    assert any("node_signature_lookup" in row[3] for row in plan)
