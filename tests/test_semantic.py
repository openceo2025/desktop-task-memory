from concurrent.futures import ThreadPoolExecutor

import pytest
from PIL import Image

from r10a.embedding import EmbeddingUnavailable
from r10a.semantic import SemanticIndex


class FakeEmbedder:
    model_id = "test-fixed-space-v1"
    dimension = 3

    def __init__(self):
        self.calls = []
        self.offline = False

    def encode(self, text="", image=None):
        self.calls.append(text)
        if self.offline:
            raise EmbeddingUnavailable("offline")
        if image is not None:
            return list(image.getpixel((0, 0)))
        return {"save": [1, 0, 0], "keep draft": [1, .1, 0], "delete": [0, 1, 0],
                "record audio": [0, 0, 1]}[text]


def test_cache_and_provenance_are_append_only(tmp_path):
    embedder = FakeEmbedder()
    index = SemanticIndex(tmp_path / "semantic.sqlite", embedder)
    first = index.index("a", "save", observation_id="obs1")
    repeated = index.index("a", "save", observation_id="obs1")
    later = index.index("a", "save", observation_id="obs2")
    another = index.index("b", "save", observation_id="obs3")
    assert first["source_hash"] == later["source_hash"] == another["source_hash"]
    assert repeated["cached"] and not repeated["created"]
    assert later["created"] and len(index.records("a")) == 2
    assert embedder.calls == ["save"]
    assert index.counts()["vectors"] == 1 and index.counts()["representations"] == 3
    index.close()


def test_query_ranks_best_per_node_and_allowed_filter(tmp_path):
    index = SemanticIndex(tmp_path / "semantic.sqlite", FakeEmbedder())
    index.index("a", "save")
    index.index("a", "keep draft")
    index.index("b", "delete")
    assert index.search("save")[0][0] == "a"
    assert len(index.search("save")) == 2
    assert index.search("save", allowed_ids={"b"}) == [("b", 0.)]
    assert index.search("save", allowed_ids=set()) == []
    index.close()


def test_recall_provenance_is_the_observation_that_actually_won_similarity(tmp_path):
    index=SemanticIndex(tmp_path/'semantic.sqlite',FakeEmbedder())
    try:
        index.index('same-node','delete',observation_id='latest-but-wrong')
        index.index('same-node','save',observation_id='actual-nearest')
        hit=index.search_hits('save')[0]
        assert hit['node_id']=='same-node' and hit['observation_id']=='actual-nearest'
        assert hit['text']=='save' and hit['score']==1. and hit['dimension']==3
        assert not index.search_hits('save',allowed_observations={'removed'})
    finally:index.close()


def test_other_models_do_not_mix_but_their_originals_remain(tmp_path):
    path = tmp_path / "semantic.sqlite"
    first = SemanticIndex(path, FakeEmbedder())
    first.index("a", "save")
    first.close()
    second_model = FakeEmbedder()
    second_model.model_id = "another-space"
    second = SemanticIndex(path, second_model)
    assert second.search("save") == []
    second.index("b", "delete")
    assert second.counts()["representations"] == 1
    assert second.counts()["total_representations"] == 2
    assert second.records()[0]["node_id"] == "b"
    second.close()


def test_revised_meaning_filters_old_vectors_without_deleting_them(tmp_path):
    index=SemanticIndex(tmp_path/'semantic.sqlite',FakeEmbedder())
    index.index('a','save');index.index('a','delete')
    assert index.search('save',allowed_texts_by_node={'a':{'delete'}})==[('a',0.)]
    assert index.search('save',allowed_texts_by_node={'a':{'not yet indexed'}})==[]
    assert len(index.records('a'))==2
    index.close()


def test_offline_does_not_insert_hash_features(tmp_path):
    embedder = FakeEmbedder()
    index = SemanticIndex(tmp_path / "semantic.sqlite", embedder)
    embedder.offline = True
    with pytest.raises(EmbeddingUnavailable, match="offline"):
        index.index("a", "save")
    assert index.counts()["representations"] == 0
    embedder.offline = False
    index.index("a", "save")
    embedder.offline = True
    with pytest.raises(EmbeddingUnavailable, match="offline"):
        index.search("save")
    assert index.index("a", "save")["cached"]  # exact stored evidence remains usable
    index.close()


def test_parallel_identical_index_requests_infer_once(tmp_path):
    embedder = FakeEmbedder()
    index = SemanticIndex(tmp_path / "semantic.sqlite", embedder)
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(lambda i: index.index(str(i), "save"), range(12)))
    assert len(rows) == 12 and embedder.calls == ["save"]
    assert index.counts()["nodes"] == 12
    index.close()


def test_image_sources_are_distinct_and_immutable(tmp_path):
    index = SemanticIndex(tmp_path / "semantic.sqlite", FakeEmbedder())
    red = index.index("a", "", image=Image.new("RGB", (8, 8), "red"))
    blue = index.index("a", "", image=Image.new("RGB", (8, 8), "blue"))
    assert red["source_hash"] != blue["source_hash"]
    assert red["image_sha256"] != blue["image_sha256"]
    assert len(index.records("a")) == 2
    assert index.search(image=Image.new("RGB", (8, 8), "red"))[0][1] == pytest.approx(1.)
    index.close()


def test_mutated_model_identity_is_refused(tmp_path):
    embedder = FakeEmbedder()
    index = SemanticIndex(tmp_path / "semantic.sqlite", embedder)
    embedder.model_id = "changed"
    with pytest.raises(EmbeddingUnavailable, match="changed"):
        index.counts()
    index.close()


def test_text_view_preserves_combined_evidence_and_observation_filter(tmp_path):
    index = SemanticIndex(tmp_path / "semantic.sqlite", FakeEmbedder())
    rows = index.index_views("save", "save", Image.new("RGB", (8, 8), "blue"), "obs")
    assert len(rows) == 2 and rows[0]["source_hash"] != rows[1]["source_hash"]
    assert rows[0]["image_sha256"] and not rows[1]["image_sha256"]
    assert {row["observation_id"] for row in rows} == {"obs"}
    assert index.search("save")[0] == ("save", 1.)
    assert index.search("save", allowed_observations=set()) == []
    assert index.counts()["representations"] == 2
    assert all(row["cached"] for row in index.index_views("save", "save", Image.new("RGB", (8, 8), "blue"), "obs"))
    index.close()


def test_off_revocation_also_applies_to_appended_text_view(tmp_path):
    index = SemanticIndex(tmp_path / "semantic.sqlite", FakeEmbedder())
    calls = []
    def should_commit():
        calls.append(True)
        return len(calls) == 1
    with pytest.raises(InterruptedError):
        index.index_views("a", "save", Image.new("RGB", (8, 8), "blue"), "obs", should_commit)
    assert index.counts()["representations"] == 1
    assert index.records()[0]["image_sha256"]
    index.close()
