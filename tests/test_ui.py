"""UI contract tests do not capture or operate the user's desktop."""
import threading

from r10a.schema import Primitive
from r10a.ui import CommandQueue, display_time, edge_endpoints, graph_positions, item_label, probability, probability_label


def test_node_labels_cover_schema_primitives_and_preserve_user_names():
    assert item_label({"primitive": Primitive.CLICK_LEFT}) == "左クリック"
    assert item_label({"primitive": Primitive.KEY_CHORD}) == "同時押し"
    assert item_label({"primitive": Primitive.CLICK_LEFT, "label": "申請を開く"}) == "申請を開く"


def test_graph_layout_keeps_cycles_and_disconnected_nodes_visible():
    nodes = [{"id": key} for key in "abcde"]
    edges = [{"source": "a", "target": "b"}, {"source": "b", "target": "a"},
             {"source": "c", "target": "c"}, {"source": "d", "target": "e"}]
    positions = graph_positions(nodes, edges)
    assert set(positions) == set("abcde")
    assert len(set(positions.values())) == len(nodes)
    assert positions["b"][0] > positions["a"][0]
    assert positions["e"][0] > positions["d"][0]
    assert positions == graph_positions(nodes, edges)


def test_missing_edges_and_nodes_do_not_break_graph():
    assert graph_positions([], [{"source": "absent", "target": "also-absent"}]) == {}
    assert edge_endpoints({"source_id": "a", "target_id": "b"}) == ("a", "b")


def test_probability_display_never_invents_invalid_certainty():
    assert probability("0.62") == 0.62
    assert probability(float("nan")) == 0
    assert probability(None) == 0
    assert probability(-1) == 0
    assert probability(2) == 1
    assert probability_label(None) == "未取得"
    assert probability_label(float("nan")) == "未取得"
    assert probability_label(0) == "0.0%"


def test_timeline_uses_client_japan_timezone_for_utc_evidence():
    assert display_time("2026-10-07T18:30:00+00:00") == "03:30:00"
    assert display_time("10:24:01") == "10:24:01"


def test_stop_bypasses_slow_command_and_invalidates_queued_actions():
    entered = threading.Event()
    unblock = threading.Event()
    stopped = threading.Event()
    completed = threading.Event()
    calls = []

    class Controller:
        def slow(self):
            calls.append("slow")
            entered.set()
            unblock.wait(2)
            completed.set()

        def forbidden(self):
            calls.append("forbidden")

        def stop(self):
            calls.append("stop")
            stopped.set()

    commands = CommandQueue(Controller())
    try:
        commands.submit("slow")
        assert entered.wait(1)
        commands.submit("forbidden")
        commands.submit("stop", urgent=True)
        assert stopped.wait(1)
        assert not completed.is_set()
        unblock.set()
        assert completed.wait(1)
        commands.worker.join(0.03)
        assert "forbidden" not in calls
        assert calls.count("stop") >= 1
    finally:
        unblock.set()
        commands.close()
        commands.worker.join(1)


def test_command_failures_are_reported_and_do_not_kill_worker():
    done = threading.Event()

    class Controller:
        def fail(self):
            raise ValueError("fixture failure")

        def continue_work(self):
            done.set()

    commands = CommandQueue(Controller())
    try:
        commands.submit("fail")
        commands.submit("continue_work")
        assert done.wait(1)
        method, _, error = commands.results.get(timeout=1)
        assert method == "fail"
        assert isinstance(error, ValueError)
    finally:
        commands.close()
        commands.worker.join(1)
