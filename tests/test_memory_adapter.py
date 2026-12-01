"""Memory.view, plan and verify on synthetic screens: what memory may offer, and
what it must refuse to offer."""
import hashlib
import shutil

import pytest

from memory_world import JOB_VECTOR, World, button, embedder, screen
from r10a.experience import Result
from r10a.maturity import Level, MaturityBook
from r10a.memory_adapter import (MAX_GROUNDINGS, Cursor, GraphMemory, load_index, seed_demonstrations)
from r10a.navigator import Action, Planned
from r10a.pilot import Done, Grounding, Pilot, Situation, CAREFUL

GOAL = "使用量を表示して"
TAB = (40, 160)                  # top-left of the usage tab on the settings screen
SETTINGS = screen((1, (40, 100)), (2, TAB))
USAGE = screen((1, (40, 100)), (2, TAB), (9, (300, 40)))
HEADING = (290, 30, 360, 84)


@pytest.fixture
def usage(tmp_path):
    """One demonstrated click from the settings screen to the usage page."""
    world = World(tmp_path / "data")
    click = world.step("click_left", SETTINGS, (TAB[0] + 24, TAB[1] + 16))
    world.procedure("click_left: 使用状況", [click], completion=world.completion(USAGE, HEADING))
    root = world.publish()
    book = MaturityBook(tmp_path / "experience.sqlite3")
    index = load_index(root)
    seed_demonstrations(index, book)
    memory = GraphMemory(index, book, embed=embedder({GOAL: JOB_VECTOR}), assets=tmp_path / "frames")
    yield memory, click, root
    book.close()


def test_a_target_moved_on_screen_is_clicked_where_it_is_now(usage):
    memory, click, _ = usage
    moved = screen((1, (40, 100)), (2, (340, 260)))
    view = memory.view(GOAL, moved, None)
    [option] = view.options
    assert (option.unit, option.grounding, option.level) == ("node:" + click, Grounding.UNIQUE, Level.SHOWN)
    planned = memory.plan(option, moved)
    # Recorded at (64, 176); now the tab is drawn 300 right and 100 down.
    assert planned.action == Action("click_left", {"target": [364, 276]})
    assert planned.target_rect[:2] == [300, 242]        # the recorded crop, found where it is now


def test_an_absent_target_is_not_offered_and_a_duplicated_one_is_not_usable(usage):
    memory, click, _ = usage
    assert memory.view(GOAL, screen((1, (40, 100))), None).options == ()
    twice = screen((2, (40, 160)), (2, (400, 160)))
    [option] = memory.view(GOAL, twice, None).options
    assert option.grounding is Grounding.AMBIGUOUS and not option.usable
    # The pilot never acts on it: not even a person is asked to approve a guess.
    s = Situation((option,), Done.NO, True, frontier=False, human=True, local=True)
    assert Pilot(CAREFUL).decide(s).why == "no_grounded_option"


def test_completion_evidence_on_screen_means_done_and_nothing_is_offered(usage):
    memory, _, _ = usage
    view = memory.view(GOAL, USAGE, None)
    assert (view.done, view.options) == (Done.YES, ())
    assert memory.view(GOAL, SETTINGS, None).done is Done.NO


def test_a_request_memory_does_not_know_finds_nothing_to_do(usage):
    memory, _, _ = usage
    view = memory.view("請求書を送って", SETTINGS, None)
    assert (view.options, view.done, view.located) == ((), Done.UNKNOWN, False)
    assert memory.job_for("請求書を送って") == ""


def test_a_procedure_can_be_entered_in_the_middle(tmp_path):
    world = World(tmp_path / "data")
    a, b, c = (screen((seed, (200, 200))) for seed in (3, 4, 5))
    first, second, third = (world.step("click_left", frame, (224, 216)) for frame in (a, b, c))
    world.procedure("三つ押す", [first, second, third])
    book = MaturityBook(tmp_path / "x.sqlite3")
    index = load_index(world.publish())
    memory = GraphMemory(index, book, embed=embedder({GOAL: JOB_VECTOR}), assets=tmp_path / "frames")
    [option] = memory.view(GOAL, b, None).options          # the first step was already done by hand
    assert option.unit == "node:" + second and option.grounding is Grounding.UNIQUE
    book.close()


def test_view_work_is_bounded_however_large_the_procedure(tmp_path):
    world = World(tmp_path / "data")
    path = [world.step("click_left", screen((100 + i, (200, 200))), (224, 216)) for i in range(40)]
    world.procedure("長い手順", path)
    book = MaturityBook(tmp_path / "x.sqlite3")
    embed = embedder({GOAL: JOB_VECTOR})
    memory = GraphMemory(load_index(world.publish()), book, embed=embed, assets=tmp_path / "frames")
    nothing_there = screen((7, (10, 10)))
    for _ in range(3):
        assert memory.view(GOAL, nothing_there, None).options == ()
        assert memory.last_view["groundings"] <= MAX_GROUNDINGS
    assert len(embed.calls) == 1                           # one search per request, not per frame
    book.close()


def test_from_where_the_body_stands_memory_follows_edges_through_moves_but_not_held_inputs(tmp_path):
    world = World(tmp_path / "data")
    here = screen((3, (100, 100)), (4, (300, 100)), (6, (500, 100)))
    start = world.step("click_left", here, (124, 116))
    hover = world.step("move", here, (300, 120))
    onward = world.step("click_left", here, (324, 116))
    press = world.step("mouse_down", here, (524, 116), args={"button": "left"})
    shortcut = world.step("key_chord", here, args={"keys": ["ctrl", "c"]})
    typed = world.step("type_text", here, args={"text": "昔の値"})
    world.procedure("進む", [start, hover, onward])
    world.edge(start, press), world.edge(start, shortcut), world.edge(start, typed)
    book = MaturityBook(tmp_path / "x.sqlite3")
    index = load_index(world.publish())
    memory = GraphMemory(index, book, embed=embedder({GOAL: JOB_VECTOR}), assets=tmp_path / "frames")
    view = memory.view(GOAL, here, Cursor(("procedure-0",), start))
    first_edge = next(e for e, t in index.outgoing[start] if t == hover)
    shortcut_edge = next(e for e, t in index.outgoing[start] if t == shortcut)
    assert {o.unit: o.grounding for o in view.options} == {
        "edge:" + first_edge: Grounding.UNIQUE,              # the click after the move
        "edge:" + shortcut_edge: Grounding.NOT_NEEDED}       # a key needs no target
    # Held inputs end the walk; a recorded text is an old value and never offered.
    planned = memory.plan(view.options[0], here)
    assert (planned.node_id, planned.action.args["target"]) == (onward, [324, 116])
    # Without a cursor, a key is not a way into a procedure.
    assert all(o.grounding is not Grounding.NOT_NEEDED for o in memory.view(GOAL, here, None).options)
    book.close()


def test_verify_says_matched_only_when_something_new_that_memory_expected_appears(tmp_path):
    world = World(tmp_path / "data")
    a, b = screen((3, (100, 100))), screen((4, (300, 100)))
    first, second = world.step("click_left", a, (124, 116)), world.step("click_left", b, (324, 116))
    world.procedure("二つ", [first, second])
    book = MaturityBook(tmp_path / "x.sqlite3")
    memory = GraphMemory(load_index(world.publish()), book, embed=embedder({GOAL: JOB_VECTOR}),
                         assets=tmp_path / "frames", verify_timeout=0.2)
    memory.view(GOAL, a, None)
    planned = Planned(Action("click_left", {"target": [124, 116]}), unit="node:" + first, node_id=first)
    assert memory.verify(planned, a, a) is Result.UNCHANGED
    assert memory.verify(planned, a, b) is Result.MATCHED                 # the next target appeared
    assert memory.verify(planned, a, screen((8, (300, 300)))) is Result.MISMATCH
    # The next target was already there before the input: its presence proves nothing.
    both = screen((3, (100, 100)), (4, (300, 100)))
    assert memory.verify(planned, both, screen((4, (300, 100)), (8, (0, 0)))) is Result.CHANGED
    # An invented input has no stored expectation to meet.
    novel = Planned(Action("click_left", {"target": [1, 1]}))
    assert memory.verify(novel, a, b) is Result.CHANGED
    book.close()


def test_human_demonstrations_are_shown_never_more_and_r10_replays_are_not_demonstrations(tmp_path):
    world = World(tmp_path / "data")
    frame = screen((3, (100, 100)), (4, (300, 100)))
    by_hand = world.step("click_left", frame, (124, 116))
    by_r10 = world.step("click_left", frame, (324, 116), actor="r10")
    world.procedure("手で", [by_hand])
    world.procedure("R10が", [by_r10])
    book = MaturityBook(tmp_path / "x.sqlite3")
    index = load_index(world.publish())
    assert seed_demonstrations(index, book) == 2           # the hand's step and its job
    assert seed_demonstrations(index, book) == 0           # idempotent
    assert book.get("node:" + by_hand).level is Level.SHOWN
    assert book.get("job:job-0").level is Level.SHOWN
    assert book.get("node:" + by_r10).level is Level.UNSEEN
    assert book.get("job:job-1").level is Level.UNSEEN
    book.close()


def test_a_copied_memory_is_read_in_place_without_writing_or_reaching_back(usage, tmp_path):
    memory, click, root = usage
    copy = tmp_path / "copy"
    shutil.copytree(root, copy)
    shutil.rmtree(root)                                    # the original must not be needed
    digests = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in copy.glob("*.sqlite3")}
    index = load_index(copy)
    step = index.steps[click]
    assert step.crop.startswith(str(copy)) and step.frame.startswith(str(copy))
    assert all(index.procedures["procedure-0"].completion["template"].startswith(str(copy)) for _ in [0])
    book = MaturityBook(tmp_path / "other.sqlite3")
    GraphMemory(index, book, embed=embedder({GOAL: JOB_VECTOR}), assets=tmp_path / "f").view(GOAL, SETTINGS, None)
    assert {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in copy.glob("*.sqlite3")} == digests
    book.close()


def test_plan_never_falls_back_to_recorded_coordinates(usage):
    memory, _, _ = usage
    [option] = memory.view(GOAL, SETTINGS, None).options
    with pytest.raises(RuntimeError):
        memory.plan(option, screen((1, (40, 100))))        # the target is gone from this frame


def test_sketch_cuts_the_target_from_the_current_frame(usage):
    from r10a.pilot import Proposal
    memory, _, _ = usage
    planned = memory.sketch(Proposal("novel", primitive="click_left", args={"target": [64, 176]},
                                     intent="使用状況を開く", expect="使用状況の見出し"), SETTINGS)
    assert planned.target_rect == [0, 142, 134, 68] and planned.unit == ""
    with pytest.raises(ValueError):
        memory.sketch(Proposal("novel", primitive="click_left", args={"target": [9999, 5]},
                               intent="外", expect="なし"), SETTINGS)


def test_an_option_is_described_by_the_words_on_its_own_recorded_line(usage):
    from types import SimpleNamespace as Word
    memory, click, _ = usage
    # Recorded click at (64, 176). The reader sees a label beside it on the same
    # line, and a closer-looking word on the line below that must not be used.
    def read(strip):
        return [Word(text="◎使用状況", bbox=(150, 30, 210, 46)), Word(text="請求", bbox=(0, 62, 30, 78))]
    memory.read_text = read
    [option] = memory.view(GOAL, SETTINGS, None).options
    assert option.label.startswith("「使用状況」をクリック")
    memory.read_text, memory._target_texts = (lambda strip: []), {}
    memory._sightings.clear()
    [option] = memory.view(GOAL, screen((1, (40, 100)), (2, TAB), (6, (500, 300))), None).options
    assert option.label.startswith("クリック")                 # no words: no invented ones


# -- the picture changed, the words did not ------------------------------------
from types import SimpleNamespace as Word  # noqa: E402

from memory_world import SIZE  # noqa: E402
from r10a.memory_adapter import _lines, _same_words  # noqa: E402
from r10a.pilot import BOLD, Kind  # noqa: E402

# Recorded click at (64, 176); the reader is given a 384x80 strip from (0, 136).
# The label sits right of the pointer, centred at (120, 176): the person clicked
# 56 px left of its centre (an icon, say).
RECORDED_LINE = [Word(text="仞使用状況", bbox=(90, 32, 150, 48)), Word(text="請求", bbox=(0, 62, 30, 78))]
REORDERED = screen((1, (40, 100)))          # the tab's picture is gone: a menu was reordered


def reader(live_words):
    """OCR: the recorded strip reads ``RECORDED_LINE``; a whole current frame
    reads ``live_words``. Calls on whole frames are counted."""
    def read(image):
        if image.size == SIZE:
            read.frames += 1
            return list(live_words)
        return list(RECORDED_LINE)
    read.frames = 0
    return read


def test_when_the_picture_changed_the_recorded_words_find_the_target_once(usage):
    memory, click, _ = usage
    memory.read_text = reader([Word(text="使用状況", bbox=(400, 300, 460, 316))])
    [option] = memory.view(GOAL, REORDERED, None).options
    assert (option.unit, option.grounding) == ("node:" + click, Grounding.UNIQUE)
    planned = memory.plan(option, REORDERED)
    # Where the pointer stood beside the words, on their line: 56 px left of
    # their centre (430, 308). Not the recorded (64, 176).
    assert planned.action == Action("click_left", {"target": [374, 308]})
    x, y, w, h = planned.target_rect
    assert x <= 366 and x + w >= 460 and y <= 300 and y + h >= 316
    # The unit was proven on a picture this is not: nobody acts on it alone.
    assert option.shaky
    proven = type(option)(**{**option.__dict__, "level": Level.PROVEN})
    for profile in (BOLD, CAREFUL):
        alone = Pilot(profile).decide(Situation((proven,), Done.NO, True, frontier=False, human=False, local=False))
        assert alone.kind is not Kind.ACT
        with_person = Pilot(profile).resolve_local(
            Situation((proven,), Done.NO, True, frontier=False, human=True, local=True), proven.id)
        assert with_person.kind is Kind.ACT and with_person.approval


def test_words_seen_twice_or_only_inside_a_longer_line_do_not_ground(usage):
    memory, _, _ = usage
    memory.read_text = reader([Word(text="使用状況", bbox=(400, 300, 460, 316)),
                               Word(text="使用状況", bbox=(100, 40, 160, 56))])
    [option] = memory.view(GOAL, REORDERED, None).options
    assert option.grounding is Grounding.AMBIGUOUS and not option.usable
    # "使用状況" as one word of the line "使用状況レポート" is not that label.
    memory.read_text = reader([Word(text="使用状況", bbox=(400, 300, 460, 316)),
                               Word(text="レポート", bbox=(462, 300, 520, 316)),
                               Word(text="使用状況レポート", bbox=(400, 300, 520, 316))])
    later = screen((1, (40, 100)))                         # the next look is a new frame
    view = memory.view(GOAL, later, None)
    assert (view.options, view.located) == ((), False)
    with pytest.raises(RuntimeError):                      # and plan does not guess either
        memory.plan(option, later)


def test_label_matching_tolerates_one_misread_icon_and_nothing_more():
    assert _same_words("仞使用状況", "使用状況") and _same_words("使用状況", "使用状況")
    assert not _same_words("使用状況", "使用状況分析")      # two more characters: another label
    assert not _same_words("使用", "使用状況")
    assert not _same_words("仞使", "使")                     # one character identifies nothing
    words = [Word(text="Chrome", bbox=(242, 96, 284, 105)), Word(text="Experiment", bbox=(288, 96, 355, 108)),
             Word(text="ChromeExperiment", bbox=(242, 96, 355, 108)), Word(text="使用状況", bbox=(42, 560, 98, 573))]
    assert [w.text for w in _lines(words)] == ["ChromeExperiment", "使用状況"]


def test_reading_words_stays_inside_the_budget_and_reads_each_frame_once(tmp_path):
    world = World(tmp_path / "data")
    path = [world.step("click_left", screen((100 + i, (200, 200))), (224, 216)) for i in range(40)]
    world.procedure("長い手順", path)
    book = MaturityBook(tmp_path / "x.sqlite3")
    memory = GraphMemory(load_index(world.publish()), book, embed=embedder({GOAL: JOB_VECTOR}),
                         assets=tmp_path / "frames")
    memory.read_text = reader([])                          # every target has words; the screen has none
    for seed in (7, 8, 9):
        assert memory.view(GOAL, screen((seed, (10, 10))), None).options == ()
        assert memory.last_view["groundings"] <= MAX_GROUNDINGS
    assert memory.read_text.frames == 3
    book.close()


def test_a_step_is_finished_by_any_demonstration_that_ended_there(tmp_path):
    """The request ranked an unrelated procedure first, and the procedure it
    followed holds completion evidence the screen no longer shows; another
    demonstration that ended at the same step holds evidence it does."""
    world = World(tmp_path / "data")
    elsewhere = world.step("click_left", screen((5, (400, 300))), (424, 316))
    click = world.step("click_left", SETTINGS, (TAB[0] + 24, TAB[1] + 16))
    world.procedure("別の仕事", [elsewhere])                                       # job-0, ranked first
    old_page = world.completion(screen((8, (300, 40))), HEADING)
    world.procedure("使用状況 / 利用状況分析", [click], completion=old_page)        # job-1
    world.procedure("click_left: 使用状況", [click], completion=world.completion(USAGE, HEADING),
                    vector=[0.0, 0.0, 1.0] + [0.0] * 765)                          # job-2, never searched
    book = MaturityBook(tmp_path / "x.sqlite3")
    memory = GraphMemory(load_index(world.publish()), book, embed=embedder({GOAL: JOB_VECTOR}),
                         assets=tmp_path / "frames", verify_timeout=0.2)
    assert memory.job_for(GOAL) == "job-0"
    [option] = memory.view(GOAL, SETTINGS, None).options
    assert memory.last_view["procedures"] == ["procedure-0", "procedure-1"]
    planned = memory.plan(option, SETTINGS)
    assert memory.verify(planned, SETTINGS, USAGE) is Result.MATCHED
    assert memory.verify(planned, SETTINGS, screen((1, (40, 100)), (8, (500, 300)))) is Result.MISMATCH
    followed = []
    memory.on_job = followed.append
    cursor = memory.advance(None, planned, Result.MATCHED)
    assert cursor == Cursor(("procedure-1", "procedure-2"), click) and followed == ["job-1"]
    assert memory.view(GOAL, USAGE, cursor).done is Done.YES
    assert memory.view(GOAL, SETTINGS, cursor).done is Done.NO
    # No progress, no change of job.
    memory.advance(None, planned, Result.UNCHANGED)
    assert followed == ["job-1"]
    book.close()
