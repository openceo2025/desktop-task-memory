import pytest

from r10a.experience import Basis, DecidedBy, Risk
from r10a.maturity import Level
from r10a.pilot import (BOLD, CAREFUL, REHEARSAL, Done, Grounding, Kind, Option, Pick, Pilot, Profile, Proposal,
                        Situation, consistent_choice, profile_for)


def option(name="a", level=Level.SHOWN, grounding=Grounding.UNIQUE, **fields):
    return Option(name, "edge:" + name, "「" + name + "」を押す", level, grounding, **fields)


def situation(*options, frontier=False, human=False, local=True, done=Done.NO, **fields):
    return Situation(tuple(options), done, bool(options), frontier, human, local, **fields)


def test_the_same_screen_is_tried_with_a_frontier_brain_and_stopped_without_one():
    shown = option(level=Level.SHOWN)
    # A frontier is watching: the local model may try what it was only shown.
    bold = Pilot(BOLD).resolve_local(situation(shown, frontier=True), "a")
    assert (bold.kind, bold.decided_by, bold.approval, bold.why) == (Kind.ACT, DecidedBy.LOCAL, False, "local_choice")
    # Alone with a person: the same choice becomes a proposal the person approves.
    asked = Pilot(CAREFUL).resolve_local(situation(shown, human=True), "a")
    assert (asked.kind, asked.approval, asked.why) == (Kind.ACT, True, "local_proposal")
    # Alone with nobody: it does not send the input.
    alone = Pilot(CAREFUL).resolve_local(situation(shown), "a")
    assert (alone.kind, alone.why) == (Kind.STOP, "immature_option")
    assert profile_for(frontier=True) is BOLD and profile_for(frontier=False) is CAREFUL
    assert profile_for(frontier=True, rehearsal=True) is REHEARSAL


def test_reflex_needs_a_sole_mature_option_and_never_a_model():
    for profile, enough, too_young in ((BOLD, Level.DRILLED, Level.SHOWN), (CAREFUL, Level.PROVEN, Level.DRILLED)):
        pilot = Pilot(profile)
        reflex = pilot.decide(situation(option(level=enough)))
        assert (reflex.kind, reflex.decided_by, reflex.basis, reflex.why) == (
            Kind.ACT, DecidedBy.REFLEX, Basis.MEMORY, "sole_mature_option")
        assert reflex.preview == profile.preview_reflex
        assert pilot.decide(situation(option(level=too_young))).kind is Kind.CONSULT_LOCAL
        # Two mature options are a choice, and a choice is not a reflex.
        assert pilot.decide(situation(option("a", enough), option("b", enough))).kind is Kind.CONSULT_LOCAL
        # A setback suspends the reflex until the unit succeeds again.
        assert pilot.decide(situation(option(level=enough, shaky=True))).kind is Kind.CONSULT_LOCAL
    pinned = Pilot(CAREFUL).decide(situation(option("a"), option("b", pinned=True)))
    assert (pinned.option.id, pinned.why) == ("b", "human_pinned")       # 「違う、こっち」 holds without a model


def test_where_memory_ends_the_step_goes_up_exactly_one_level():
    pilot = Pilot(BOLD)
    nothing = Situation((), Done.UNKNOWN, False, True, True, True)
    assert (pilot.decide(nothing).kind, pilot.decide(nothing).why) == (Kind.ESCALATE, "unknown_screen")
    hidden = situation(option(grounding=Grounding.ABSENT), option("b", grounding=Grounding.AMBIGUOUS), frontier=True)
    assert pilot.decide(hidden).why == "no_grounded_option"
    assert Pilot(CAREFUL).decide(situation(option(grounding=Grounding.ABSENT), human=True)).kind is Kind.ASK_HUMAN
    assert Pilot(CAREFUL).decide(situation(option(grounding=Grounding.ABSENT))).kind is Kind.STOP
    assert pilot.resolve_local(situation(option(), frontier=True), None).why == "local_uncertain"
    assert pilot.decide(situation(option(), frontier=True, stalled=BOLD.stall_limit)).why == "stalled"
    assert pilot.decide(situation(option(), frontier=True, local=False)).why == "no_local_brain"
    assert pilot.decide(situation(option(level=Level.PROVEN), done=Done.YES)).kind is Kind.DONE
    assert Pilot(BOLD, max_steps=3).decide(situation(option(), frontier=True, steps=3)).kind is Kind.STOP
    with pytest.raises(ValueError, match="not on offer"):
        pilot.resolve_local(situation(option()), "zzz")
    with pytest.raises(ValueError, match="not uniquely visible"):
        pilot.resolve_local(situation(option(grounding=Grounding.AMBIGUOUS), option("b")), "a")


def test_irreversible_inputs_wait_for_a_person_whichever_brain_chose_them():
    submit = option(level=Level.PROVEN, risk=Risk.COMMIT)
    for pilot in (Pilot(BOLD), Pilot(CAREFUL)):
        with_person = pilot.decide(situation(submit, frontier=True, human=True))
        assert (with_person.kind, with_person.approval) == (Kind.ACT, True)
        assert pilot.decide(situation(submit, frontier=True)).why == "approval_unavailable"
    flagged = Pilot(BOLD).decide(situation(option(level=Level.PROVEN, requires_approval=True), human=True))
    assert flagged.approval
    send = Proposal("novel", primitive="click_left", args={"target": [1, 2]}, intent="送信する",
                    expect="送信済みと表示される", risk="commit")
    assert Pilot(BOLD).resolve_frontier(situation(frontier=True, human=True), send).approval
    assert Pilot(BOLD).resolve_frontier(situation(frontier=True), send).kind is Kind.STOP


def test_only_a_frontier_under_a_bold_profile_may_invent_and_only_within_budget():
    click = Proposal("novel", primitive="click_left", args={"target": [1, 2]}, intent="設定を開く", expect="設定画面")
    explored = Pilot(BOLD).resolve_frontier(situation(frontier=True), click)
    assert (explored.kind, explored.decided_by, explored.basis, explored.why) == (
        Kind.ACT, DecidedBy.FRONTIER, Basis.NOVEL, "brain_explores")
    # Memory had a usable option and the frontier ignored it: allowed, but visible.
    assert Pilot(BOLD).resolve_frontier(situation(option(), frontier=True), click).why == "brain_overrides_memory"
    spent = situation(frontier=True, human=True, novel_used=BOLD.novel_budget)
    assert Pilot(BOLD).resolve_frontier(spent, click).why == "novel_budget_spent"
    assert Pilot(CAREFUL).resolve_frontier(situation(frontier=True, human=True), click).why == "novel_not_allowed"
    followed = Pilot(BOLD).resolve_frontier(situation(option(), frontier=True), Proposal("follow", option_id="a"))
    assert (followed.decided_by, followed.basis) == (DecidedBy.FRONTIER, Basis.MEMORY)
    assert Pilot(BOLD).resolve_frontier(situation(frontier=True), Proposal("done", text="使用量が表示された")).kind is Kind.DONE
    assert Pilot(BOLD).resolve_frontier(situation(frontier=True), Proposal("giveup", text="権限がない")).kind is Kind.STOP


def test_an_invented_action_must_say_what_it_is_for_and_what_it_should_cause():
    with pytest.raises(ValueError, match="intent and its expected result"):
        Proposal("novel", primitive="click_left", args={"target": [1, 2]}, intent="設定を開く")
    with pytest.raises(ValueError, match="Invalid click_left arguments"):
        Proposal("novel", primitive="click_left", args={"text": "x"}, intent="a", expect="b")
    with pytest.raises(ValueError):
        Proposal("novel", primitive="teleport", args={}, intent="a", expect="b")
    with pytest.raises(ValueError):
        Proposal("done")


def test_profiles_cannot_be_configured_to_execute_the_unseen_or_invert_trust():
    with pytest.raises(ValueError):
        Profile("x", Level.SHOWN, Level.DRILLED, Level.SHOWN, False, 0, 2, .7, .1)   # reflex below local
    with pytest.raises(ValueError):
        Profile("x", Level.PROVEN, Level.DRILLED, Level.UNSEEN, False, 0, 2, .7, .1)  # proposing the unseen
    with pytest.raises(ValueError):
        Profile("x", Level.PROVEN, Level.DRILLED, Level.SHOWN, False, 5, 2, .7, .1)   # budget without permission


def test_confidence_thresholds_follow_the_profile():
    pick = Pick("a", probability=0.65, margin=0.12)
    assert Pilot(BOLD).confident(pick) and not Pilot(CAREFUL).confident(pick)
    assert not Pilot(BOLD).confident(Pick("a", 0.99, 0.9, complete=False))            # a truncated distribution
    assert not Pilot(BOLD).confident(Pick("ASK", 0.99, 0.9))


def test_an_answer_that_follows_the_option_order_is_noise_not_a_choice():
    items = [option(name) for name in "abcd"]
    first_listed = lambda order: (order[0].id, True)                                   # position bias
    assert consistent_choice(first_listed, items, "step-1") is None
    assert consistent_choice(first_listed, items, "step-1", permutations=1) is not None  # one order cannot reveal it
    steady = lambda order: ("c", True)
    assert consistent_choice(steady, items, "step-1") == "c"
    assert consistent_choice(lambda order: ("c", False), items, "step-1") is None
    assert consistent_choice(lambda order: ("ASK", True), items, "step-1") is None
    orders = []
    consistent_choice(lambda order: (orders.append([o.id for o in order]) or "c", True), items, "step-1", 3)
    again = []
    consistent_choice(lambda order: (again.append([o.id for o in order]) or "c", True), items, "step-1", 3)
    assert orders == again and len({tuple(order) for order in orders}) > 1             # reproducible, and really reordered
