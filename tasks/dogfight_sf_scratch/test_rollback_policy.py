"""Rollback rules (rollback_policy.py, Exp 24.8; ROLLBACK_DESIGN.md sections 3-5). Plain asserts:

    python -m tasks.dogfight_sf_scratch.test_rollback_policy

Steps are slice numbers. The scenarios are the ones agreed on in the design: a stuck point that is passed, one that is not
(three rollbacks, then the forced continuation from the best attempt), a trigger at another step, the stops.
"""
from tasks.dogfight_sf_scratch.rollback_policy import Eval, RollbackEngine, RollbackParams


def _engine(**kw):
    return RollbackEngine(RollbackParams(**{"end_step": 40, "max_total_slices": 400, **kw}))


def _feed(engine, scores):
    """[(step, score), ...] -> the decisions."""
    return [engine.on_eval(s, v) for s, v in scores]


def test_the_reference_is_the_mean_of_the_best_three_good_evals():
    e = _engine(threshold=10)
    assert e.reference() is None
    e.on_eval(1, 80)
    assert e.reference() == 80
    e.on_eval(2, 78)
    assert e.reference() == 79
    e.on_eval(3, 70)  # 70 > 79 - 10: good
    assert abs(e.reference() - (80 + 78 + 70) / 3) < 1e-9
    e.on_eval(4, 90)  # the best three now: 90, 80, 78
    assert abs(e.reference() - (90 + 80 + 78) / 3) < 1e-9
    assert [x.step for x in e.good] == [1, 2, 3, 4]


def test_the_first_eval_is_good_and_a_bad_eval_does_not_join_the_list():
    e = _engine(threshold=10)
    d = e.on_eval(1, 5.0)
    assert d.kind == "continue" and not d.info["bad"] and len(e.good) == 1
    e.on_eval(2, 80)  # good (above the reference)
    d = e.on_eval(3, 60)  # reference (5 + 80) / 2 = 42.5 -> 60 is not bad
    assert not d.info["bad"]
    d = e.on_eval(4, 40)  # reference now (80 + 60 + 5) / 3 = 48.3; 40 > 38.3: still good
    assert not d.info["bad"]
    d = e.on_eval(5, 30)  # reference (80 + 60 + 40) / 3 = 60, 30 <= 50: bad
    assert d.info["bad"] and len(e.good) == 4 and e.bad_run == 1


def test_a_stuck_point_that_is_passed_resets_the_count():
    e = _engine(threshold=10)  # the example of the design (steps = 30M .. 60M)
    out = _feed(e, [(1, 70), (2, 76), (3, 72)])
    assert all(d.kind == "continue" for d in out)
    d = e.on_eval(4, 58)  # reference 72.67: bad, but only the first
    assert d.kind == "continue" and d.info["bad"] and e.bad_run == 1
    d = e.on_eval(5, 71)  # good again: the bad count starts over
    assert d.kind == "continue" and e.bad_run == 0
    assert e.on_eval(6, 55).kind == "continue"
    d = e.on_eval(7, 52)  # two bad in a row: trigger, the target is the last good eval (step 5)
    assert d.kind == "rollback" and (d.from_attempt, d.from_step) == (0, 5)
    assert d.attempt == 1 and d.seed == 1 and d.delta == 0.0
    assert d.info["stuck"] == 7 and d.info["target_step"] == 5
    assert [x.step for x in e.good] == [1, 2, 3, 5] and [x.step for x in e.lineage] == [1, 2, 3, 4, 5]
    assert e.on_eval(6, 73).kind == "continue"
    d = e.on_eval(7, 69)  # good at the stuck step: passed
    assert d.kind == "continue" and e.cycle == {"stuck": None, "attempts": [], "used": 0}


def _stuck_at_6_and_7(e):
    """Five good evals, then bad, bad of attempt 0: the trigger at step 7 with the target step 5 (the reference is 74)."""
    _feed(e, [(1, 70), (2, 72), (3, 74), (4, 73), (5, 75)])
    assert e.on_eval(6, 60).kind == "continue"
    return e.on_eval(7, 58)


def test_three_rollbacks_then_the_forced_continuation_from_the_best_attempt():
    e = _engine(threshold=5, base_seed=100)
    d = _stuck_at_6_and_7(e)
    assert (d.kind, d.attempt, d.from_attempt, d.from_step, d.seed, d.delta) == ("rollback", 1, 0, 5, 101, 0.0)
    assert e.on_eval(6, 68).kind == "continue"
    d = e.on_eval(7, 66)  # the same trigger step: the second rollback of this stuck point, to the same checkpoint
    assert (d.kind, d.attempt, d.from_attempt, d.from_step, d.seed, d.delta) == ("rollback", 2, 0, 5, 102, 0.2)
    assert e.on_eval(6, 55).kind == "continue"
    d = e.on_eval(7, 50)
    assert (d.kind, d.attempt, d.from_attempt, d.from_step, d.seed, d.delta) == ("rollback", 3, 0, 5, 103, 0.4)
    assert e.on_eval(6, 62).kind == "continue"
    d = e.on_eval(7, 57)  # the third rollback failed too
    # step 6 of the attempts: 60, 68, 55, 62 -> attempt 1 (68) is the base; attempt 4 starts from it
    assert (d.kind, d.attempt, d.from_attempt, d.from_step, d.delta) == ("forced", 4, 1, 6, 0.0)
    assert d.seed == 104 and d.info["forced_scores"] == {0: 60.0, 1: 68.0, 2: 55.0, 3: 62.0}
    # the accepted eval is the floor, NOT a good eval: the good list and so the reference (74) are what they were
    assert e.floor == Eval(1, 6, 68.0) and [x.step for x in e.good] == [1, 2, 3, 4, 5]
    assert e.cycle["used"] == 0 and e.cycle["stuck"] is None and e.reference() == 74.0
    assert e.on_eval(7, 70).kind == "continue"  # 70 > 74 - 5: good, so it is the target of the next trigger
    assert e.on_eval(8, 60).kind == "continue"
    d = e.on_eval(9, 59)  # a new stuck point (step 9): the target is the last good eval, step 7 of attempt 4
    assert d.kind == "rollback" and (d.from_attempt, d.from_step, d.delta) == (4, 7, 0.0)
    assert d.attempt == 5 and d.info["stuck"] == 9 and d.info["rollbacks_used"] == 0


def test_the_floor_moves_up_with_every_forced_continuation():
    e = _engine(threshold=5)
    _stuck_at_6_and_7(e)
    for a, (s6, s7) in zip((1, 2, 3), ((68, 66), (55, 50), (62, 57))):
        e.on_eval(6, s6)
        d = e.on_eval(7, s7)
    assert d.kind == "forced" and d.from_step == 6
    # attempt 4 starts at step 6 and gets stuck right away: the next forced base is step 7, never step 6 again
    e.on_eval(7, 50)
    d = e.on_eval(8, 49)
    assert d.kind == "rollback" and (d.from_attempt, d.from_step) == (1, 6) and d.info["stuck"] == 8
    for s7, s8 in ((52, 51), (48, 47)):
        e.on_eval(7, s7)
        d = e.on_eval(8, s8)
    e.on_eval(7, 55)
    d = e.on_eval(8, 53)
    assert d.kind == "forced" and d.from_step == 7 and d.info["target_step"] == 6
    assert e.floor == Eval(7, 7, 55.0) and [x.step for x in e.good] == [1, 2, 3, 4, 5] and e.reference() == 74.0


def _forced(e):
    """The design scenario up to the forced continuation: floor (attempt 1, step 6, 68), reference 74, attempt 4 next."""
    _stuck_at_6_and_7(e)
    for s6, s7 in ((68, 66), (55, 50), (62, 57)):
        e.on_eval(6, s6)
        d = e.on_eval(7, s7)
    assert d.kind == "forced"
    return d


def test_the_reference_never_falls_a_lower_level_keeps_being_bad():
    # Exp 24.8 ran with the reference reset at the forced continuation: the later evals around 60 were then "normal" against
    # a reference of 64 and no trigger came. Now the reference stays at the best level reached.
    e = _engine(threshold=5)
    _forced(e)
    assert e.reference() == 74.0
    d = e.on_eval(7, 64)  # a level the old rule would have accepted
    assert d.info["bad"] and d.info["reference"] == 74.0
    d = e.on_eval(8, 63)
    assert d.kind == "rollback" and (d.from_attempt, d.from_step) == (1, 6)  # no good eval after the floor: the floor
    # only a good eval raises the reference or the target
    e2 = _engine(threshold=5)
    _forced(e2)
    e2.on_eval(7, 80)
    assert e2.reference() == (80 + 75 + 74) / 3


def test_after_a_forced_continuation_the_target_is_the_later_of_the_floor_and_the_last_good_eval():
    e = _engine(threshold=5)
    _forced(e)
    assert e.on_eval(7, 70).kind == "continue"  # good (> 69)
    assert e.on_eval(8, 60).kind == "continue"
    d = e.on_eval(9, 59)
    assert d.kind == "rollback" and (d.from_attempt, d.from_step) == (4, 7)  # the good eval at step 7, later than the floor (6)
    assert e.floor == Eval(1, 6, 68.0)  # kept: it is older than the target
    twin = RollbackEngine.loads(e.dumps())
    assert twin.to_dict() == e.to_dict() and twin.floor == e.floor


def test_a_trigger_at_another_step_starts_a_new_stuck_point():
    e = _engine(threshold=5)
    d = _stuck_at_6_and_7(e)
    assert d.kind == "rollback" and e.cycle["used"] == 1 and e.cycle["stuck"] == 7
    assert e.on_eval(6, 75).kind == "continue"  # attempt 1 gets past step 6 ...
    assert e.on_eval(7, 60).kind == "continue"
    d = e.on_eval(8, 58)  # ... and is stuck at step 8: a different stuck point, its own three rollbacks
    assert d.kind == "rollback" and d.info["stuck"] == 8 and d.info["rollbacks_used"] == 0 and d.delta == 0.0
    assert (d.from_attempt, d.from_step) == (1, 6)


def test_stops():
    e = _engine(end_step=3)
    _feed(e, [(1, 50), (2, 51)])
    d = e.on_eval(3, 52)
    assert d.kind == "stop" and "finished" in d.reason
    e = _engine(end_step=10, max_total_slices=3)
    _feed(e, [(1, 50), (2, 51)])
    d = e.on_eval(3, 52)
    assert d.kind == "stop" and "budget" in d.reason
    # a rollback does not give slices back: the budget counts every slice trained
    e = _engine(threshold=5, max_total_slices=8, end_step=20)
    _feed(e, [(1, 70), (2, 72), (3, 74), (4, 60)])
    assert e.on_eval(5, 58).kind == "rollback" and e.slices_run == 5
    assert e.on_eval(4, 75).kind == "continue" and e.on_eval(5, 76).kind == "continue"
    assert e.on_eval(6, 77).kind == "stop"  # the 8th slice trained


def test_the_best_eval_of_the_final_path():
    e = _engine(threshold=5)
    _feed(e, [(1, 70), (2, 72), (3, 74), (4, 60)])
    e.on_eval(5, 58)  # rollback to step 3: the bad steps 4 and 5 leave the path
    e.on_eval(4, 73)
    assert e.best() == Eval(0, 3, 74.0)
    e.on_eval(5, 76)
    assert e.best() == Eval(1, 5, 76.0)


def test_the_state_file_round_trips_in_the_middle_of_a_stuck_point():
    e = _engine(threshold=5, base_seed=7)
    _stuck_at_6_and_7(e)
    e.on_eval(6, 68)
    twin = RollbackEngine.loads(e.dumps())
    assert twin.to_dict() == e.to_dict()
    for engine in (e, twin):
        engine.on_eval(7, 66)
        engine.on_eval(6, 55)
    assert [e.on_eval(7, 50)] and [twin.on_eval(7, 50)]
    assert twin.to_dict() == e.to_dict() and twin.attempt == 3


def test_bad_parameters_are_rejected():
    for kw in ({"deltas": (0.0, 0.2)}, {"threshold": -1}, {"consecutive": 0}, {"end_step": 0}, {"max_total_slices": 0}):
        try:
            RollbackParams(**kw)
        except ValueError:
            continue
        raise AssertionError(f"accepted {kw}")


def test_threshold_0_an_equal_score_is_good_and_a_lower_one_is_bad():
    e = _engine(threshold=0)
    assert e.on_eval(1, 50.0).info["bad"] is False
    assert e.on_eval(2, 50.0).info["bad"] is False  # equal to the reference
    first = e.on_eval(3, 49.9)
    assert first.info["bad"] is True and first.kind == "continue"
    second = e.on_eval(4, 49.9)
    assert second.kind == "rollback" and (second.from_attempt, second.from_step) == (0, 2)


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print("PASS", name)
    print(f"{len(tests)}/{len(tests)} passed")
