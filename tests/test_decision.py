import numpy as np
import pytest
from sklearn.metrics import f1_score

from dark_fleet import CLASSES, N_CLASSES, decide, decided_proba, decision_level_ensemble, macro_f1
from dark_fleet.decision import labels_from_indices, normalise_rows


def _proba(n=50, seed=0):
    p = np.random.default_rng(seed).dirichlet(np.ones(N_CLASSES), n)
    return p


def test_class_order_is_fixed():
    assert len(CLASSES) == N_CLASSES == 18 and len(set(CLASSES)) == 18
    assert CLASSES[0] == "cargo_transit" and CLASSES[5] == "drifting_breakdown" and CLASSES[-1] == "going_dark"
    assert list(labels_from_indices([0, 17])) == ["cargo_transit", "going_dark"]


def test_unit_weights_give_argmax():
    p = _proba()
    assert np.array_equal(decide(p, np.ones(N_CLASSES)), p.argmax(1))


def test_weights_move_decisions_towards_upweighted_class():
    p = np.full((1, N_CLASSES), 0.04)
    p[0, 0], p[0, 3] = 0.20, 0.12
    w = np.ones(N_CLASSES)
    assert decide(p, w)[0] == 0
    w[3] = 2.0  # 0.12 * 2 > 0.20
    assert decide(p, w)[0] == 3


def test_ties_go_to_lower_index():
    p = np.full((1, N_CLASSES), 1 / N_CLASSES)
    assert decide(p, np.ones(N_CLASSES))[0] == 0


def test_decided_proba_is_normalised_and_agrees_with_decide():
    p, w = _proba(), np.random.default_rng(1).uniform(0.3, 3, N_CLASSES)
    q = decided_proba(p, w)
    assert np.allclose(q.sum(1), 1)
    assert np.array_equal(q.argmax(1), decide(p, w))


def test_normalise_rows():
    q = normalise_rows(np.arange(1, 19, dtype=float)[None, :].repeat(3, 0))
    assert np.allclose(q.sum(1), 1)
    with pytest.raises(ValueError):
        normalise_rows(np.zeros((2, N_CLASSES)))


@pytest.mark.parametrize("bad", [np.ones((3, 17)), np.full((2, 18), np.nan), -np.ones((2, 18)), np.ones(18)])
def test_invalid_probabilities_are_rejected(bad):
    with pytest.raises(ValueError):
        decide(bad, np.ones(N_CLASSES))


@pytest.mark.parametrize("w", [np.ones(17), np.zeros(18), -np.ones(18), np.full(18, np.inf)])
def test_invalid_weights_are_rejected(w):
    with pytest.raises(ValueError):
        decide(_proba(), w)


def test_single_member_ensemble_equals_its_own_decision():
    p, w = _proba(seed=3), np.random.default_rng(4).uniform(0.5, 2, N_CLASSES)
    assert np.array_equal(decision_level_ensemble([p], [w]), decide(p, w))


def test_equal_weight_ensemble_averages_decided_scores():
    rng = np.random.default_rng(5)
    ps = [_proba(seed=s) for s in range(3)]
    ws = [rng.uniform(0.5, 2, N_CLASSES) for _ in range(3)]
    expected = np.mean([decided_proba(p, w) for p, w in zip(ps, ws)], 0).argmax(1)
    assert np.array_equal(decision_level_ensemble(ps, ws), expected)
    # a zero family weight removes that member
    assert np.array_equal(decision_level_ensemble(ps, ws, [1, 0, 0]), decide(ps[0], ws[0]))


def test_ensemble_validation():
    with pytest.raises(ValueError):
        decision_level_ensemble([], [])
    with pytest.raises(ValueError):
        decision_level_ensemble([_proba()], [np.ones(N_CLASSES), np.ones(N_CLASSES)])
    with pytest.raises(ValueError):
        decision_level_ensemble([_proba(10), _proba(11)], [np.ones(N_CLASSES)] * 2)
    with pytest.raises(ValueError):
        decision_level_ensemble([_proba()] * 2, [np.ones(N_CLASSES)] * 2, [-1, 2])


def test_macro_f1_matches_scikit_learn_over_all_classes():
    rng = np.random.default_rng(6)
    y, p = rng.integers(0, 12, 400), rng.integers(0, 18, 400)  # some classes never occur in y_true
    expected = f1_score(y, p, labels=list(range(18)), average="macro", zero_division=0)
    assert macro_f1(y, p) == pytest.approx(expected)
    assert macro_f1(y, y) == pytest.approx(12 / 18)  # absent classes score 0
