"""State bookkeeping for an experimental single-candidate PRM policy.

This module does not call a model or a segmentation tool. Each observation is
an independently supplied score for the current mask *before* the next click.
The caller is responsible for preserving or reconstructing mask snapshots.
"""
from dataclasses import dataclass
from math import isfinite
from numbers import Real
from typing import Optional


@dataclass(frozen=True)
class K1Decision:
    should_stop: bool
    reason: Optional[str]
    current_state: int
    selected_state: int
    best_score: Optional[float]
    observation_count: int
    valid_observation_count: int
    stale_valid_observations: int
    current_score_valid: bool
    current_score: Optional[float]
    score_status: str


class K1Tracker:
    """Track states M0..Mmax and optionally stop after score stagnation.

    patience=None evaluates the complete budget. Otherwise, stop after that
    many consecutive valid scores fail to improve the progress reference by
    more than min_delta points. A missing, non-finite, or out-of-range score
    resets the stagnation counter and cannot itself trigger stopping. The
    separately tracked best score is an exact maximum: ties keep the earlier
    state, irrespective of min_delta. Scores are assumed to be in [0, 100].

    This is an experimental stopping policy, not a verified reproduction of
    the paper's unspecified convergence threshold or PRM implementation.
    """

    def __init__(self, *, max_clicks=7, patience=None, min_delta=0.0, min_clicks=1):
        if isinstance(max_clicks, bool) or not isinstance(max_clicks, int) or max_clicks < 1:
            raise ValueError('max_clicks must be a positive integer')
        if patience is not None and (isinstance(patience, bool) or not isinstance(patience, int) or patience < 1):
            raise ValueError('patience must be a positive integer or None')
        if isinstance(min_delta, bool) or not isinstance(min_delta, Real) or not isfinite(min_delta) or min_delta < 0:
            raise ValueError('min_delta must be a finite nonnegative number')
        if isinstance(min_clicks, bool) or not isinstance(min_clicks, int) or not 0 <= min_clicks <= max_clicks:
            raise ValueError('min_clicks must be between 0 and max_clicks')
        self.max_clicks = max_clicks
        self.patience = patience
        self.min_delta = float(min_delta)
        self.min_clicks = min_clicks
        self.best_score = None
        self.best_state = None
        self._progress_reference = None
        self.stale = 0
        self.observations = 0
        self.valid_observations = 0
        self.last_observed = None
        self.finished = False
        self._history = []

    @property
    def history(self):
        """Immutable record of observed decisions and the final event."""
        return tuple(self._history)

    def _decision(self, state_index, valid, reason=None, current_score=None, score_status="not_observed"):
        return K1Decision(
            should_stop=reason is not None, reason=reason, current_state=state_index,
            selected_state=self.best_state if self.best_state is not None else state_index,
            best_score=self.best_score, observation_count=self.observations,
            valid_observation_count=self.valid_observations,
            stale_valid_observations=self.stale, current_score_valid=valid,
            current_score=current_score, score_status=score_status,
        )

    def observe(self, state_index, score):
        if self.finished:
            raise RuntimeError('tracker already stopped')
        if isinstance(state_index, bool) or not isinstance(state_index, int) or state_index != self.observations or state_index > self.max_clicks:
            raise ValueError('states must be observed in order starting at M0')
        if score is None:
            score_status = 'missing'
        elif not isinstance(score, Real) or isinstance(score, bool):
            score_status = 'invalid_type'
        elif not isfinite(score):
            score_status = 'non_finite'
        elif not 0 <= score <= 100:
            score_status = 'out_of_range'
        else:
            score_status = 'valid'
        valid = score_status == 'valid'
        self.observations += 1
        self.last_observed = state_index
        if valid:
            self.valid_observations += 1
            score = float(score)
            if self.best_score is None or score > self.best_score:
                self.best_score, self.best_state = score, state_index
            if self._progress_reference is None or score > self._progress_reference + self.min_delta:
                self._progress_reference = score
                self.stale = 0
            else:
                self.stale += 1
        else:
            self.stale = 0

        reason = None
        if state_index == self.max_clicks:
            reason = 'click_budget_reached'
        elif valid and self.patience is not None and state_index >= self.min_clicks and self.stale >= self.patience:
            reason = 'score_stagnation'
        if reason:
            self.finished = True
        decision = self._decision(state_index, valid, reason, float(score) if valid else None, score_status)
        self._history.append(decision)
        return decision

    def finish(self, reason, *, current_state=None):
        """Stop after an invalid action or when the final state lacks a score.

        current_state may be the last observed state or exactly its successor,
        allowing the caller to report an executed click whose result is unscored.
        If no valid score exists, select this current state as an explicit
        fallback; otherwise select the earliest highest-scored state.
        """
        if self.finished:
            raise RuntimeError('tracker already stopped')
        if self.last_observed is None:
            raise RuntimeError('observe the initial state before finishing')
        if reason not in ('invalid_action', 'unscored_final', 'cancelled'):
            raise ValueError('unrecognized finish reason')
        state = self.last_observed if current_state is None else current_state
        if isinstance(state, bool) or not isinstance(state, int) or state not in (self.last_observed, self.last_observed + 1) or state > self.max_clicks:
            raise ValueError('current_state must be the last observed state or its successor')
        if reason == 'invalid_action' and state != self.last_observed:
            raise ValueError('an invalid action cannot advance the current state')
        if reason == 'unscored_final' and state != self.last_observed + 1:
            raise ValueError('unscored_final must be the successor of the last observed state')
        self.finished = True
        decision = self._decision(state, False, reason)
        self._history.append(decision)
        return decision
