"""
HMM + Viterbi smoothing over per-frame emotion distributions.

WHY:
  The frame-level CNN sees one ~640x480 image every 2 s. Even a strong
  classifier flickers — a single "angry" spike between ten "neutral"
  frames is almost certainly model noise, not a genuine emotional state
  change. The raw `emotion_transitions` stat counts those flickers and
  overstates volatility, which biases the clinical interpretation.

  We model the session as a Hidden Markov Model:
    - hidden state at each step t  = underlying emotion E_t in {7 classes}
    - observation at each step t   = the CNN's softmax distribution O_t
    - transition prior             = "emotion is sticky" — high self-loop
                                     probability, small uniform leakage
    - emission                     = treat the CNN softmax as P(O | E) up
                                     to a constant; Viterbi works in
                                     log-space so the constant drops out
  Viterbi finds the single most likely state sequence  argmax_E P(E | O),
  which collapses sub-second flickers into clinically-meaningful runs.

WHY VITERBI (not e.g. a rolling mode):
  A rolling mode flattens *correctly classified short bursts* (a 3-frame
  laugh inside a sad stretch) — the patient briefly is happy and we want
  to see that. Viterbi penalises transitions proportionally to the
  evidence, so a strong 3-frame happy spike (high emission probability)
  survives smoothing, while a weak 1-frame "angry" blip (low emission,
  shaped like noise) gets absorbed. That's the right inductive bias for
  clinical review.

COMPLEXITY:
  O(T * K^2) with K=7 emotion classes. For a 1-hour session at 0.5 Hz
  that's T=1800 frames, K^2=49 → 88200 ops. Sub-millisecond on any CPU.

The module exposes one function:
    smooth(frames) -> SmoothResult
which takes the SessionFrame dicts and returns the Viterbi-smoothed
sequence plus a couple of derived stats. The aggregator merges those
into the session summary.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Tuple

EMOTION_LABELS: Tuple[str, ...] = (
    "angry", "disgust", "fear", "happy", "neutral", "sad", "surprise",
)
K = len(EMOTION_LABELS)
_LABEL_TO_IDX: Dict[str, int] = {lab: i for i, lab in enumerate(EMOTION_LABELS)}

# Stickiness prior. 0.88 on the diagonal, the remaining 0.12 spread
# evenly across the 6 off-diagonals. Tuned by intuition (most utterances
# carry one dominant affect for several frames at our 0.5 Hz sampling
# rate); easy to retune from labelled data later.
_SELF_TRANSITION = 0.88
_OFF_DIAGONAL = (1.0 - _SELF_TRANSITION) / (K - 1)

_NEG_INF = float("-inf")
# tiny floor on emissions so log() never overflows on a zero score
_EPS = 1e-9


def _build_log_transition() -> List[List[float]]:
    """K x K log-transition matrix, computed once at import."""
    mat: List[List[float]] = []
    log_self = math.log(_SELF_TRANSITION)
    log_off = math.log(_OFF_DIAGONAL)
    for i in range(K):
        row = [log_off] * K
        row[i] = log_self
        mat.append(row)
    return mat


_LOG_TRANS = _build_log_transition()
_LOG_PRIOR = [math.log(1.0 / K)] * K   # uniform initial state


@dataclass
class SmoothResult:
    """Output of one Viterbi pass over a session's frames.

    `states` is a list of (frame_index, label) pairs aligned to the input
    frames that had an `emotion` dict. Frames without emission data
    (no face / legacy 3-class) are skipped entirely — they neither
    contribute to nor break the smoothed run.
    """
    states: List[Tuple[int, str]]
    log_likelihood: float

    @property
    def transition_count(self) -> int:
        return sum(
            1 for (_, a), (_, b) in zip(self.states, self.states[1:]) if a != b
        )

    @property
    def dominant(self) -> Optional[str]:
        if not self.states:
            return None
        counts: Dict[str, int] = {}
        for _, lab in self.states:
            counts[lab] = counts.get(lab, 0) + 1
        return max(counts, key=counts.get)

    @property
    def runs(self) -> List[Tuple[str, int, int]]:
        """Compressed run-length encoding: [(label, start_frame, end_frame), ...].

        Useful for the clinician timeline — instead of plotting 1800
        per-frame markers, plot 8 contiguous coloured bars. Each tuple
        spans inclusive frame indices.
        """
        if not self.states:
            return []
        out: List[Tuple[str, int, int]] = []
        cur_label = self.states[0][1]
        cur_start = self.states[0][0]
        cur_end = cur_start
        for idx, lab in self.states[1:]:
            if lab == cur_label:
                cur_end = idx
            else:
                out.append((cur_label, cur_start, cur_end))
                cur_label = lab
                cur_start = idx
                cur_end = idx
        out.append((cur_label, cur_start, cur_end))
        return out


def _emission_log(frame: Mapping) -> Optional[List[float]]:
    """Per-state log emission probabilities, or None if the frame has no
    7-class emotion distribution we can use."""
    em = frame.get("emotion")
    if not em:
        return None
    # build the K-vector; missing labels default to 0 (eps).
    log_vec: List[float] = []
    s = 0.0
    raw: List[float] = []
    for lab in EMOTION_LABELS:
        v = float(em.get(lab, 0.0))
        if v < 0.0:
            v = 0.0
        raw.append(v)
        s += v
    if s <= 0.0:
        return None
    # normalise so the vector behaves like a proper distribution; this
    # makes the absolute log-likelihoods comparable across frames and
    # keeps the transition prior on a meaningful scale.
    for v in raw:
        log_vec.append(math.log(v / s + _EPS))
    return log_vec


def smooth(frames: Iterable[Mapping]) -> SmoothResult:
    """Run Viterbi over the frames that carry a 7-class emotion field.

    Pure function. Returns SmoothResult; .states is the list of
    (frame_index, label) pairs for the frames that contributed.
    """
    indexed: List[Tuple[int, List[float]]] = []
    for i, f in enumerate(frames):
        emi = _emission_log(f)
        if emi is None:
            continue
        indexed.append((i, emi))

    if not indexed:
        return SmoothResult(states=[], log_likelihood=0.0)

    # Viterbi DP — log space. `delta[t][k]` = max log-prob of any path
    # ending in state k at time t. `psi[t][k]` = arg-prev state.
    T = len(indexed)
    delta: List[List[float]] = [[_NEG_INF] * K for _ in range(T)]
    psi: List[List[int]] = [[0] * K for _ in range(T)]

    first_emi = indexed[0][1]
    for k in range(K):
        delta[0][k] = _LOG_PRIOR[k] + first_emi[k]

    for t in range(1, T):
        emi = indexed[t][1]
        prev_delta = delta[t - 1]
        cur_delta = delta[t]
        cur_psi = psi[t]
        for k in range(K):
            best_prev = 0
            best_val = prev_delta[0] + _LOG_TRANS[0][k]
            for j in range(1, K):
                v = prev_delta[j] + _LOG_TRANS[j][k]
                if v > best_val:
                    best_val = v
                    best_prev = j
            cur_delta[k] = best_val + emi[k]
            cur_psi[k] = best_prev

    # backtrace
    last = delta[T - 1]
    best_last = 0
    best_val = last[0]
    for k in range(1, K):
        if last[k] > best_val:
            best_val = last[k]
            best_last = k
    path: List[int] = [0] * T
    path[T - 1] = best_last
    for t in range(T - 2, -1, -1):
        path[t] = psi[t + 1][path[t + 1]]

    states = [(indexed[t][0], EMOTION_LABELS[path[t]]) for t in range(T)]
    return SmoothResult(states=states, log_likelihood=best_val)
