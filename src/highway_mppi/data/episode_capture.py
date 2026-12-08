"""Bounded, current-state training snapshots from the shared CARLA runner."""

from collections import deque
import math

from highway_mppi.data.common import serialize_observation


def observed_hazard(events, observation, episode_time):
    """Return the runtime reveal and its actor in the present observation, if available."""
    reveal = next((event for event in events if event["event"] == "hazard_revealed"), None)
    if reveal is None or episode_time < reveal["time_s"] - 1e-9:
        return reveal, None
    actor = next((item for item in observation.obstacles if item.actor_id == str(reveal["actor_id"])), None)
    return reveal, actor


class EpisodeTrainingCapture:
    """Keep the prior observation, a physical reveal, and two later frames."""

    def __init__(self, config, scenario, *, reference_time=None):
        self.delay = config.carla_braking_response.delay_s
        samples = math.ceil(self.delay / config.timing.planner_dt_s)
        self.holds = deque(maxlen=max(1, samples))
        self.reference_time = scenario.get("control_reference_time_s")
        if self.reference_time is None:
            self.reference_time = reference_time
        self.control = scenario.get("h1_control", False) or scenario.get("h2_control", False)
        if self.control and self.reference_time is None:
            raise ValueError("Training controls need a matched reference time")
        if not self.control and reference_time is not None:
            raise ValueError("A training reference override is only valid for a no-obstacle control")
        if self.reference_time is not None and (not math.isfinite(self.reference_time) or self.reference_time < 0):
            raise ValueError("Training reference time must be finite and nonnegative")
        self.previous = None
        self.trigger = None
        self.snapshots = []
        self.skipped = {}

    def applied(self, start_s, duration_s, control, fractions):
        """Record a command only after the runner has completed its world tick."""
        self.holds.append((float(start_s), float(duration_s), list(map(float, control)), list(map(float, fractions))))

    def _snapshot(self, observation, frame, episode_time):
        history = [{"start_offset_s": start - observation.sim_time_s, "duration_s": duration,
                    "control": control, "carla_control": fractions}
                   for start, duration, control, fractions in self.holds]
        continuous = (history and history[0]["start_offset_s"] <= -self.delay + 1e-8
                      and abs(history[-1]["start_offset_s"] + history[-1]["duration_s"]) <= 1e-8
                      and all(abs(last["start_offset_s"] + last["duration_s"] - nxt["start_offset_s"]) <= 1e-8
                              for last, nxt in zip(history, history[1:])))
        reason = None if observation.route is not None else "missing_route"
        if not continuous:
            reason = "insufficient_applied_history"
        return {"frame": int(frame), "episode_time_s": float(episode_time), "skip_reason": reason,
                "observation": serialize_observation(observation) if reason is None else None,
                "applied_history": history if reason is None else None}

    def _save(self, snapshot, phase):
        reason = snapshot["skip_reason"] if snapshot is not None else "episode_start"
        if reason is not None:
            self.skipped[phase] = reason
        else:
            self.snapshots.append({**snapshot, "phase": phase})

    def observe(self, observation, frame, episode_time, events):
        """Pick frames relative to the first observation of the real hazard."""
        if self.trigger is not None:
            phase = int(frame) - self.trigger["frame"]
            if phase in (1, 2):
                self._save(self._snapshot(observation, frame, episode_time), f"after_{phase}")
            return
        snapshot = self._snapshot(observation, frame, episode_time)
        reveal, actor = None, None
        if self.control:
            if episode_time < self.reference_time - 1e-8:
                self.previous = snapshot
                return
        else:
            reveal, actor = observed_hazard(events, observation, episode_time)
            if actor is None:
                self.previous = snapshot
                return
        self.trigger = {"frame": int(frame), "episode_time_s": float(episode_time),
                        "actor_id": actor.actor_id if actor is not None else None,
                        "kind": "matched_control" if self.control else "actual_reveal"}
        if reveal is not None:
            self.trigger["runtime_event"] = dict(reveal)
        self._save(self.previous, "before")
        self._save(snapshot, "reference" if self.control else "reveal")
        self.previous = None

    def result(self):
        skipped = dict(self.skipped)
        if self.trigger is None:
            skipped["trigger"] = "control_time_not_reached" if self.control else "hazard_not_observed"
        else:
            observed_phases = set(skipped) | {row["phase"] for row in self.snapshots}
            for phase in ("after_1", "after_2"):
                if phase not in observed_phases:
                    skipped[phase] = "episode_ended"
        return {"trigger": self.trigger, "snapshots": self.snapshots, "skip_reasons": skipped}
