"""Causal gate counters. The current shot owns all live state."""

from collections import Counter, defaultdict
from math import hypot

import cv2
import numpy as np

from .journeys import Fragment, GateState, duplicate, link_gap


class LiveTraffic:
    def __init__(self, scene, fps):
        self.scene, self.fps = scene, fps
        self.states = {}
        self.samples = defaultdict(list)
        self.moved = set()
        self.closed = set()
        self.ignore = set()
        self.joins = {}
        self.observed = set()
        self.entries, self.exits = Counter(), Counter()
        self.wait, self.n = Counter(), Counter()
        self.queue = Counter()
        self.events = []

    def fragment(self, tid):
        a = np.asarray(self.samples[tid])
        return Fragment(tid, a[:, 0], a[:, 1:3], a[:, 3:7], a[:, 7].mean())

    def update(self, frame, observations):
        """Pass (track_id, cx_ref, cy_ref, raw_xyxy, confidence) for current hits only."""
        self.queue.clear()
        for tid, x, y, box, score in observations:
            self.samples[tid].append((frame, x, y, *box, score))
        for tid, x, y, box, score in observations:
            if tid in self.ignore:
                continue
            if tid not in self.states:
                self.states[tid] = GateState(self.scene, self.fps)
            state = self.states[tid]
            a = self.samples[tid]
            events = state.update(frame, x, y)
            if tid not in self.moved and hypot(x - a[0][1], y - a[0][2]) >= 30:
                self.moved.add(tid)
                # Reconsider a short prefix only when enough motion supports a link.
                new = self.fragment(tid)
                matches = []
                for other in self.moved - self.closed - self.ignore - {tid}:
                    last = self.samples[other][-1]
                    if (
                        0 < a[0][0] - last[0] <= self.fps * 13
                        and hypot(a[0][1] - last[1], a[0][2] - last[2]) <= 250
                        and link_gap(self.scene, self.fps, self.fragment(other), new)
                    ):
                        matches.append(other)
                if (
                    len(matches) == 1
                    and not self.states[matches[0]].exit
                    and not any(e[0] == tid for e in self.events)
                ):
                    other = matches[0]
                    self.closed.add(other)
                    state = self.states[tid] = self.states[other]
                    events = []
                    for j, (f, u, v, *_) in enumerate(a):
                        events.extend(state.update(f, u, v, new_fragment=j == 0))
                    for gate in self.scene.gate_names:
                        if (other, gate) in self.joins:
                            self.joins[tid, gate] = self.joins[other, gate]
                        if (other, gate) in self.observed:
                            self.observed.add((tid, gate))
            if events:
                part = self.fragment(tid)
                if any(
                    other != tid and hypot(u - x, v - y) <= 150 and duplicate(self.fragment(other), part)
                    for other, u, v, _, _ in observations
                ):
                    self.ignore.add(tid)
                    continue
            for event in events:
                gate = event.gate
                wait = None
                if event.kind == "entry":
                    self.entries[gate] += 1
                    if (tid, gate) in self.observed:
                        wait = (event.frame - self.joins.get((tid, gate), event.frame)) / self.fps
                        self.wait[gate] += wait
                        self.n[gate] += 1
                else:
                    self.exits[gate] += 1
                self.events.append((tid, event.kind, gate, event.frame, wait))
            if state.entry or state.exit:
                continue
            window = max(1, round(0.5 * self.fps))
            if frame - a[0][0] < window:
                continue
            for gate in self.scene.gates:
                if cv2.pointPolygonTest(gate.queue, (x, y), False) < 0:
                    continue
                key = tid, gate.name
                last = frame
                for f, u, v, *_ in reversed(a):
                    if last - f > round(0.2 * self.fps) or frame - f > window + round(0.1 * self.fps):
                        break
                    if frame - f >= window:
                        self.observed.add(key)
                        speed = (
                            hypot(x - u, y - v) * self.scene.meters_per_pixel * self.fps / (frame - f)
                        )
                        if speed < 0.5:
                            self.joins.setdefault(key, frame)
                        break
                    last = f
                if key in self.joins and tid in self.moved:
                    self.queue[gate.name] += 1
