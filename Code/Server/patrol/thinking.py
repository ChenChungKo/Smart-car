"""Keeps a path to the current goal: plans when there is none, when the map no longer allows it, or when the car left it."""
from __future__ import annotations

import math
import threading
import time

import numpy as np

from patrol.mission import Mission
from patrol.planner import Space, plan
from route_common import SONIC_PIVOT_M

REFRESH_S = 3.0          # plan again this often anyway: the map has learned more
OFF_PATH_M = 0.06
# where the gimbal camera sees the floor: from its pan axis this near to this far, this far round from the nose
# (pan reaches 90 deg, and the columns within 40 deg of the camera axis are used; the frame bottom is 18 cm away)
SEE_NEAR_M, SEE_FAR_M, SEE_DEG = 0.22, 0.40, 125.0
PLAN_TOL_SHARE = 0.75    # the path ends this far into the goal's tolerance, so arriving there counts as reached
NO_PLACE_S = 6.0         # a goal with nowhere allowed near it for this long is given up
PROGRESS_M = 0.05        # moved this far: getting on, however the plans go
STUCK_S = 12.0           # no way to a goal for this long (looking, going to look): it waits until the others are done


class Thinker(threading.Thread):
    def __init__(self, world, mission: Mission, pose, half, margin: float, recorder):
        super().__init__(daemon=True)
        self.world, self.mission, self.pose, self.half, self.margin, self.rec = world, mission, pose, half, margin, recorder
        self.halt = threading.Event()
        self.space = None
        self.path, self.path_goal, self.planned_at = None, None, 0.0
        self.note = "starting"
        self.no_place_since = None
        self.look_at = None      # (x, y) of floor not seen yet that a path to the goal would need: the eyes look there
        self.stuck_since, self.stuck_goal, self.stuck_pose = None, None, None

    def refresh_space(self) -> None:
        if self.space is None or self.space.version != self.world.version:
            log = self.world.snapshot()
            self.space = Space(log, self.world.edge, self.half[0], self.half[1], self.margin, self.world.version)
            self.rec.map(log)

    def why_plan(self, goal, pose) -> str | None:
        if self.path is None or self.path_goal is not goal:
            return "no path to this goal yet"
        d = np.hypot(np.array([q[0] for q in self.path]) - pose[0], np.array([q[1] for q in self.path]) - pose[1])
        i = int(np.argmin(d))
        if float(d[i]) > OFF_PATH_M:
            return f"the car is {d[i] * 100:.0f} cm off the path"
        if not self.space.path_ok(self.path, i + 1):
            return "the map no longer allows the path"
        if time.monotonic() - self.planned_at > REFRESH_S:
            return "refresh"
        return None

    def step(self) -> None:
        self.refresh_space()
        goal = self.mission.current()
        if goal is None:
            self.path = None
            return
        pose = self.pose()
        why = self.why_plan(goal, pose)
        if why is None:
            return
        place = Mission.place(self.space, goal)
        if place is None:
            self.path, self.note = None, f"nowhere allowed near {goal.name}"
            self.no_place_since = self.no_place_since or time.monotonic()
            if time.monotonic() - self.no_place_since > NO_PLACE_S:
                self.rec.event("goal given up: something stands on it and around it", goal=goal.name)
                self.mission.advance(skipped=True)
                self.no_place_since = None
            return
        self.no_place_since = None
        if math.hypot(place[0] - goal.x, place[1] - goal.y) > 1e-6:
            self.rec.event("goal moved to the nearest allowed point", goal=goal.name, to=[place[0], place[1]], asked=list(goal.want))
            goal.x, goal.y = place
        path, info = plan(self.space, pose, (goal.x, goal.y), goal.yaw, PLAN_TOL_SHARE * goal.tol_m)
        self.planned_at = time.monotonic()
        self.rec.plan(dict(goal=goal.name, to=[goal.x, goal.y, goal.yaw], start=list(pose), reason=why, info=info, path=path, map_version=self.space.version))
        if path is not None:
            self.path, self.path_goal, self.note, self.look_at, self.stuck_since = path, goal, "ok", None, None
            return
        # No way over floor already seen. The way it would take if the floor not seen yet were free is followed
        # instead: the gimbal looks along it, and the safety check lets the body onto seen floor only.
        self.path = None
        if self.stuck_goal is not goal or self.stuck_pose is None or math.hypot(pose[0] - self.stuck_pose[0], pose[1] - self.stuck_pose[1]) > PROGRESS_M:
            self.stuck_since, self.stuck_goal, self.stuck_pose = time.monotonic(), goal, pose     # getting on: the clock starts again
        if time.monotonic() - self.stuck_since > STUCK_S:
            what = self.mission.defer()
            self.rec.event(f"goal {what}: no way there for {STUCK_S:.0f} s", goal=goal.name, why=info.get("why", "no path"),
                           order=[g.name for g in self.mission.goals[self.mission.index:]])
            self.stuck_since, self.stuck_pose, self.look_at = None, None, None
            return
        hopeful, hinfo = plan(self.space, pose, (goal.x, goal.y), goal.yaw, PLAN_TOL_SHARE * goal.tol_m, need_seen=False)
        self.rec.plan(dict(goal=goal.name, to=[goal.x, goal.y, goal.yaw], start=list(pose), reason="over floor not seen yet", info=hinfo,
                           path=hopeful, map_version=self.space.version))
        if hopeful is None:
            self.note, self.look_at = info.get("why", "no path"), None
            return
        first, self.look_at = self.first_unseen(hopeful)
        where = "" if self.look_at is None else f" ({self.look_at[0] * 100:.0f}, {self.look_at[1] * 100:.0f}) cm"
        self.path, self.path_goal, self.note = hopeful, goal, "over floor not seen yet" + where
        if self.look_at is not None and first <= 2 and not self.can_see(*pose, self.look_at):
            # the very next step needs floor the camera cannot see from here: go where it can, first
            view, vinfo = plan(self.space, pose, (goal.x, goal.y), arrived=lambda x, y, yaw: self.can_see(x, y, yaw, self.look_at))
            self.rec.plan(dict(goal=goal.name, to=list(self.look_at), start=list(pose), reason="to see" + where, info=vinfo, path=view,
                               map_version=self.space.version))
            if view and len(view) > 1:
                self.path, self.note = view, "going where the camera sees the floor at" + where

    @staticmethod
    def can_see(x: float, y: float, yaw: float, pt) -> bool:
        """Can the gimbal camera see the floor at pt from the car at (x, y, yaw)?"""
        px, py = x + SONIC_PIVOT_M * math.cos(yaw), y + SONIC_PIVOT_M * math.sin(yaw)
        d = math.hypot(pt[0] - px, pt[1] - py)
        b = math.degrees(math.atan2(pt[1] - py, pt[0] - px) - yaw)
        return SEE_NEAR_M <= d <= SEE_FAR_M and abs((b + 180.0) % 360.0 - 180.0) <= SEE_DEG

    def first_unseen(self, path):
        """(index, (x, y)) of the first pose on the path whose body would stand on floor not seen yet; (len, None) if none."""
        for n, (x, y, yaw) in enumerate(path):
            pts = self.space.unseen_under(x, y, yaw, self.half[0], self.half[1])
            if len(pts):
                return n, (float(pts[:, 0].mean()), float(pts[:, 1].mean()))
        return len(path), None

    def run(self) -> None:
        while not self.halt.is_set():
            try:
                self.step()
            except Exception as exc:  # noqa: BLE001
                self.note = f"planner error: {exc}"
                self.rec.event("planner error", error=str(exc))
                self.path = None
            time.sleep(0.1)
