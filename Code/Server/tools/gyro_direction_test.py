#!/usr/bin/env python3
"""Does the gyro read left turns and right turns alike? The car TURNS in place, one direction at a time.

    python3 tools/gyro_direction_test.py        # 3 x (720 deg left only, then 720 deg right only), about 6 min
    python3 tools/gyro_direction_test.py 2      # 2 x each

Why: in the spins of 2026-11-17 (360 deg left then 360 deg right) the gyro's net turn came out +3.6 deg (mean of 10)
more than the wall tags', nearly always the same sign, while the bias explains at most ~1.7 deg. A gyro that reads
left turns ~1 % high and right turns not would do exactly that; the check of 2026-11-03 was counter-clockwise only.

Each run: a tag fix, 16 turns of 45 deg the same way (1 s still after each), a tag fix. The gyro's net turn is taken
with the bias re-measured at that run's own still stops (so a bias error does not enter), and compared with the
tags' change of heading (the tags see heading modulo 360, so the gyro picks the turn count). Per direction:
    error = gyro - tags (deg over 720 deg),  scale = gyro / true turn  (1.000 = right)
If left and right differ, the gyro needs a scale per direction; if both are off alike, look at the tags instead.

Put the car in the middle of the arena (30 cm or more free on every side, tags in view), load power on, leave it.
Results: route_follow_debug/imu/gyro_direction_<time>.json and .csv (every IMU frame).
"""
import json
import math
import pathlib
import statistics as st
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from imu_test import GZ, OUT, T, Recorder, wrap_deg  # noqa: E402

STEP_DEG, STEPS = 45.0, 16          # 16 x 45 = 720 deg per run


def main() -> None:
    from calibrate_motion import wall_cm
    from route_follow import Abort, RouteFollower, parse_args

    repeats = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    car = RouteFollower(parse_args(["--arm", "--no-window", "--debug-dir", "route_follow_debug/calibrate"]))
    rec = None
    runs = []
    try:
        car.start()
        if car.gyro is None:
            raise Abort("no IMU: plug it in and keep the car still while the program starts")
        rec = Recorder(car.gyro.imu)
        room = {pan: wall_cm(car, pan) for pan in (0.0, 90.0, -90.0)}
        car.look(0.0)
        print(f"placement: wall ahead {room[0.0]:.0f} cm, left {room[90.0]:.0f} cm, right {room[-90.0]:.0f} cm "
              f"(needs 30 or more each, and behind too)", flush=True)
        if min(room.values()) < 30:
            raise Abort("move the car toward the middle: too close to a wall to turn in place (nothing has moved yet)")
        step = math.radians(STEP_DEG)

        def still_window(stops) -> None:
            time.sleep(0.5)
            t0 = rec.mark("still")
            time.sleep(1.0)
            stops.append((t0, time.monotonic()))

        for i in range(repeats):
            for kind, sign in (("left", 1.0), ("right", -1.0)):
                print(f"\n=== run {len(runs) + 1}/{2 * repeats}: {STEPS} x {STEP_DEG:.0f} deg {kind} ===", flush=True)
                before = car.localize(3.0)
                stops = []
                still_window(stops)
                for _ in range(STEPS):
                    rec.mark(kind)
                    car.move(kind, STEP_DEG / car.turn_rate(kind), turn_rad=sign * step)
                    still_window(stops)
                after = car.localize(3.0)
                runs.append(dict(kind=kind, sign=sign, stops=stops,
                                 yaw_before=None if before is None else math.degrees(before.yaw),
                                 yaw_after=None if after is None else math.degrees(after.yaw)))
                print(f"    tag fix before: {'yes' if before is not None else 'NO'}, after: "
                      f"{'yes' if after is not None else 'NO'}", flush=True)
    except Abort as exc:
        print(f"ABORT: {exc}")
    except KeyboardInterrupt:
        print("\nstopped by hand")
    finally:
        car.close()
        if rec is not None:
            rec.stop()
    if rec is None or not runs:
        return
    report(rec, runs, car.gyro.scale)


def report(rec, runs, scale) -> None:
    a = np.array(rec.rows, float)
    t, gz = a[:, T], a[:, GZ]
    dt = np.minimum(np.diff(t, prepend=t[0]), 0.1)
    rows = []
    for r in runs:
        s0, s1 = r["stops"][0], r["stops"][-1]
        # the bias of this run: the gyro at its own still stops (the car is not turning there)
        still = np.zeros(len(t), bool)
        for w in r["stops"]:
            still |= (t >= w[0]) & (t <= w[1])
        bias = float(gz[still].mean())
        spread = float(np.ptp([gz[(t >= w[0]) & (t <= w[1])].mean() for w in r["stops"]]))
        span = (t >= (s0[0] + s0[1]) / 2) & (t <= (s1[0] + s1[1]) / 2)   # from the middle of the first stop to the last
        gyro_net = float(np.sum((gz[span] - bias) * scale * dt[span]))
        row = dict(kind=r["kind"], gyro_net=gyro_net, bias=bias, bias_spread=spread)
        if r["yaw_before"] is not None and r["yaw_after"] is not None:
            tags_delta = wrap_deg(r["yaw_after"] - r["yaw_before"])
            err = wrap_deg(gyro_net - tags_delta)
            true_turn = gyro_net - err
            row.update(tags_delta=tags_delta, error=err, scale=abs(gyro_net / true_turn))
        rows.append(row)
    print("\n run  direction  gyro net (deg)  tags change  gyro - tags  scale (gyro/true)  bias (deg/s)  bias spread")
    for i, r in enumerate(rows, 1):
        tags = f"{r['tags_delta']:+7.1f}" if "error" in r else "    -  "
        err = f"{r['error']:+6.2f}" if "error" in r else "   -  "
        sc = f"{r['scale']:.4f}" if "error" in r else "  -   "
        print(f"  {i:2d}   {r['kind']:5s}      {r['gyro_net']:+8.1f}       {tags}     {err}        {sc}"
              f"           {r['bias']:+.4f}       {r['bias_spread']:.4f}")
    summary = {}
    print("\n direction  runs  gyro - tags mean (sd)    scale mean      correction (multiply the gyro by)")
    for kind in ("left", "right"):
        rs = [r for r in rows if r["kind"] == kind and "error" in r]
        if not rs:
            print(f"  {kind:5s}      0   (no run with tags before and after)")
            continue
        errs, scales = [r["error"] for r in rs], [r["scale"] for r in rs]
        sd = st.stdev(errs) if len(errs) > 1 else float("nan")
        summary[kind] = dict(runs=len(rs), error_mean=st.mean(errs), error_sd=sd, scale_mean=st.mean(scales))
        print(f"  {kind:5s}    {len(rs):3d}    {st.mean(errs):+6.2f} ({sd:.2f})          {st.mean(scales):.4f}"
              f"          {1 / st.mean(scales):.4f}")
    if "left" in summary and "right" in summary:
        d = summary["left"]["scale_mean"] - summary["right"]["scale_mean"]
        print(f"\nleft scale - right scale = {d * 100:+.2f} %  (a 360 deg left + 360 deg right spin would then be off by "
              f"{d * 360:+.1f} deg; the spins of 2026-11-17 averaged +3.6)")
    name = f"gyro_direction_{time.strftime('%Y%m%d-%H%M%S')}"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(dict(gyro_scale_used=scale, runs=rows, summary=summary), indent=1) + "\n")
    np.savetxt(OUT / f"{name}.csv", a, delimiter=",", fmt="%.5f",
               header="t,ax,ay,az,gx,gy,gz,roll,pitch,yaw,mx,my,mz,level,temp", comments="")
    print(f"\nsaved {OUT}/{name}.json and .csv")


if __name__ == "__main__":
    main()
