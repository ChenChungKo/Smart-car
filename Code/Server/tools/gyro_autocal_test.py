#!/usr/bin/env python3
"""Does the GY-95's own gyro auto-calibration (register 0x06 bit 6) help or hurt the heading? The car TURNS in place.

    python3 tools/gyro_autocal_test.py          # 3 trials each, alternating ON, OFF, ON, OFF, ON, OFF (about 10 min)
    python3 tools/gyro_autocal_test.py 2        # 2 trials each

Each trial is `imu_test.py spin` (8 x 45 deg left, then 8 x 45 deg right, 1 s still after each turn) with register 0x06:
    ON  = 0x74   gyro auto-calibration on  (the module's own setting), magnetometer raw
    OFF = 0x34   gyro auto-calibration off, magnetometer raw
The magnetometer setting is the same in both, so only the gyro auto-calibration differs. Alternating spreads any slow
change (battery, temperature) over both settings. Nothing is saved in the module; at the end 0x06 is put back to what
it was before, and a power cycle restores the module's saved setting anyway.

Two numbers per trial, both about the heading the patrol takes from the gyro (bias measured in the first 2 s):
  gyro - tags   the net turn by the gyro minus the net turn by the wall tags (seen before and after the spin); left and
                right laps are equal, so a scale error cancels and what remains is mostly the bias error (or the tags)
  bias error    the gyro z at the 17 still stops minus the bias measured at the start: the car is not turning there,
                so this is what the bias really was at that moment; its mean x the test time = drift it adds

Put the car in the middle of the arena (30 cm or more free on every side, tags in view), load power on, and leave it.
Results: route_follow_debug/imu/gyro_autocal_<time>.json, one spin_cfgXX_<time>.csv/.json per trial.
"""
import json
import math
import pathlib
import statistics as st
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import imu_test  # noqa: E402

SETTINGS = {"ON": 0x74, "OFF": 0x34}
SETTLE_S = 20.0          # the car stands still this long after the register changes, before the spin starts
OUT = imu_test.OUT


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    start_cfg = imu_test.imu_config()
    if start_cfg is None:
        sys.exit("the IMU does not answer: is it plugged in and no other program reading it?")
    print(f"register 0x06 now 0x{start_cfg:02X}; {n} trials each, alternating ON / OFF", flush=True)
    trials = []
    try:
        for i in range(n):
            for name in ("ON", "OFF"):
                cfg = SETTINGS[name]
                print(f"\n===== trial {len(trials) + 1}/{2 * n}: gyro auto-calibration {name} (0x06 = 0x{cfg:02X}) =====",
                      flush=True)
                got = imu_test.imu_config(cfg)
                if got != cfg:
                    print(f"the IMU did not take it (0x06 = {got}); stopping")
                    raise SystemExit(1)
                print(f"standing still {SETTLE_S:.0f} s ...", flush=True)
                time.sleep(SETTLE_S)
                s = imu_test.spin(cfg=cfg)
                if s is None:
                    print("the spin did not run; stopping")
                    raise SystemExit(1)
                gz = s["still_gyro_z"]
                err = [g - s["gyro_bias_dps"] for g in gz]
                span = s["still_t"][-1] - s["still_t"][0]
                row = dict(setting=name, cfg=cfg, cfg_after=s.get("cfg_after"), gap_ms=s.get("longest_gap_ms"),
                           gyro_minus_tags=(imu_test.wrap_deg(s["net_gyro"] - s["net_tags"])
                                            if "net_tags" in s else None),
                           bias=s["gyro_bias_dps"], bias_err_mean=st.mean(err), bias_err_min=min(err),
                           bias_err_max=max(err), drift_from_bias_deg=st.mean(err) * span, span_s=span)
                trials.append(row)
                ok = row["cfg_after"] == cfg and (row["gap_ms"] or 0) < 500
                print(f"--> {name}: gyro - tags {fmt(row['gyro_minus_tags'])} deg, bias error at the stops "
                      f"{row['bias_err_mean']:+.3f} deg/s (from {row['bias_err_min']:+.3f} to {row['bias_err_max']:+.3f})"
                      + ("" if ok else "   <-- NOT VALID: the IMU setting changed or the IMU dropped out"), flush=True)
                row["valid"] = ok
    finally:
        back = imu_test.imu_config(start_cfg)
        print(f"\nregister 0x06 put back to 0x{start_cfg:02X}: {'OK' if back == start_cfg else back}")
        if trials:
            report(trials)


def fmt(v, digits=1):
    return "  -  " if v is None else f"{v:+.{digits}f}"


def report(trials) -> None:
    print("\n trial  setting  gyro-tags(deg)  bias error mean (deg/s)  min..max          drift from bias (deg)  valid")
    for i, r in enumerate(trials, 1):
        print(f"  {i:3d}   {r['setting']:4s}     {fmt(r['gyro_minus_tags']):>7s}        {r['bias_err_mean']:+.3f}"
              f"                 {r['bias_err_min']:+.3f}..{r['bias_err_max']:+.3f}     {r['drift_from_bias_deg']:+6.1f}"
              f"            {'yes' if r['valid'] else 'NO'}")
    print("\n setting  trials  |gyro-tags| mean  rms     |drift from bias| mean   bias error spread (max-min) mean")
    for name in SETTINGS:
        rs = [r for r in trials if r["setting"] == name and r["valid"]]
        if not rs:
            continue
        gt = [abs(r["gyro_minus_tags"]) for r in rs if r["gyro_minus_tags"] is not None]
        print(f"  {name:4s}    {len(rs):3d}      {st.mean(gt) if gt else float('nan'):6.1f}        "
              f"{math.sqrt(st.mean([g * g for g in gt])) if gt else float('nan'):5.1f}       "
              f"{st.mean([abs(r['drift_from_bias_deg']) for r in rs]):6.1f}                 "
              f"{st.mean([r['bias_err_max'] - r['bias_err_min'] for r in rs]):.3f} deg/s")
    path = OUT / f"gyro_autocal_{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(trials, indent=1) + "\n")
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
