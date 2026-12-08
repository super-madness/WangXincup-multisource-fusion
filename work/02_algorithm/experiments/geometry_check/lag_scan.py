"""Scan a time offset between A and B clocks; report per-platform receiver-FOV compliance and node speed."""
import sys
import numpy as np, pandas as pd
src = open(sys.argv[3], encoding="utf8").read().split("# node heading per platform")[0]
sys.argv = sys.argv[:3] + ["25"]
exec(src)  # loads a, b, helpers from fov_check.py
b = b.sort_values(["target_id", "t"])
out = {}
for lag in [-3, -2, -1, -0.5, 0, 0.5, 1, 2, 3]:
    res = []
    for tid, rows in a[a.target_id.isin(set(b.target_id))].groupby("target_id").groups.items():
        tr = b[b.target_id == tid]; t = a.loc[rows, "t"].to_numpy() + lag
        ok = (t >= tr.t.min()) & (t <= tr.t.max()); sub = a.loc[np.asarray(rows)[ok]]
        az, _, _ = enu_az_el(sub.sensor_lontitude.to_numpy(), sub.sensor_latitude.to_numpy(), sub.sensor_height.to_numpy(float),
                             np.interp(t[ok], tr.t, tr.target_lontitude), np.interp(t[ok], tr.t, tr.target_latitude), np.interp(t[ok], tr.t, tr.target_height))
        bound = np.where(sub.sensor_height > 0, 1.5, 3.0)
        res.append(np.abs(wrap(sub.doa.to_numpy() - az)) > bound + .05)
    out[lag] = round(float(np.concatenate(res).mean()), 4)
print("share outside bound by B-time lag (s):", out)
node = a.groupby(["platform_id", "t"], as_index=False)[["sensor_lontitude", "sensor_latitude", "sensor_height"]].first()
for pid, g in node.groupby("platform_id"):
    t = g.t.to_numpy(); _, _, d = enu_az_el(g.sensor_lontitude.to_numpy()[:-1], g.sensor_latitude.to_numpy()[:-1], 0*t[:-1], g.sensor_lontitude.to_numpy()[1:], g.sensor_latitude.to_numpy()[1:], 0*t[1:])
    dt = np.diff(t); print(pid, "node speed m/s median", round(float(np.median(d[dt > 0] / dt[dt > 0])), 1), "time span s", round(t[-1]-t[0],1))
