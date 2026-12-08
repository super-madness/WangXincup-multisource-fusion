"""Quantify how ignoring heights / ellipsoid affects DOA-vs-track bearing residuals on P1A train.

Usage: python -I -X utf8 height_effect.py <A_train.csv> <B_train.csv> [step]
Uses ground-truth target_id to pair A pulses with the B track of the same target.
"""
import sys

import numpy as np
import pandas as pd

A_PATH, B_PATH = sys.argv[1], sys.argv[2]
STEP = int(sys.argv[3]) if len(sys.argv) > 3 else 25

WGS_A = 6378137.0
WGS_E2 = 6.69437999014e-3


def ecef(lon, lat, h):
    lon, lat = np.deg2rad(lon), np.deg2rad(lat)
    n = WGS_A / np.sqrt(1 - WGS_E2 * np.sin(lat) ** 2)
    return np.stack([(n + h) * np.cos(lat) * np.cos(lon),
                     (n + h) * np.cos(lat) * np.sin(lon),
                     (n * (1 - WGS_E2) + h) * np.sin(lat)])


def enu_az_el(lon0, lat0, h0, lon1, lat1, h1):
    d = ecef(lon1, lat1, h1) - ecef(lon0, lat0, h0)
    lo, la = np.deg2rad(lon0), np.deg2rad(lat0)
    e = -np.sin(lo) * d[0] + np.cos(lo) * d[1]
    n = -np.sin(la) * np.cos(lo) * d[0] - np.sin(la) * np.sin(lo) * d[1] + np.cos(la) * d[2]
    u = np.cos(la) * np.cos(lo) * d[0] + np.cos(la) * np.sin(lo) * d[1] + np.sin(la) * d[2]
    az = np.rad2deg(np.arctan2(e, n)) % 360
    el = np.rad2deg(np.arctan2(u, np.hypot(e, n)))
    return az, el, np.hypot(e, n)


def sphere_bearing(lon, lat, tlon, tlat):  # identical to b04_pipeline.bearing
    delta = np.deg2rad(tlon - lon)
    lat, tlat = np.deg2rad(lat), np.deg2rad(tlat)
    y = np.sin(delta) * np.cos(tlat)
    x = np.cos(lat) * np.sin(tlat) - np.sin(lat) * np.cos(tlat) * np.cos(delta)
    return np.rad2deg(np.arctan2(y, x)) % 360


def wrap(x):
    return (x + 180) % 360 - 180


cols = ["datetime", "doa", "sensor_lontitude", "sensor_latitude", "sensor_height", "platform_id", "target_id"]
parts = []
for chunk in pd.read_csv(A_PATH, usecols=cols, dtype={"platform_id": str, "target_id": str}, chunksize=500_000):
    parts.append(chunk.iloc[::STEP])
a = pd.concat(parts, ignore_index=True)
a["t"] = pd.to_datetime(a.datetime).dt.as_unit("ms").astype("int64") / 1e3

b = pd.read_csv(B_PATH, dtype={"target_id": str, "track_id": str})
b["t"] = pd.to_datetime(b.datetime).dt.as_unit("ms").astype("int64") / 1e3
a = a[a.target_id.isin(set(b.target_id.dropna()))].copy()

for name in ("tlon", "tlat", "th"):
    a[name] = np.nan
for tid, rows in a.groupby("target_id").groups.items():
    tr = b[b.target_id == tid].sort_values("t")
    t = a.loc[rows, "t"].to_numpy()
    inside = (t >= tr.t.min()) & (t <= tr.t.max())
    idx = np.asarray(rows)[inside]
    a.loc[idx, "tlon"] = np.interp(t[inside], tr.t, tr.target_lontitude)
    a.loc[idx, "tlat"] = np.interp(t[inside], tr.t, tr.target_latitude)
    a.loc[idx, "th"] = np.interp(t[inside], tr.t, tr.target_height)
a = a.dropna(subset=["tlon"])

s_lon, s_lat, s_h = a.sensor_lontitude.to_numpy(), a.sensor_latitude.to_numpy(), a.sensor_height.to_numpy(float)
t_lon, t_lat, t_h = a.tlon.to_numpy(), a.tlat.to_numpy(), a.th.to_numpy()
doa = a.doa.to_numpy()

az_sphere = sphere_bearing(s_lon, s_lat, t_lon, t_lat)
az_flat, _, _ = enu_az_el(s_lon, s_lat, 0 * s_h, t_lon, t_lat, 0 * t_h)
az_full, el_full, rng = enu_az_el(s_lon, s_lat, s_h, t_lon, t_lat, t_h)

a["res_sphere"] = wrap(doa - az_sphere)
a["res_flat"] = wrap(doa - az_flat)
a["res_full"] = wrap(doa - az_full)
a["height_only"] = wrap(az_full - az_flat)
a["sphere_vs_ellipsoid"] = wrap(az_flat - az_sphere)
a["elev"] = el_full
a["range_km"] = rng / 1000
a["node"] = np.where(a.sensor_height > 0, "air", "sea")
a["tgt"] = np.where(a.th > 0, "air", "sea")

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
print(f"paired pulses: {len(a):,} (every {STEP}th row)")
print("\nsensor height by platform:")
print(a.groupby("platform_id").sensor_height.agg(["min", "median", "max"]))
print("\nrange / elevation / pure-height azimuth shift by node x target type:")
g = a.groupby(["node", "tgt"])
print(pd.DataFrame({
    "n": g.size(),
    "range_km_med": g.range_km.median(),
    "range_km_min": g.range_km.min(),
    "elev_med_deg": g.elev.median(),
    "elev_max_deg": g.elev.max(),
    "|height_shift|_max_deg": g.height_only.apply(lambda x: x.abs().max()),
    "|sphere_vs_ell|_max_deg": g.sphere_vs_ellipsoid.apply(lambda x: x.abs().max()),
}).round(4))
print("\nDOA residual (deg) per model, by node type:")
for col in ("res_sphere", "res_flat", "res_full"):
    q = a.groupby("node")[col].describe(percentiles=[.01, .5, .99])
    print(col); print(q[["count", "mean", "std", "1%", "50%", "99%", "min", "max"]].round(3))
inside = {"air": 1.5, "sea": 3.0}
print("\nshare of residuals inside the documented error bound (+-1.5 air node, +-3 sea node):")
for col in ("res_sphere", "res_full"):
    share = a.groupby("node").apply(lambda x: (x[col].abs() <= inside[x.name] + 0.05).mean())
    print(col, share.round(5).to_dict())
