"""Check the D3 field-of-view rules on P1A train and where DOA residual tails come from.

Usage: python -I -X utf8 fov_check.py <A_train.csv> <B_train.csv> [step]
Receiver rule: |DOA - node heading| <= 60 deg.  Emitter rule: |bearing(target->node) - target heading| <= 60 deg.
"""
import sys

import numpy as np
import pandas as pd

WGS_A, WGS_E2 = 6378137.0, 6.69437999014e-3


def ecef(lon, lat, h):
    lon, lat = np.deg2rad(lon), np.deg2rad(lat)
    n = WGS_A / np.sqrt(1 - WGS_E2 * np.sin(lat) ** 2)
    return np.stack([(n + h) * np.cos(lat) * np.cos(lon), (n + h) * np.cos(lat) * np.sin(lon),
                     (n * (1 - WGS_E2) + h) * np.sin(lat)])


def enu_az_el(lon0, lat0, h0, lon1, lat1, h1):
    d = ecef(lon1, lat1, h1) - ecef(lon0, lat0, h0)
    lo, la = np.deg2rad(lon0), np.deg2rad(lat0)
    e = -np.sin(lo) * d[0] + np.cos(lo) * d[1]
    n = -np.sin(la) * np.cos(lo) * d[0] - np.sin(la) * np.sin(lo) * d[1] + np.cos(la) * d[2]
    u = np.cos(la) * np.cos(lo) * d[0] + np.cos(la) * np.sin(lo) * d[1] + np.sin(la) * d[2]
    return np.rad2deg(np.arctan2(e, n)) % 360, np.rad2deg(np.arctan2(u, np.hypot(e, n))), np.hypot(e, n)


def wrap(x):
    return (x + 180) % 360 - 180

A_PATH, B_PATH = sys.argv[1], sys.argv[2]
STEP = int(sys.argv[3]) if len(sys.argv) > 3 else 25

cols = ["datetime", "doa", "sensor_lontitude", "sensor_latitude", "sensor_height", "platform_id", "target_id"]
a = pd.concat([c.iloc[::STEP] for c in pd.read_csv(A_PATH, usecols=cols, dtype={"platform_id": str, "target_id": str},
                                                    chunksize=500_000)], ignore_index=True)
a["t"] = pd.to_datetime(a.datetime).dt.as_unit("ms").astype("int64") / 1e3
b = pd.read_csv(B_PATH, dtype={"target_id": str, "track_id": str})
b["t"] = pd.to_datetime(b.datetime).dt.as_unit("ms").astype("int64") / 1e3


def heading_series(t, lon, lat, h, horizon=2.0):
    """Heading at each sample from the position `horizon` seconds later (or earlier at the end)."""
    j = np.searchsorted(t, t + horizon).clip(0, len(t) - 1)
    i = np.arange(len(t))
    back = j == i
    k = np.where(back, np.searchsorted(t, t - horizon).clip(0, len(t) - 1), i)
    j = np.where(back, i, j)
    az, _, dist = enu_az_el(lon[k], lat[k], h[k], lon[j], lat[j], h[j])
    return az, dist


# node heading per platform from its own recorded positions
node = a.groupby(["platform_id", "t"], as_index=False)[["sensor_lontitude", "sensor_latitude", "sensor_height"]].first()
node["node_heading"] = np.nan
for pid, g in node.groupby("platform_id"):
    hd, _ = heading_series(g.t.to_numpy(), g.sensor_lontitude.to_numpy(), g.sensor_latitude.to_numpy(),
                           g.sensor_height.to_numpy(float))
    node.loc[g.index, "node_heading"] = hd
a = a.merge(node[["platform_id", "t", "node_heading"]], on=["platform_id", "t"], how="left")

# target position + heading interpolated from its B track
b = b.sort_values(["target_id", "t"])
b["tgt_heading"] = np.nan
for tid, g in b.groupby("target_id"):
    hd, _ = heading_series(g.t.to_numpy(), g.target_lontitude.to_numpy(), g.target_latitude.to_numpy(),
                           g.target_height.to_numpy(float))
    b.loc[g.index, "tgt_heading"] = hd
a = a[a.target_id.isin(set(b.target_id))].copy()
for name in ("tlon", "tlat", "th", "thd", "gap"):
    a[name] = np.nan
for tid, rows in a.groupby("target_id").groups.items():
    tr = b[b.target_id == tid]
    t = a.loc[rows, "t"].to_numpy()
    ok = (t >= tr.t.min()) & (t <= tr.t.max())
    idx = np.asarray(rows)[ok]
    tt = tr.t.to_numpy()
    a.loc[idx, "tlon"] = np.interp(t[ok], tt, tr.target_lontitude)
    a.loc[idx, "tlat"] = np.interp(t[ok], tt, tr.target_latitude)
    a.loc[idx, "th"] = np.interp(t[ok], tt, tr.target_height)
    hd = np.deg2rad(tr.tgt_heading.to_numpy())
    a.loc[idx, "thd"] = np.rad2deg(np.arctan2(np.interp(t[ok], tt, np.sin(hd)), np.interp(t[ok], tt, np.cos(hd)))) % 360
    r = np.searchsorted(tt, t[ok]).clip(0, len(tt) - 1)
    l = (r - 1).clip(0)
    a.loc[idx, "gap"] = np.minimum(abs(tt[r] - t[ok]), abs(tt[l] - t[ok]))
a = a.dropna(subset=["tlon"])

az, _, rng = enu_az_el(a.sensor_lontitude.to_numpy(), a.sensor_latitude.to_numpy(), a.sensor_height.to_numpy(float),
                       a.tlon.to_numpy(), a.tlat.to_numpy(), a.th.to_numpy())
back, _, _ = enu_az_el(a.tlon.to_numpy(), a.tlat.to_numpy(), a.th.to_numpy(),
                       a.sensor_lontitude.to_numpy(), a.sensor_latitude.to_numpy(), a.sensor_height.to_numpy(float))
a["res"] = wrap(a.doa - az)
a["rx_off"] = wrap(a.doa - a.node_heading).abs()
a["tx_off"] = wrap(back - a.thd).abs()
a["range_km"] = rng / 1000
a["node"] = np.where(a.sensor_height > 0, "air", "sea")
bound = np.where(a.node == "air", 1.5, 3.0)
a["outside"] = a.res.abs() > bound + 0.05

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
print(f"paired pulses {len(a):,}")
print("\nreceiver FOV |DOA - node heading| quantiles:", a.rx_off.quantile([.5, .99, .999, 1]).round(2).to_dict())
print("emitter sector |bearing(target->node) - target heading| quantiles:", a.tx_off.quantile([.5, .99, .999, 1]).round(2).to_dict())
print("share rx_off<=61:", round((a.rx_off <= 61).mean(), 5), " share tx_off<=61:", round((a.tx_off <= 61).mean(), 5))
print("\nresidual tail vs range (share outside documented bound):")
a["range_bin"] = pd.cut(a.range_km, [0, 5, 10, 20, 40, 200])
print(a.groupby(["node", "range_bin"], observed=True).outside.agg(["mean", "size"]).round(4))
print("\nresidual tail vs distance to nearest B sample (s):")
a["gap_bin"] = pd.cut(a.gap, [-.01, .25, .5, 1, 2, 10])
print(a.groupby("gap_bin", observed=True).outside.agg(["mean", "size"]).round(4))
print("\nper target outside share:")
print(a.groupby("target_id").agg(outside=("outside", "mean"), n=("res", "size"), rng_med=("range_km", "median")).round(4))
