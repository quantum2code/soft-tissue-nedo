#!/usr/bin/env python3
"""
Extract real 60 fps human soft-tissue dynamics from DFAUST (registrations_f.hdf5)
and export calibration targets for VBD inverse parameter fitting.
"""
import json
import math
import os
import sys
import h5py
import numpy as np
from scipy.signal import butter, filtfilt, welch, hilbert


def kabsch_rigid(P, Q):
    """Find rigid transform (R, t) minimizing ||R @ P.T + t - Q.T||^2."""
    cP = P.mean(axis=0)
    cQ = Q.mean(axis=0)
    X = P - cP
    Y = Q - cQ
    H = X.T @ Y
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    t = cQ - R @ cP
    return R, t


def segment_smpl_regions(v0):
    """
    Segment upright Y-up SMPL rest mesh (6890, 3) in meters into anatomical regions
    using normalized height h in [0, 1], lateral |x|, and anterior/posterior z.
    """
    ymin, ymax = v0[:, 1].min(), v0[:, 1].max()
    height = ymax - ymin
    h = (v0[:, 1] - ymin) / max(height, 1e-6)
    x = v0[:, 0]
    ax = np.abs(x)
    # Center z around torso median
    torso_mask = (h > 0.50) & (h < 0.78) & (ax < 0.16)
    z0 = np.median(v0[torso_mask, 2])
    z = v0[:, 2] - z0

    # Bony anchor vertices for rigid torso tracking (upper back/spine, sternum center, neck/head base)
    # These have minimal subcutaneous fat so Kabsch gives the true kinematic torso pose.
    anchor = (
        ((h > 0.76) & (h < 0.84) & (ax < 0.08))  # neck/collar/clavicle
        | ((h > 0.62) & (h < 0.78) & (ax < 0.06) & (z < -0.02))  # thoracic spine
        | ((h > 0.70) & (h < 0.76) & (ax < 0.04) & (z > 0.02))   # upper sternum
    )

    regions = {
        "Abdomen": (h > 0.54) & (h < 0.65) & (ax < 0.14) & (z > 0.01),
        "Chest": (h > 0.66) & (h < 0.75) & (ax < 0.16) & (z > 0.03),
        "HipGlute": (h > 0.45) & (h < 0.55) & (ax < 0.19) & (z < 0.02),
        "Thigh": (h > 0.31) & (h < 0.45) & (ax > 0.02) & (ax < 0.20),
        "UpperArm": (h > 0.64) & (h < 0.77) & (ax > 0.18) & (ax < 0.34),
    }
    return anchor, regions, float(height)


def analyze_sequence(verts, fps=60.0):
    """
    verts: (6890, 3, T) float32 in meters.
    Returns rigid torso trajectory and per-region soft-tissue residuals.
    """
    T = verts.shape[2]
    v0 = verts[:, :, 0]
    anchor_mask, regions, height = segment_smpl_regions(v0)
    P_anchor = v0[anchor_mask]

    rotations = np.zeros((T, 3, 3), dtype=np.float64)
    translations = np.zeros((T, 3), dtype=np.float64)
    # Per-frame torso-local positions of all vertices
    local_disp = np.zeros((6890, 3, T), dtype=np.float32)

    for t in range(T):
        vt = verts[:, :, t]
        R, tr = kabsch_rigid(P_anchor, vt[anchor_mask])
        rotations[t] = R
        translations[t] = tr
        # Transform frame t back into frame 0 rigid torso frame
        vt_local = (vt - tr) @ R  # (R^T @ (vt - tr)^T)^T
        local_disp[:, :, t] = (vt_local - v0).astype(np.float32)

    # Torso vertical trajectory & acceleration (world Y)
    torso_y = translations[:, 1]
    # Smooth slightly at 20 Hz to avoid 60 Hz scan noise in 2nd derivative
    b, a = butter(3, 18.0 / (0.5 * fps), btype="low")
    torso_y_smooth = filtfilt(b, a, torso_y)
    torso_ay = np.gradient(np.gradient(torso_y_smooth, 1.0 / fps), 1.0 / fps)

    region_stats = {}
    region_curves = {}
    for name, mask in regions.items():
        if mask.sum() < 10:
            continue
        # Mean vertical & 3D residual displacement of the region in torso-local frame
        disp_reg = local_disp[mask]  # (N_reg, 3, T)
        mean_xyz = disp_reg.mean(axis=0)  # (3, T)
        # Remove DC/slow posture drift (< 1.2 Hz high-pass) to isolate dynamic soft-tissue oscillation
        b_hp, a_hp = butter(2, 1.2 / (0.5 * fps), btype="high")
        if T > 30:
            dyn_y = filtfilt(b_hp, a_hp, mean_xyz[1])
            dyn_z = filtfilt(b_hp, a_hp, mean_xyz[2])
            dyn_mag = np.sqrt(dyn_y**2 + dyn_z**2)
        else:
            dyn_y = mean_xyz[1] - mean_xyz[1].mean()
            dyn_z = mean_xyz[2] - mean_xyz[2].mean()
            dyn_mag = np.sqrt(dyn_y**2 + dyn_z**2)

        # Also per-vertex 95th percentile dynamic displacement magnitude
        vert_mag = np.linalg.norm(disp_reg - disp_reg.mean(axis=2, keepdims=True), axis=1)
        p95_peak_cm = float(np.percentile(vert_mag.max(axis=1), 95) * 100.0)
        mean_peak_cm = float(np.max(dyn_mag) * 100.0)
        rms_cm = float(np.sqrt(np.mean(dyn_mag**2)) * 100.0)

        # Dominant frequency via Welch PSD on vertical component (2-20 Hz band)
        nperseg = min(128, T)
        freqs, psd = welch(dyn_y, fs=fps, nperseg=nperseg)
        band = (freqs >= 2.0) & (freqs <= 20.0)
        if band.any() and psd[band].max() > 0:
            f_band = freqs[band]
            p_band = psd[band]
            dom_freq = float(f_band[np.argmax(p_band)])
            # Estimate damping ratio from half-power bandwidth of spectral peak (zeta = df / (2 f0))
            peak_idx = int(np.argmax(p_band))
            half_p = 0.5 * p_band[peak_idx]
            above = np.where(p_band >= half_p)[0]
            if len(above) >= 2:
                bw = float(f_band[above[-1]] - f_band[above[0]])
                zeta = float(np.clip(bw / (2.0 * max(dom_freq, 1.0)), 0.08, 0.55))
            else:
                zeta = 0.20
        else:
            dom_freq = 5.0
            zeta = 0.20

        region_stats[name] = {
            "num_verts": int(mask.sum()),
            "mean_peak_cm": round(mean_peak_cm, 3),
            "p95_peak_cm": round(p95_peak_cm, 3),
            "rms_cm": round(rms_cm, 3),
            "dom_freq_hz": round(dom_freq, 2),
            "damping_ratio_zeta": round(zeta, 3),
        }
        region_curves[name] = {
            "dyn_y_m": [round(float(v), 6) for v in dyn_y],
            "dyn_z_m": [round(float(v), 6) for v in dyn_z],
        }

    return {
        "frames": int(T),
        "fps": fps,
        "height_m": round(height, 3),
        "peak_torso_accel_g": round(float(np.max(np.abs(torso_ay)) / 9.81), 2),
        "torso_y_range_cm": round(float((torso_y.max() - torso_y.min()) * 100.0), 2),
        "regions": region_stats,
        "rotations": rotations.tolist(),
        "translations": translations.tolist(),
        "curves": region_curves,
    }


def main():
    hdf5_path = sys.argv[1] if len(sys.argv) > 1 else "data/registrations_f.hdf5"
    out_path = sys.argv[2] if len(sys.argv) > 2 else "data/dfaust_calibration_targets.json"

    target_seqs = [
        "50004_jiggle_on_toes",
        "50020_jiggle_on_toes",
        "50022_jiggle_on_toes",
        "50025_jiggle_on_toes",
        "50004_light_hopping_loose",
        "50022_light_hopping_loose",
        "50025_light_hopping_loose",
    ]

    results = {}
    with h5py.File(hdf5_path, "r") as f:
        for seq in target_seqs:
            if seq not in f:
                continue
            verts = f[seq][:]
            info = analyze_sequence(verts, fps=60.0)
            results[seq] = info
            print(
                f"{seq:26s} | T={info['frames']:3d} | H={info['height_m']:.2f}m | "
                f"Yrng={info['torso_y_range_cm']:5.1f}cm | peakA={info['peak_torso_accel_g']:4.1f}g"
            )
            for rname, rs in info["regions"].items():
                print(
                    f"    {rname:10s}: mean_peak={rs['mean_peak_cm']:5.2f}cm  "
                    f"p95={rs['p95_peak_cm']:5.2f}cm  rms={rs['rms_cm']:4.2f}cm  "
                    f"f0={rs['dom_freq_hz']:4.1f}Hz  zeta={rs['damping_ratio_zeta']:.2f}"
                )

    # Aggregate median empirical stats across all jiggle_on_toes + light_hopping_loose sequences
    summary = {}
    for rname in ["Abdomen", "Chest", "HipGlute", "Thigh", "UpperArm"]:
        vals = [r["regions"][rname] for r in results.values() if rname in r["regions"]]
        summary[rname] = {
            "median_mean_peak_cm": round(float(np.median([v["mean_peak_cm"] for v in vals])), 3),
            "median_p95_peak_cm": round(float(np.median([v["p95_peak_cm"] for v in vals])), 3),
            "median_rms_cm": round(float(np.median([v["rms_cm"] for v in vals])), 3),
            "median_freq_hz": round(float(np.median([v["dom_freq_hz"] for v in vals])), 2),
            "median_zeta": round(float(np.median([v["damping_ratio_zeta"] for v in vals])), 3),
        }

    print("\n=== Empirical DFAUST Female Summary (7 sequences across 4 subjects) ===")
    for rname, s in summary.items():
        print(
            f"  {rname:10s}: peak={s['median_mean_peak_cm']:4.2f}cm (p95={s['median_p95_peak_cm']:4.2f}cm) | "
            f"rms={s['median_rms_cm']:4.2f}cm | f0={s['median_freq_hz']:4.1f}Hz | zeta={s['median_zeta']:.2f}"
        )

    # Save compact JSON with summary + primary calibration sequences (50004_jiggle_on_toes & 50022_light_hopping_loose)
    export = {
        "summary": summary,
        "calibration_sequences": {
            k: results[k]
            for k in ["50004_jiggle_on_toes", "50022_light_hopping_loose"]
            if k in results
        },
    }
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as fp:
        json.dump(export, fp)
    print(f"\nSaved calibration targets to {out_path} ({os.path.getsize(out_path)/1024:.1f} KB)")


if __name__ == "__main__":
    main()
