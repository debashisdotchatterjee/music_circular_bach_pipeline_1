
#!/usr/bin/env python3
"""
music_circular_bach_pipeline.py

Colab-ready pipeline for circular/toroidal statistical analysis of symbolic music
using the Bach chorale corpus bundled with music21.

Main features
-------------
1. Extracts note-event data from Bach chorales in the music21 core corpus.
2. Implements the proposed chromatic-circle and circle-of-fifths encodings.
3. Computes duration-weighted circular summaries:
   - mean directions
   - resultant lengths
   - circular variances
   - kappa estimates
   - gamma index (functional minus chromatic concentration)
4. Computes dynamic summaries:
   - local tonal paths
   - note-window modulation burden
   - measure-window modulation burden via music21 floatingKey
   - melody-line circular persistence
5. Benchmarks directional tonic estimates against music21 global key analysis.
6. Fits an embedded toroidal hidden-state approximation on a representative piece
   using a Gaussian HMM (or Gaussian Mixture fallback if hmmlearn is unavailable).
7. Saves all outputs (tables, plots, data, logs) and zips the results folder.
8. Prints and displays key tables and plots inline for easy copy-back from Colab.

This script is designed to be honest and reproducible rather than over-automated.
The hidden-state regime model is an embedded toroidal approximation:
features are built from circular means/resultants and then modeled in Euclidean
feature space by a Gaussian HMM / GMM.

Author: OpenAI ChatGPT
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import subprocess
import sys
import textwrap
import time
import traceback
import warnings
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

warnings.filterwarnings("ignore")


# =============================================================================
# Package bootstrap
# =============================================================================
def ensure_package(import_name: str, pip_name: Optional[str] = None) -> None:
    """Install package with pip only if import fails."""
    import importlib.util

    if importlib.util.find_spec(import_name) is not None:
        return

    pkg = pip_name or import_name
    print(f"[setup] Installing missing package: {pkg}")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])


REQUIRED_PACKAGES = [
    ("numpy", None),
    ("pandas", None),
    ("matplotlib", None),
    ("scipy", None),
    ("sklearn", "scikit-learn"),
    ("music21", None),
]

OPTIONAL_PACKAGES = [
    ("hmmlearn", None),
]

for import_name, pip_name in REQUIRED_PACKAGES:
    ensure_package(import_name, pip_name)

for import_name, pip_name in OPTIONAL_PACKAGES:
    try:
        ensure_package(import_name, pip_name)
    except Exception:
        print(f"[setup] Optional package '{import_name}' could not be installed. Falling back later if needed.")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture

try:
    from hmmlearn.hmm import GaussianHMM
    HMMLEARN_AVAILABLE = True
except Exception:
    HMMLEARN_AVAILABLE = False

from music21 import analysis, corpus, note, stream


# =============================================================================
# Display helpers
# =============================================================================
try:
    from IPython.display import display, Markdown

    IPYTHON_AVAILABLE = True
except Exception:
    IPYTHON_AVAILABLE = False

    def display(x):  # type: ignore
        print(x)

    def Markdown(x):  # type: ignore
        return x


def show_header(text: str) -> None:
    line = "=" * len(text)
    print(f"\n{line}\n{text}\n{line}")
    if IPYTHON_AVAILABLE:
        display(Markdown(f"## {text}"))


def display_df(df: pd.DataFrame, name: str, n: Optional[int] = None) -> None:
    print(f"\n[{name}] shape={df.shape}")
    if n is not None:
        out = df.head(n)
    else:
        out = df
    if IPYTHON_AVAILABLE:
        display(out)
    else:
        with pd.option_context("display.max_rows", 20, "display.max_columns", None, "display.width", 200):
            print(out)


# =============================================================================
# Configuration
# =============================================================================
DEFAULT_CONFIG = {
    "max_chorales": 120,                # use 371 for full corpus when time permits
    "numbering_system": "riemenschneider",
    "note_window_size": 32,             # rolling note-event window for local tonal path
    "floating_key_window_measures": 2,  # suitable for Bach chorales
    "min_notes_per_piece": 24,
    "max_hmm_states": 5,
    "random_state": 2026,
    "top_n_tables": 12,
    "selected_piece_strategy": "highest_modulation",  # or 'longest'
    "results_root": "music_circular_bach_results",
}


# =============================================================================
# Circular / toroidal utilities
# =============================================================================
TWO_PI = 2.0 * math.pi
PC_NAMES_SHARP = ["C", "C#", "D", "E-", "E", "F", "F#", "G", "A-", "A", "B-", "B"]


def wrap_angle(theta: np.ndarray | float) -> np.ndarray | float:
    return np.mod(theta, TWO_PI)


def circ_diff(a: np.ndarray | float, b: np.ndarray | float) -> np.ndarray | float:
    return np.angle(np.exp(1j * (np.asarray(a) - np.asarray(b))))


def pitchclass_to_chromatic_angle(pc: int) -> float:
    return TWO_PI * (pc % 12) / 12.0


def pitchclass_to_fifths_angle(pc: int) -> float:
    return TWO_PI * ((7 * (pc % 12)) % 12) / 12.0


def fifths_angle_to_pitchclass(theta: float) -> int:
    k = int(np.round((wrap_angle(theta) / TWO_PI) * 12.0)) % 12
    # inverse of multiplication by 7 modulo 12 is again 7, since 7*7 = 49 = 1 mod 12
    return (7 * k) % 12


def pc_name(pc: int) -> str:
    return PC_NAMES_SHARP[int(pc) % 12]


def circular_integer_distance(a: int, b: int, modulus: int = 12) -> int:
    d = (a - b) % modulus
    return min(d, modulus - d)


def estimate_kappa_from_rho(rho: float) -> float:
    """
    Standard approximation for von Mises kappa from mean resultant length.
    """
    if np.isnan(rho):
        return np.nan
    rho = float(np.clip(rho, 0.0, 0.999999))
    if rho < 1e-8:
        return 0.0
    if rho < 0.53:
        return 2.0 * rho + rho**3 + 5.0 * (rho**5) / 6.0
    if rho < 0.85:
        return -0.4 + 1.39 * rho + 0.43 / (1.0 - rho)
    return 1.0 / (rho**3 - 4.0 * rho**2 + 3.0 * rho)


def effective_sample_size(weights: np.ndarray) -> float:
    weights = np.asarray(weights, dtype=float)
    s1 = weights.sum()
    s2 = np.square(weights).sum()
    if s2 <= 0:
        return float(len(weights))
    return float((s1**2) / s2)


def weighted_circular_stats(angles: Sequence[float], weights: Optional[Sequence[float]] = None) -> Dict[str, float]:
    angles = np.asarray(angles, dtype=float)
    if weights is None:
        weights = np.ones_like(angles, dtype=float)
    else:
        weights = np.asarray(weights, dtype=float)

    mask = np.isfinite(angles) & np.isfinite(weights) & (weights > 0)
    angles = angles[mask]
    weights = weights[mask]

    if len(angles) == 0:
        return {
            "mu": np.nan,
            "rho": np.nan,
            "circ_var": np.nan,
            "kappa": np.nan,
            "C": np.nan,
            "S": np.nan,
            "n_eff": np.nan,
            "n_obs": 0,
        }

    weights = weights / weights.sum()
    C = float(np.sum(weights * np.cos(angles)))
    S = float(np.sum(weights * np.sin(angles)))
    rho = float(np.sqrt(C**2 + S**2))
    mu = float(np.mod(np.arctan2(S, C), TWO_PI))
    circ_var = float(1.0 - rho)
    kappa = float(estimate_kappa_from_rho(rho))
    n_eff = float(effective_sample_size(weights))

    return {
        "mu": mu,
        "rho": rho,
        "circ_var": circ_var,
        "kappa": kappa,
        "C": C,
        "S": S,
        "n_eff": n_eff,
        "n_obs": int(len(angles)),
    }


def weighted_rayleigh_test(angles: Sequence[float], weights: Optional[Sequence[float]] = None) -> Dict[str, float]:
    """
    Approximate Rayleigh test using effective sample size for weighted data.
    This is reported as an approximate reference calculation only.
    """
    stats_dict = weighted_circular_stats(angles, weights)
    rho = stats_dict["rho"]
    n_eff = stats_dict["n_eff"]

    if np.isnan(rho) or np.isnan(n_eff) or n_eff <= 0:
        return {"z": np.nan, "p_value": np.nan}

    R = n_eff * rho
    z = (R**2) / n_eff
    # Common large-sample approximation:
    p = np.exp(np.sqrt(1 + 4 * n_eff + 4 * (n_eff**2 - R**2)) - (1 + 2 * n_eff))
    p = float(np.clip(p, 0.0, 1.0))
    return {"z": float(z), "p_value": p}


def circular_persistence_lag1(angles: Sequence[float], mu: Optional[float] = None) -> float:
    angles = np.asarray(angles, dtype=float)
    angles = angles[np.isfinite(angles)]
    if len(angles) < 3:
        return np.nan
    if mu is None or np.isnan(mu):
        mu = weighted_circular_stats(angles)["mu"]
    x = np.sin(angles[1:] - mu)
    y = np.sin(angles[:-1] - mu)
    denom = np.sqrt(np.sum(x**2) * np.sum(y**2))
    if denom <= 0:
        return np.nan
    return float(np.sum(x * y) / denom)


def rolling_local_path(
    angles_phi: Sequence[float],
    angles_psi: Sequence[float],
    weights: Sequence[float],
    onsets: Sequence[float],
    piece_id: str,
    window_size: int = 32,
) -> pd.DataFrame:
    angles_phi = np.asarray(angles_phi, dtype=float)
    angles_psi = np.asarray(angles_psi, dtype=float)
    weights = np.asarray(weights, dtype=float)
    onsets = np.asarray(onsets, dtype=float)

    n = len(angles_phi)
    rows = []
    if n < window_size:
        return pd.DataFrame(columns=[
            "piece_id", "window_index", "center_onset",
            "mu_phi", "rho_phi", "mu_psi", "rho_psi"
        ])

    for end in range(window_size - 1, n):
        start = end - window_size + 1
        idx = slice(start, end + 1)

        st_phi = weighted_circular_stats(angles_phi[idx], weights[idx])
        st_psi = weighted_circular_stats(angles_psi[idx], weights[idx])

        try:
            center_onset = float(np.average(onsets[idx], weights=weights[idx]))
        except Exception:
            center_onset = float(np.mean(onsets[idx]))

        rows.append({
            "piece_id": piece_id,
            "window_index": int(end - window_size + 2),
            "center_onset": center_onset,
            "mu_phi": st_phi["mu"],
            "rho_phi": st_phi["rho"],
            "mu_psi": st_psi["mu"],
            "rho_psi": st_psi["rho"],
        })

    return pd.DataFrame(rows)


def modulation_burden_from_path(path_angles: Sequence[float]) -> Tuple[float, float]:
    arr = np.asarray(path_angles, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 2:
        return np.nan, np.nan
    diffs = np.abs(np.angle(np.exp(1j * np.diff(arr))))
    burden = float(np.sum(diffs))
    burden_norm = float(np.mean(diffs))
    return burden, burden_norm


# =============================================================================
# Data extraction
# =============================================================================
def safe_get_metadata_title(score_obj, fallback: str) -> str:
    try:
        if score_obj.metadata is not None and score_obj.metadata.title:
            return str(score_obj.metadata.title)
    except Exception:
        pass
    return fallback


def canonical_voice_label(raw: str) -> str:
    s = (raw or "").strip().lower()
    if "sop" in s:
        return "Soprano"
    if "alto" in s:
        return "Alto"
    if "tenor" in s:
        return "Tenor"
    if "bass" in s:
        return "Bass"
    return raw.strip() if raw else "Unknown"


def guess_melody_voice(part_summaries: pd.DataFrame) -> str:
    if part_summaries.empty:
        return "Unknown"

    labels = part_summaries["voice_label"].astype(str).tolist()
    for preferred in ["Soprano", "soprano", "S", "Treble", "treble"]:
        for lab in labels:
            if preferred.lower() in lab.lower():
                return lab

    tmp = part_summaries.copy()
    tmp = tmp.sort_values(["median_midi_pitch", "n_notes"], ascending=[False, False])
    return str(tmp.iloc[0]["voice_label"])


def extract_note_events_for_score(score_obj, piece_id: str, filename_ref: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    voice_rows = []

    try:
        parts = list(score_obj.parts)
    except Exception:
        parts = []

    for p_idx, part in enumerate(parts):
        raw_label = getattr(part, "partName", None) or getattr(part, "id", None) or f"Part{p_idx+1}"
        voice_label = canonical_voice_label(str(raw_label))
        midi_values = []
        n_notes = 0

        for n in part.recurse().getElementsByClass(note.Note):
            try:
                onset = float(n.getOffsetInHierarchy(score_obj))
            except Exception:
                onset = float(getattr(n, "offset", np.nan))

            duration = float(getattr(n, "quarterLength", np.nan))
            if not np.isfinite(onset) or not np.isfinite(duration) or duration <= 0:
                continue

            try:
                measure_obj = n.getContextByClass(stream.Measure)
                measure_no = int(measure_obj.number) if measure_obj is not None and measure_obj.number is not None else np.nan
            except Exception:
                measure_no = np.nan

            pc = int(n.pitch.pitchClass)
            midi_pitch = int(n.pitch.midi)
            midi_values.append(midi_pitch)
            n_notes += 1

            rows.append({
                "piece_id": piece_id,
                "filename_ref": filename_ref,
                "title": safe_get_metadata_title(score_obj, piece_id),
                "voice_label": voice_label,
                "part_index": int(p_idx),
                "onset_quarter": onset,
                "duration_quarter": duration,
                "measure_number": measure_no,
                "pitch_name": str(n.pitch.nameWithOctave),
                "pitch_class": pc,
                "midi_pitch": midi_pitch,
                "phi": pitchclass_to_chromatic_angle(pc),
                "psi": pitchclass_to_fifths_angle(pc),
            })

        if n_notes > 0:
            voice_rows.append({
                "piece_id": piece_id,
                "voice_label": voice_label,
                "part_index": int(p_idx),
                "n_notes": int(n_notes),
                "median_midi_pitch": float(np.median(midi_values)),
                "mean_midi_pitch": float(np.mean(midi_values)),
            })

    events_df = pd.DataFrame(rows)
    if not events_df.empty:
        events_df = events_df.sort_values(["onset_quarter", "part_index", "midi_pitch"]).reset_index(drop=True)

    voice_df = pd.DataFrame(voice_rows)
    return events_df, voice_df


def compute_floating_key_path(score_obj, window_measures: int, piece_id: str) -> pd.DataFrame:
    try:
        ka = analysis.floatingKey.KeyAnalyzer(score_obj)
        ka.windowSize = int(max(1, window_measures))
        key_path = ka.run()
    except Exception:
        return pd.DataFrame(columns=[
            "piece_id", "measure_index", "key_name", "mode", "tonic_pc", "tonic_name", "psi"
        ])

    rows = []
    for idx, key_obj in enumerate(key_path):
        try:
            tonic_pc = int(key_obj.tonic.pitchClass)
            tonic_name = str(key_obj.tonic.name)
            mode = str(key_obj.mode)
            key_name = f"{tonic_name} {mode}"
            psi = pitchclass_to_fifths_angle(tonic_pc)
        except Exception:
            tonic_pc = np.nan
            tonic_name = np.nan
            mode = np.nan
            key_name = str(key_obj)
            psi = np.nan

        rows.append({
            "piece_id": piece_id,
            "measure_index": int(idx + 1),
            "key_name": key_name,
            "mode": mode,
            "tonic_pc": tonic_pc,
            "tonic_name": tonic_name,
            "psi": psi,
        })

    return pd.DataFrame(rows)


# =============================================================================
# Piece-level summaries
# =============================================================================
def compute_piece_summary(
    piece_id: str,
    title: str,
    filename_ref: str,
    events_df: pd.DataFrame,
    voice_df: pd.DataFrame,
    note_window_size: int,
    floating_key_df: pd.DataFrame,
    score_obj,
) -> Tuple[Dict[str, object], pd.DataFrame]:
    if events_df.empty:
        return {}, pd.DataFrame()

    melody_voice = guess_melody_voice(voice_df)
    melody_df = events_df.loc[events_df["voice_label"] == melody_voice].copy()

    weights = events_df["duration_quarter"].to_numpy(dtype=float)
    phi = events_df["phi"].to_numpy(dtype=float)
    psi = events_df["psi"].to_numpy(dtype=float)
    onsets = events_df["onset_quarter"].to_numpy(dtype=float)

    st_phi = weighted_circular_stats(phi, weights)
    st_psi = weighted_circular_stats(psi, weights)
    ray_phi = weighted_rayleigh_test(phi, weights)
    ray_psi = weighted_rayleigh_test(psi, weights)

    gamma_index = float(st_psi["rho"] - st_phi["rho"])

    local_df = rolling_local_path(phi, psi, weights, onsets, piece_id=piece_id, window_size=note_window_size)
    note_burden, note_burden_norm = modulation_burden_from_path(local_df["mu_psi"].values) if not local_df.empty else (np.nan, np.nan)

    measure_burden, measure_burden_norm = modulation_burden_from_path(floating_key_df["psi"].values) if not floating_key_df.empty else (np.nan, np.nan)

    melody_persistence = np.nan
    if not melody_df.empty:
        melody_persistence = circular_persistence_lag1(melody_df["psi"].values)

    try:
        global_key = score_obj.analyze("key")
        global_key_name = f"{global_key.tonic.name} {global_key.mode}"
        global_key_tonic_pc = int(global_key.tonic.pitchClass)
        global_key_mode = str(global_key.mode)
    except Exception:
        global_key_name = np.nan
        global_key_tonic_pc = np.nan
        global_key_mode = np.nan

    directional_pc = fifths_angle_to_pitchclass(st_psi["mu"])
    directional_name = pc_name(directional_pc)

    if np.isfinite(global_key_tonic_pc):
        global_fifths_idx = (7 * int(global_key_tonic_pc)) % 12
        directional_fifths_idx = (7 * int(directional_pc)) % 12
        fifths_distance = circular_integer_distance(global_fifths_idx, directional_fifths_idx, 12)
        pitchclass_distance = circular_integer_distance(int(global_key_tonic_pc), int(directional_pc), 12)
    else:
        fifths_distance = np.nan
        pitchclass_distance = np.nan

    n_measures = int(floating_key_df["measure_index"].max()) if not floating_key_df.empty else np.nan

    summary = {
        "piece_id": piece_id,
        "title": title,
        "filename_ref": filename_ref,
        "n_notes": int(len(events_df)),
        "n_voices": int(events_df["voice_label"].nunique()),
        "melody_voice": melody_voice,
        "n_melody_notes": int(len(melody_df)),
        "total_duration_quarter": float(events_df["duration_quarter"].sum()),
        "max_onset_quarter": float(events_df["onset_quarter"].max()),
        "n_measures": n_measures,
        "mu_phi": st_phi["mu"],
        "rho_phi": st_phi["rho"],
        "circ_var_phi": st_phi["circ_var"],
        "kappa_phi": st_phi["kappa"],
        "rayleigh_z_phi": ray_phi["z"],
        "rayleigh_p_phi": ray_phi["p_value"],
        "mu_psi": st_psi["mu"],
        "rho_psi": st_psi["rho"],
        "circ_var_psi": st_psi["circ_var"],
        "kappa_psi": st_psi["kappa"],
        "rayleigh_z_psi": ray_psi["z"],
        "rayleigh_p_psi": ray_psi["p_value"],
        "gamma_index": gamma_index,
        "note_modulation_burden": note_burden,
        "note_modulation_burden_norm": note_burden_norm,
        "measure_modulation_burden": measure_burden,
        "measure_modulation_burden_norm": measure_burden_norm,
        "melody_persistence_lag1": melody_persistence,
        "directional_tonic_pc": int(directional_pc),
        "directional_tonic_name": directional_name,
        "global_key_name": global_key_name,
        "global_key_tonic_pc": global_key_tonic_pc,
        "global_key_mode": global_key_mode,
        "directional_vs_global_fifths_distance": fifths_distance,
        "directional_vs_global_pitchclass_distance": pitchclass_distance,
    }
    return summary, local_df


# =============================================================================
# Regime model (embedded toroidal approximation)
# =============================================================================
@dataclass
class RegimeModelResult:
    method: str
    feature_columns: List[str]
    model_selection_df: pd.DataFrame
    window_df: pd.DataFrame
    state_summary_df: pd.DataFrame
    transition_df: pd.DataFrame
    selected_n_states: int
    selected_score: float


def hmm_num_parameters(n_states: int, n_features: int) -> int:
    init_params = n_states - 1
    trans_params = n_states * (n_states - 1)
    mean_params = n_states * n_features
    cov_params = n_states * (n_features * (n_features + 1) // 2)
    return int(init_params + trans_params + mean_params + cov_params)


def fit_regime_model(local_df: pd.DataFrame, max_states: int, random_state: int) -> Optional[RegimeModelResult]:
    if local_df.empty or len(local_df) < 12:
        return None

    work_df = local_df.copy()
    work_df["cos_mu_phi"] = np.cos(work_df["mu_phi"])
    work_df["sin_mu_phi"] = np.sin(work_df["mu_phi"])
    work_df["cos_mu_psi"] = np.cos(work_df["mu_psi"])
    work_df["sin_mu_psi"] = np.sin(work_df["mu_psi"])

    feature_columns = ["cos_mu_phi", "sin_mu_phi", "rho_phi", "cos_mu_psi", "sin_mu_psi", "rho_psi"]
    X = work_df[feature_columns].to_numpy(dtype=float)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    ms_rows = []

    best_model = None
    best_method = None
    best_states = None
    best_bic = np.inf

    if HMMLEARN_AVAILABLE:
        for k in range(1, max_states + 1):
            try:
                model = GaussianHMM(
                    n_components=k,
                    covariance_type="full",
                    n_iter=300,
                    random_state=random_state,
                )
                model.fit(Xs)
                loglik = float(model.score(Xs))
                p = hmm_num_parameters(k, Xs.shape[1])
                bic = -2.0 * loglik + p * np.log(len(Xs))
                ms_rows.append({"n_states": k, "criterion": "BIC", "value": bic, "method": "GaussianHMM"})
                if bic < best_bic:
                    best_bic = bic
                    best_model = model
                    best_method = "GaussianHMM"
                    best_states = k
            except Exception:
                ms_rows.append({"n_states": k, "criterion": "BIC", "value": np.nan, "method": "GaussianHMM"})

    if best_model is None:
        for k in range(1, max_states + 1):
            try:
                model = GaussianMixture(
                    n_components=k,
                    covariance_type="full",
                    random_state=random_state,
                    n_init=5,
                )
                model.fit(Xs)
                bic = float(model.bic(Xs))
                ms_rows.append({"n_states": k, "criterion": "BIC", "value": bic, "method": "GaussianMixture"})
                if bic < best_bic:
                    best_bic = bic
                    best_model = model
                    best_method = "GaussianMixture"
                    best_states = k
            except Exception:
                ms_rows.append({"n_states": k, "criterion": "BIC", "value": np.nan, "method": "GaussianMixture"})

    if best_model is None or best_states is None:
        return None

    if best_method == "GaussianHMM":
        states = best_model.predict(Xs)
    else:
        states = best_model.predict(Xs)

    work_df["state"] = states.astype(int) + 1

    # Empirical transition matrix from decoded state path
    n_states = int(best_states)
    transition_counts = np.zeros((n_states, n_states), dtype=float)
    state_seq = work_df["state"].to_numpy(dtype=int)
    for a, b in zip(state_seq[:-1], state_seq[1:]):
        transition_counts[a - 1, b - 1] += 1.0
    row_sums = transition_counts.sum(axis=1, keepdims=True)
    transition_probs = np.divide(
        transition_counts, row_sums, out=np.zeros_like(transition_counts), where=row_sums > 0
    )
    transition_df = pd.DataFrame(
        transition_probs,
        index=[f"State {k}" for k in range(1, n_states + 1)],
        columns=[f"State {k}" for k in range(1, n_states + 1)],
    )

    def circular_mean_from_series(theta_series: pd.Series) -> float:
        st = weighted_circular_stats(theta_series.dropna().to_numpy())
        return st["mu"]

    state_summary_df = (
        work_df.groupby("state", as_index=False)
        .agg(
            n_windows=("state", "size"),
            mean_onset=("center_onset", "mean"),
            mean_rho_phi=("rho_phi", "mean"),
            mean_rho_psi=("rho_psi", "mean"),
        )
        .sort_values("state")
        .reset_index(drop=True)
    )
    state_summary_df["state_mu_phi"] = [
        circular_mean_from_series(work_df.loc[work_df["state"] == s, "mu_phi"])
        for s in state_summary_df["state"]
    ]
    state_summary_df["state_mu_psi"] = [
        circular_mean_from_series(work_df.loc[work_df["state"] == s, "mu_psi"])
        for s in state_summary_df["state"]
    ]
    state_summary_df["state_directional_tonic_pc"] = state_summary_df["state_mu_psi"].apply(fifths_angle_to_pitchclass)
    state_summary_df["state_directional_tonic_name"] = state_summary_df["state_directional_tonic_pc"].apply(pc_name)

    model_selection_df = pd.DataFrame(ms_rows)
    return RegimeModelResult(
        method=best_method,
        feature_columns=feature_columns,
        model_selection_df=model_selection_df,
        window_df=work_df,
        state_summary_df=state_summary_df,
        transition_df=transition_df,
        selected_n_states=n_states,
        selected_score=float(best_bic),
    )


# =============================================================================
# Plotting
# =============================================================================
def save_fig(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def rose_plot(
    angles: np.ndarray,
    weights: Optional[np.ndarray],
    title: str,
    save_path: Path,
    bins: int = 24,
) -> None:
    angles = np.asarray(angles, dtype=float)
    if weights is None:
        weights = np.ones_like(angles, dtype=float)
    else:
        weights = np.asarray(weights, dtype=float)

    mask = np.isfinite(angles) & np.isfinite(weights) & (weights > 0)
    angles = angles[mask]
    weights = weights[mask]

    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection="polar")
    ax.hist(angles, bins=bins, weights=weights, alpha=0.8)
    ax.set_title(title, pad=20)
    save_fig(fig, save_path)


def plot_histogram(series: pd.Series, title: str, xlabel: str, save_path: Path) -> None:
    vals = series.dropna().to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(vals, bins=25, alpha=0.85)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Count")
    save_fig(fig, save_path)


def plot_scatter(piece_df: pd.DataFrame, xcol: str, ycol: str, title: str, xlabel: str, ylabel: str, save_path: Path) -> None:
    x = piece_df[xcol].to_numpy(dtype=float)
    y = piece_df[ycol].to_numpy(dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(x[mask], y[mask], alpha=0.8)
    lims = [0, max(np.nanmax(x[mask]) if mask.any() else 1.0, np.nanmax(y[mask]) if mask.any() else 1.0)]
    ax.plot(lims, lims, linestyle="--")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    save_fig(fig, save_path)


def plot_top_bar(piece_df: pd.DataFrame, metric: str, title: str, save_path: Path, top_n: int = 12) -> None:
    tmp = piece_df[["title", metric]].dropna().sort_values(metric, ascending=False).head(top_n)
    tmp = tmp.iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(tmp["title"], tmp[metric])
    ax.set_title(title)
    ax.set_xlabel(metric)
    save_fig(fig, save_path)


def plot_local_path_with_keys(
    local_df: pd.DataFrame,
    floating_key_df: pd.DataFrame,
    piece_title: str,
    save_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(11, 5))
    if not local_df.empty:
        y1 = np.unwrap(local_df["mu_psi"].to_numpy(dtype=float))
        ax.plot(local_df["center_onset"], y1, label="Local fifths-path (note window)")

    if not floating_key_df.empty:
        y2 = np.unwrap(floating_key_df["psi"].to_numpy(dtype=float))
        ax.plot(floating_key_df["measure_index"], y2, marker="o", linestyle="--", label="Floating key path (measure window)")

    ax.set_title(f"Local tonal path vs floating key path: {piece_title}")
    ax.set_xlabel("Score time / measure index")
    ax.set_ylabel("Unwrapped fifths angle")
    ax.legend()
    save_fig(fig, save_path)


def plot_state_timeline(regime_df: pd.DataFrame, piece_title: str, save_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 4))
    y = np.unwrap(regime_df["mu_psi"].to_numpy(dtype=float))
    ax.scatter(regime_df["center_onset"], y, c=regime_df["state"], s=35)
    ax.plot(regime_df["center_onset"], y, alpha=0.6)
    ax.set_title(f"Decoded latent tonal regimes: {piece_title}")
    ax.set_xlabel("Score time")
    ax.set_ylabel("Unwrapped fifths angle")
    save_fig(fig, save_path)


def plot_transition_heatmap(transition_df: pd.DataFrame, title: str, save_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(transition_df.to_numpy(dtype=float), aspect="auto")
    ax.set_xticks(np.arange(len(transition_df.columns)))
    ax.set_yticks(np.arange(len(transition_df.index)))
    ax.set_xticklabels(transition_df.columns, rotation=45, ha="right")
    ax.set_yticklabels(transition_df.index)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    save_fig(fig, save_path)


def plot_model_selection(ms_df: pd.DataFrame, piece_title: str, save_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    for method, sub in ms_df.groupby("method"):
        ax.plot(sub["n_states"], sub["value"], marker="o", label=method)
    ax.set_title(f"State-number selection by BIC: {piece_title}")
    ax.set_xlabel("Number of states")
    ax.set_ylabel("BIC")
    ax.legend()
    save_fig(fig, save_path)


# =============================================================================
# File and summary helpers
# =============================================================================
def save_df(df: pd.DataFrame, path: Path, index: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".csv":
        df.to_csv(path, index=index)
    elif path.suffix.lower() in [".xlsx", ".xls"]:
        df.to_excel(path, index=index)
    else:
        raise ValueError(f"Unsupported table extension: {path.suffix}")


def write_text(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def zip_directory(directory: Path, zip_path: Path) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in directory.rglob("*"):
            if file_path.is_file():
                zf.write(file_path, arcname=file_path.relative_to(directory.parent))


def build_readme_summary(config: Dict[str, object], piece_df: pd.DataFrame) -> str:
    lines = []
    lines.append("# Music Circular / Toroidal Analysis Output Summary")
    lines.append("")
    lines.append("This folder was generated by `music_circular_bach_pipeline.py`.")
    lines.append("")
    lines.append("## Configuration")
    lines.append("```json")
    lines.append(json.dumps(config, indent=2))
    lines.append("```")
    lines.append("")
    if not piece_df.empty:
        lines.append("## Corpus-level summary")
        lines.append(f"- Number of analyzed pieces: {piece_df.shape[0]}")
        lines.append(f"- Median note count per piece: {piece_df['n_notes'].median():.1f}")
        lines.append(f"- Mean rho on chromatic circle: {piece_df['rho_phi'].mean():.4f}")
        lines.append(f"- Mean rho on fifths circle: {piece_df['rho_psi'].mean():.4f}")
        lines.append(f"- Mean gamma index: {piece_df['gamma_index'].mean():.4f}")
        lines.append("")
    lines.append("## Folder structure")
    lines.append("- `tables/`: CSV tables used in the manuscript pipeline")
    lines.append("- `figures/`: publication-ready PNG figures")
    lines.append("- `data/`: extracted note-event data and local-path data")
    lines.append("- `logs/`: run metadata")
    lines.append("")
    lines.append("## Honesty note")
    lines.append(
        "The latent regime model is implemented as an embedded toroidal approximation using "
        "circular features inside a Gaussian HMM (or Gaussian Mixture fallback). "
        "It is a practical computational analogue of the proposed toroidal hidden-state idea, "
        "not an exact bivariate von Mises HMM."
    )
    lines.append("")
    return "\n".join(lines)


# =============================================================================
# Main pipeline
# =============================================================================
def run_pipeline(config: Dict[str, object]) -> Dict[str, Path]:
    start_time = time.time()

    np.random.seed(int(config["random_state"]))

    results_root = Path(str(config["results_root"])).resolve()
    figs_dir = results_root / "figures"
    tables_dir = results_root / "tables"
    data_dir = results_root / "data"
    logs_dir = results_root / "logs"

    for d in [results_root, figs_dir, tables_dir, data_dir, logs_dir]:
        d.mkdir(parents=True, exist_ok=True)

    show_header("Pipeline setup")
    print(f"Results root: {results_root}")
    print(f"Python: {sys.version.split()[0]}")
    print(f"Platform: {platform.platform()}")

    show_header("Enumerating Bach chorales from music21 core corpus")
    max_chorales = int(config["max_chorales"])
    numbering_system = str(config["numbering_system"])

    stream_iter = corpus.chorales.Iterator(
        1,
        max_chorales,
        numberingSystem=numbering_system,
        returnType="stream",
    )
    file_iter = corpus.chorales.Iterator(
        1,
        max_chorales,
        numberingSystem=numbering_system,
        returnType="filename",
    )

    piece_summaries = []
    all_events = []
    all_voice_summaries = []
    all_local_paths = []
    all_floating_keys = []
    skipped = []

    min_notes_per_piece = int(config["min_notes_per_piece"])
    note_window_size = int(config["note_window_size"])
    floating_key_window_measures = int(config["floating_key_window_measures"])

    for idx, (score_obj, filename_ref) in enumerate(zip(stream_iter, file_iter), start=1):
        piece_id = f"{numbering_system}_{idx:03d}"
        title = safe_get_metadata_title(score_obj, piece_id)

        try:
            events_df, voice_df = extract_note_events_for_score(score_obj, piece_id, filename_ref)
            if events_df.empty or len(events_df) < min_notes_per_piece:
                skipped.append({"piece_id": piece_id, "title": title, "reason": "too_few_notes"})
                continue

            floating_key_df = compute_floating_key_path(score_obj, floating_key_window_measures, piece_id)
            summary, local_df = compute_piece_summary(
                piece_id=piece_id,
                title=title,
                filename_ref=filename_ref,
                events_df=events_df,
                voice_df=voice_df,
                note_window_size=note_window_size,
                floating_key_df=floating_key_df,
                score_obj=score_obj,
            )
            if not summary:
                skipped.append({"piece_id": piece_id, "title": title, "reason": "summary_failed"})
                continue

            piece_summaries.append(summary)
            all_events.append(events_df)
            all_voice_summaries.append(voice_df)
            if not local_df.empty:
                all_local_paths.append(local_df)
            if not floating_key_df.empty:
                all_floating_keys.append(floating_key_df)

            print(f"[{idx:03d}] processed: {title}")

        except Exception as exc:
            skipped.append({"piece_id": piece_id, "title": title, "reason": repr(exc)})
            print(f"[{idx:03d}] skipped: {title} -> {exc}")

    piece_df = pd.DataFrame(piece_summaries).sort_values("piece_id").reset_index(drop=True)
    events_all_df = pd.concat(all_events, ignore_index=True) if all_events else pd.DataFrame()
    voice_all_df = pd.concat(all_voice_summaries, ignore_index=True) if all_voice_summaries else pd.DataFrame()
    local_all_df = pd.concat(all_local_paths, ignore_index=True) if all_local_paths else pd.DataFrame()
    floating_all_df = pd.concat(all_floating_keys, ignore_index=True) if all_floating_keys else pd.DataFrame()
    skipped_df = pd.DataFrame(skipped)

    # Save core extracted data
    save_df(piece_df, tables_dir / "piece_level_summary.csv")
    save_df(skipped_df, tables_dir / "skipped_pieces.csv")
    save_df(events_all_df, data_dir / "note_events_all.csv")
    save_df(voice_all_df, data_dir / "voice_summaries_all.csv")
    save_df(local_all_df, data_dir / "local_note_window_paths_all.csv")
    save_df(floating_all_df, data_dir / "floating_key_paths_all.csv")

    # Inline views
    show_header("Core tables")
    display_df(piece_df[[
        "piece_id", "title", "n_notes", "rho_phi", "rho_psi", "gamma_index",
        "note_modulation_burden_norm", "melody_persistence_lag1",
        "directional_tonic_name", "global_key_name"
    ]], "Piece-level summary (selected columns)", n=15)

    if not events_all_df.empty:
        corpus_overview = pd.DataFrame({
            "n_pieces": [piece_df.shape[0]],
            "n_note_events": [events_all_df.shape[0]],
            "n_unique_voices": [events_all_df["voice_label"].nunique()],
            "median_notes_per_piece": [piece_df["n_notes"].median()],
            "mean_rho_phi": [piece_df["rho_phi"].mean()],
            "mean_rho_psi": [piece_df["rho_psi"].mean()],
            "mean_gamma_index": [piece_df["gamma_index"].mean()],
            "mean_note_modulation_burden_norm": [piece_df["note_modulation_burden_norm"].mean()],
            "mean_measure_modulation_burden_norm": [piece_df["measure_modulation_burden_norm"].mean()],
            "mean_melody_persistence_lag1": [piece_df["melody_persistence_lag1"].mean()],
        })
        save_df(corpus_overview, tables_dir / "corpus_overview.csv")
        display_df(corpus_overview, "Corpus overview")

    # Derived tables
    top_n = int(config["top_n_tables"])

    top_stable = (
        piece_df[["piece_id", "title", "rho_psi", "rho_phi", "gamma_index", "global_key_name", "directional_tonic_name"]]
        .sort_values("rho_psi", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    top_modulating = (
        piece_df[["piece_id", "title", "note_modulation_burden_norm", "measure_modulation_burden_norm", "rho_psi", "global_key_name"]]
        .sort_values("note_modulation_burden_norm", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    top_mismatch = (
        piece_df[["piece_id", "title", "directional_vs_global_fifths_distance", "directional_vs_global_pitchclass_distance", "global_key_name", "directional_tonic_name"]]
        .sort_values(["directional_vs_global_fifths_distance", "directional_vs_global_pitchclass_distance"], ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    voice_summary = (
        voice_all_df.groupby("voice_label", as_index=False)
        .agg(
            n_parts=("voice_label", "size"),
            mean_notes=("n_notes", "mean"),
            median_notes=("n_notes", "median"),
            mean_median_midi=("median_midi_pitch", "mean"),
        )
        .sort_values("mean_median_midi", ascending=False)
        .reset_index(drop=True)
    )

    save_df(top_stable, tables_dir / "top_stable_pieces.csv")
    save_df(top_modulating, tables_dir / "top_modulating_pieces.csv")
    save_df(top_mismatch, tables_dir / "largest_directional_key_mismatches.csv")
    save_df(voice_summary, tables_dir / "voice_summary.csv")

    display_df(top_stable, "Top stable pieces (high rho_psi)")
    display_df(top_modulating, "Top modulation-burden pieces")
    display_df(top_mismatch, "Largest directional/global key mismatches")
    display_df(voice_summary, "Voice summary")

    # Figures
    show_header("Generating corpus-level figures")
    if not piece_df.empty:
        plot_histogram(piece_df["n_notes"], "Distribution of note counts across chorales", "Number of note events", figs_dir / "fig_01_note_count_distribution.png")
        rose_plot(events_all_df["phi"].to_numpy(), events_all_df["duration_quarter"].to_numpy(), "Corpus-wide weighted chromatic-circle rose plot", figs_dir / "fig_02_corpus_rose_chromatic.png")
        rose_plot(events_all_df["psi"].to_numpy(), events_all_df["duration_quarter"].to_numpy(), "Corpus-wide weighted circle-of-fifths rose plot", figs_dir / "fig_03_corpus_rose_fifths.png")
        plot_scatter(piece_df, "rho_phi", "rho_psi", "Chromatic vs functional concentration", "rho_phi", "rho_psi", figs_dir / "fig_04_rho_phi_vs_rho_psi.png")
        plot_histogram(piece_df["gamma_index"], "Distribution of gamma index (rho_psi - rho_phi)", "gamma_index", figs_dir / "fig_05_gamma_index_distribution.png")
        plot_histogram(piece_df["note_modulation_burden_norm"], "Distribution of normalized note-window modulation burden", "normalized modulation burden", figs_dir / "fig_06_note_modulation_burden_distribution.png")
        plot_histogram(piece_df["melody_persistence_lag1"], "Distribution of melody-line circular persistence (lag 1)", "persistence", figs_dir / "fig_07_melody_persistence_distribution.png")
        plot_top_bar(piece_df, "rho_psi", "Top pieces by functional tonal concentration", figs_dir / "fig_08_top_stable_pieces.png", top_n=min(10, len(piece_df)))
        plot_top_bar(piece_df, "note_modulation_burden_norm", "Top pieces by normalized note-window modulation burden", figs_dir / "fig_09_top_modulating_pieces.png", top_n=min(10, len(piece_df)))

    # Representative piece selection
    show_header("Selecting representative piece for detailed path / latent-state analysis")
    selected_strategy = str(config["selected_piece_strategy"])
    if piece_df.empty:
        representative = None
    else:
        if selected_strategy == "longest":
            representative = piece_df.sort_values("n_notes", ascending=False).iloc[0]
        else:
            representative = piece_df.dropna(subset=["note_modulation_burden_norm"]).sort_values(
                ["note_modulation_burden_norm", "n_notes"], ascending=[False, False]
            ).iloc[0]

    regime_result = None
    representative_local_df = pd.DataFrame()
    representative_floating_df = pd.DataFrame()

    if representative is not None:
        rep_piece_id = representative["piece_id"]
        rep_title = representative["title"]
        print(f"Representative piece: {rep_piece_id} | {rep_title}")

        representative_local_df = local_all_df.loc[local_all_df["piece_id"] == rep_piece_id].copy()
        representative_floating_df = floating_all_df.loc[floating_all_df["piece_id"] == rep_piece_id].copy()

        display_df(pd.DataFrame([representative]), "Representative piece row")
        save_df(pd.DataFrame([representative]), tables_dir / "representative_piece.csv")

        if not representative_local_df.empty or not representative_floating_df.empty:
            plot_local_path_with_keys(
                representative_local_df,
                representative_floating_df,
                str(rep_title),
                figs_dir / "fig_10_representative_local_path_vs_floating_key.png",
            )

        regime_result = fit_regime_model(
            representative_local_df,
            max_states=int(config["max_hmm_states"]),
            random_state=int(config["random_state"]),
        )

        if regime_result is not None:
            save_df(regime_result.model_selection_df, tables_dir / "representative_state_model_selection.csv")
            save_df(regime_result.window_df, data_dir / "representative_regime_windows.csv")
            save_df(regime_result.state_summary_df, tables_dir / "representative_state_summary.csv")
            save_df(regime_result.transition_df.reset_index().rename(columns={"index": "from_state"}), tables_dir / "representative_transition_matrix.csv")

            display_df(regime_result.model_selection_df, "Representative piece model selection")
            display_df(regime_result.state_summary_df, "Representative piece state summary")
            display_df(regime_result.transition_df, "Representative piece transition matrix")

            plot_model_selection(
                regime_result.model_selection_df,
                str(rep_title),
                figs_dir / "fig_11_representative_state_model_selection.png",
            )
            plot_state_timeline(
                regime_result.window_df,
                str(rep_title),
                figs_dir / "fig_12_representative_state_timeline.png",
            )
            plot_transition_heatmap(
                regime_result.transition_df,
                f"Empirical transition matrix: {rep_title}",
                figs_dir / "fig_13_representative_transition_heatmap.png",
            )

    # Run log
    runtime_sec = time.time() - start_time
    log_text = textwrap.dedent(f"""
    Run completed successfully.

    Runtime (seconds): {runtime_sec:.2f}
    Results root: {results_root}
    Python version: {sys.version}
    Platform: {platform.platform()}
    HMM available: {HMMLEARN_AVAILABLE}
    Analyzed pieces: {piece_df.shape[0]}
    Skipped pieces: {skipped_df.shape[0]}
    """).strip()
    write_text(log_text + "\n", logs_dir / "run_log.txt")
    write_text(json.dumps(config, indent=2), logs_dir / "config.json")
    write_text(build_readme_summary(config, piece_df), results_root / "README_RESULTS.md")

    # Zip final results directory
    zip_path = results_root.parent / f"{results_root.name}.zip"
    zip_directory(results_root, zip_path)

    show_header("Done")
    print(f"Results folder: {results_root}")
    print(f"Results zip:    {zip_path}")

    return {
        "results_root": results_root,
        "results_zip": zip_path,
        "tables_dir": tables_dir,
        "figs_dir": figs_dir,
        "data_dir": data_dir,
        "logs_dir": logs_dir,
    }


# =============================================================================
# CLI
# =============================================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Circular/toroidal symbolic-music pipeline for Bach chorales.")
    parser.add_argument("--max-chorales", type=int, default=DEFAULT_CONFIG["max_chorales"], help="How many Bach chorales to analyze (<= 371 in Riemenschneider system).")
    parser.add_argument("--note-window-size", type=int, default=DEFAULT_CONFIG["note_window_size"], help="Rolling note-event window size for local tonal path.")
    parser.add_argument("--floating-key-window-measures", type=int, default=DEFAULT_CONFIG["floating_key_window_measures"], help="Window size for music21 floating key analysis.")
    parser.add_argument("--min-notes-per-piece", type=int, default=DEFAULT_CONFIG["min_notes_per_piece"], help="Minimum note events required to keep a piece.")
    parser.add_argument("--max-hmm-states", type=int, default=DEFAULT_CONFIG["max_hmm_states"], help="Maximum number of latent states to consider in the representative-piece regime model.")
    parser.add_argument("--random-state", type=int, default=DEFAULT_CONFIG["random_state"], help="Random seed.")
    parser.add_argument("--results-root", type=str, default=DEFAULT_CONFIG["results_root"], help="Output directory.")
    parser.add_argument("--selected-piece-strategy", type=str, default=DEFAULT_CONFIG["selected_piece_strategy"], choices=["highest_modulation", "longest"], help="How to select the representative piece.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = DEFAULT_CONFIG.copy()
    config.update({
        "max_chorales": args.max_chorales,
        "note_window_size": args.note_window_size,
        "floating_key_window_measures": args.floating_key_window_measures,
        "min_notes_per_piece": args.min_notes_per_piece,
        "max_hmm_states": args.max_hmm_states,
        "random_state": args.random_state,
        "results_root": args.results_root,
        "selected_piece_strategy": args.selected_piece_strategy,
    })

    try:
        run_pipeline(config)
    except Exception as exc:
        err = traceback.format_exc()
        print(err)
        Path("pipeline_error.log").write_text(err, encoding="utf-8")
        raise exc


if __name__ == "__main__":
    main()
