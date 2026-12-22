#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Démodulateur DVB-S2 complet (QPSK, 8PSK, 16APSK et 32APSK).

Le script lit un fichier I/Q entrelacé et son descripteur JSON, puis :

1. estime le centre, le rythme symbole, le roll-off et le calage temporel ;
2. applique une correction grossière de fréquence et un filtre adapté SRRC ;
3. recherche le résidu de fréquence avec les symétries 4/8/12/48 et la SOF ;
4. détecte les SOF et décode le PLS pour retrouver chaque MODCOD/TYPE ;
5. déduit le code Gold PL par rétropropagation sur les DUMMY si nécessaire,
   puis désentrelace la charge utile (repli sur n=0 sans DUMMY exploitables) ;
6. estime le résidu de fréquence avec les pilotes et suit la phase SOF/pilotes ;
7. extrait et démape les symboles de données pour tous les MODCOD de la
   table 12, en trames normale/courte avec ou sans pilotes ;
8. inverse les entrelaceurs (y compris 8PSK 3/5), calcule les LLR max-log
   puis décode LDPC et BCH avec les bindings Python AFF3CT ;
9. désrandomise les BBFRAME avec le PRBS, contrôle leur CRC-8 et écrit les
   DATA FIELD finaux dans ``payload.bin``.

Les chaînes de trames de même ou de différents MODCOD sont sélectionnées
séparément.  Références : ETSI EN 302 307-1, clauses 5.3 à 5.5.4.
numpy et scipy sont nécessaires au traitement radio ; AFF3CT et StreamPU
sont nécessaires au décodage FEC ; matplotlib est optionnel pour --plot.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
from scipy import fft as sp_fft
from scipy import ndimage, signal

from dvbs2_specs import (
    MODCOD as SPEC_MODCOD,
    deinterleave_bits,
    get_constellation,
    get_fec,
    get_modcod,
    legal_frame_keys,
)

EPS = 1.0e-30
PROGRESS_TOTAL = 8
SOF_HEX = 0x18D2E82
SOF_LEN = 26
PLS_LEN = 64
HEADER_LEN = 90
SLOT_LEN = 90
PILOT_LEN = 36
SLOTS_PER_PILOT_BLOCK = 16
FEC_NORMAL = 64800
FEC_SHORT = 16200
GOLD_PERIOD = (1 << 18) - 1
_GOLD_STATE_MASK = (1 << 18) - 1
PILOT_REFERENCE = np.full(PILOT_LEN, (1.0 + 1.0j) / math.sqrt(2.0))


def _emit_progress(step: int, label: str) -> None:
    """Émet un événement de progression lisible par la GUI en continu."""
    print(
        "PROGRESS " + json.dumps({
            "step": int(step), "total": PROGRESS_TOTAL, "label": label,
        }, ensure_ascii=False),
        flush=True,
    )


# Table 12 d'EN 302 307-1 : la valeur 0 est la trame dummy.
# La table normative est partagée avec la GUI et les tests synthétiques.
MODCOD: dict[int, tuple[str, int]] = SPEC_MODCOD

# Figure 10 d'EN 302 307-1.  Les points sont indexés par leur angle
# 0, pi/4, ..., 7pi/4 ; les bits sont dans l'ordre MSB d'abord.
PSK8_POINTS = np.exp(1j * np.arange(8, dtype=np.float64) * math.pi / 4.0)
PSK8_BITS_BY_ANGLE = (
    "001", "000", "100", "110", "010", "011", "111", "101",
)
PSK8_LABELS = np.array(
    [[int(bit) for bit in word] for word in PSK8_BITS_BY_ANGLE],
    dtype=np.uint8,
)

# Ancien sous-ensemble 8PSK conservé pour compatibilité avec les scripts
# externes.  Le décodeur utilise désormais dvbs2_specs.get_fec pour tous les
# MODCOD, les formats normal/court et l'entrelaceur spécial 8PSK 3/5.
FEC_PARAMETERS_8PSK = {
    (False, 13): (43200, 43040, 10),
    (False, 14): (48600, 48408, 12),
    (False, 15): (54000, 53840, 10),
    (False, 16): (57600, 57472, 8),
    (False, 17): (58320, 58192, 8),
    (True, 13): (10800, 10632, 12),
    (True, 14): (11880, 11712, 12),
    (True, 15): (13320, 13152, 12),
    (True, 16): (14400, 14232, 12),
}


def _bits_msb(value: int, n_bits: int) -> np.ndarray:
    return np.array(
        [(int(value) >> (n_bits - 1 - i)) & 1 for i in range(n_bits)],
        dtype=np.uint8,
    )


SOF_BITS = _bits_msb(SOF_HEX, SOF_LEN)
PLS_SCRAMBLING_HEX = 0x719D83C953422DFA
PLS_SCRAMBLING = _bits_msb(PLS_SCRAMBLING_HEX, PLS_LEN)

# Matrice génératrice (32,6), figure 13b de la norme.
_RM_ROWS = (
    0x55555555, 0x33333333, 0x0F0F0F0F,
    0x00FF00FF, 0x0000FFFF, 0xFFFFFFFF,
)
RM_MATRIX = np.array([_bits_msb(row, 32) for row in _RM_ROWS], dtype=np.uint8)

# π/2-BPSK : les symboles impairs et pairs ont des bases différentes.
_PI2_BASE = np.array(
    [(1.0 + 1.0j) / math.sqrt(2.0),
     (-1.0 + 1.0j) / math.sqrt(2.0)],
    dtype=np.complex128,
)


def pi2_bpsk(bits: Sequence[int] | np.ndarray) -> np.ndarray:
    """Module des bits en π/2-BPSK selon la règle du PLHEADER."""
    bits = np.asarray(bits, dtype=np.uint8)
    return _PI2_BASE[np.arange(bits.size) % 2] * (1.0 - 2.0 * bits)


SOF_REFERENCE = pi2_bpsk(SOF_BITS)


def encode_pls(modcod: int, short: bool, pilots: bool) -> np.ndarray:
    """Code PLS (64,7), entrelacement et brouillage de la norme."""
    info = _bits_msb((int(modcod) << 1) | int(short), 6)
    coded32 = (info @ RM_MATRIX) % 2
    code = np.empty(PLS_LEN, dtype=np.uint8)
    code[0::2] = coded32
    code[1::2] = coded32 ^ np.uint8(pilots)
    return code ^ PLS_SCRAMBLING


# Livre des mots PLS DVB-S2 utilisés pour la détection.  Le mode dummy
# n'a que la configuration normal/sans pilotes.
PLS_KEYS: list[tuple[int, int, int]] = legal_frame_keys()
_pls_words: list[np.ndarray] = [
    encode_pls(modcod, short, pilots) for modcod, short, pilots in PLS_KEYS
]
PLS_WORDS = np.asarray(_pls_words, dtype=np.uint8)
PLS_SIGNS = 1.0 - 2.0 * PLS_WORDS.astype(np.float64)


@dataclass(frozen=True)
class FrameGeometry:
    modcod: int
    name: str
    bits_per_symbol: int
    short: bool
    pilots: bool
    slots: int
    pilot_blocks: int
    payload_len: int
    frame_len: int
    pilot_starts: tuple[int, ...]
    data_count: int

    @property
    def key(self) -> tuple[int, int, int]:
        return (self.modcod, int(self.short), int(self.pilots))

    def data_mask(self) -> np.ndarray:
        mask = np.ones(self.payload_len, dtype=bool)
        for start in self.pilot_starts:
            mask[start:start + PILOT_LEN] = False
        return mask

    def public(self) -> dict[str, Any]:
        info: dict[str, Any] = {
            "modcod": self.modcod,
            "name": self.name,
            "modulation": self.name.rsplit(" ", 1)[0] if self.modcod else "DUMMY",
            "code_rate": self.name.rsplit(" ", 1)[1] if self.modcod else None,
            "bits_per_symbol": self.bits_per_symbol,
            "short_fecframe": self.short,
            "pilots": self.pilots,
            "slots": self.slots,
            "pilot_blocks": self.pilot_blocks,
            "payload_len_symbols": self.payload_len,
            "frame_len_symbols": self.frame_len,
            "data_symbols": self.data_count if self.modcod else 0,
        }
        if self.modcod:
            info["fec"] = get_fec(self.modcod, self.short).public()
        else:
            info["dummy"] = True
        return info


def frame_geometry(key: tuple[int, int, int]) -> FrameGeometry:
    """Géométrie d'une PLFRAME, y compris le cas particulier DUMMY."""
    modcod, short, pilots = (int(key[0]), bool(key[1]), bool(key[2]))
    if modcod == 0:
        if short or pilots:
            raise ValueError("La trame DUMMY est toujours normale et sans pilotes.")
        # Clause 5.5.1 : PLHEADER + 36 SLOTs de porteuses non modulées.
        name, bps, slots = "DUMMY", 2, 36
        fec_bits = 0
    else:
        spec = get_modcod(modcod)
        fec = get_fec(modcod, short)  # valide aussi les combinaisons short interdites
        name, bps = spec.name, spec.bits_per_symbol
        fec_bits = fec.n_ldpc
        slots = fec_bits // (SLOT_LEN * bps)
        if slots * SLOT_LEN * bps != fec_bits:
            raise RuntimeError(f"Géométrie FEC incohérente pour {name}")
    pilot_blocks = (slots - 1) // SLOTS_PER_PILOT_BLOCK if pilots else 0
    pilot_starts = tuple(
        SLOTS_PER_PILOT_BLOCK * SLOT_LEN + b * (SLOTS_PER_PILOT_BLOCK * SLOT_LEN + PILOT_LEN)
        for b in range(pilot_blocks)
    )
    payload_len = slots * SLOT_LEN + pilot_blocks * PILOT_LEN
    return FrameGeometry(
        modcod=modcod,
        name=name,
        bits_per_symbol=bps,
        short=short,
        pilots=pilots,
        slots=slots,
        pilot_blocks=pilot_blocks,
        payload_len=payload_len,
        frame_len=HEADER_LEN + payload_len,
        pilot_starts=pilot_starts,
        data_count=slots * SLOT_LEN,
    )


@dataclass
class Acquisition:
    iq: np.ndarray
    fs: float
    descriptor: dict[str, Any]
    iq_path: Path


def load_acquisition(iq_path: Path, descriptor_path: Path) -> Acquisition:
    """Lit le descripteur et convertit les échantillons en complexe normalisé."""
    with descriptor_path.open("r", encoding="utf-8") as handle:
        descriptor = json.load(handle)
    fmt = str(descriptor.get("sample_format") or descriptor.get("format") or "")
    if fmt not in ("int16_le", "float32_le"):
        raise ValueError(f"Format I/Q non supporté : {fmt!r}")
    order = descriptor.get("channel_order", ["I", "Q"])
    if list(order) != ["I", "Q"]:
        raise ValueError(f"Ordre des voies non supporté : {order!r}")
    dtype = "<i2" if fmt == "int16_le" else "<f4"
    raw = np.fromfile(iq_path, dtype=dtype)
    if raw.size == 0 or raw.size % 2:
        raise ValueError("Le fichier I/Q est vide ou ne contient pas de paires I/Q.")
    if fmt == "int16_le":
        scale = float(descriptor.get("scale") or descriptor.get("full_scale") or 32767.0)
    else:
        scale = float(descriptor.get("scale") or 1.0)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("Facteur d'échelle I/Q invalide.")
    iq = (raw[0::2].astype(np.float64) + 1j * raw[1::2].astype(np.float64)) / scale
    fs = float(descriptor.get("sample_rate_hz") or descriptor.get("fs_hz") or 0.0)
    if not math.isfinite(fs) or fs <= 0.0:
        raise ValueError("Fréquence d'échantillonnage absente ou invalide.")
    declared = descriptor.get("n_samples", descriptor.get("captured_samples"))
    if declared is not None:
        declared = int(declared)
        if declared <= 0 or iq.size < declared:
            raise ValueError(
                f"Le descripteur déclare {declared} échantillons, "
                f"mais le fichier en contient {iq.size}."
            )
        iq = iq[:declared]
    if iq.size < HEADER_LEN:
        raise ValueError("Capture trop courte pour un PLHEADER DVB-S2.")
    return Acquisition(iq=iq, fs=fs, descriptor=descriptor, iq_path=iq_path)


def validate_sampling_ratio(fs: float, symbol_rate: float) -> float:
    """Impose le suréchantillonnage strict ``Fs/Rs > 2``."""
    if not math.isfinite(symbol_rate) or symbol_rate <= 0.0:
        raise ValueError("Le rythme symbole doit être positif.")
    if not math.isfinite(fs) or fs <= 0.0:
        raise ValueError("La fréquence d'échantillonnage doit être positive.")
    if fs / symbol_rate <= 2.0:
        raise ValueError(
            f"Contrainte Fs/Rs > 2 non respectée : Fs={fs:.3f} Hz, "
            f"Rs={symbol_rate:.3f} sym/s, Fs/Rs={fs / symbol_rate:.6f}. "
            "Utilisez Fs strictement supérieur à 2·Rs."
        )
    return symbol_rate


# ---------------------------------------------------------------------------
# Estimation initiale : PSD, cyclospectre, roll-off et filtrage adapté
# ---------------------------------------------------------------------------


def compute_psd(iq: np.ndarray, fs: float, nperseg: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    nperseg = min(int(nperseg), iq.size)
    if nperseg % 2:
        nperseg -= 1
    nperseg = max(64, nperseg)
    f, psd = signal.welch(
        iq, fs=fs, window="hann", nperseg=nperseg,
        noverlap=nperseg // 2, detrend=False, return_onesided=False,
        scaling="density",
    )
    order = np.argsort(f)
    return f[order], np.maximum(psd[order], EPS)


def raised_cosine_psd(freq: np.ndarray, symbol_rate: float, rolloff: float) -> np.ndarray:
    """Gabarit de PSD à cosinus surélevé, normalisé à une unité plate."""
    x = np.abs(freq)
    out = np.zeros_like(x, dtype=np.float64)
    if symbol_rate <= 0.0:
        return out
    if rolloff <= 0.0:
        out[x <= symbol_rate / 2.0] = 1.0
        return out
    flat = (1.0 - rolloff) * symbol_rate / 2.0
    edge = (1.0 + rolloff) * symbol_rate / 2.0
    out[x <= flat] = 1.0
    transition = (x > flat) & (x < edge)
    out[transition] = 0.5 * (
        1.0 + np.cos(math.pi / (rolloff * symbol_rate) * (x[transition] - flat))
    )
    return out


def estimate_psd_parameters(
    f: np.ndarray, psd: np.ndarray, bandwidth: float,
) -> dict[str, Any]:
    """Estimation grossière du rythme et du centre par la largeur à -3 dB."""
    df = float(f[1] - f[0])
    in_band = np.abs(f) <= bandwidth / 2.0
    noise = float(np.percentile(psd[in_band], 5.0)) if np.any(in_band) else float(np.min(psd))
    smooth = ndimage.gaussian_filter1d(
        psd, sigma=max(1, int(round(0.02 * bandwidth / df))), mode="nearest"
    )
    grid = np.linspace(-bandwidth / 2.0, bandwidth / 2.0, 1024)
    values = np.interp(grid, f, smooth)
    # Le signal est supposé être la porteuse principale autour de la baseband.
    # On autorise toutefois un centre décalé en choisissant le pic central.
    central = np.abs(grid) <= 0.25 * bandwidth
    if np.any(central):
        mid = int(np.argmax(np.where(central, values, -np.inf)))
    else:
        mid = grid.size // 2
    center_guess = float(grid[mid])
    carrier = np.maximum(values - noise, 0.0)
    flat_mask = np.abs(grid - center_guess) <= 0.15 * (grid[-1] - grid[0])
    flat_level = float(np.median(values[flat_mask])) if np.any(flat_mask) else float(np.max(values))
    for level in (0.5, 0.6, 0.4, 0.7, 0.3):
        half = level * max(flat_level - noise, EPS)
        left: Optional[float] = None
        right: Optional[float] = None
        for i in range(mid, 0, -1):
            if carrier[i] <= half:
                denominator = carrier[i + 1] - carrier[i]
                fraction = (half - carrier[i]) / denominator if abs(denominator) > EPS else 0.0
                left = float(grid[i] + fraction * (grid[i + 1] - grid[i]))
                break
        for i in range(mid, grid.size - 1):
            if carrier[i] <= half:
                denominator = carrier[i - 1] - carrier[i]
                fraction = (carrier[i - 1] - half) / denominator if abs(denominator) > EPS else 0.0
                right = float(grid[i] - fraction * (grid[i] - grid[i - 1]))
                break
        if left is not None and right is not None and right > left:
            return {
                "symbol_rate_hz": right - left,
                "center_offset_hz": 0.5 * (left + right),
                "noise_psd": noise,
                "success": True,
                "level": level,
            }
    return {
        "symbol_rate_hz": bandwidth / 1.15,
        "center_offset_hz": center_guess,
        "noise_psd": noise,
        "success": False,
        "level": None,
    }


def estimate_cyclostationary(
    iq: np.ndarray, fs: float, coarse_rate: float, max_samples: int = 1_000_000,
) -> dict[str, Any]:
    """Estime Rs et le calage par la raie cyclostationnaire de |IQ|²."""
    block_start = 0
    if max_samples > 0 and iq.size > max_samples:
        block_start = (iq.size - int(max_samples)) // 2
        iq = iq[block_start:block_start + int(max_samples)]
    n = iq.size
    if n < 64 or coarse_rate <= 0.0:
        return {"success": False}
    envelope = np.abs(iq) ** 2
    envelope = envelope - np.mean(envelope)
    moving = max(3, int(round(fs / coarse_rate)))
    if moving % 2 == 0:
        moving += 1
    moving = min(moving, n - 1 if n % 2 == 0 else n)
    if moving >= 3:
        envelope = envelope - ndimage.uniform_filter1d(envelope, size=moving, mode="nearest")
    window = signal.windows.hann(n, sym=True)
    spectrum = np.fft.fft(envelope * window)
    df = fs / n
    frequencies = np.arange(n, dtype=np.float64) * df
    # La PSD grossière peut être biaisée par la fenêtre et le bruit.  Ne pas
    # enfermer la recherche cyclostationnaire dans ±5 % autour de cette
    # estimation ; la raie à Rs doit rester accessible.
    low = max(fs / n, 0.50 * coarse_rate)
    # Contrainte de suréchantillonnage strict : Fs/Rs > 2, donc Rs < Fs/2.
    # La raie de Nyquist et ses alias ne sont pas des configurations supportées.
    high = min(0.49 * fs, 1.50 * coarse_rate)
    indices = np.where((frequencies >= low) & (frequencies <= high))[0]
    indices = indices[(indices >= 1) & (indices <= n - 2)]
    if indices.size < 3:
        return {"success": False}
    j = int(indices[np.argmax(np.abs(spectrum[indices]))])
    a, b, c = (float(abs(spectrum[j - 1])), float(abs(spectrum[j])), float(abs(spectrum[j + 1])))
    denominator = a - 2.0 * b + c
    delta = 0.5 * (a - c) / denominator if abs(denominator) > EPS else 0.0
    peak = float((j + delta) * df)
    centered = np.arange(n, dtype=np.float64) - 0.5 * (n - 1)
    peak_complex = np.sum(
        envelope * window * np.exp(-1j * 2.0 * math.pi * peak * centered / fs)
    )
    peak_phase = float(np.angle(peak_complex))
    tau = (math.pi * peak * (n - 1) / fs - peak_phase) / (2.0 * math.pi * peak)
    tau = float((tau + block_start / fs) % (1.0 / peak))
    keep = indices[(indices < j - 4) | (indices > j + 4)]
    background = float(np.median(np.abs(spectrum[keep]))) if keep.size > 10 else float(np.median(np.abs(spectrum[indices])))
    prominence = float(20.0 * math.log10((b + EPS) / (background + EPS)))
    return {
        "success": True,
        "symbol_rate_hz": peak,
        "timing_offset_s": tau,
        "prominence_db": prominence,
        "block_start": block_start,
    }


def estimate_rolloff(
    f: np.ndarray, psd: np.ndarray, bandwidth: float,
    symbol_rate: float, center: float,
) -> dict[str, Any]:
    """Ajuste le roll-off sur le gabarit de cosinus surélevé."""
    df = float(f[1] - f[0])
    smooth = ndimage.gaussian_filter1d(
        psd, sigma=max(1, int(round(0.005 * bandwidth / df))), mode="nearest"
    )
    grid = center + np.linspace(-bandwidth / 2.0, bandwidth / 2.0, 1024)
    values = np.interp(grid, f, smooth)
    keep = np.abs(grid - center) <= 0.495 * bandwidth
    relative = grid[keep] - center
    values = values[keep]

    def residual(alpha: float) -> float:
        template = raised_cosine_psd(relative, symbol_rate, alpha)
        design = np.column_stack([template, np.ones_like(template)])
        coefficients = np.linalg.lstsq(design, values, rcond=None)[0]
        error = values - design @ coefficients
        return float(np.sum(error ** 2) / (np.sum(values ** 2) + EPS))

    raw_alpha = min((float(a) for a in np.arange(0.03, 0.451, 0.002)), key=residual)
    normative = (0.20, 0.25, 0.35)
    residuals = {str(a): residual(a) for a in normative}
    best_normative = min(normative, key=lambda a: residuals[str(a)])
    return {
        "rolloff_raw": raw_alpha,
        "rolloff": best_normative,
        "residuals": residuals,
    }


def recommended_srrc_span(rolloff: float) -> int:
    """Longueur de filtre adaptive pour les roll-offs faibles.

    Les queues SRRC décroissent lentement lorsque le roll-off tend vers zéro.
    Une troncature à 16 symboles dégrade alors fortement l'EVM.  Les valeurs
    restent des multiples pratiques pour les convolutions et la GUI.
    """
    if not math.isfinite(rolloff) or rolloff < 0.0:
        raise ValueError("Le roll-off doit être fini et positif ou nul.")
    if rolloff >= 0.20:
        return 16
    if rolloff >= 0.10:
        return 32
    if rolloff >= 0.05:
        return 64
    return 128


def srrc_taps(sps: int, span: int, rolloff: float) -> np.ndarray:
    """Coefficients SRRC normalisés à une énergie unitaire."""
    if not 0.0 <= rolloff <= 1.0:
        raise ValueError("Roll-off hors de [0, 1].")
    n = span * sps
    t = np.arange(-(n // 2), n // 2 + 1, dtype=np.float64) / sps
    numerator = (
        np.sin(math.pi * t * (1.0 - rolloff))
        + 4.0 * rolloff * t * np.cos(math.pi * t * (1.0 + rolloff))
    )
    denominator = math.pi * t * (1.0 - (4.0 * rolloff * t) ** 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        taps = numerator / denominator
    taps[np.abs(t) < 1.0e-12] = 1.0 - rolloff + 4.0 * rolloff / math.pi
    if rolloff > 0.0:
        singular = 1.0 / (4.0 * rolloff)
        limit = (rolloff / math.sqrt(2.0)) * (
            (1.0 + 2.0 / math.pi) * math.sin(math.pi / (4.0 * rolloff))
            + (1.0 - 2.0 / math.pi) * math.cos(math.pi / (4.0 * rolloff))
        )
        for value in (-singular, singular):
            taps[np.isclose(t, value, atol=1.0e-12, rtol=0.0)] = limit
    taps /= math.sqrt(float(np.sum(taps * taps)))
    return taps


def _overlap_add_convolve(values: np.ndarray, taps: np.ndarray) -> np.ndarray:
    """Convolution pleine 1D par blocs, avec une mémoire bornée.

    Contrairement à ``oaconvolve``, les FFT sont traitées par blocs de taille
    fixe : le tableau de sortie complet est le seul grand tampon supplémentaire.
    """
    block_size = 1 << 18
    n_fft = sp_fft.next_fast_len(block_size + taps.size - 1)
    tap_spectrum = sp_fft.fft(taps, n_fft)
    result = np.zeros(
        values.size + taps.size - 1, dtype=np.complex128,
    )
    for begin in range(0, values.size, block_size):
        block = values[begin:begin + block_size]
        size = block.size + taps.size - 1
        spectrum = sp_fft.fft(block, n_fft)
        convolution = sp_fft.ifft(spectrum * tap_spectrum, n_fft)
        result[begin:begin + size] += convolution[:size]
    return result


def matched_filter(
    iq: np.ndarray, fs: float, symbol_rate: float, rolloff: float,
    sps: int, span: int,
) -> tuple[np.ndarray, float]:
    """Rééchantillonne à sps échantillons/symbole et applique le filtre adapté."""
    n_up = int(round(iq.size * sps * symbol_rate / fs))
    if n_up < 64:
        raise ValueError("Capture trop courte pour le filtre adapté.")
    up = signal.resample(iq, n_up)
    fs_up = fs * n_up / iq.size
    taps = srrc_taps(sps, span, rolloff)
    if up.size >= 65536:
        # Pour les captures longues, la convolution overlap-add par blocs
        # évite le coût direct O(N × M) de upfirdn sans allouer les tampons
        # FFT de toute la capture. Le repli conserve l'implémentation historique.
        try:
            filtered = _overlap_add_convolve(up, taps)
        except MemoryError:
            filtered = signal.upfirdn(taps, up)
    else:
        filtered = signal.upfirdn(taps, up)
    delay = (taps.size - 1) // 2
    return filtered[delay:delay + up.size], fs_up


def sample_symbols(
    filtered: np.ndarray, fs_up: float, symbol_rate: float,
    timing_offset: float, n_max: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Prélève les symboles avec interpolation linéaire et retourne leurs indices."""
    period = 1.0 / symbol_rate
    count = int(math.floor((filtered.size / fs_up - timing_offset) / period)) - 1
    if n_max is not None:
        count = min(count, int(n_max))
    if count < 1:
        raise ValueError("Aucun symbole complet après le calage temporel.")
    indices = np.arange(count, dtype=np.float64)
    positions = (timing_offset + indices * period) * fs_up
    valid = (positions >= 0.0) & (positions < filtered.size - 1)
    positions = positions[valid]
    indices = indices[valid]
    if positions.size == 0:
        raise ValueError("Aucun échantillon valide après le calage temporel.")
    left = positions.astype(np.int64)
    fraction = positions - left
    symbols = (
        filtered[left] * (1.0 - fraction) + filtered[left + 1] * fraction
    )
    return symbols, indices


def radial_timing_metric(
    filtered: np.ndarray, fs_up: float, symbol_rate: float,
    timing_offset: float, max_symbols: int,
) -> float:
    try:
        symbols, _ = sample_symbols(
            filtered, fs_up, symbol_rate, timing_offset, n_max=max_symbols
        )
    except ValueError:
        return math.inf
    if symbols.size < 32:
        return math.inf
    radius = np.abs(symbols)
    mean = float(np.mean(radius))
    return float(np.std(radius) / mean) if mean > EPS else math.inf


def refine_timing(
    filtered: np.ndarray, fs_up: float, symbol_rate: float,
    initial_offset: float, max_symbols: int = 1_000_000,
) -> tuple[float, float]:
    """Recherche grossière puis fine du meilleur instant de décision."""
    best_metric = math.inf
    best_offset = initial_offset
    for delta in np.linspace(-0.5, 0.5, 21):
        offset = initial_offset + float(delta) / symbol_rate
        metric = radial_timing_metric(filtered, fs_up, symbol_rate, offset, max_symbols)
        if metric < best_metric:
            best_metric, best_offset = metric, offset
    center = best_offset
    for delta in np.linspace(-0.05, 0.05, 11):
        offset = center + float(delta) / symbol_rate
        metric = radial_timing_metric(filtered, fs_up, symbol_rate, offset, max_symbols)
        if metric < best_metric:
            best_metric, best_offset = metric, offset
    return best_offset, best_metric


def estimate_initial_cfo(
    symbols: np.ndarray, symbol_numbers: np.ndarray, symbol_rate: float,
    power: int = 8,
) -> tuple[float, float, float]:
    """Estimation du CFO par la symétrie d'ordre ``power`` d'une constellation.

    QPSK utilise 4, 8PSK 8, 16APSK 12 et 32APSK 48.  Les amplitudes
    variables des anneaux APSK ne changent pas la phase de ces puissances.
    """
    if power not in (4, 8, 12, 48):
        raise ValueError("Puissance de symétrie non supportée.")
    n = symbols.size
    if n < 64:
        return 0.0, 0.0, -math.inf
    window = signal.windows.hann(n, sym=True)
    spectrum = np.fft.fft((symbols ** power) * window)
    frequencies = np.fft.fftfreq(n, d=1.0 / symbol_rate)
    # Chercher sur toute la bande : le raie à M*CFO peut se replier dans
    # [-Rs/2, Rs/2].  Les alias sont ensuite résolus par la SOF.
    limit = 0.49 * symbol_rate
    indices = np.where(np.abs(frequencies) <= limit)[0]
    indices = indices[(indices >= 1) & (indices <= n - 2)]
    if indices.size < 3:
        return 0.0, 0.0, -math.inf
    j = int(indices[np.argmax(np.abs(spectrum[indices]))])
    a, b, c = (float(abs(spectrum[j - 1])), float(abs(spectrum[j])), float(abs(spectrum[j + 1])))
    denominator = a - 2.0 * b + c
    delta = 0.5 * (a - c) / denominator if abs(denominator) > EPS else 0.0
    peak = float(frequencies[j] + delta * symbol_rate / n)
    fine_cfo = peak / float(power)
    corrected = symbols * np.exp(-1j * 2.0 * math.pi * fine_cfo * symbol_numbers / symbol_rate)
    phase = float(np.angle(np.mean(corrected ** power)) / power)
    keep = indices[(indices < j - 4) | (indices > j + 4)]
    background = float(np.median(np.abs(spectrum[keep]))) if keep.size > 10 else float(np.median(np.abs(spectrum[indices])))
    prominence = float(20.0 * math.log10((b + EPS) / (background + EPS)))
    return fine_cfo, phase, prominence


def _derotate_symbols(
    symbols: np.ndarray, symbol_numbers: np.ndarray, symbol_rate: float,
    cfo: float, phase: float = 0.0,
) -> np.ndarray:
    return symbols * np.exp(
        -1j * (2.0 * math.pi * cfo * symbol_numbers / symbol_rate + phase)
    )


def _sof_normalized_correlation(
    symbols: np.ndarray, symbol_numbers: np.ndarray, symbol_rate: float,
    cfo: float, phase: float = 0.0, max_symbols: int = 250000,
) -> np.ndarray:
    """Corrélation SOF normalisée après une hypothèse de CFO."""
    if symbols.size < HEADER_LEN:
        return np.asarray([], dtype=np.float64)
    count = min(symbols.size, int(max_symbols))
    work = _derotate_symbols(
        symbols[:count], symbol_numbers[:count], symbol_rate, cfo, phase
    )
    # La SOF ne contient que 26 taps : la corrélation directe est ici
    # nettement plus rapide qu'une FFT sur les longues fenêtres.
    correlation = signal.correlate(work, SOF_REFERENCE, mode="valid", method="direct")
    power = float(np.mean(np.abs(work) ** 2) + EPS)
    return np.abs(correlation) / math.sqrt(SOF_LEN * power)


def _sof_acquisition_score(
    symbols: np.ndarray, symbol_numbers: np.ndarray, symbol_rate: float,
    cfo: float, phase: float = 0.0,
) -> float:
    correlation = _sof_normalized_correlation(
        symbols, symbol_numbers, symbol_rate, cfo, phase
    )
    if correlation.size == 0:
        return -math.inf
    # Quelques pics plutôt que le maximum isolé : une SOF réellement présente
    # produit plusieurs trames dans la fenêtre d'acquisition.
    count = min(12, correlation.size)
    top = np.partition(correlation, correlation.size - count)[-count:]
    return float(np.mean(top))


def _sof_phase_coherence(
    symbols: np.ndarray, detection: dict[str, Any],
) -> Optional[float]:
    """Cohérence circulaire des phases SOF entre les trames détectées.

    Une hypothèse CFO incorrecte fait tourner cette phase d'une trame à
    l'autre.  Le critère est inutile avec une seule trame ; on retourne alors
    ``None`` pour ne pas inventer une mesure.
    """
    phases: list[float] = []
    for item in detection.get("frames", []):
        if "start" not in item:
            continue
        start = int(item["start"])
        if start < 0 or start + SOF_LEN > symbols.size:
            continue
        correlation = np.sum(
            symbols[start:start + SOF_LEN] * np.conj(SOF_REFERENCE)
        )
        if abs(correlation) > EPS:
            phases.append(float(np.angle(correlation)))
    if len(phases) < 2:
        return None
    values = np.asarray(phases, dtype=np.float64)
    return float(abs(np.mean(np.exp(1j * values))))


def estimate_initial_cfo_candidates(
    symbols: np.ndarray, symbol_numbers: np.ndarray, symbol_rate: float,
) -> list[dict[str, float | int]]:
    """Banque d'hypothèses CFO pour QPSK, 8PSK, 16APSK et 32APSK.

    La puissance d'une constellation ne donne que le CFO modulo Rs/M.  Les
    alias sont donc conservés et classés par leur corrélation avec la SOF,
    qui lève cette ambiguïté sans connaître le MODCOD à l'avance.
    """
    candidates: list[dict[str, float | int]] = []
    seen: set[int] = set()
    for power in (8, 4, 12, 48):
        fine, phase, prominence = estimate_initial_cfo(
            symbols, symbol_numbers, symbol_rate, power=power
        )
        if not math.isfinite(fine):
            continue
        for alias in range(-power, power + 1):
            cfo = fine + alias * symbol_rate / power
            if abs(cfo) > 0.49 * symbol_rate:
                continue
            key = int(round(cfo * 1000.0))
            if key in seen:
                continue
            seen.add(key)
            candidates.append({
                "cfo": float(cfo), "phase": float(phase),
                "prominence": float(prominence), "power": int(power),
            })
    # Une hypothèse nulle est utile pour les captures déjà corrigées en CFO.
    if not any(abs(float(item["cfo"])) < 1.0e-9 for item in candidates):
        candidates.append({"cfo": 0.0, "phase": 0.0, "prominence": -math.inf, "power": 0})
    for item in candidates:
        item["sof_score"] = _sof_acquisition_score(
            symbols, symbol_numbers, symbol_rate,
            float(item["cfo"]), float(item["phase"]),
        )
    candidates.sort(
        key=lambda item: (float(item["sof_score"]), float(item["prominence"])),
        reverse=True,
    )

    # Raffinement itératif des meilleurs alias.  Après une correction grossière,
    # la raie de symétrie 48 (commune à QPSK, 8PSK, 16APSK et 32APSK) mesure
    # directement le petit résidu de CFO, au lieu de rester enfermé dans les
    # alias initiaux.  Cela couvre notamment les CFO jusqu'à ±10 % de Rs sans
    # ajouter une grille dense et coûteuse.
    for seed in candidates[:6]:
        initial_cfo = float(seed["cfo"])
        initial_phase = float(seed["phase"])
        work = _derotate_symbols(
            symbols, symbol_numbers, symbol_rate, initial_cfo, initial_phase,
        )
        fine, phase, prominence = estimate_initial_cfo(
            work, symbol_numbers, symbol_rate, power=48,
        )
        if not math.isfinite(fine):
            continue
        cfo = initial_cfo + fine
        key = int(round(cfo * 1000.0))
        if abs(cfo) > 0.49 * symbol_rate or key in seen:
            continue
        seen.add(key)
        refined_phase = initial_phase + phase
        item = {
            "cfo": float(cfo), "phase": float(refined_phase),
            "prominence": float(prominence), "power": 48,
        }
        item["sof_score"] = _sof_acquisition_score(
            symbols, symbol_numbers, symbol_rate, cfo, refined_phase,
        )
        candidates.append(item)
    candidates.sort(
        key=lambda item: (float(item["sof_score"]), float(item["prominence"])),
        reverse=True,
    )
    return candidates


def refine_timing_with_sof(
    filtered: np.ndarray, fs_up: float, symbol_rate: float,
    initial_offset: float, cfo: float, phase: float = 0.0,
    max_symbols: int = 250000,
) -> tuple[float, float]:
    """Affine le calage en maximisant la corrélation de la SOF connue."""
    def metric(offset: float) -> float:
        try:
            symbols, numbers = sample_symbols(
                filtered, fs_up, symbol_rate, offset, n_max=max_symbols
            )
        except ValueError:
            return -math.inf
        correlation = _sof_normalized_correlation(
            symbols, numbers, symbol_rate, cfo, phase,
            max_symbols=max_symbols,
        )
        if correlation.size == 0:
            return -math.inf
        count = min(8, correlation.size)
        top = np.partition(correlation, correlation.size - count)[-count:]
        return float(np.mean(top))

    best_offset = float(initial_offset)
    best_metric = metric(best_offset)
    for delta in np.linspace(-0.5, 0.5, 21):
        offset = initial_offset + float(delta) / symbol_rate
        value = metric(offset)
        if value > best_metric:
            best_metric, best_offset = value, float(offset)
    center = best_offset
    for delta in np.linspace(-0.05, 0.05, 11):
        offset = center + float(delta) / symbol_rate
        value = metric(offset)
        if value > best_metric:
            best_metric, best_offset = value, float(offset)
    return best_offset, best_metric


def acquire_frames(
    filtered: np.ndarray, fs_up: float, symbol_rate: float,
    initial_timing: float, pfa: float = 1.0e-6, max_candidates: int = 512,
    max_attempts: int = 6, refine: bool = True,
    max_symbols: Optional[int] = None,
) -> dict[str, Any]:
    """Acquiert les symboles et détecte les trames avec plusieurs hypothèses CFO."""
    initial_symbols, initial_numbers = sample_symbols(
        filtered, fs_up, symbol_rate, initial_timing, n_max=max_symbols
    )
    rms = float(np.sqrt(np.mean(np.abs(initial_symbols) ** 2)))
    if rms <= EPS:
        raise RuntimeError("Puissance des symboles nulle après filtrage.")
    initial_symbols = initial_symbols / rms
    # En l'absence de raffinement, toutes les hypothèses CFO utilisent le même
    # calage. Réutiliser ces échantillons évite de refaire l'interpolation pour
    # chaque candidat, sans conserver plusieurs grands tableaux en mémoire.
    cached_timing = float(initial_timing)
    cached_symbols = initial_symbols
    cached_numbers = initial_numbers
    candidates = estimate_initial_cfo_candidates(
        initial_symbols, initial_numbers, symbol_rate
    )
    # L'hypothèse CFO nulle est essayée en premier : sur des signaux
    # synthétiques ou très propres, les pilotes peuvent biaiser l'estimation
    # cyclostationnaire. Les autres hypothèses restent évaluées et le score
    # global détermine le meilleur candidat.
    estimated = [
        candidate for candidate in candidates
        if int(candidate["power"]) != 0
        and math.isfinite(float(candidate["prominence"]))
    ]
    zero_candidate = next(
        (candidate for candidate in candidates if int(candidate["power"]) == 0),
        None,
    )
    if estimated:
        candidates = [candidate for candidate in candidates if int(candidate["power"]) != 0]
    # Les meilleures corrélations SOF suivent l'hypothèse nulle.  Le nombre
    # d'essais reste borné pour que la GUI reste réactive sur de longues captures.
    if zero_candidate is not None:
        candidates = [zero_candidate] + [
            candidate for candidate in candidates if candidate is not zero_candidate
        ]
    candidates = candidates[:max_attempts]
    best: Optional[dict[str, Any]] = None
    attempts: list[dict[str, Any]] = []
    for candidate in candidates:
        cfo = float(candidate["cfo"])
        phase = float(candidate["phase"])
        try:
            if refine:
                timing, timing_score = refine_timing_with_sof(
                    filtered, fs_up, symbol_rate, initial_timing, cfo, phase,
                    max_symbols=max_symbols if max_symbols is not None else 250000,
                )
            else:
                timing, timing_score = float(initial_timing), math.nan
            if float(timing) == cached_timing:
                symbols, numbers = cached_symbols, cached_numbers
            else:
                symbols, numbers = sample_symbols(
                    filtered, fs_up, symbol_rate, timing, n_max=max_symbols
                )
                rms = float(np.sqrt(np.mean(np.abs(symbols) ** 2)))
                if rms <= EPS:
                    continue
                symbols = symbols / rms
            symbols = _derotate_symbols(
                symbols, numbers, symbol_rate, cfo, phase
            )
            detection = detect_frames(symbols, pfa=pfa, max_candidates=max_candidates)
        except (ValueError, RuntimeError) as error:
            attempts.append({"cfo_hz": cfo, "error": str(error)})
            continue
        chain = detection["frames"]
        # Le score doit décrire la capture, pas seulement la plus longue
        # chaîne de même PLS.  Dans un flux avec DUMMY, deux trames utiles de
        # même MODCOD sont séparées par une trame plus courte : la chaîne
        # historique de ``detect_frames`` s'arrête alors après quelques trames
        # et un faux alias peut gagner le score.  Les chaînes non chevauchantes
        # sélectionnées reprennent aussi les trames individuelles et restent
        # donc représentatives d'un flux ACM/VCM ou mixte DUMMY/utile.
        scoring_chains = (
            select_frame_chains(detection)
            if detection.get("chain_candidates") else [{"frames": chain}]
        )
        scoring_frames = [
            frame
            for scoring_chain in scoring_chains
            for frame in scoring_chain["frames"]
        ] or chain
        timing_component = float(timing_score) if math.isfinite(timing_score) else 0.0
        useful_count = sum(item["geometry"].modcod != 0 for item in scoring_frames)
        chain_component = (
            useful_count * 100.0 + len(scoring_frames) * 0.01
            if useful_count else len(scoring_frames) * 100.0
        )
        prominence = float(candidate["prominence"])
        if not math.isfinite(prominence):
            prominence = -100.0
        # La prominence d'un pic cyclostationnaire ne suffit pas à lever les
        # alias CFO.  La cohérence des phases SOF entre trames est complémentaire
        # : une hypothèse incorrecte fait dériver ces phases, même lorsque la
        # corrélation locale de chaque SOF reste élevée.
        coherence = _sof_phase_coherence(
            symbols, {"frames": scoring_frames}
        )
        # La cohérence module le score de la chaîne : une chaîne nombreuse mais
        # dont les phases SOF tournent ne doit pas gagner sur une chaîne plus
        # courte avec un CFO correct.  Sans deux trames, on ne pénalise pas le
        # candidat pour l'absence de mesure.
        coherence_factor = coherence if coherence is not None else 1.0
        base_score = (
            chain_component
            + float(np.mean([item["metric"] for item in scoring_frames]))
            + timing_component * 0.001
            + 0.01 * float(candidate["sof_score"])
            + 0.001 * prominence
        )
        score = base_score * coherence_factor
        attempt = {
            "cfo_hz": cfo, "phase_rad": phase, "power": candidate["power"],
            "timing_offset_s": timing, "timing_score": timing_score,
            "detected_frames": len(chain), "score": score,
            "sof_score": float(candidate["sof_score"]),
            "sof_phase_coherence": coherence,
            "cfo_prominence_db": float(candidate["prominence"]),
        }
        attempts.append(attempt)
        if best is None or score > best["score"]:
            best = {
                "symbols": symbols, "symbol_numbers": numbers,
                "detection": detection, "timing": float(timing),
                "timing_metric": float(timing_score), "fine_cfo": cfo,
                "initial_phase": phase, "cfo_prominence": float(candidate["prominence"]),
                "cfo_power": int(candidate["power"]), "score": score,
                "attempts": attempts,
            }
    if best is None:
        raise RuntimeError(
            "Aucune SOF/PLS valide détectée après recherche des CFO QPSK/8PSK/APSK. "
            "Vérifiez Rs, le roll-off, le calage et le décalage de fréquence."
        )
    best["attempts"] = attempts
    return best


# ---------------------------------------------------------------------------
# Détection SOF + PLS
# ---------------------------------------------------------------------------


def decode_pls_candidate(header: np.ndarray, sof_correlation: complex) -> tuple[float, float, int, float]:
    """Retourne métrique, marge, index du mot PLS et phase utilisée."""
    phase = float(np.angle(sof_correlation))
    pls = header[SOF_LEN:HEADER_LEN]
    base = _PI2_BASE[np.arange(PLS_LEN) % 2]
    best: Optional[tuple[float, float, int, float]] = None
    # La phase du SOF est le premier essai.  La grille de repli couvre les
    # ambiguïtés résiduelles laissées par la estimation aveugle en amont.
    for phases in (np.array([phase]), phase + np.arange(16) * math.pi / 8.0):
        soft = np.real(
            pls[None, :] * np.conj(base)[None, :]
            * np.exp(-1j * phases[:, None])
        )
        norms = np.linalg.norm(soft, axis=1)
        scores = (soft @ PLS_SIGNS.T) / (8.0 * np.maximum(norms[:, None], EPS))
        phase_index, code_index = np.unravel_index(int(np.argmax(scores)), scores.shape)
        metric = float(scores[phase_index, code_index])
        row = scores[phase_index]
        order = np.argsort(row)[::-1]
        margin = float(row[order[0]] - row[order[1]]) if order.size > 1 else 0.0
        candidate = (metric, margin, int(code_index), float(phases[phase_index]))
        if best is None or candidate[0] > best[0]:
            best = candidate
        if best[0] >= 0.75:
            break
    assert best is not None
    return best


def detect_frames(
    symbols: np.ndarray, pfa: float = 1.0e-6, max_candidates: int = 512,
) -> dict[str, Any]:
    """Détecte les SOF, décode le PLS et reconstruit une chaîne de trames."""
    symbols = np.asarray(symbols, dtype=np.complex128)
    if symbols.size < HEADER_LEN:
        raise ValueError("Capture trop courte pour détecter une SOF.")
    correlation = signal.correlate(symbols, SOF_REFERENCE, mode="valid", method="direct")
    magnitude = np.abs(correlation)
    power = float(np.mean(np.abs(symbols) ** 2) + EPS)
    threshold = math.sqrt(SOF_LEN * power * math.log(1.0 / pfa))
    work = magnitude.copy()
    candidates: list[tuple[int, complex]] = []
    for _ in range(max_candidates):
        index = int(np.argmax(work))
        if work[index] <= 0.0:
            break
        candidates.append((index, correlation[index]))
        work[max(0, index - SOF_LEN // 2):min(work.size, index + SOF_LEN // 2 + 1)] = 0.0

    accepted: list[dict[str, Any]] = []
    for index, sof_correlation in candidates:
        if index + HEADER_LEN > symbols.size:
            continue
        metric, margin, code_index, phase = decode_pls_candidate(
            symbols[index:index + HEADER_LEN], sof_correlation
        )
        key = PLS_KEYS[code_index]
        geometry = frame_geometry(key)
        next_ok = False
        target = index + geometry.frame_len
        if target + SOF_LEN <= symbols.size:
            lo = max(0, target - 3)
            hi = min(magnitude.size - 1, target + 3)
            next_ok = bool(np.max(magnitude[lo:hi + 1]) >= 0.5 * threshold)
        item = {
            "start": index,
            "sof_peak": float(abs(sof_correlation)),
            "metric": metric,
            "margin": margin,
            "key": key,
            "phase": phase,
            "next_sof": next_ok,
            "score": metric + (0.01 if next_ok else 0.0),
            "geometry": geometry,
        }
        if metric >= 0.55:
            accepted.append(item)

    if not accepted:
        raise RuntimeError(
            "Aucune SOF/PLS valide détectée. Vérifiez le rythme symbole, "
            "le roll-off et le décalage de fréquence (ou forcez-les en ligne de commande)."
        )
    accepted.sort(key=lambda item: item["score"], reverse=True)
    global_best = accepted[0]

    def deduplicate(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        ordered = sorted(items, key=lambda item: item["start"])
        result: list[dict[str, Any]] = []
        for item in ordered:
            if result and item["start"] - result[-1]["start"] <= 5:
                if item["score"] > result[-1]["score"]:
                    result[-1] = item
            else:
                result.append(item)
        return result

    def build_chain(items: list[dict[str, Any]], anchor_start: int) -> list[dict[str, Any]]:
        geometry = items[0]["geometry"]
        by_start = {item["start"]: item for item in items}
        anchor = min(by_start, key=lambda start: abs(start - anchor_start))
        chain = [by_start[anchor]]
        for direction in (-1, 1):
            current = anchor
            while True:
                target = current + direction * geometry.frame_len
                found: Optional[int] = None
                for start in by_start:
                    if abs(start - target) <= 4 and (
                        found is None or abs(start - target) < abs(found - target)
                    ):
                        found = start
                if found is None:
                    break
                chain.append(by_start[found])
                current = found
        chain.sort(key=lambda item: item["start"])
        return chain

    # Une chaîne est construite pour chaque clé PLS.  Cela permet à un flux
    # ACM/VCM de changer de MODCOD sans réutiliser la géométrie d'une trame
    # précédente.  Les chaînes concurrentes sont conservées dans chains.
    chains: dict[tuple[int, int, int], list[dict[str, Any]]] = {}
    chain_candidates: list[dict[str, Any]] = []
    for key in sorted({item["key"] for item in accepted}):
        items = deduplicate([item for item in accepted if item["key"] == key])
        anchor_item = global_best if global_best["key"] == key else max(items, key=lambda item: item["score"])
        chain = build_chain(items, int(anchor_item["start"]))
        chains[key] = chain
        chain_candidates.append({
            "key": key,
            "frames": chain,
            "score": len(chain) * 100.0 + float(np.mean([item["metric"] for item in chain])),
            "anchor": anchor_item,
        })
    selected = max(
        chain_candidates,
        key=lambda item: (
            len(item["frames"]), float(np.mean([frame["metric"] for frame in item["frames"]])),
            item["score"],
        ),
    )
    # Pour une capture à MODCOD unique, conserver exactement l'ancre et la
    # chaîne choisies par l'implémentation historique.
    if selected["key"] == global_best["key"]:
        best = global_best
        chain = chains[global_best["key"]]
    else:
        best = selected["anchor"]
        chain = selected["frames"]
    return {
        "best": best,
        "frames": chain,
        "chains": chains,
        "chain_candidates": chain_candidates,
        "accepted": accepted,
        "correlation": correlation,
        "magnitude": magnitude,
        "threshold": threshold,
        "n_candidates": len(candidates),
    }


# ---------------------------------------------------------------------------
# Séquence Gold PL et synchronisation SOF/pilotes
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _gold_reference_sequences() -> tuple[np.ndarray, np.ndarray]:
    """Construit une fois les deux m-séquences normatives de référence."""
    x = np.zeros(GOLD_PERIOD + 18, dtype=np.uint8)
    y = np.ones(GOLD_PERIOD + 18, dtype=np.uint8)
    x[0] = 1
    for i in range(GOLD_PERIOD):
        x[i + 18] = x[i + 7] ^ x[i]
        y[i + 18] = y[i + 10] ^ y[i + 7] ^ y[i + 5] ^ y[i]
    x.setflags(write=False)
    y.setflags(write=False)
    return x, y


def gold_scrambling(code_number: int, length: int) -> np.ndarray:
    """Séquence complexe de brouillage PL, réinitialisée après chaque PLHEADER."""
    if code_number < 0 or code_number >= GOLD_PERIOD:
        raise ValueError(f"Numéro Gold hors plage [0, {GOLD_PERIOD - 1}].")
    x, y = _gold_reference_sequences()
    indices = np.arange(length + 131072, dtype=np.int64)
    z_a = x[(indices + code_number) % GOLD_PERIOD] ^ y[indices % GOLD_PERIOD]
    shifted = indices + 131072
    z_b = x[(shifted + code_number) % GOLD_PERIOD] ^ y[shifted % GOLD_PERIOD]
    rn = 2 * z_b + z_a
    return np.exp(1j * rn * math.pi / 2.0)[:length]


def _gold_retro_code(observed_x: np.ndarray) -> Optional[int]:
    """Retrouve le décalage Gold en rétropropageant 18 bits de ``x``.

    Les bits sont supposés exacts.  La fenêtre est encodée avec le bit le plus
    ancien en bit de poids faible ; l'état normatif de référence vaut donc 1.
    """
    if observed_x.size < 18:
        return None
    state = 0
    for index, bit in enumerate(observed_x[:18]):
        state |= (int(bit) & 1) << index
    if state == 0:
        return None
    for steps in range(GOLD_PERIOD):
        if state == 1:
            return steps
        # x(i) = x(i+18) + x(i+7) mod 2.
        previous = ((state >> 17) ^ (state >> 6)) & 1
        state = ((state << 1) & _GOLD_STATE_MASK) | previous
    return None


def _dummy_payloads_for_gold(
    symbols: np.ndarray, detection: dict[str, Any], max_frames: int = 8,
) -> list[np.ndarray]:
    """Extrait les charges utiles DUMMY normalisées après correction SOF."""
    if max_frames < 1:
        return []
    by_start: dict[int, dict[str, Any]] = {}
    items = list(detection.get("accepted", [])) + list(detection.get("frames", []))
    for item in items:
        geometry: FrameGeometry = item["geometry"]
        if geometry.modcod != 0:
            continue
        start = int(item["start"])
        if start + geometry.frame_len > symbols.size:
            continue
        previous = by_start.get(start)
        if previous is None or float(item.get("metric", 0.0)) > float(previous.get("metric", 0.0)):
            by_start[start] = item
    ordered = [by_start[start] for start in sorted(by_start)[:max_frames]]
    payloads: list[np.ndarray] = []
    for item in ordered:
        geometry: FrameGeometry = item["geometry"]
        start = int(item["start"])
        sof = np.sum(
            symbols[start:start + SOF_LEN] * np.conj(SOF_REFERENCE)
        )
        if abs(sof) <= EPS:
            continue
        payload = np.asarray(
            symbols[start + HEADER_LEN:start + geometry.frame_len],
            dtype=np.complex128,
        )
        payload = payload * np.exp(-1j * np.angle(sof))
        rms = float(np.sqrt(np.mean(np.abs(payload) ** 2)))
        if rms <= EPS:
            continue
        payloads.append(payload / rms)
    return payloads


def _gold_payload_correlation(payload: np.ndarray, code_number: int) -> float:
    """Corrélation normalisée entre une charge utile et une séquence Gold."""
    reference = gold_scrambling(code_number, payload.size)
    denominator = math.sqrt(float(np.sum(np.abs(payload) ** 2)) * payload.size)
    return float(
        abs(np.sum(payload * np.conj(reference))) / max(denominator, EPS)
    )


def verify_gold_on_dummy_frames(
    symbols: np.ndarray, detection: dict[str, Any], code_number: int,
    max_frames: int = 8,
) -> dict[str, Any]:
    """Vérifie un code Gold fourni sur les DUMMY complets disponibles."""
    if code_number < 0 or code_number >= GOLD_PERIOD:
        raise ValueError(f"Numéro Gold hors plage [0, {GOLD_PERIOD - 1}].")
    payloads = _dummy_payloads_for_gold(symbols, detection, max_frames=max_frames)
    if not payloads:
        return {
            "code": int(code_number), "valid": False, "n_frames": 0,
            "min_correlation": None, "mean_correlation": None,
            "correlations": [], "threshold": 0.80,
        }
    correlations = [
        _gold_payload_correlation(payload, code_number) for payload in payloads
    ]
    minimum = float(np.min(correlations))
    return {
        "code": int(code_number),
        "valid": bool(minimum >= 0.80),
        "n_frames": len(correlations),
        "min_correlation": minimum,
        "mean_correlation": float(np.mean(correlations)),
        "correlations": correlations,
        "threshold": 0.80,
    }


def estimate_gold_from_dummy_frames(
    symbols: np.ndarray, detection: dict[str, Any], max_frames: int = 8,
) -> Optional[int]:
    """Estime le code Gold par rétropropagation puis validation des DUMMY.

    Le premier DUMMY complet fournit les bits de ``x`` après correction de la
    phase SOF.  Les huit phases QPSK possibles sont essayées pour lever les
    ambiguïtés de démappage.  Un candidat n'est accepté que si sa corrélation
    avec les DUMMY suivants reste élevée sur toutes les trames validées.
    """
    if max_frames < 2:
        return None
    payloads = _dummy_payloads_for_gold(symbols, detection, max_frames=max_frames)
    if len(payloads) < 2:
        return None

    _, y = _gold_reference_sequences()
    qpsk_points = np.exp(1j * np.arange(4, dtype=np.float64) * math.pi / 2.0)
    candidates: set[int] = set()
    for phase_index in range(8):
        phase = phase_index * math.pi / 4.0
        work = payloads[0] * np.exp(-1j * phase)
        decisions = np.argmin(
            np.abs(work[:, None] - qpsk_points[None, :]) ** 2, axis=1,
        )
        z_a = (decisions & 1).astype(np.uint8)
        observed_x = z_a ^ y[:z_a.size]
        code = _gold_retro_code(observed_x)
        if code is not None:
            candidates.add(code)

    best_code: Optional[int] = None
    best_score = -math.inf
    for code in sorted(candidates):
        validation_scores: list[float] = []
        for payload in payloads[1:]:
            validation_scores.append(
                _gold_payload_correlation(payload, code)
            )
        if not validation_scores:
            continue
        score = float(np.min(validation_scores))
        if score > best_score:
            best_code = code
            best_score = score
    # Les mauvaises phases produisent des corrélations proches de zéro ; le
    # seuil laisse une marge pour le bruit tout en exigeant une validation
    # indépendante sur tous les DUMMY suivants utilisés.
    if best_code is not None and best_score >= 0.80:
        return best_code
    return None


def _phase_observations(
    symbols: np.ndarray, symbol_numbers: np.ndarray, start: int,
    geometry: FrameGeometry, scrambling: np.ndarray,
) -> tuple[list[tuple[float, float, float]], np.ndarray]:
    """Phases complexes de la SOF et des pilotes après désentrelacement PL."""
    header = symbols[start:start + HEADER_LEN]
    sof_correlation = np.sum(header[:SOF_LEN] * np.conj(SOF_REFERENCE))
    observations = [(
        float(symbol_numbers[start] + (SOF_LEN - 1) / 2.0),
        float(np.angle(sof_correlation)), float(abs(sof_correlation)),
    )]
    payload = (
        symbols[start + HEADER_LEN:start + HEADER_LEN + geometry.payload_len]
        * np.conj(scrambling[:geometry.payload_len])
    )
    for pilot_start in geometry.pilot_starts:
        block = payload[pilot_start:pilot_start + PILOT_LEN]
        correlation = np.sum(block * np.conj(PILOT_REFERENCE))
        observations.append((
            float(symbol_numbers[start + HEADER_LEN] + pilot_start + (PILOT_LEN - 1) / 2.0),
            float(np.angle(correlation)), float(abs(correlation)),
        ))
    return observations, payload


def _fit_pilot_frequency(
    observations: Sequence[tuple[float, float, float]], symbol_rate: float,
) -> Optional[float]:
    """Pente phase/temps d'un bloc de pilotes, convertie en Hz."""
    if len(observations) < 2:
        return None
    times = np.array([item[0] for item in observations], dtype=np.float64)
    phases = np.unwrap(np.array([item[1] for item in observations], dtype=np.float64))
    weights = np.array([item[2] for item in observations], dtype=np.float64)
    weight_sum = float(np.sum(weights))
    if weight_sum <= EPS:
        return None
    mean_time = float(np.sum(weights * times) / weight_sum)
    mean_phase = float(np.sum(weights * phases) / weight_sum)
    denominator = float(np.sum(weights * (times - mean_time) ** 2))
    if denominator <= EPS:
        return None
    slope = float(np.sum(weights * (times - mean_time) * (phases - mean_phase)) / denominator)
    return slope * symbol_rate / (2.0 * math.pi)


def _pilot_block_frequency_estimate(
    payload: np.ndarray, geometry: FrameGeometry, symbol_rate: float,
) -> Optional[float]:
    """Estime grossièrement le CFO par la pente de phase intra-pilotes.

    Une phase moyenne par bloc ne permet pas de distinguer les CFO séparés
    par ``Rs / espacement_des_blocs``.  La pente sur les 36 symboles du bloc
    donne une estimation sans cet alias, assez grossière pour choisir le bon
    alias de la mesure inter-blocs plus précise.
    """
    if not geometry.pilot_starts:
        return None
    times = np.arange(PILOT_LEN, dtype=np.float64)
    slopes: list[float] = []
    weights: list[float] = []
    for start in geometry.pilot_starts:
        block = payload[start:start + PILOT_LEN]
        if block.size != PILOT_LEN:
            continue
        rotated = block * np.conj(PILOT_REFERENCE)
        phases = np.unwrap(np.angle(rotated))
        amplitude = np.abs(rotated) ** 2
        weight_sum = float(np.sum(amplitude))
        if weight_sum <= EPS:
            continue
        mean_time = float(np.sum(amplitude * times) / weight_sum)
        mean_phase = float(np.sum(amplitude * phases) / weight_sum)
        denominator = float(np.sum(amplitude * (times - mean_time) ** 2))
        if denominator <= EPS:
            continue
        slope = float(np.sum(
            amplitude * (times - mean_time) * (phases - mean_phase)
        ) / denominator)
        slopes.append(slope)
        weights.append(denominator)
    if not slopes:
        return None
    values = np.asarray(slopes, dtype=np.float64)
    quality = np.asarray(weights, dtype=np.float64)
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    inliers = np.abs(values - median) <= max(4.0 * mad, 0.002)
    if not np.any(inliers):
        inliers = np.ones(values.size, dtype=bool)
    slope = float(np.sum(values[inliers] * quality[inliers]) / np.sum(quality[inliers]))
    return slope * symbol_rate / (2.0 * math.pi)


def _pilot_cfo_coherence(
    payload: np.ndarray, geometry: FrameGeometry, cfo: float, symbol_rate: float,
) -> float:
    """Mesure la cohérence des pilotes après une correction de CFO candidate."""
    coherent = 0.0
    total = 0.0
    offsets = np.arange(PILOT_LEN, dtype=np.float64)
    for start in geometry.pilot_starts:
        block = payload[start:start + PILOT_LEN]
        if block.size != PILOT_LEN:
            continue
        rotated = block * np.conj(PILOT_REFERENCE)
        positions = start + offsets
        corrected = rotated * np.exp(-2j * math.pi * cfo * positions / symbol_rate)
        coherent += float(abs(np.sum(corrected)))
        total += float(np.sum(np.abs(rotated)))
    return coherent / max(total, EPS)


def _estimate_pilot_cfo(
    observations: Sequence[tuple[float, float, float]], payload: np.ndarray,
    geometry: FrameGeometry, symbol_rate: float,
) -> Optional[float]:
    """Combine la précision inter-blocs et la résolution intra-blocs."""
    coarse = _fit_pilot_frequency(observations[1:], symbol_rate)
    fine = _pilot_block_frequency_estimate(payload, geometry, symbol_rate)
    if coarse is None:
        return fine
    if fine is None:
        return coarse
    times = np.asarray([item[0] for item in observations[1:]], dtype=np.float64)
    if times.size < 2:
        return fine
    periods = np.diff(times)
    periods = periods[periods > EPS]
    if not periods.size:
        return fine
    alias_period = symbol_rate / float(np.median(periods))
    if not math.isfinite(alias_period) or alias_period <= EPS:
        return fine
    alias_index = int(np.rint((fine - coarse) / alias_period))
    base = coarse + alias_index * alias_period
    # Le choix par la seule pente intra-bloc est trop bruité à faible Es/N0.
    # Évaluer quelques alias voisins par cohérence des pilotes permet de
    # rejeter les corrections parasites tout en conservant les vrais CFO.
    candidates = [
        base + offset * alias_period for offset in range(-4, 5)
        if abs(base + offset * alias_period) <= 0.49 * symbol_rate
    ]
    if abs(coarse) <= 0.49 * symbol_rate:
        candidates.append(coarse)
    if not candidates:
        return fine
    return max(
        candidates,
        key=lambda candidate: _pilot_cfo_coherence(
            payload, geometry, candidate, symbol_rate
        ),
    )


def synchronize_and_demap(
    symbols: np.ndarray, symbol_numbers: np.ndarray,
    detection: dict[str, Any], scrambling: np.ndarray, symbol_rate: float,
) -> dict[str, Any]:
    """Correction SOF/pilotes, extraction des données et démappage générique."""
    geometry: FrameGeometry = detection["best"]["geometry"]
    if geometry.modcod == 0:
        raise RuntimeError("La trame DUMMY ne contient pas de charge utile FEC à démaper.")
    frames = [
        item for item in detection["frames"]
        if item["start"] + geometry.frame_len <= symbols.size
    ]
    if not frames:
        raise RuntimeError("Aucune trame complète dans la capture.")

    # Estimation du résidu de fréquence : chaque trame fournit une pente
    # indépendante, ce qui évite de confondre phase absolue et fréquence.
    frequency_estimates: list[float] = []
    for item in frames:
        observations, payload = _phase_observations(
            symbols, symbol_numbers, item["start"], geometry, scrambling
        )
        estimate = (
            _estimate_pilot_cfo(observations, payload, geometry, symbol_rate)
            if geometry.pilots else _fit_pilot_frequency(observations[1:], symbol_rate)
        )
        if estimate is not None and math.isfinite(estimate):
            frequency_estimates.append(float(estimate))
    if frequency_estimates:
        median_frequency = float(np.median(frequency_estimates))
        mad = float(np.median(np.abs(np.asarray(frequency_estimates) - median_frequency)))
        tolerance = max(1.0, 4.0 * mad)
        inliers = [
            value for value in frequency_estimates
            if abs(value - median_frequency) <= tolerance
        ]
        residual_cfo = float(np.mean(inliers or frequency_estimates))
    else:
        # Repli sans pilots : la phase des SOF successives donne une pente.
        sof_observations = []
        for item in frames:
            start = item["start"]
            correlation = np.sum(
                symbols[start:start + SOF_LEN] * np.conj(SOF_REFERENCE)
            )
            sof_observations.append((float(symbol_numbers[start]), float(np.angle(correlation)), float(abs(correlation))))
        residual_cfo = _fit_pilot_frequency(sof_observations, symbol_rate) or 0.0

    numbers = np.asarray(symbol_numbers, dtype=np.float64)
    symbols = symbols * np.exp(-1j * 2.0 * math.pi * residual_cfo * numbers / symbol_rate)

    # La phase absolue est levée par la SOF de la première trame complète.
    first_start = frames[0]["start"]
    first_sof = np.sum(
        symbols[first_start:first_start + SOF_LEN] * np.conj(SOF_REFERENCE)
    )
    reference_phase = float(np.angle(first_sof))
    symbols = symbols * np.exp(-1j * reference_phase)

    data_frames: list[np.ndarray] = []
    frame_reports: list[dict[str, Any]] = []
    pilot_coherences: list[float] = []
    data_offset = 0
    for frame_index, item in enumerate(frames):
        start = int(item["start"])
        observations, payload = _phase_observations(
            symbols, symbol_numbers, start, geometry, scrambling
        )
        times = np.array([entry[0] for entry in observations], dtype=np.float64)
        phases = np.unwrap(np.array([entry[1] for entry in observations], dtype=np.float64))
        payload_positions = (
            float(symbol_numbers[start + HEADER_LEN])
            + np.arange(geometry.payload_len, dtype=np.float64)
        )
        # Interpolation entre SOF et pilotes ; après le dernier pilote, on
        # conserve sa phase (comportement usuel d'un tracker à pilotes).
        phase_curve = np.interp(payload_positions, times, phases)
        corrected_payload = payload * np.exp(-1j * phase_curve)
        data = corrected_payload[geometry.data_mask()]
        if data.size != geometry.data_count:
            raise RuntimeError(
                f"Longueur de données incohérente dans la trame {start} : "
                f"{data.size} au lieu de {geometry.data_count}."
            )
        data_frames.append(data)
        for pilot_start in geometry.pilot_starts:
            block = corrected_payload[pilot_start:pilot_start + PILOT_LEN]
            coherence = float(abs(np.sum(block * np.conj(PILOT_REFERENCE))) / max(np.sum(np.abs(block)), EPS))
            pilot_coherences.append(coherence)
        frame_reports.append({
            "frame_index": frame_index,
            "sof_index": start,
            "sof_symbol_number": float(symbol_numbers[start]),
            "frame_len_symbols": geometry.frame_len,
            "modcod": geometry.name,
            "sof_phase_rad": float(phases[0]),
            "pilot_phases_rad": [float(value) for value in phases[1:]],
            "data_symbols": int(data.size),
            "symbol_offset": data_offset,
            "symbol_count": int(data.size),
            "dummy": False,
        })
        data_offset += int(data.size)

    data = np.concatenate(data_frames)
    rms = float(np.sqrt(np.mean(np.abs(data) ** 2)))
    if rms <= EPS:
        raise RuntimeError("Les symboles de données sont nuls.")
    data = data / rms

    # Démappage par distance euclidienne, par blocs pour limiter la mémoire.
    # Les points et les étiquettes viennent de la table normative du MODCOD.
    constellation = get_constellation(geometry.modcod)
    points = constellation.points
    labels = constellation.labels
    decisions_index = np.empty(data.size, dtype=np.int64)
    block = 32768
    for begin in range(0, data.size, block):
        end = min(data.size, begin + block)
        distances = np.abs(data[begin:end, None] - points[None, :]) ** 2
        decisions_index[begin:end] = np.argmin(distances, axis=1)
    decisions = points[decisions_index]
    evm = float(100.0 * np.sqrt(
        np.mean(np.abs(data - decisions) ** 2) / max(np.mean(np.abs(data) ** 2), EPS)
    ))
    bitstream = "".join(constellation.words[int(index)] for index in decisions_index)
    return {
        "data": data,
        "decisions_index": decisions_index,
        "bitstream": bitstream,
        "evm_percent": evm,
        "residual_cfo_hz": residual_cfo,
        "reference_phase_rad": reference_phase,
        "frequency_estimates_hz": frequency_estimates,
        "frames": frame_reports,
        "mean_pilot_coherence": float(np.mean(pilot_coherences)) if pilot_coherences else None,
        "geometry": geometry,
        "constellation": constellation,
        "n_frames": len(frames),
    }


def select_frame_chains(detection: dict[str, Any]) -> list[dict[str, Any]]:
    """Sélectionne des chaînes PLS non chevauchantes par programmation dynamique.

    Chaque chaîne a un poids proportionnel à son nombre de trames et à la
    qualité de son PLS.  Le chemin de poids maximal évite de conserver à la
    fois une SOF vraie et de faux candidats PLS à la même position.
    """
    candidates = list(detection.get("chain_candidates") or [])
    if not candidates:
        return [{"key": detection["best"]["key"], "frames": detection["frames"]}]
    # Dans un flux ACM, deux trames de même clé peuvent être séparées par
    # une autre géométrie.  Les candidats individuels permettent donc de
    # sélectionner ces trames, tandis que le bonus ci-dessous privilégie une
    # chaîne cohérente lorsqu'elle existe (capture mono-MODCOD).
    candidates.extend(
        {"key": item["key"], "frames": [item]}
        for item in detection.get("accepted", [])
    )
    intervals: list[dict[str, Any]] = []
    for candidate in candidates:
        frames = candidate["frames"]
        if not frames or frames[0]["geometry"].modcod == 0:
            continue
        start = int(frames[0]["start"])
        end = int(frames[-1]["start"] + frames[-1]["geometry"].frame_len)
        weight = len(frames) * 100.0 + float(sum(item["metric"] for item in frames))
        if len(frames) > 1:
            weight += 5.0 * len(frames)
        intervals.append({**candidate, "start": start, "end": end, "weight": weight})
    if not intervals:
        return [{"key": detection["best"]["key"], "frames": detection["frames"]}]
    intervals.sort(key=lambda item: (item["end"], item["start"]))
    ends = [item["end"] for item in intervals]
    import bisect
    # Index de la dernière chaîne dont la fin ne chevauche pas celle-ci.
    previous = [bisect.bisect_right(ends, item["start"]) - 1 for item in intervals]
    best_value = [0.0] * (len(intervals) + 1)
    take = [False] * (len(intervals) + 1)
    for i, item in enumerate(intervals, start=1):
        p = previous[i - 1] + 1
        without = best_value[i - 1]
        with_item = best_value[p] + float(item["weight"])
        if with_item > without:
            best_value[i] = with_item
            take[i] = True
        else:
            best_value[i] = without
    selected: list[dict[str, Any]] = []
    i = len(intervals)
    while i > 0:
        if take[i]:
            selected.append(intervals[i - 1])
            i = previous[i - 1] + 1
        else:
            i -= 1
    selected.reverse()
    return selected


def _merge_demodulation_groups(groups: list[dict[str, Any]]) -> dict[str, Any]:
    """Fusionne des résultats de chaînes de MODCOD différents."""
    results = [group["result"] for group in groups]
    first = results[0]
    sizes = [result["data"].size for result in results]
    total = sum(sizes)
    data_groups = []
    for group in groups:
        result = group["result"]
        data_groups.append({
            "key": group["key"], "geometry": group["geometry"],
            "result": result, "data": result["data"],
            "decisions_index": result["decisions_index"],
            "constellation": result["constellation"],
        })
    pilot_values = [result["mean_pilot_coherence"] for result in results if result["mean_pilot_coherence"] is not None]
    merged_frames: list[dict[str, Any]] = []
    symbol_base = 0
    for result in results:
        for frame in result["frames"]:
            adjusted = dict(frame)
            adjusted["symbol_offset"] = int(frame.get("symbol_offset", 0) or 0) + symbol_base
            adjusted["symbol_count"] = int(
                frame.get("symbol_count", frame.get("data_symbols", 0)) or 0
            )
            adjusted["dummy"] = bool(frame.get("dummy", False))
            merged_frames.append(adjusted)
        symbol_base += int(result["data"].size)
    return {
        "data": np.concatenate([result["data"] for result in results]),
        "decisions_index": np.concatenate([result["decisions_index"] for result in results]),
        "bitstream": "".join(result["bitstream"] for result in results),
        "evm_percent": float(sum(result["evm_percent"] * size for result, size in zip(results, sizes)) / max(total, 1)),
        "residual_cfo_hz": first["residual_cfo_hz"],
        "residual_cfo_by_group_hz": [result["residual_cfo_hz"] for result in results],
        "reference_phase_rad": first["reference_phase_rad"],
        "frequency_estimates_hz": [value for result in results for value in result["frequency_estimates_hz"]],
        "frames": merged_frames,
        "mean_pilot_coherence": float(np.mean(pilot_values)) if pilot_values else None,
        "geometry": first["geometry"],
        "constellation": first["constellation"],
        "n_frames": sum(result["n_frames"] for result in results),
        "data_groups": data_groups,
    }


def _global_residual_cfo(
    symbols: np.ndarray, symbol_numbers: np.ndarray,
    selected: list[dict[str, Any]], symbol_rate: float, gold_code: int,
) -> float:
    """Estime le résidu CFO sur toutes les trames d'un flux ACM/VCM."""
    scramblings: dict[tuple[int, int, int], np.ndarray] = {}
    pilot_estimates: list[float] = []
    sof_observations: list[tuple[float, float, float]] = []
    for candidate in selected:
        for item in candidate["frames"]:
            geometry: FrameGeometry = item["geometry"]
            start = int(item["start"])
            if geometry.modcod == 0 or start + geometry.frame_len > symbols.size:
                continue
            if geometry.key not in scramblings:
                scramblings[geometry.key] = gold_scrambling(gold_code, geometry.payload_len)
            observations, payload = _phase_observations(
                symbols, symbol_numbers, start, geometry, scramblings[geometry.key]
            )
            if geometry.pilots:
                estimate = _estimate_pilot_cfo(
                    observations, payload, geometry, symbol_rate
                )
                if estimate is not None and math.isfinite(estimate):
                    pilot_estimates.append(float(estimate))
            else:
                sof_observations.append(observations[0])
    if pilot_estimates:
        median = float(np.median(pilot_estimates))
        mad = float(np.median(np.abs(np.asarray(pilot_estimates) - median)))
        tolerance = max(1.0, 4.0 * mad)
        inliers = [value for value in pilot_estimates if abs(value - median) <= tolerance]
        return float(np.mean(inliers or pilot_estimates))
    if len(sof_observations) >= 2:
        sof_observations.sort(key=lambda item: item[0])
        return float(_fit_pilot_frequency(sof_observations, symbol_rate) or 0.0)
    return 0.0


def _complete_dummy_candidates(
    detection: dict[str, Any], symbols: np.ndarray,
) -> list[dict[str, Any]]:
    """Retourne les DUMMY complets détectés, y compris dans un flux mixte."""
    candidates = list(detection.get("accepted", [])) + list(detection.get("frames", []))
    by_start: dict[int, dict[str, Any]] = {}
    for item in candidates:
        geometry: FrameGeometry = item["geometry"]
        if geometry.modcod != 0:
            continue
        start = int(item["start"])
        if start + geometry.frame_len > symbols.size:
            continue
        by_start[start] = item
    return [by_start[start] for start in sorted(by_start)]


def _dummy_frame_reports(
    frames: Sequence[dict[str, Any]], symbol_numbers: np.ndarray,
) -> list[dict[str, Any]]:
    """Décrit les trames DUMMY sans leur attribuer de charge utile FEC."""
    by_start: dict[int, dict[str, Any]] = {}
    for item in frames:
        geometry: FrameGeometry = item["geometry"]
        if geometry.modcod != 0:
            continue
        start = int(item["start"])
        by_start[start] = item
    reports: list[dict[str, Any]] = []
    for start in sorted(by_start):
        item = by_start[start]
        geometry = item["geometry"]
        reports.append({
            "sof_index": start,
            "sof_symbol_number": float(symbol_numbers[start]),
            "frame_len_symbols": geometry.frame_len,
            "modcod": "DUMMY",
            "pls_key": [int(value) for value in geometry.key],
            "pls_metric": float(item.get("metric", 0.0)),
            "dummy": True,
            "data_symbols": 0,
        })
    return reports


def _dummy_only_result(
    frames: Sequence[dict[str, Any]], symbols: np.ndarray,
    symbol_numbers: np.ndarray,
) -> dict[str, Any]:
    """Résultat DUMMY avec SLOTs affichables, sans charge utile FEC.

    Les SLOTs sont démappés en QPSK **uniquement pour la visualisation**.
    Les octets produits ne sont pas une charge utile BBFRAME et ne passent pas
    par le FEC.  Le PLHEADER reste documenté dans ``frames.json`` mais n'est
    pas inclus dans les symboles/octets affichés.
    """
    by_start = {
        int(item["start"]): item for item in frames
        if item["geometry"].modcod == 0
    }
    ordered = [by_start[start] for start in sorted(by_start)]
    reports = _dummy_frame_reports(ordered, symbol_numbers)
    if not reports:
        raise ValueError("Aucune trame DUMMY complète à retourner.")

    # Les porteuses DUMMY sont affichées avec la constellation QPSK normative,
    # sans prétendre qu'il s'agit d'un décodage de données utiles.
    constellation = get_constellation(1)
    data_parts: list[np.ndarray] = []
    decision_parts: list[np.ndarray] = []
    bit_parts: list[str] = []
    byte_parts: list[bytes] = []
    symbol_offset = 0
    byte_offset = 0
    for item, report in zip(ordered, reports):
        geometry: FrameGeometry = item["geometry"]
        start = int(item["start"])
        frame = np.asarray(
            symbols[start + HEADER_LEN:start + geometry.frame_len],
            dtype=np.complex128,
        ).copy()
        if frame.size != geometry.payload_len:
            raise RuntimeError("Longueur de SLOTs DUMMY incohérente.")
        sof = np.sum(
            symbols[start:start + SOF_LEN] * np.conj(SOF_REFERENCE)
        )
        frame *= np.exp(-1j * np.angle(sof))
        rms = float(np.sqrt(np.mean(np.abs(frame) ** 2)))
        if rms > EPS:
            frame /= rms
        distances = np.abs(frame[:, None] - constellation.points[None, :]) ** 2
        decisions = np.argmin(distances, axis=1).astype(np.int64)
        bits = constellation.labels[decisions].reshape(-1)
        frame_bytes = _pack_bits(bits)
        report.update({
            "symbol_offset": symbol_offset,
            "symbol_count": int(frame.size),
            "byte_offset": byte_offset,
            "byte_count": len(frame_bytes),
            "display_modulation": "QPSK indicatif (SLOTs DUMMY)",
        })
        data_parts.append(frame)
        decision_parts.append(decisions)
        bit_parts.append(
            "".join(constellation.words[int(index)] for index in decisions)
        )
        byte_parts.append(frame_bytes)
        symbol_offset += int(frame.size)
        byte_offset += len(frame_bytes)

    first_start = int(ordered[0]["start"])
    first_sof = np.sum(
        symbols[first_start:first_start + SOF_LEN] * np.conj(SOF_REFERENCE)
    )
    return {
        "data": np.concatenate(data_parts),
        "decisions_index": np.concatenate(decision_parts),
        "bitstream": "".join(bit_parts),
        "evm_percent": None,
        "residual_cfo_hz": 0.0,
        "reference_phase_rad": float(np.angle(first_sof)),
        "frequency_estimates_hz": [],
        "frames": reports,
        "dummy_frames": reports,
        "dummy_bytes": b"".join(byte_parts),
        "mean_pilot_coherence": None,
        "geometry": frame_geometry(tuple(reports[0]["pls_key"])),
        "constellation": constellation,
        "n_frames": len(reports),
        "dummy_only": True,
        "display_scope": "36 SLOTs par PLFRAME DUMMY, PLHEADER exclu",
    }


def _build_mixed_display(
    result: dict[str, Any], dummy_result: dict[str, Any],
    fec_result: Optional[dict[str, Any]],
) -> None:
    """Ajoute des vues mixtes sans modifier les données utilisées par le FEC."""
    payload_chunks: dict[int, bytes] = {}
    if fec_result is not None:
        payload = fec_result.get("payload_bytes", b"")
        header_reports = fec_result.get("bbheader_reports", [])
        total_bytes = sum(
            int(report.get("data_field_bytes", 0) or 0)
            for report in header_reports
        )
        byte_aligned = all(
            int((report.get("bbheader") or {}).get("DFL_bits", 0)) % 8 == 0
            for report in header_reports
        )
        if total_bytes == len(payload) and byte_aligned:
            source_reports = [
                report for report in fec_result.get("frames", [])
                if report.get("valid")
            ]
            offset = 0
            for index, report in enumerate(header_reports):
                count = int(report.get("data_field_bytes", 0) or 0)
                sof_index = report.get("sof_index")
                if sof_index is None and index < len(source_reports):
                    sof_index = source_reports[index].get("sof_index")
                if sof_index is not None and count:
                    payload_chunks[int(sof_index)] = payload[offset:offset + count]
                offset += count

    entries: list[dict[str, Any]] = []
    symbol_cursor = 0
    for frame in result.get("frames", []):
        start = int(frame["sof_index"])
        if "symbol_offset" in frame:
            symbol_start = int(frame.get("symbol_offset", 0) or 0)
        else:
            symbol_start = symbol_cursor
        symbol_count = int(
            frame.get("symbol_count", frame.get("data_symbols", 0)) or 0
        )
        symbol_chunk = result["data"][symbol_start:symbol_start + symbol_count]
        entries.append({
            "sof_index": start,
            "frame_index": frame.get("frame_index", len(entries)),
            "modcod": frame.get("modcod"),
            "dummy": False,
            "symbols": symbol_chunk,
            "bytes": payload_chunks.get(start, b""),
        })
        symbol_cursor = symbol_start + symbol_count

    dummy_bytes = dummy_result.get("dummy_bytes", b"")
    for frame in dummy_result.get("frames", []):
        start = int(frame["sof_index"])
        symbol_start = int(frame.get("symbol_offset", 0) or 0)
        symbol_count = int(frame.get("symbol_count", 0) or 0)
        byte_start = int(frame.get("byte_offset", 0) or 0)
        byte_count = int(frame.get("byte_count", 0) or 0)
        entries.append({
            "sof_index": start,
            "frame_index": frame.get("frame_index", len(entries)),
            "modcod": "DUMMY",
            "dummy": True,
            "symbols": dummy_result["data"][
                symbol_start:symbol_start + symbol_count
            ],
            "bytes": dummy_bytes[byte_start:byte_start + byte_count],
        })

    entries.sort(key=lambda entry: (entry["sof_index"], bool(entry["dummy"])))
    symbol_parts: list[np.ndarray] = []
    byte_parts: list[bytes] = []
    display_frames: list[dict[str, Any]] = []
    symbol_base = 0
    byte_base = 0
    for entry in entries:
        symbols = entry["symbols"]
        bytes_ = entry["bytes"]
        display_frames.append({
            "sof_index": entry["sof_index"],
            "frame_index": entry.get("frame_index", len(display_frames)),
            "modcod": entry.get("modcod"),
            "dummy": bool(entry["dummy"]),
            "symbol_offset": symbol_base,
            "symbol_count": int(symbols.size),
            "byte_offset": byte_base,
            "byte_count": len(bytes_),
        })
        if symbols.size:
            symbol_parts.append(symbols)
        if bytes_:
            byte_parts.append(bytes_)
        symbol_base += int(symbols.size)
        byte_base += len(bytes_)

    result["display_symbols"] = (
        np.concatenate(symbol_parts) if symbol_parts
        else np.asarray([], dtype=np.complex128)
    )
    result["display_bytes"] = b"".join(byte_parts)
    result["display_frames"] = display_frames
    result["display_dummy_frames"] = sum(
        bool(frame["dummy"]) for frame in display_frames
    )


def synchronize_detection(
    symbols: np.ndarray, symbol_numbers: np.ndarray, detection: dict[str, Any],
    symbol_rate: float, gold_code: int = 0,
) -> dict[str, Any]:
    """Synchronise chaque chaîne sélectionnée avec sa propre géométrie PLS."""
    selected = select_frame_chains(detection)
    working_symbols = symbols
    global_residual = 0.0
    if len(selected) > 1:
        # Les trames ACM peuvent être isolées dans leur propre chaîne PLS.
        # Estimer le CFO sur toutes les SOF/pilotes évite de perdre cette
        # information lorsque chaque groupe ne contient qu'une trame.
        global_residual = _global_residual_cfo(
            symbols, symbol_numbers, selected, symbol_rate, gold_code
        )
        if math.isfinite(global_residual) and abs(global_residual) > 1.0e-12:
            working_symbols = _derotate_symbols(
                symbols, symbol_numbers, symbol_rate, global_residual
            )
    groups: list[dict[str, Any]] = []
    dummy_frames: list[dict[str, Any]] = []
    for candidate in selected:
        # Une capture peut se terminer au milieu d'une PLFRAME.  Ne pas
        # laisser une seule trame tronquée faire échouer toutes les trames
        # complètes déjà détectées.
        frames = [
            item for item in candidate["frames"]
            if item["start"] + item["geometry"].frame_len <= symbols.size
        ]
        if not frames:
            continue
        geometry: FrameGeometry = frames[0]["geometry"]
        if geometry.modcod == 0:
            dummy_frames.extend(frames)
            continue
        sub_detection = {"best": frames[0], "frames": frames}
        scrambling = gold_scrambling(gold_code, geometry.payload_len)
        result = synchronize_and_demap(
            working_symbols, symbol_numbers, sub_detection, scrambling, symbol_rate
        )
        groups.append({"key": geometry.key, "geometry": geometry, "result": result})
    if groups:
        # Les DUMMY ne font pas partie des chaînes FEC, mais doivent rester
        # visibles dans un flux mixte.  Les candidats acceptés sont donc
        # repris indépendamment de la sélection des trames utiles.
        dummy_frames = _complete_dummy_candidates(detection, symbols)
    if not groups:
        if dummy_frames:
            result = _dummy_only_result(dummy_frames, working_symbols, symbol_numbers)
            result["selected_chains"] = [
                {"key": [0, 0, 0], "n_frames": result["n_frames"]}
            ]
            result["global_residual_cfo_hz"] = global_residual
            return result
        raise RuntimeError("Aucune chaîne de données exploitable après sélection PLS.")
    if len(groups) == 1:
        result = groups[0]["result"]
        result["selected_chains"] = [{"key": group["key"], "n_frames": group["result"]["n_frames"]} for group in groups]
        result["global_residual_cfo_hz"] = global_residual
        if dummy_frames:
            result["dummy_display"] = _dummy_only_result(
                dummy_frames, working_symbols, symbol_numbers
            )
        return result
    merged = _merge_demodulation_groups(groups)
    merged["global_residual_cfo_hz"] = global_residual
    if dummy_frames:
        merged["dummy_display"] = _dummy_only_result(
            dummy_frames, working_symbols, symbol_numbers
        )
    return merged


# ---------------------------------------------------------------------------
# Décodage FEC DVB-S2 avec AFF3CT
# ---------------------------------------------------------------------------


def _fec_parameters(geometry: FrameGeometry) -> dict[str, int]:
    """Paramètres LDPC/BCH de tous les MODCOD et formats normal/court."""
    if geometry.modcod == 0:
        raise ValueError("Une trame DUMMY ne contient pas de FECFRAME à décoder.")
    return get_fec(geometry.modcod, geometry.short).public()


def _deinterleave(values: np.ndarray, modcod: int | FrameGeometry, short: bool = False) -> np.ndarray:
    """Inverse l'entrelaceur de la modulation détectée."""
    if isinstance(modcod, FrameGeometry):
        short = modcod.short
        modcod = modcod.modcod
    return deinterleave_bits(values, int(modcod), bool(short))


def _deinterleave_8psk(
    values: np.ndarray, modcod: int = 14, short: bool = False,
) -> np.ndarray:
    """Compatibilité : entrelaceur générique, 8PSK 3/4 par défaut."""
    return _deinterleave(values, modcod, short)


def _demap_soft(
    data: np.ndarray, modcod: int | FrameGeometry = 14,
    llr_scale: float = 8.0, llr_clip: float = 20.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Démappe QPSK/8PSK/16APSK/32APSK et calcule des LLR max-log.

    Le signe des LLR est positif pour le bit 0, comme attendu par les
    décodeurs AFF3CT du script.
    """
    if llr_scale <= 0.0 or llr_clip <= 0.0:
        raise ValueError("L'échelle et la limitation des LLR doivent être positives.")
    if isinstance(modcod, FrameGeometry):
        modcod = modcod.modcod
    constellation = get_constellation(int(modcod))
    points = constellation.points
    labels = constellation.labels
    width = constellation.bits_per_symbol
    data = np.asarray(data, dtype=np.complex128).reshape(-1)
    decisions = np.empty(data.size, dtype=np.int64)
    bits = np.empty((data.size, width), dtype=np.uint8)
    llr = np.empty((data.size, width), dtype=np.float32)
    block = 32768
    for begin in range(0, data.size, block):
        end = min(data.size, begin + block)
        distances = np.abs(data[begin:end, None] - points[None, :]) ** 2
        index = np.argmin(distances, axis=1)
        decisions[begin:end] = index
        bits[begin:end] = labels[index]
        llr_block = np.empty((end - begin, width), dtype=np.float32)
        for bit in range(width):
            zero = labels[:, bit] == 0
            d_zero = np.min(distances[:, zero], axis=1)
            d_one = np.min(distances[:, ~zero], axis=1)
            llr_block[:, bit] = (d_one - d_zero) * llr_scale
        llr[begin:end] = np.clip(llr_block, -llr_clip, llr_clip)
    return decisions, bits, llr


def _demap_8psk_soft(
    data: np.ndarray, llr_scale: float = 8.0, llr_clip: float = 20.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compatibilité avec l'ancien point d'entrée 8PSK."""
    return _demap_soft(data, 14, llr_scale=llr_scale, llr_clip=llr_clip)


def _as_spu_llr(values: np.ndarray, spu: Any) -> Any:
    """Convertit un vecteur numpy en socket StreamPU d'une trame."""
    array = np.asarray(values, dtype=np.float32).reshape(1, -1)
    return spu.array(array, dtype=spu.float32)


def _decode_siho(decoder: Any, llr: np.ndarray, spu: Any) -> tuple[bool, np.ndarray]:
    """Exécute un décodeur AFF3CT et retourne (mot de code valide, bits)."""
    cwd, decoded = decoder.decode_siho(_as_spu_llr(llr, spu))
    status = np.asarray(cwd.numpy).reshape(-1)
    if status.size != 1:
        raise RuntimeError("Statut AFF3CT inattendu pour une trame.")
    bits = np.asarray(decoded.numpy[0], dtype=np.uint8).copy()
    return bool(status[0]), bits


def _pack_bits(bits: np.ndarray) -> bytes:
    """Packe des bits MSB d'abord, avec un éventuel remplissage à zéro."""
    bits = np.asarray(bits, dtype=np.uint8).reshape(-1)
    if bits.size % 8:
        bits = np.pad(bits, (0, 8 - bits.size % 8))
    return np.packbits(bits, bitorder="big").tobytes()


_PRBS_CACHE: Optional[np.ndarray] = None


def bb_prbs_sequence(length: int) -> np.ndarray:
    """Séquence PRBS 1 + X^14 + X^15, initialisée à chaque BBFRAME.

    C'est l'implémentation de la figure 5 de la norme, avec le registre
    initial 0x4A80.  La même séquence est réutilisée pour chaque BBFRAME.
    """
    global _PRBS_CACHE
    length = int(length)
    if length < 0:
        raise ValueError("Longueur PRBS négative.")
    if _PRBS_CACHE is None or _PRBS_CACHE.size < length:
        size = max(length, 65535)
        sequence = np.empty(size, dtype=np.uint8)
        sr = 0x4A80
        for i in range(size):
            bit = (sr ^ (sr >> 1)) & 1
            sequence[i] = bit
            sr >>= 1
            if bit:
                sr |= 0x4000
        _PRBS_CACHE = sequence
    return _PRBS_CACHE[:length]


def bb_descramble(bits: np.ndarray) -> np.ndarray:
    """Désrandomise un BBFRAME (l'opération PRBS est son propre inverse)."""
    bits = np.asarray(bits, dtype=np.uint8).reshape(-1)
    return bits ^ bb_prbs_sequence(bits.size)


def crc8_dvbs2(data: bytes) -> int:
    """CRC-8 du BBHEADER DVB-S2 (convention de la norme, constante 0xD5)."""
    crc = 0
    for byte in data:
        crc ^= int(byte)
        for _ in range(8):
            crc = ((crc << 1) ^ 0xD5) & 0xFF if crc & 0x80 else (crc << 1) & 0xFF
    return crc


def parse_bbheader(raw: bytes) -> dict[str, Any]:
    """Analyse les dix octets d'un BBHEADER désrandomisé."""
    if len(raw) < 10:
        raise ValueError("BBHEADER trop court.")
    header = raw[:10]
    matype1, matype2 = header[0], header[1]
    upl = int.from_bytes(header[2:4], "big")
    dfl = int.from_bytes(header[4:6], "big")
    calculated_crc = crc8_dvbs2(header[:9])
    return {
        "MATYPE1": matype1,
        "MATYPE2": matype2,
        "TS_GS": (matype1 >> 6) & 0x03,
        "SIS_MIS": (matype1 >> 5) & 0x01,
        "CCM_ACM": (matype1 >> 4) & 0x01,
        "ISSYI": (matype1 >> 3) & 0x01,
        "NPD": (matype1 >> 2) & 0x01,
        "rolloff": (matype1 & 0x03),
        "UPL_bits": upl,
        "DFL_bits": dfl,
        "SYNC": header[6],
        "SYNCD_bits": int.from_bytes(header[7:9], "big"),
        "CRC8": header[9],
        "CRC8_calculated": calculated_crc,
        "crc_valid": header[9] == calculated_crc,
    }


def _extract_ts_packets(data: bytes, sync: int = 0x47, packet_len: int = 188) -> bytes:
    """Extrait des paquets TS lorsque le flux est clairement packetisé.

    Les flux génériques continus ne sont pas forcés dans du MPEG-TS.  On
    recherche un alignement dont tous les octets de synchronisation valent
    0x47 ; à défaut, la charge utile reste disponible dans ``payload.bin``.
    """
    if sync != 0x47 or len(data) < packet_len:
        return b""
    for offset in range(min(packet_len, len(data) - packet_len + 1)):
        positions = list(range(offset, len(data), packet_len))
        if positions and all(data[pos] == sync for pos in positions):
            end = offset + ((len(data) - offset) // packet_len) * packet_len
            return data[offset:end]
    return b""


def postprocess_bbframes(fec_result: dict[str, Any]) -> dict[str, Any]:
    """Désrandomise les BBFRAME, contrôle les en-têtes et extrait les octets."""
    clear_frames: list[np.ndarray] = []
    payload_bit_parts: list[np.ndarray] = []
    ts_parts: list[bytes] = []
    reports: list[dict[str, Any]] = []
    valid_source_reports = [
        report for report in fec_result.get("frames", [])
        if report.get("valid")
    ]
    for index, randomized in enumerate(fec_result.get("bbframes", [])):
        source = (
            valid_source_reports[index]
            if index < len(valid_source_reports) else {}
        )
        clear = bb_descramble(randomized)
        raw = _pack_bits(clear)
        header = parse_bbheader(raw)
        dfl = int(header["DFL_bits"])
        data = b""
        data_field_bits = 0
        if dfl < 0 or 80 + dfl > clear.size:
            header["data_field_valid"] = False
        else:
            header["data_field_valid"] = True
            field_bits = clear[80:80 + dfl]
            data_field_bits = int(field_bits.size)
            payload_bit_parts.append(field_bits)
            # Le TS ne peut être aligné octet par octet que si DFL est
            # multiple de huit.  Les bits sont de toute façon conservés dans
            # le flux payload continu ci-dessous.
            data = _pack_bits(field_bits)
            if dfl % 8 == 0:
                ts_parts.append(_extract_ts_packets(data, int(header["SYNC"])))
        reports.append({
            "frame_index": index,
            "source_frame_index": source.get("frame_index", index),
            "sof_index": source.get("sof_index"),
            "bbheader": header,
            "data_field_bits": data_field_bits,
            "data_field_bytes": len(data),
            "padding_bits": int(clear.size - 80 - max(dfl, 0)),
        })
        clear_frames.append(clear)
    payload_bits = (
        np.concatenate(payload_bit_parts) if payload_bit_parts
        else np.asarray([], dtype=np.uint8)
    )
    result = dict(fec_result)
    result["bbframes_clear"] = clear_frames
    result["bbheader_reports"] = reports
    # Ne pas insérer de bits de remplissage entre deux DATA FIELD dont DFL
    # n'est pas un multiple de huit.
    result["payload_bytes"] = _pack_bits(payload_bits)
    result["transport_stream_bytes"] = b"".join(ts_parts)
    result["postprocess"] = {
        "prbs": "1 + X^14 + X^15, init 0x4A80, réinitialisation par BBFRAME",
        "crc_valid_frames": sum(bool(item["bbheader"]["crc_valid"]) for item in reports),
        "frames": len(reports),
        "payload_bytes": len(result["payload_bytes"]),
        "transport_stream_bytes": len(result["transport_stream_bytes"]),
        "note": "payload.bin contient les DATA FIELD ; le TS n'est extrait que si la synchronisation 0x47 est cohérente.",
    }
    return result


# Polynômes primitifs des tables 6a/6b d'ETSI EN 302 307-1.  AFF3CT
# utilise par défaut un autre polynôme primitif : sans ce paramètre, son
# codeur/décodeur BCH ne correspond pas aux codes DVB-S2.
_BCH_PRIMITIVE_POLYNOMIALS = {
    # Table 6b : g1(x) = 1 + x + x^3 + x^5 + x^14.
    True: (1, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1),
    # Table 6a : g1(x) = 1 + x^2 + x^3 + x^5 + x^16.
    False: (1, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1),
}


@lru_cache(maxsize=None)
def _bch_polynomial_generator(field_n: int, t: int, short: bool) -> Any:
    """Construit une fois le générateur BCH normatif par configuration.

    Le générateur est utilisé en lecture seule par les décodeurs Python et
    AFF3CT ; le cache évite de refaire le calcul coûteux pour chaque trame.
    """
    import aff3ct as af
    primitive = list(_BCH_PRIMITIVE_POLYNOMIALS[bool(short)])
    return af.tools.BCH_polynomial_generator(field_n, t, primitive)


class _BCHPythonDecoder:
    """Décodeur BCH Berlekamp–Massey/Chien avec les tables GF normatives.

    Le décodeur STD d'AFF3CT alloue des tampons en O((2^m)^2). Ce repli
    évite cette allocation quadratique pour les grands codes DVB-S2.
    """

    def __init__(self, gf: Any, K: int, N: int, t: int):
        self.gf = gf
        self.K = int(K)
        self.N = int(N)
        self.t = int(t)
        self.field_n = int(gf.N)
        self.alpha = np.asarray(gf.alpha_to, dtype=np.int32)
        self.index = np.asarray(gf.index_of, dtype=np.int32)
        positions = np.arange(self.N, dtype=np.int64)
        self.syndrome_tables = np.empty((2 * self.t, self.N), dtype=np.int32)
        for i in range(1, 2 * self.t + 1):
            self.syndrome_tables[i - 1] = self.alpha[(i * positions) % self.field_n]
        field_positions = np.arange(self.field_n, dtype=np.int64)
        self.chien_logs = np.asarray([
            (k * field_positions) % self.field_n for k in range(1, self.t + 1)
        ], dtype=np.int32)

    def _mul(self, a: int, b: int) -> int:
        if a == 0 or b == 0:
            return 0
        return int(self.alpha[(int(self.index[a]) + int(self.index[b])) % self.field_n])

    def _inv(self, a: int) -> int:
        return int(self.alpha[(-int(self.index[a])) % self.field_n])

    def _syndromes(self, bits: np.ndarray) -> np.ndarray:
        selected = self.syndrome_tables[:, bits.astype(bool)]
        if selected.shape[1] == 0:
            return np.zeros(2 * self.t, dtype=np.int32)
        return np.bitwise_xor.reduce(selected, axis=1)

    def decode(self, llr: np.ndarray) -> tuple[bool, np.ndarray]:
        """Retourne (mot de code valide, message du degré faible au fort)."""
        hard = (np.asarray(llr).reshape(-1) < 0).astype(np.uint8)
        synd = self._syndromes(hard)
        if not np.any(synd):
            return True, hard[self.N - self.K:].copy()
        S = [int(value) for value in synd]
        size = 2 * self.t + 1
        C = [0] * size
        B = [0] * size
        C[0] = B[0] = 1
        L = 0
        shift = 1
        b = 1
        # Berlekamp–Massey sur les 2t syndromes S1,...,S2t.
        for n in range(2 * self.t):
            discrepancy = S[n]
            for i in range(1, L + 1):
                discrepancy ^= self._mul(C[i], S[n - i])
            if discrepancy == 0:
                shift += 1
                continue
            previous = C.copy()
            scale = self._mul(discrepancy, self._inv(b))
            for j in range(0, size - shift):
                if B[j]:
                    C[j + shift] ^= self._mul(scale, B[j])
            if 2 * L <= n:
                L = n + 1 - L
                B = previous
                b = discrepancy
                shift = 1
            else:
                shift += 1
        if L < 1 or L > self.t:
            return False, hard[self.N - self.K:].copy()
        # Recherche de Chien : une racine alpha^i correspond à une erreur en -i.
        evaluation = np.ones(self.field_n, dtype=np.int32)  # C[0] = 1
        for k in range(1, L + 1):
            coefficient = C[k]
            if coefficient == 0:
                continue
            logs = self.chien_logs[k - 1]
            if coefficient == 1:
                term = self.alpha[logs]
            else:
                term = self.alpha[(int(self.index[coefficient]) + logs) % self.field_n]
            evaluation ^= term
        roots = np.flatnonzero(evaluation == 0)
        positions = (-roots) % self.field_n
        positions = positions[positions < self.N]
        if positions.size != L:
            return False, hard[self.N - self.K:].copy()
        hard[positions] ^= 1
        valid = not np.any(self._syndromes(hard))
        return bool(valid), hard[self.N - self.K:].copy()


def decode_fec_frames(
    result: dict[str, Any], iterations: int = 50,
    llr_scale: float = 8.0, llr_clip: float = 20.0, bch_backend: str = "auto",
) -> dict[str, Any]:
    """Désentrelace, calcule les LLR puis décode LDPC et BCH.

    LDPC utilise AFF3CT. Le BCH utilise AFF3CT ou le repli Python sélectionné
    par ``bch_backend`` pour éviter l'allocation quadratique du décodeur STD
    sur les grands corps GF. Les BBFRAME retournés sont encore randomisés par
    le PRBS DVB-S2 ; `postprocess_bbframes` effectue ensuite la
    désrandomisation, le contrôle BBHEADER et l'extraction conservative du TS.
    """
    if iterations < 1:
        raise ValueError("Le nombre d'itérations LDPC doit être positif.")
    if "data_groups" in result:
        return _decode_mixed_fec_frames(
            result, iterations=iterations, llr_scale=llr_scale,
            llr_clip=llr_clip, bch_backend=bch_backend,
        )
    try:
        import aff3ct as af
        import streampu as spu
    except ImportError as error:
        raise RuntimeError(
            "Le décodage FEC nécessite les bindings Python AFF3CT et StreamPU. "
            "Installez-les dans l'environnement Python ou utilisez --no-fec."
        ) from error

    geometry: FrameGeometry = result["geometry"]
    params = _fec_parameters(geometry)
    n_frames = int(result["n_frames"])
    expected_size = n_frames * geometry.data_count
    if result["data"].size != expected_size:
        raise RuntimeError("Les symboles de données ne correspondent pas aux trames FEC.")

    # Le codec DVBS2 construit lui-même H et donne les positions systématiques.
    # Il évite de dépendre d'un fichier AList externe au paquet Python.
    ldpc_codec = af.codec.ldpc(
        params["K_ldpc"], params["N_ldpc"],
        enc_type="LDPC_DVBS2",
        dec_type="BP_HORIZONTAL_LAYERED",
        dec_implem="NMS",
        dec_n_ite=iterations,
        B=spu.int32,
        Q=spu.float32,
    )
    # Le BCH DVB-S2 est raccourci depuis le code complet de longueur 2^m-1.
    # On décode donc ce code complet en ajoutant des zéros de poids fort.
    # Cela évite aussi les longueurs raccourcies dans la finalisation du
    # binding Python et conserve les paramètres GF(2^16)/GF(2^14) de la norme.
    # Tables 6a/6b : les codes normaux utilisent GF(2^16), les codes
    # courts GF(2^14), y compris lorsque Nbch est fortement raccourci.
    field_n = 16383 if geometry.short else 65535
    bch_redundancy = params["N_bch"] - params["K_bch"]
    full_k = field_n - bch_redundancy
    params["BCH_full_N"] = field_n
    params["BCH_full_K"] = full_k
    params["BCH_shortening"] = field_n - params["N_bch"]
    if bch_backend not in ("auto", "aff3ct", "python"):
        raise ValueError("Backend BCH inconnu : auto, aff3ct ou python.")
    selected_bch_backend = (
        "python" if bch_backend == "auto" and field_n > 1023
        else "aff3ct" if bch_backend == "auto"
        else bch_backend
    )
    # Le polynôme primitif est celui de la table ETSI 6a/6b.  La valeur par
    # défaut d'AFF3CT est différente et produit un autre code BCH, même si
    # les tailles (N, K, t) sont identiques.
    bch_gf = _bch_polynomial_generator(field_n, params["BCH_t"], geometry.short)
    bch_python_decoder = None
    if selected_bch_backend == "aff3ct":
        # Le factory de haut niveau n'expose pas l'argument GF.  Le builder
        # bas niveau permet de fournir explicitement le générateur normatif.
        bch_decoder = af.dec.bch(
            full_k, field_n,
            GF=bch_gf,
            type="ALGEBRAIC",
            implem="STD",
            t=params["BCH_t"],
            B=spu.int32,
            Q=spu.float32,
        )
        if bch_decoder is None:
            raise RuntimeError("AFF3CT n'a pas construit le décodeur BCH demandé.")
    else:
        bch_decoder = None
        bch_python_decoder = _BCHPythonDecoder(
            bch_gf, params["K_bch"], params["N_bch"], params["BCH_t"]
        )
    ldpc_decoder = ldpc_codec.decoder_siho
    if ldpc_decoder is None:
        raise RuntimeError("AFF3CT n'a pas construit le décodeur LDPC demandé.")
    expected_info_pos = np.arange(params["K_ldpc"], dtype=np.uint32)
    if not np.array_equal(np.asarray(ldpc_codec.info_bits_pos), expected_info_pos):
        raise RuntimeError("Positions des bits d'information LDPC DVB-S2 inattendues.")

    reports: list[dict[str, Any]] = []
    valid_bbframes: list[np.ndarray] = []
    offset = 0
    for frame_index in range(n_frames):
        count = geometry.data_count
        frame_data = result["data"][offset:offset + count]
        frame_decisions = result["decisions_index"][offset:offset + count]
        decisions, tx_bits, tx_llr = _demap_soft(
            frame_data, geometry, llr_scale=llr_scale, llr_clip=llr_clip
        )
        if not np.array_equal(decisions, frame_decisions):
            raise RuntimeError("Démappage incohérent pendant le calcul des LLR.")
        cw_bits = _deinterleave(tx_bits, geometry)
        cw_llr = _deinterleave(tx_llr, geometry)
        if cw_bits.size != params["N_ldpc"] or cw_llr.size != params["N_ldpc"]:
            raise RuntimeError("Longueur FECFRAME incohérente après désentrelacement.")

        ldpc_ok, ldpc_info = _decode_siho(ldpc_decoder, cw_llr, spu)
        if ldpc_info.size != params["K_ldpc"]:
            raise RuntimeError("Sortie LDPC AFF3CT de taille inattendue.")

        # Le BCH doit décoder la sortie du LDPC, pas les LLR du canal
        # d'origine : sinon les erreurs corrigées par le LDPC restent présentes
        # dans le mot BCH et font échouer la concaténation dès que le canal est
        # bruité.  AFF3CT renvoie ici les décisions dures systématiques du
        # LDPC ; on leur donne le signe corrigé en conservant la magnitude des
        # LLR canal.  DVB-S2 et AFF3CT ordenent ensuite les bits en sens
        # opposé, d'où l'inversion finale.
        ldpc_systematic_llr = (
            np.abs(cw_llr[:params["K_ldpc"]])
            * np.where(ldpc_info != 0, -1.0, 1.0)
        ).astype(np.float32)
        bch_llr_aff3ct = ldpc_systematic_llr[::-1]
        if bch_decoder is not None:
            bch_llr_full = np.full(params["BCH_full_N"], llr_clip, dtype=np.float32)
            bch_llr_full[:params["N_bch"]] = bch_llr_aff3ct
            bch_ok, bch_full_info = _decode_siho(bch_decoder, bch_llr_full, spu)
            if bch_full_info.size != params["BCH_full_K"]:
                raise RuntimeError("Sortie BCH AFF3CT de taille inattendue.")
            # Les K_bch premiers bits d'information du code complet sont le
            # message raccourci, du degré faible au degré fort.
            bch_info_aff3ct = bch_full_info[:params["K_bch"]]
        else:
            bch_ok, bch_info_aff3ct = bch_python_decoder.decode(bch_llr_aff3ct)
            if bch_info_aff3ct.size != params["K_bch"]:
                raise RuntimeError("Sortie BCH Python de taille inattendue.")
        bbframe = bch_info_aff3ct[::-1].copy()

        hard_bch_aff3ct = cw_bits[:params["K_ldpc"]][::-1]
        input_message_aff3ct = hard_bch_aff3ct[
            params["N_bch"] - params["K_bch"]:params["N_bch"]
        ]
        valid = bool(ldpc_ok and bch_ok)
        report = {
            "frame_index": frame_index,
            "sof_index": result["frames"][frame_index]["sof_index"],
            "ldpc_valid": bool(ldpc_ok),
            "bch_valid": bool(bch_ok),
            "valid": valid,
            "ldpc_systematic_corrections": int(np.count_nonzero(
                ldpc_info != cw_bits[:params["K_ldpc"]]
            )),
            "bch_message_corrections": int(np.count_nonzero(
                bch_info_aff3ct != input_message_aff3ct
            )),
            "bbframe_bits": int(bbframe.size),
        }
        reports.append(report)
        if valid:
            valid_bbframes.append(bbframe)
        offset += count

    metadata = {
        "library": "AFF3CT / pyAFF3CT",
        "version": getattr(af, "__version__", "unknown"),
        "modcod": geometry.name,
        "parameters": params,
        "ldpc_decoder": "BP_HORIZONTAL_LAYERED/NMS",
        "ldpc_iterations": int(iterations),
        "bch_backend": selected_bch_backend,
        "bch_decoder": (
            "ALGEBRAIC/STD" if selected_bch_backend == "aff3ct"
            else "Berlekamp-Massey/Chien (tables GF AFF3CT)"
        ),
        "llr": {
            "type": f"max-log {geometry.name.split(' ', 1)[0]}, positif pour bit 0",
            "scale": float(llr_scale),
            "clip": float(llr_clip),
        },
        "n_frames": n_frames,
        "ldpc_valid_frames": sum(report["ldpc_valid"] for report in reports),
        "bch_valid_frames": sum(report["bch_valid"] for report in reports),
        "valid_frames": len(valid_bbframes),
        "note": "BBFRAME encore randomisés ; postprocess_bbframes appliqué ensuite.",
    }
    return {"metadata": metadata, "frames": reports, "bbframes": valid_bbframes}


def _decode_mixed_fec_frames(
    result: dict[str, Any], iterations: int, llr_scale: float,
    llr_clip: float, bch_backend: str,
) -> dict[str, Any]:
    """Décode une fois par géométrie FEC et restaure l'ordre des trames.

    Les DUMMY peuvent isoler deux trames de même MODCOD dans ``data_groups``.
    On concatène donc les résultats compatibles pour réutiliser leurs codecs
    LDPC/BCH, puis on replace les rapports et les BBFRAME valides selon leur
    position d'origine.  ``data_groups`` reste inchangé pour l'affichage.
    """
    original_groups = result["data_groups"]
    if not original_groups:
        raise ValueError("Aucun groupe de données à décoder.")

    # La clé est exactement celle utilisée par la géométrie PLS.  La liste
    # des entrées conserve la correspondance avec les groupes d'origine.
    grouped: dict[tuple[int, int, int], dict[str, Any]] = {}
    global_index = 0
    for original_group_index, group in enumerate(original_groups):
        geometry: FrameGeometry = group["geometry"]
        key = geometry.key
        if key not in grouped:
            grouped[key] = {
                "geometry": geometry, "groups": [], "entries": [],
            }
        info = grouped[key]
        info["groups"].append((original_group_index, group))
        group_result = group["result"]
        for local_frame_index in range(int(group_result["n_frames"])):
            info["entries"].append(
                (original_group_index, local_frame_index, global_index)
            )
            global_index += 1

    decoded_groups: list[dict[str, Any]] = []
    reports_by_index: dict[int, dict[str, Any]] = {}
    ordered_bbframes: list[tuple[int, np.ndarray]] = []
    for info in grouped.values():
        geometry: FrameGeometry = info["geometry"]
        parts = info["groups"]
        first_result = parts[0][1]["result"]
        combined = dict(first_result)
        combined.pop("data_groups", None)
        combined["data"] = np.concatenate(
            [group["result"]["data"] for _, group in parts]
        )
        combined["decisions_index"] = np.concatenate(
            [group["result"]["decisions_index"] for _, group in parts]
        )
        combined["frames"] = [
            frame
            for _, group in parts
            for frame in group["result"]["frames"]
        ]
        combined["n_frames"] = len(combined["frames"])

        decoded = decode_fec_frames(
            combined, iterations=iterations, llr_scale=llr_scale,
            llr_clip=llr_clip, bch_backend=bch_backend,
        )
        decoded_groups.append(decoded)
        entries = info["entries"]
        if len(entries) != len(decoded["frames"]):
            raise RuntimeError("Correspondance des trames FEC inattendue.")
        valid_index = 0
        for local_index, report in enumerate(decoded["frames"]):
            original_group_index, original_frame_index, order = entries[local_index]
            # Conserver la convention historique (group_index, frame_index)
            # tout en restaurant l'ordre global des rapports.
            report["group_index"] = original_group_index
            report["frame_index"] = original_frame_index
            report["modcod"] = geometry.name
            reports_by_index[order] = report
            if report["valid"]:
                if valid_index >= len(decoded["bbframes"]):
                    raise RuntimeError("BBFRAME valide manquant après décodage.")
                ordered_bbframes.append(
                    (order, decoded["bbframes"][valid_index])
                )
                valid_index += 1
        if valid_index != len(decoded["bbframes"]):
            raise RuntimeError("BBFRAME invalide ou rapport FEC incohérent.")

    reports = [reports_by_index[index] for index in range(global_index)]
    bbframes = [frame for _, frame in sorted(ordered_bbframes, key=lambda item: item[0])]
    first = decoded_groups[0]["metadata"]
    metadata = dict(first)
    metadata.update({
        "modcod": (
            first["modcod"] if len(decoded_groups) == 1
            else "mixed (plusieurs MODCOD)"
        ),
        "parameters": {"groups": [item["metadata"]["parameters"] for item in decoded_groups]},
        "groups": [item["metadata"] for item in decoded_groups],
        "llr": {"type": "max-log par groupe de MODCOD", "scale": float(llr_scale), "clip": float(llr_clip)},
        "n_frames": global_index,
        "ldpc_valid_frames": sum(item["metadata"]["ldpc_valid_frames"] for item in decoded_groups),
        "bch_valid_frames": sum(item["metadata"]["bch_valid_frames"] for item in decoded_groups),
        "valid_frames": len(bbframes),
        "note": "BBFRAME randomisés ; désrandomisation PRBS et BBHEADER traités ensuite.",
    })
    return {"metadata": metadata, "frames": reports, "bbframes": bbframes}


# ---------------------------------------------------------------------------
# Sorties et interface en ligne de commande
# ---------------------------------------------------------------------------


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value


_BYTE_TO_BINARY = tuple(f"{value:08b}" for value in range(256))


def _bits_to_text(bits: np.ndarray) -> str:
    """Convertit des bits en texte sans conversion Python bit par bit."""
    array = np.asarray(bits, dtype=np.uint8).reshape(-1)
    if array.size % 8 == 0:
        packed = np.packbits(array, bitorder="big")
        return "".join(_BYTE_TO_BINARY[int(value)] for value in packed)
    return "".join("01"[int(bit)] for bit in array)


def _write_symbol_words(handle: Any, constellation: Any, indices: Any) -> None:
    """Écrit les mots de constellation par blocs, avec un lookup immuable."""
    words = constellation.words
    block_size = 8192
    for begin in range(0, len(indices), block_size):
        block = indices[begin:begin + block_size]
        handle.write("\n".join(words[int(index)] for index in block))
        handle.write("\n")


def _write_wrapped_text(handle: Any, text: str, width: int = 120) -> None:
    """Écrit du texte wrapé par blocs sans changer les sauts de ligne."""
    block_size = width * 1024
    for begin in range(0, len(text), block_size):
        block = text[begin:begin + block_size]
        handle.write("\n".join(
            block[offset:offset + width]
            for offset in range(0, len(block), width)
        ))
        handle.write("\n")


def write_outputs(
    outdir: Path, result: dict[str, Any], metadata: dict[str, Any],
    make_plot: bool = False, fec_result: Optional[dict[str, Any]] = None,
    write_text_outputs: bool = True,
) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    data = np.asarray(result["data"], dtype="<c8")
    dummy_only = bool(result.get("dummy_only"))
    constellation = result.get("constellation")
    if constellation is None and not dummy_only:
        constellation = get_constellation(result["geometry"].modcod)
    data.tofile(outdir / "data_symbols.iq")
    if write_text_outputs:
        with (outdir / "data_bits.txt").open("w", encoding="utf-8") as handle:
            groups = result.get("data_groups")
            if dummy_only:
                handle.write(
                    "# SLOTs DUMMY affichés en QPSK indicatif, PLHEADER exclu ; "
                    "ce ne sont pas des données FEC\n"
                )
                _write_symbol_words(handle, constellation, result["decisions_index"])
            elif groups:
                handle.write("# bits DVB-S2, un groupe par chaîne de MODCOD, MSB d'abord\n")
                for group in groups:
                    group_constellation = group["constellation"]
                    handle.write(f"# {group_constellation.name} / {group['geometry'].name}\n")
                    _write_symbol_words(
                        handle, group_constellation, group["decisions_index"]
                    )
            else:
                handle.write(
                    f"# bits {constellation.name} DVB-S2, une ligne de "
                    f"{constellation.bits_per_symbol} bits par symbole, MSB d'abord\n"
                )
                handle.write("# mapping ETSI EN 302 307-1, figures 9 à 12\n")
                _write_symbol_words(handle, constellation, result["decisions_index"])
        with (outdir / "data_bitstream.txt").open("w", encoding="utf-8") as handle:
            handle.write(
                "# SLOTs DUMMY : bits QPSK indicatifs, pas une charge utile FEC\n"
                if dummy_only else
                "# flux concaténé des bits démappés, hors en-têtes et pilotes\n"
            )
            _write_wrapped_text(handle, result["bitstream"])
    with (outdir / "frames.json").open("w", encoding="utf-8") as handle:
        json.dump(_json_ready(result["frames"]), handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    if dummy_only:
        (outdir / "dummy_bytes.bin").write_bytes(result.get("dummy_bytes", b""))
    if result.get("display_frames") is not None:
        np.asarray(result["display_symbols"], dtype="<c8").tofile(
            outdir / "display_symbols.iq"
        )
        (outdir / "display_bytes.bin").write_bytes(result.get("display_bytes", b""))
        with (outdir / "display_frames.json").open("w", encoding="utf-8") as handle:
            json.dump(_json_ready(result["display_frames"]), handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    if fec_result is not None and not dummy_only:
        with (outdir / "fec_frames.json").open("w", encoding="utf-8") as handle:
            json.dump(_json_ready(fec_result["frames"]), handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        with (outdir / "bbframes.bin").open("wb") as handle:
            for bits in fec_result["bbframes"]:
                handle.write(_pack_bits(bits))
        if write_text_outputs:
            with (outdir / "decoded_bitstream.txt").open("w", encoding="utf-8") as handle:
                handle.write("# BBFRAME FEC valides, encore randomisés, concaténés sans en-tête\n")
                for bits in fec_result["bbframes"]:
                    _write_wrapped_text(handle, _bits_to_text(bits))
        if "bbframes_clear" in fec_result:
            with (outdir / "bbframes_clear.bin").open("wb") as handle:
                for bits in fec_result["bbframes_clear"]:
                    handle.write(_pack_bits(bits))
            (outdir / "payload.bin").write_bytes(fec_result.get("payload_bytes", b""))
            if fec_result.get("transport_stream_bytes"):
                (outdir / "transport_stream.ts").write_bytes(fec_result["transport_stream_bytes"])
            with (outdir / "bbheaders.json").open("w", encoding="utf-8") as handle:
                json.dump(_json_ready(fec_result.get("bbheader_reports", [])), handle, ensure_ascii=False, indent=2)
                handle.write("\n")
    with (outdir / "metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(_json_ready(metadata), handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    if make_plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        count = min(20000, result["data"].size)
        fig, axis = plt.subplots(figsize=(6, 6))
        if dummy_only:
            if count:
                axis.scatter(
                    result["data"][:count].real, result["data"][:count].imag,
                    s=4, c="gray", alpha=0.45, label="SLOTs DUMMY",
                )
            axis.scatter(
                constellation.points.real, constellation.points.imag,
                c="dimgray", s=35, marker="+", label="QPSK indicatif",
            )
            axis.set_aspect("equal", adjustable="box")
            axis.set_xlabel("I")
            axis.set_ylabel("Q")
            axis.set_title(f"Symboles DUMMY SLOTs — {result['n_frames']} trames (gris)")
            axis.legend()
        else:
            axis.scatter(result["data"][:count].real, result["data"][:count].imag, s=3, alpha=0.35)
            axis.scatter(constellation.points.real, constellation.points.imag, c="red", s=35, marker="+", label=f"{constellation.name} DVB-S2")
            axis.set_aspect("equal", adjustable="box")
            axis.set_xlabel("I")
            axis.set_ylabel("Q")
            axis.set_title(f"Démappage {constellation.name} — EVM {result['evm_percent']:.2f} %")
            axis.legend()
        fig.tight_layout()
        fig.savefig(outdir / "constellation.png", dpi=150)
        plt.close(fig)


def _discover_iq(argument: Optional[str]) -> Path:
    if argument:
        return Path(argument)
    candidates = sorted(
        path for path in Path.cwd().glob("*.iq")
        if not path.name.endswith(".json")
    )
    if len(candidates) != 1:
        raise ValueError(
            "Précisez le fichier I/Q : une seule capture *.iq est attendue "
            f"dans le répertoire courant, {len(candidates)} trouvée(s)."
        )
    return candidates[0]


def _descriptor_float(descriptor: dict[str, Any], key: str) -> Optional[float]:
    """Lit un paramètre optionnel du descripteur sans masquer une erreur."""
    value = descriptor.get(key)
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Champ {key} du descripteur invalide.") from error
    if not math.isfinite(result):
        raise ValueError(f"Champ {key} du descripteur non fini.")
    return result


def _descriptor_int(descriptor: dict[str, Any], key: str) -> Optional[int]:
    """Lit un entier optionnel du descripteur en refusant les fractions."""
    value = descriptor.get(key)
    if value is None:
        return None
    try:
        number = float(value)
        result = int(number)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"Champ {key} du descripteur invalide.") from error
    if not math.isfinite(number) or number != result:
        raise ValueError(f"Champ {key} du descripteur invalide.")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Démodulation DVB-S2 QPSK/8PSK/16APSK/32APSK avec SOF/pilotes et FEC AFF3CT."
    )
    parser.add_argument("iq", nargs="?", help="fichier I/Q (défaut : unique *.iq du répertoire)")
    parser.add_argument("--descriptor", help="descripteur JSON (défaut : <fichier>.iq.json)")
    parser.add_argument("--outdir", default="demod_output", help="répertoire des sorties")
    parser.add_argument("--symbol-rate-hz", type=float, help="force Rs en sym/s au lieu de l'estimation")
    parser.add_argument(
        "--sample-rate-hz", "--fs-hz", dest="sample_rate_hz", type=float,
        help="force Fs en échantillons/s au lieu du descripteur",
    )
    parser.add_argument("--rolloff", type=float, help="force le roll-off SRRC")
    parser.add_argument("--center-offset-hz", type=float, help="force le centre grossier en baseband")
    parser.add_argument("--timing-offset-s", type=float, help="force le calage temporel initial")
    parser.add_argument(
        "--gold-code", type=int, default=None,
        help="force le code Gold PL ; par défaut, déduction par les trames DUMMY puis repli à 0",
    )
    parser.add_argument(
        "--auto-gold", action="store_true",
        help="ignore gold_code du descripteur et déduit automatiquement le PL",
    )
    parser.add_argument("--sps", type=int, default=8, help="échantillons par symbole après rééchantillonnage")
    parser.add_argument(
        "--span", type=int, default=None,
        help="demi-longueur du filtre SRRC en symboles (défaut : adaptive selon le roll-off)",
    )
    parser.add_argument("--pfa", type=float, default=1.0e-6, help="probabilité de fausse alarme SOF")
    parser.add_argument("--max-candidates", type=int, default=512, help="nombre maximal de pics SOF examinés")
    parser.add_argument("--max-symbols", type=int, default=None, help="nombre maximal de symboles à démoduler (défaut : tous les symboles du fichier)")
    parser.add_argument("--no-fec", action="store_true", help="s'arrête au démappage sans importer AFF3CT")
    parser.add_argument(
        "--no-text-outputs", action="store_true",
        help="ne régénère pas data_bits.txt, data_bitstream.txt ni decoded_bitstream.txt",
    )
    parser.add_argument(
        "--bch-backend", choices=("auto", "aff3ct", "python"), default="auto",
        help="backend BCH ; auto utilise Python pour les grands corps GF (défaut : auto)",
    )
    parser.add_argument("--ldpc-iterations", type=int, default=50, help="itérations max du décodeur LDPC (défaut : 50)")
    parser.add_argument("--llr-scale", type=float, default=8.0, help="échelle des LLR max-log (défaut : 8)")
    parser.add_argument("--llr-clip", type=float, default=20.0, help="limitation absolue des LLR (défaut : 20)")
    parser.add_argument("--plot", action="store_true", help="écrit aussi constellation.png")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        _emit_progress(1, "Lecture et normalisation du signal I/Q")
        iq_path = _discover_iq(args.iq)
        descriptor_path = Path(args.descriptor) if args.descriptor else Path(str(iq_path) + ".json")
        acquisition = load_acquisition(iq_path, descriptor_path)
        iq = acquisition.iq - np.mean(acquisition.iq)
        fs = acquisition.fs
        if args.sample_rate_hz is not None:
            fs = float(args.sample_rate_hz)
            if not math.isfinite(fs) or fs <= 0.0:
                raise ValueError("La fréquence d'échantillonnage Fs doit être positive.")
        bandwidth = float(acquisition.descriptor.get("bandwidth_hz") or min(fs, 4.0e6))
        bandwidth = min(max(bandwidth, 1.0), fs)

        _emit_progress(2, "Estimation PSD, cyclostationnaire et roll-off")
        f, psd = compute_psd(iq, fs)
        psd_parameters = estimate_psd_parameters(f, psd, bandwidth)
        coarse_rate = float(psd_parameters["symbol_rate_hz"])
        center = float(psd_parameters["center_offset_hz"])
        cyclo = estimate_cyclostationary(iq, fs, coarse_rate)
        if cyclo.get("success") and cyclo.get("prominence_db", -math.inf) >= 10.0:
            symbol_rate = float(cyclo["symbol_rate_hz"])
            initial_timing = float(cyclo["timing_offset_s"])
        else:
            symbol_rate = coarse_rate
            initial_timing = 0.0
        descriptor_symbol_rate = (
            None if args.symbol_rate_hz is not None else
            _descriptor_float(acquisition.descriptor, "symbol_rate_hz")
        )
        if args.symbol_rate_hz is not None:
            symbol_rate = float(args.symbol_rate_hz)
        elif descriptor_symbol_rate is not None:
            symbol_rate = descriptor_symbol_rate
        if symbol_rate >= fs:
            raise ValueError("Le rythme symbole doit être dans ]0, Fs[.")
        symbol_rate = validate_sampling_ratio(fs, symbol_rate)
        if args.max_symbols is not None and args.max_symbols < HEADER_LEN:
            raise ValueError(
                f"Le nombre de symboles doit être au moins {HEADER_LEN} "
                "pour contenir un PLHEADER DVB-S2."
            )
        descriptor_center = (
            None if args.center_offset_hz is not None else
            _descriptor_float(acquisition.descriptor, "baseband_center_offset_hz")
        )
        if args.center_offset_hz is not None:
            center = float(args.center_offset_hz)
        elif descriptor_center is not None:
            center = descriptor_center
        rolloff_info = estimate_rolloff(f, psd, bandwidth, symbol_rate, center)
        rolloff = float(rolloff_info["rolloff"])
        descriptor_rolloff = (
            None if args.rolloff is not None else
            _descriptor_float(acquisition.descriptor, "rolloff")
        )
        if args.rolloff is not None:
            rolloff = float(args.rolloff)
        elif descriptor_rolloff is not None:
            rolloff = descriptor_rolloff

        _emit_progress(3, "Filtrage adapté SRRC et calage grossier")
        # Correction grossière du centre avant le filtre adapté.
        sample_numbers = np.arange(iq.size, dtype=np.float64)
        iq = iq * np.exp(-1j * 2.0 * math.pi * center * sample_numbers / fs)
        span = args.span or recommended_srrc_span(rolloff)
        if span <= 0:
            raise ValueError("La demi-longueur du filtre SRRC doit être positive.")
        filtered, fs_up = matched_filter(iq, fs, symbol_rate, rolloff, args.sps, span)
        descriptor_timing = (
            None if args.timing_offset_s is not None else
            _descriptor_float(acquisition.descriptor, "timing_offset_s")
        )
        timing_forced = args.timing_offset_s is not None or descriptor_timing is not None
        if timing_forced:
            initial_timing = float(
                args.timing_offset_s if args.timing_offset_s is not None else descriptor_timing
            )
            timing_metric = math.nan
        else:
            # Le critère radial est très bon pour les porteuses à enveloppe
            # constante et ne dégrade pas la capture 8PSK de référence.
            initial_timing, timing_metric = refine_timing(
                filtered, fs_up, symbol_rate, initial_timing,
                max_symbols=args.max_symbols or 1_000_000,
            )
        _emit_progress(4, "Acquisition SOF/PLS, calage fin et CFO")
        try:
            acquired = acquire_frames(
                filtered, fs_up, symbol_rate, initial_timing,
                pfa=args.pfa, max_candidates=args.max_candidates,
                refine=False, max_symbols=args.max_symbols,
            )
        except RuntimeError:
            if timing_forced:
                raise
            # Pour les APSK à anneaux, le module peut être peu discriminant.
            # En second passage, la SOF fournit un critère de calage indépendant.
            acquired = acquire_frames(
                filtered, fs_up, symbol_rate, float(cyclo.get("timing_offset_s", 0.0)),
                pfa=args.pfa, max_candidates=args.max_candidates,
                refine=True, max_symbols=args.max_symbols,
            )
        symbols = acquired["symbols"]
        symbol_numbers = acquired["symbol_numbers"]
        detection = acquired["detection"]
        timing = float(acquired["timing"] % (1.0 / symbol_rate))
        if args.timing_offset_s is not None or not math.isnan(acquired["timing_metric"]):
            timing_metric = acquired["timing_metric"]
        fine_cfo = acquired["fine_cfo"]
        initial_phase = acquired["initial_phase"]
        cfo_prominence = acquired["cfo_prominence"]
        _emit_progress(5, "Synchronisation Gold/pilotes et démappage")
        gold_code = args.gold_code
        gold_code_source = "cli" if gold_code is not None else "default"
        if args.auto_gold and args.gold_code is None:
            gold_code = None
            gold_code_source = "default"
        elif gold_code is None:
            descriptor_gold = _descriptor_int(acquisition.descriptor, "gold_code")
            if descriptor_gold is not None:
                if not 0 <= descriptor_gold < GOLD_PERIOD:
                    raise ValueError(
                        f"gold_code du descripteur doit être dans [0, {GOLD_PERIOD - 1}]."
                    )
                gold_code = descriptor_gold
                gold_code_source = "descriptor"
        gold_verification: Optional[dict[str, Any]] = None
        if gold_code is None:
            estimated_gold = estimate_gold_from_dummy_frames(symbols, detection)
            if estimated_gold is not None:
                gold_code = estimated_gold
                gold_code_source = "dummy_retropropagation"
            else:
                gold_code = 0
        if gold_code_source in ("cli", "descriptor"):
            gold_verification = verify_gold_on_dummy_frames(
                symbols, detection, gold_code,
            )
            if gold_verification["n_frames"]:
                print(
                    f"Vérification Gold forcé {gold_code} sur "
                    f"{gold_verification['n_frames']} DUMMY : "
                    f"corrélation min={gold_verification['min_correlation']:.3f}, "
                    f"moyenne={gold_verification['mean_correlation']:.3f} ; "
                    f"{'valide' if gold_verification['valid'] else 'INVALIDE'}"
                )
            else:
                print(
                    f"Vérification Gold forcé {gold_code} : "
                    "aucun DUMMY complet disponible"
                )
        elif gold_code_source == "dummy_retropropagation":
            print(f"Code Gold déduit des DUMMY : {gold_code}")
        result = synchronize_detection(
            symbols, symbol_numbers, detection, symbol_rate, gold_code=gold_code
        )
        geometry: FrameGeometry = result["geometry"]
        dummy_only = bool(result.get("dummy_only"))
        # Contrôle de qualité des pilotes : un mauvais numéro Gold se voit
        # immédiatement sur leur cohérence après désentrelacement.
        if result["mean_pilot_coherence"] is not None and result["mean_pilot_coherence"] < 0.50:
            raise RuntimeError(
                "Cohérence des pilotes faible après désentrelacement. "
                "Vérifiez --gold-code ou la déduction automatique depuis les DUMMY."
            )

        fec_enabled = not args.no_fec and not dummy_only
        _emit_progress(
            6,
            "Décodage FEC LDPC/BCH" if fec_enabled
            else "Décodage FEC ignoré (--no-fec ou capture DUMMY)",
        )
        fec_result = None
        if fec_enabled:
            fec_result = decode_fec_frames(
                result,
                iterations=args.ldpc_iterations,
                llr_scale=args.llr_scale,
                llr_clip=args.llr_clip,
                bch_backend=args.bch_backend,
            )
        _emit_progress(
            7,
            "Post-traitement BBHEADER, PRBS et DATA FIELD" if fec_enabled
            else "Post-traitement BBHEADER ignoré (pas de FEC)",
        )
        if fec_result is not None:
            fec_result = postprocess_bbframes(fec_result)

        if not dummy_only and result.get("dummy_display") is not None:
            _build_mixed_display(result, result["dummy_display"], fec_result)
        dummy_frame_count = (
            len(result["dummy_display"]["frames"])
            if result.get("dummy_display") is not None else
            len(result.get("dummy_frames", []))
        )

        metadata = {
            "script": "demodulate_dvbs2.py",
            "input": {
                "iq_file": str(iq_path),
                "descriptor_file": str(descriptor_path),
                "sample_rate_hz": fs,
                "descriptor_sample_rate_hz": acquisition.fs,
                "n_samples": int(acquisition.iq.size),
                "max_symbols": args.max_symbols,
                "center_frequency_hz": acquisition.descriptor.get("center_frequency_hz"),
            },
            "processing": {
                "sps": args.sps,
                "span": span,
                "pfa": args.pfa,
                "max_candidates": args.max_candidates,
                "llr_scale": args.llr_scale,
                "llr_clip": args.llr_clip,
                "plot": args.plot,
                "text_outputs": not args.no_text_outputs,
            },
            "acquisition_estimation": {
                "psd": psd_parameters,
                "cyclostationary": cyclo,
                "rolloff_fit": rolloff_info,
                "symbol_rate_hz": symbol_rate,
                "rolloff": rolloff,
                "center_offset_hz": center,
                "timing_offset_s": timing,
                "timing_metric": timing_metric,
                "initial_fine_cfo_hz": fine_cfo,
                "initial_phase_rad": initial_phase,
                "initial_cfo_prominence_db": cfo_prominence,
                "initial_cfo_symmetry_power": acquired.get("cfo_power", 8),
                "cfo_acquisition_attempts": acquired.get("attempts", []),
                "total_initial_cfo_hz": center + fine_cfo,
            },
            "sync": {
                "modcod": geometry.public(),
                "modcod_groups": [
                    group["geometry"].public() for group in result.get("data_groups", [])
                ] or [geometry.public()],
                "detected_frames": len(detection["frames"]),
                "accepted_pls_candidates": len(detection.get("accepted", [])),
                "selected_frames": len(result["frames"]),
                "symbols_processed": int(symbols.size),
                "complete_frames": result["n_frames"],
                "dummy_only": dummy_only,
                "dummy_frames": dummy_frame_count,
                "residual_cfo_hz": result["residual_cfo_hz"],
                "global_residual_cfo_hz": result.get("global_residual_cfo_hz", result["residual_cfo_hz"]),
                "reference_phase_rad": result["reference_phase_rad"],
                "pilot_frequency_estimates_hz": result["frequency_estimates_hz"],
                "mean_pilot_coherence": result["mean_pilot_coherence"],
                "gold_code": gold_code,
                "gold_code_source": gold_code_source,
                "gold_verification": gold_verification,
            },
            "demapping": {
                "modulation": (
                    "DUMMY" if dummy_only else
                    "mixed" if result.get("data_groups") else result["constellation"].name
                ),
                "mapping": (
                    "Aucune charge utile FEC : trames DUMMY (MODCOD 0)"
                    if dummy_only else
                    "ETSI EN 302 307-1 figures 9 à 12, MSB first"
                ),
                "groups": [
                    {
                        "modcod": group["geometry"].modcod,
                        "name": group["geometry"].name,
                        "n_symbols": int(group["data"].size),
                        "evm_percent": group["result"]["evm_percent"],
                    }
                    for group in result.get("data_groups", [])
                ],
                "n_symbols": int(result["data"].size),
                "n_bits": len(result["bitstream"]),
                "evm_percent": result["evm_percent"],
                "outputs": {
                    "symbols": "data_symbols.iq (complex64_le, I puis Q)",
                    "bits": "data_bits.txt",
                    "bitstream": "data_bitstream.txt",
                    "frames": "frames.json",
                },
            },
        }
        if args.no_text_outputs:
            metadata["demapping"]["outputs"].pop("bits", None)
            metadata["demapping"]["outputs"].pop("bitstream", None)
        if dummy_only:
            metadata["display"] = {
                "kind": "dummy",
                "symbols_file": "data_symbols.iq",
                "bytes_file": "dummy_bytes.bin",
                "frames_file": "frames.json",
                "scope": result.get("display_scope", "SLOTs DUMMY"),
                "modulation": "QPSK indicatif — aucune charge utile FEC",
            }
            metadata["demapping"]["outputs"]["symbols"] = (
                "data_symbols.iq (SLOTs DUMMY normalisés, complex64_le)"
            )
            metadata["demapping"]["outputs"]["dummy_bytes"] = (
                "dummy_bytes.bin (SLOTs démappés QPSK indicatif, PLHEADER exclu)"
            )
        elif result.get("display_frames") is not None:
            metadata["display"] = {
                "kind": "mixed",
                "symbols_file": "display_symbols.iq",
                "bytes_file": "display_bytes.bin",
                "frames_file": "display_frames.json",
                "scope": "trames utiles et SLOTs DUMMY triés par SOF",
                "modulation": "couleurs pour les trames utiles, gris pour les DUMMY",
            }
            metadata["demapping"]["outputs"]["display_symbols"] = (
                "display_symbols.iq (trames utiles + SLOTs DUMMY)"
            )
            metadata["demapping"]["outputs"]["display_bytes"] = (
                "display_bytes.bin (payload utile + octets DUMMY indicatifs)"
            )
            metadata["demapping"]["outputs"]["display_frames"] = (
                "display_frames.json (offsets et type de chaque trame affichée)"
            )
        if fec_result is not None:
            fec_result["metadata"]["outputs"] = {
                "frames": "fec_frames.json",
                "bbframes": "bbframes.bin (BBFRAME valides randomisés)",
                "bbframes_clear": "bbframes_clear.bin (BBFRAME désrandomisés)",
                "payload": "payload.bin (DATA FIELD concaténés)",
                "transport_stream": "transport_stream.ts (si synchronisation TS cohérente)",
                "bbheaders": "bbheaders.json (MATYPE, UPL, DFL, SYNC, CRC-8)",
                "bitstream": "decoded_bitstream.txt (BBFRAME encore randomisés)",
            }
            if args.no_text_outputs:
                fec_result["metadata"]["outputs"].pop("bitstream", None)
            fec_result["metadata"]["postprocess"] = fec_result["postprocess"]
            metadata["fec"] = fec_result["metadata"]
        _emit_progress(8, "Écriture des sorties et génération des affichages")
        write_outputs(
            Path(args.outdir), result, metadata, make_plot=args.plot,
            fec_result=fec_result, write_text_outputs=not args.no_text_outputs,
        )
        print(f"MODCOD détecté : {geometry.name}, pilotes={'oui' if geometry.pilots else 'non'}")
        if dummy_only:
            print(f"Trames DUMMY complètes détectées : {result['n_frames']}")
            print("Charge utile FEC : aucune (les trames DUMMY ne sont pas décodées LDPC/BCH)")
        else:
            print(f"Trames complètes démodulées : {result['n_frames']}")
        print(f"Rs = {symbol_rate:.3f} sym/s, roll-off = {rolloff:.2f}")
        print(f"CFO initial = {center + fine_cfo:.3f} Hz, résidu pilots = {result['residual_cfo_hz']:.3f} Hz")
        print(f"Cohérence moyenne des pilotes = {result['mean_pilot_coherence']}")
        if dummy_only:
            print(
                f"Symboles DUMMY SLOTs affichés : {result['data'].size}, "
                f"octets indicatifs : {len(result.get('dummy_bytes', b''))} ; "
                "EVM/FEC non applicable"
            )
        else:
            print(f"Symboles démappés : {result['data'].size}, bits : {len(result['bitstream'])}")
            print(f"EVM après démappage : {result['evm_percent']:.3f} %")
        if fec_result is not None:
            fec_metadata = fec_result["metadata"]
            print(
                f"FEC : {fec_metadata['valid_frames']}/{fec_metadata['n_frames']} trames valides "
                f"(LDPC {fec_metadata['ldpc_valid_frames']}, BCH {fec_metadata['bch_valid_frames']} ; "
                f"backend BCH {fec_metadata['bch_backend']})"
            )
            print(f"BBFRAME valides écrits : {fec_metadata['valid_frames']}")
            post = fec_result["postprocess"]
            print(
                f"BBHEADER CRC-8 valides : {post['crc_valid_frames']}/{post['frames']} ; "
                f"charge utile : {post['payload_bytes']} octets"
            )
        print(f"Sorties : {Path(args.outdir).resolve()}")
        if fec_result is not None and fec_result["metadata"]["valid_frames"] == 0:
            print("Erreur : aucun BBFRAME valide ; consultez fec_frames.json.", file=sys.stderr)
            return 1
        return 0
    except Exception as error:
        print(f"Erreur : {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
