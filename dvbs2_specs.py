#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tables normatives DVB-S2 partagées par le CLI et la GUI.

Les références sont ETSI EN 302 307-1 V1.4.1 : tables 5a/5b (FEC),
table 8 (entrelaceur), figures 9 à 12 (mappings), tables 9/10 (rayons)
et table 12 (MODCOD).  Les bits sont toujours dans l'ordre MSB d'abord.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import math
from typing import Iterable

import numpy as np

FEC_NORMAL = 64800
FEC_SHORT = 16200


@dataclass(frozen=True)
class ModcodSpec:
    modcod: int
    modulation: str
    rate: str
    bits_per_symbol: int

    @property
    def name(self) -> str:
        return f"{self.modulation} {self.rate}"


@dataclass(frozen=True)
class FecSpec:
    n_ldpc: int
    k_ldpc: int
    k_bch: int
    bch_t: int

    @property
    def n_bch(self) -> int:
        return self.k_ldpc

    def public(self) -> dict[str, int]:
        return {
            "N_ldpc": self.n_ldpc,
            "K_ldpc": self.k_ldpc,
            "N_bch": self.n_bch,
            "K_bch": self.k_bch,
            "BCH_t": self.bch_t,
        }


@dataclass(frozen=True)
class Constellation:
    name: str
    points: np.ndarray
    labels: np.ndarray
    _words: tuple[str, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        # Les mots sont immuables et réutilisés à chaque démappage/export.  Les
        # calculer dans __post_init__ évite de reconstruire le tuple pour
        # chaque symbole, sans exiger que les tableaux NumPy soient hashables.
        object.__setattr__(
            self, "_words",
            tuple("".join(str(int(b)) for b in row) for row in self.labels),
        )

    @property
    def bits_per_symbol(self) -> int:
        return int(self.labels.shape[1])

    @property
    def words(self) -> tuple[str, ...]:
        return self._words


# MODCOD 1 à 28, table 12.  Le dummy (0) est traité séparément.
_MODCOD_ROWS = (
    (1, "QPSK", "1/4"), (2, "QPSK", "1/3"),
    (3, "QPSK", "2/5"), (4, "QPSK", "1/2"),
    (5, "QPSK", "3/5"), (6, "QPSK", "2/3"),
    (7, "QPSK", "3/4"), (8, "QPSK", "4/5"),
    (9, "QPSK", "5/6"), (10, "QPSK", "8/9"),
    (11, "QPSK", "9/10"),
    (12, "8PSK", "3/5"), (13, "8PSK", "2/3"),
    (14, "8PSK", "3/4"), (15, "8PSK", "5/6"),
    (16, "8PSK", "8/9"), (17, "8PSK", "9/10"),
    (18, "16APSK", "2/3"), (19, "16APSK", "3/4"),
    (20, "16APSK", "4/5"), (21, "16APSK", "5/6"),
    (22, "16APSK", "8/9"), (23, "16APSK", "9/10"),
    (24, "32APSK", "3/4"), (25, "32APSK", "4/5"),
    (26, "32APSK", "5/6"), (27, "32APSK", "8/9"),
    (28, "32APSK", "9/10"),
)
MODCOD_SPECS: dict[int, ModcodSpec] = {
    number: ModcodSpec(number, modulation, rate, {"QPSK": 2, "8PSK": 3, "16APSK": 4, "32APSK": 5}[modulation])
    for number, modulation, rate in _MODCOD_ROWS
}
# Compatibility with the original script's small table.
MODCOD: dict[int, tuple[str, int]] = {
    number: (spec.name, spec.bits_per_symbol) for number, spec in MODCOD_SPECS.items()
}

# (k LDPC, k BCH, t BCH), tables 5a et 5b.  Nbch = kldpc.
_FEC_NORMAL_ROWS = (
    ("1/4", 16200, 16008, 12), ("1/3", 21600, 21408, 12),
    ("2/5", 25920, 25728, 12), ("1/2", 32400, 32208, 12),
    ("3/5", 38880, 38688, 12), ("2/3", 43200, 43040, 10),
    ("3/4", 48600, 48408, 12), ("4/5", 51840, 51648, 12),
    ("5/6", 54000, 53840, 10), ("8/9", 57600, 57472, 8),
    ("9/10", 58320, 58192, 8),
)
_FEC_SHORT_ROWS = (
    ("1/4", 3240, 3072, 12), ("1/3", 5400, 5232, 12),
    ("2/5", 6480, 6312, 12), ("1/2", 7200, 7032, 12),
    ("3/5", 9720, 9552, 12), ("2/3", 10800, 10632, 12),
    ("3/4", 11880, 11712, 12), ("4/5", 12600, 12432, 12),
    ("5/6", 13320, 13152, 12), ("8/9", 14400, 14232, 12),
)
_FEC_NORMAL = {row[0]: FecSpec(FEC_NORMAL, *row[1:]) for row in _FEC_NORMAL_ROWS}
_FEC_SHORT = {row[0]: FecSpec(FEC_SHORT, *row[1:]) for row in _FEC_SHORT_ROWS}


def get_modcod(modcod: int) -> ModcodSpec:
    try:
        return MODCOD_SPECS[int(modcod)]
    except (KeyError, ValueError, TypeError) as error:
        raise ValueError(f"MODCOD inconnu ou réservé : {modcod!r}") from error


def get_fec(modcod: int, short: bool = False) -> FecSpec:
    """Retourne les paramètres FEC d'un MODCOD et d'un format de trame."""
    spec = get_modcod(modcod)
    table = _FEC_SHORT if bool(short) else _FEC_NORMAL
    try:
        return table[spec.rate]
    except KeyError as error:
        format_name = "courte" if short else "normale"
        raise ValueError(
            f"Le MODCOD {spec.name} n'a pas de FECFRAME {format_name} "
            "dans la norme (débit 9/10 en court)."
        ) from error


def legal_frame_keys() -> list[tuple[int, int, int]]:
    """Clés PLS légales (MODCOD, short, pilots), dummy compris."""
    keys = [(0, 0, 0)]
    for modcod, spec in MODCOD_SPECS.items():
        for short in (0, 1):
            try:
                get_fec(modcod, bool(short))
            except ValueError:
                continue
            for pilots in (0, 1):
                keys.append((modcod, short, pilots))
    return keys


def _bits(value: int, width: int) -> np.ndarray:
    return np.array([(value >> (width - 1 - i)) & 1 for i in range(width)], dtype=np.uint8)


def _labels(values: Iterable[int], width: int) -> np.ndarray:
    return np.asarray([_bits(int(value), width) for value in values], dtype=np.uint8)


def _psk_points(count: int, phase0: float, radius: float = 1.0) -> np.ndarray:
    return radius * np.exp(1j * (phase0 + 2.0 * math.pi * np.arange(count) / count))


# Mapping arrays from figures 9 to 12.  Each ring is listed in increasing
# angle order, starting at the phase indicated by the standard figure.
_QPSK_MAPPING = (0, 2, 3, 1)
# 8PSK is kept in angle-0-first order for compatibility with the original
# demodulate_dvbs2.py constants (figure 10).
_8PSK_MAPPING = (1, 0, 4, 6, 2, 3, 7, 5)
_16APSK_INNER_MAPPING = (12, 14, 15, 13)
_16APSK_OUTER_MAPPING = (4, 0, 8, 10, 2, 6, 7, 3, 11, 9, 1, 5)
_32APSK_INNER_MAPPING = (17, 21, 23, 19)
_32APSK_MIDDLE_MAPPING = (16, 0, 1, 5, 4, 20, 22, 6, 7, 3, 2, 18)
_32APSK_OUTER_MAPPING = (24, 8, 25, 9, 13, 29, 12, 28, 30, 14, 31, 15, 11, 27, 10, 26)

_16APSK_GAMMA = {"2/3": 3.15, "3/4": 2.85, "4/5": 2.75, "5/6": 2.70, "8/9": 2.60, "9/10": 2.57}
_32APSK_GAMMA = {
    "3/4": (2.84, 5.27), "4/5": (2.72, 4.87), "5/6": (2.64, 4.64),
    "8/9": (2.54, 4.33), "9/10": (2.53, 4.30),
}


@lru_cache(maxsize=None)
def get_constellation(modcod: int) -> Constellation:
    """Constellation normalisée à une énergie moyenne symbole égale à 1."""
    spec = get_modcod(modcod)
    modulation = spec.modulation
    if modulation == "QPSK":
        points = _psk_points(4, math.pi / 4.0)
        labels = _labels(_QPSK_MAPPING, 2)
    elif modulation == "8PSK":
        points = _psk_points(8, 0.0)
        labels = _labels(_8PSK_MAPPING, 3)
    elif modulation == "16APSK":
        gamma = _16APSK_GAMMA[spec.rate]
        # R1^2 + 3 R2^2 = 4, avec R2 = gamma R1.
        r1 = math.sqrt(4.0 / (1.0 + 3.0 * gamma * gamma))
        r2 = gamma * r1
        points = np.concatenate((_psk_points(4, math.pi / 4.0, r1), _psk_points(12, math.pi / 12.0, r2)))
        labels = _labels(_16APSK_INNER_MAPPING + _16APSK_OUTER_MAPPING, 4)
    elif modulation == "32APSK":
        gamma1, gamma2 = _32APSK_GAMMA[spec.rate]
        # R1^2 + 3 R2^2 + 4 R3^2 = 8.
        r1 = math.sqrt(8.0 / (1.0 + 3.0 * gamma1 * gamma1 + 4.0 * gamma2 * gamma2))
        r2, r3 = gamma1 * r1, gamma2 * r1
        points = np.concatenate((
            _psk_points(4, math.pi / 4.0, r1),
            _psk_points(12, math.pi / 12.0, r2),
            _psk_points(16, 0.0, r3),
        ))
        labels = _labels(_32APSK_INNER_MAPPING + _32APSK_MIDDLE_MAPPING + _32APSK_OUTER_MAPPING, 5)
    else:  # pragma: no cover - get_modcod prevents this branch
        raise ValueError(modulation)
    # Keep the points and labels in exactly the same order.
    assert points.size == labels.shape[0] == (1 << spec.bits_per_symbol)
    # Normalize away only round-off; the standard already gives unit energy.
    points = points / math.sqrt(float(np.mean(np.abs(points) ** 2)))
    return Constellation(modulation, np.asarray(points, dtype=np.complex128), labels)


def interleaver_order(modcod: int, short: bool = False) -> tuple[int, ...]:
    """Ordres des colonnes pour la conversion série/parallèle.

    Pour QPSK il n'y a pas d'entrelaceur de bloc : la fonction retourne
    ``(0, 1)`` mais :func:`deinterleave_bits` conserve le flux pair/impair.
    Pour 8PSK 3/5, la norme impose l'ordre ``2,1,0`` (MSB du BBHEADER lu
    en troisième), figures 7 et 8.
    """
    spec = get_modcod(modcod)
    if spec.modulation == "QPSK":
        return (0, 1)
    if spec.modulation == "8PSK":
        if spec.modcod == 12:  # 8PSK 3/5, figures 7 and 8
            return (2, 1, 0)
        return (0, 1, 2)
    if spec.modulation == "16APSK":
        return (0, 1, 2, 3)
    if spec.modulation == "32APSK":
        return (0, 1, 2, 3, 4)
    raise ValueError(spec.modulation)


def _as_symbol_rows(values: np.ndarray, width: int) -> tuple[np.ndarray, bool]:
    array = np.asarray(values)
    if array.ndim == 1:
        if array.size % width:
            raise ValueError(f"Longueur non divisible par {width}")
        return array.reshape(-1, width), True
    if array.ndim == 2 and array.shape[1] == width:
        return array, False
    raise ValueError(f"Attendu : {width} bits par symbole")


def deinterleave_bits(values: np.ndarray, modcod: int, short: bool = False) -> np.ndarray:
    """Inverse l'entrelaceur et retourne le FECFRAME dans l'ordre normatif."""
    spec = get_modcod(modcod)
    width = spec.bits_per_symbol
    rows, was_flat = _as_symbol_rows(values, width)
    if spec.modulation == "QPSK":
        # Serial-to-parallel conversion only: pairs remain in transmission order.
        result = rows.reshape(-1)
    else:
        order = interleaver_order(modcod, short)
        segments: list[np.ndarray | None] = [None] * width
        for output_bit, source_segment in enumerate(order):
            segments[source_segment] = rows[:, output_bit]
        if any(segment is None for segment in segments):  # pragma: no cover
            raise RuntimeError("Entrelaceur incomplet")
        result = np.concatenate(segments)  # type: ignore[arg-type]
    if was_flat or values.ndim == 1:
        return result.reshape(-1)
    # The FEC decoder consumes a flat vector; retaining a 2-D result is
    # useful for round-trip tests but is not required by the public API.
    return result


def interleave_bits(fecframe: np.ndarray, modcod: int, short: bool = False) -> np.ndarray:
    """Entrelace un FECFRAME ; inverse exact de :func:`deinterleave_bits`."""
    spec = get_modcod(modcod)
    width = spec.bits_per_symbol
    flat = np.asarray(fecframe).reshape(-1)
    if flat.size % width:
        raise ValueError("Le FECFRAME n'est pas divisible par la modulation")
    if spec.modulation == "QPSK":
        return flat.reshape(-1, width).reshape(-1)
    rows_count = flat.size // width
    segments = flat.reshape(width, rows_count)
    order = interleaver_order(modcod, short)
    return np.stack([segments[source] for source in order], axis=1).reshape(-1)


def fec_parameters_public(modcod: int, short: bool = False) -> dict[str, int]:
    return get_fec(modcod, short).public()


__all__ = [
    "Constellation", "FEC_NORMAL", "FEC_SHORT", "MODCOD", "MODCOD_SPECS",
    "ModcodSpec", "FecSpec", "deinterleave_bits", "get_constellation",
    "get_fec", "get_modcod", "interleave_bits", "interleaver_order",
    "legal_frame_keys", "fec_parameters_public",
]
