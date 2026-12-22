#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Génération de signals DVB-S2 synthétiques pour la GUI et les tests.

Le générateur produit des PLFRAME avec SOF/PLS, brouillage Gold et pilotes.
Par défaut, le contenu est placé dans un BBFRAME valide puis encodé BCH/LDPC
avec AFF3CT.  L'option ``encode_fec=False`` produit simplement les bits de
contenu à la couche physique, utile pour tester le démappage sans FEC.  Par
défaut, un calage dans une période symbole et un CFO dans ±10 % de Rs sont
tirés aléatoirement avec la graine de configuration. Un AWGN correspondant à
``esn0_db`` (15 dB par défaut) est ajouté aux symboles.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any, Optional

import numpy as np
from scipy import signal

from demodulate_dvbs2 import (
    GOLD_PERIOD,
    HEADER_LEN,
    PILOT_LEN,
    PILOT_REFERENCE,
    SOF_BITS,
    _bch_polynomial_generator,
    bb_prbs_sequence,
    crc8_dvbs2,
    encode_pls,
    frame_geometry,
    gold_scrambling,
    pi2_bpsk,
    recommended_srrc_span,
    srrc_taps,
    validate_sampling_ratio,
)
from dvbs2_specs import get_constellation, get_fec, get_modcod, interleave_bits


_CONTENT_MODES = ("random", "counter", "text")


@dataclass(frozen=True)
class SyntheticConfig:
    """Paramètres d'une capture synthétique."""

    fs: float = 4.0e6
    rs: float = 1.0e6
    rolloff: float = 0.35
    duration: float = 0.2
    pl: int = 0
    modcod: int = 14
    short: bool = False
    pilots: bool = False
    dummy_probability: float = 0.1
    content_mode: str = "random"
    text: str = "DVB-S2"
    encode_fec: bool = True
    seed: int = 0
    # None tire une valeur aléatoire avec ``seed``.  Les valeurs explicites
    # sont utiles pour les tests et pour reproduire un cas particulier.
    timing_offset_s: Optional[float] = None
    cfo_hz: Optional[float] = None
    esn0_db: float = 15.0


def _add_awgn(
    symbols: np.ndarray, esn0_db: float, rng: np.random.Generator,
) -> np.ndarray:
    """Ajoute un AWGN complexe en supposant une énergie symbole moyenne de 1.

    ``N0 = 10^(-Es/N0/10)` est la variance complexe totale ; chaque
    composante réelle I ou Q reçoit donc une variance ``N0/2``.
    """
    if not math.isfinite(esn0_db):
        raise ValueError("Es/N0 doit être fini.")
    try:
        noise_variance = float(10.0 ** (-esn0_db / 10.0))
    except OverflowError as error:
        raise ValueError("Es/N0 est trop négatif pour générer le bruit.") from error
    if not math.isfinite(noise_variance):
        raise ValueError("Es/N0 est trop négatif pour générer le bruit.")
    if noise_variance == 0.0:
        return symbols
    noise = (
        rng.standard_normal(symbols.size)
        + 1j * rng.standard_normal(symbols.size)
    ) * math.sqrt(noise_variance / 2.0)
    return symbols + noise


def _content_bytes(
    mode: str, size: int, rng: np.random.Generator, counter: int, text: str,
) -> tuple[bytes, int]:
    """Produit ``size`` octets et l'état suivant du contenu.

    Pour le mode ``text``, ``counter`` est un offset en bits dans le motif
    UTF-8 répété.  Cela permet de conserver la continuité même lorsque
    ``_content_bits`` s'arrête en milieu d'un octet.  Les modes ``random`` et
    ``counter`` conservent leurs conventions historiques.
    """
    if size < 0:
        raise ValueError("La taille du contenu ne peut pas être négative.")
    if mode == "random":
        return rng.integers(0, 256, size=size, dtype=np.uint8).tobytes(), counter
    if mode == "counter":
        start = counter & 0xFF
        values = (start + np.arange(size, dtype=np.int64)) & 0xFF
        return values.astype(np.uint8).tobytes(), (counter + size) & 0xFF
    if mode == "text":
        pattern = text.encode("utf-8")
        if not pattern:
            raise ValueError("La chaîne répétée ne peut pas être vide.")
        pattern_bits = np.unpackbits(
            np.frombuffer(pattern, dtype=np.uint8), bitorder="big",
        )
        bit_count = size * 8
        offset = counter % pattern_bits.size
        indices = (offset + np.arange(bit_count, dtype=np.int64)) % pattern_bits.size
        bits = pattern_bits[indices]
        return np.packbits(bits, bitorder="big").tobytes(), counter + bit_count
    raise ValueError(f"Mode de contenu inconnu : {mode!r}")


def _content_bits(
    mode: str, size: int, rng: np.random.Generator, counter: int, text: str,
) -> tuple[np.ndarray, int]:
    initial_counter = counter
    data, counter = _content_bytes(mode, (size + 7) // 8, rng, counter, text)
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8), bitorder="big")
    if mode == "text":
        # _content_bytes a généré un octet de remplissage éventuel ; ne pas
        # avancer l'offset de ces bits inutilisés entre deux BBFRAME.
        counter = initial_counter + size
    return bits[:size].astype(np.uint8), counter


def _bch_encode(message: np.ndarray, gf: Any) -> np.ndarray:
    """Encodeur BCH systématique ETSI, comme dans les tests FEC existants."""
    message = np.asarray(message, dtype=np.uint8).reshape(-1)
    redundancy = int(gf.n_rdncy)
    g_low = np.asarray(gf.g, dtype=np.uint8).reshape(-1)
    if g_low.size != redundancy + 1 or g_low[-1] != 1:
        raise RuntimeError("Polynôme BCH inattendu")
    g_high = g_low[::-1]
    work = np.concatenate((message, np.zeros(redundancy, dtype=np.uint8)))
    for index in range(message.size):
        if work[index]:
            work[index:index + redundancy + 1] ^= g_high
    return np.concatenate((message, work[-redundancy:]))


class _FecEncoder:
    """Encodeur BCH/LDPC réutilisé pour toutes les trames utiles."""

    def __init__(self, modcod: int, short: bool):
        try:
            import aff3ct as af
            import streampu as spu
        except ImportError as error:
            raise RuntimeError(
                "L'encodage FEC synthétique nécessite AFF3CT/StreamPU. "
                "Installez-les ou décochez « Encoder le FEC »."
            ) from error
        self._spu = spu
        self.fec = get_fec(modcod, short)
        field_n = 16383 if short else 65535
        self.gf = _bch_polynomial_generator(field_n, self.fec.bch_t, short)
        self.ldpc = af.codec.ldpc(
            self.fec.k_ldpc, self.fec.n_ldpc,
            enc_type="LDPC_DVBS2",
            dec_type="BP_HORIZONTAL_LAYERED",
            dec_implem="NMS",
            dec_n_ite=50,
            B=spu.int32,
            Q=spu.float32,
        )

    def encode(self, message: np.ndarray) -> np.ndarray:
        bch = _bch_encode(message, self.gf)
        encoded = self.ldpc.encoder.encode(
            self._spu.array(bch.astype(np.int32), dtype=self._spu.int32)
        )
        return encoded.numpy[0].astype(np.uint8)


def _make_bbframe(
    fec: Any, config: SyntheticConfig, rng: np.random.Generator, counter: int,
) -> tuple[np.ndarray, int]:
    """Construit un BBFRAME clair avec en-tête CRC-8 et DATA FIELD."""
    data_capacity = int(fec.k_bch) - 80
    if data_capacity <= 0 or data_capacity > 0xFFFF:
        raise ValueError("Capacité de DATA FIELD incompatible avec le BBHEADER.")
    data_bits, counter = _content_bits(
        config.content_mode, data_capacity, rng, counter, config.text,
    )
    header = bytearray(10)
    # UPL=0 et SYNC=0 : flux générique, sans prétendre extraire un TS MPEG.
    header[4:6] = data_capacity.to_bytes(2, "big")
    header[9] = crc8_dvbs2(bytes(header[:9]))
    header_bits = np.unpackbits(
        np.frombuffer(bytes(header), dtype=np.uint8), bitorder="big",
    )
    clear = np.concatenate((header_bits, data_bits)).astype(np.uint8)
    if clear.size != int(fec.k_bch):
        raise RuntimeError("Longueur de BBFRAME incohérente.")
    return clear, counter


def _map_bits_to_symbols(bits: np.ndarray, modcod: int) -> np.ndarray:
    constellation = get_constellation(modcod)
    width = constellation.bits_per_symbol
    if bits.size % width:
        raise ValueError("Le nombre de bits n'est pas divisible par la modulation.")
    rows = np.asarray(bits, dtype=np.uint8).reshape(-1, width)
    weights = (1 << np.arange(width - 1, -1, -1, dtype=np.int64))
    # Les lignes de labels sont dans l'ordre des points, pas dans l'ordre
    # numérique des mots binaires : construire la table inverse normative.
    label_values = np.sum(constellation.labels.astype(np.int64) * weights, axis=1)
    index_for_value = np.empty(1 << width, dtype=np.int64)
    index_for_value[label_values] = np.arange(label_values.size)
    values = np.sum(rows.astype(np.int64) * weights, axis=1)
    return constellation.points[index_for_value[values]]


def _header(modcod: int, short: bool, pilots: bool) -> np.ndarray:
    return pi2_bpsk(np.concatenate((SOF_BITS, encode_pls(modcod, short, pilots))))


def _make_useful_frame(
    config: SyntheticConfig, rng: np.random.Generator, counter: int,
    fec_encoder: Optional[_FecEncoder],
) -> tuple[np.ndarray, int]:
    geometry = frame_geometry((config.modcod, int(config.short), int(config.pilots)))
    fec = get_fec(config.modcod, config.short)
    if config.encode_fec:
        if fec_encoder is None:
            raise RuntimeError("Encodeur FEC non initialisé.")
        clear, counter = _make_bbframe(fec, config, rng, counter)
        randomized = clear ^ bb_prbs_sequence(clear.size)
        codeword = fec_encoder.encode(randomized)
        tx_bits = interleave_bits(codeword, config.modcod, config.short)
    else:
        tx_bits, counter = _content_bits(
            config.content_mode, geometry.data_count * geometry.bits_per_symbol,
            rng, counter, config.text,
        )
    data = _map_bits_to_symbols(tx_bits, config.modcod)
    if data.size != geometry.data_count:
        raise RuntimeError("Nombre de symboles de données incohérent.")
    payload = np.zeros(geometry.payload_len, dtype=np.complex128)
    payload[geometry.data_mask()] = data
    for start in geometry.pilot_starts:
        payload[start:start + PILOT_LEN] = PILOT_REFERENCE
    payload *= gold_scrambling(config.pl, geometry.payload_len)
    return np.concatenate((_header(config.modcod, config.short, config.pilots), payload)), counter


def _make_dummy_frame(config: SyntheticConfig) -> np.ndarray:
    geometry = frame_geometry((0, 0, 0))
    # ETSI EN 302 307-1 §5.5.1 : les SLOTs DUMMY sont des porteuses non
    # modulées I = Q = 1/√2 (phase π/4), puis le brouillage PL est appliqué.
    # La porteuse est indispensable pour aligner leur phase sur la QPSK utile.
    payload = (
        np.exp(1j * math.pi / 4.0)
        * gold_scrambling(config.pl, geometry.payload_len)
    )
    return np.concatenate((_header(0, False, False), payload))


def _validate_config(config: SyntheticConfig) -> None:
    for name in ("fs", "rs", "duration"):
        value = float(getattr(config, name))
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name.upper()} doit être strictement positif.")
    validate_sampling_ratio(float(config.fs), float(config.rs))
    rs_value = float(config.rs)
    if config.timing_offset_s is not None:
        timing = float(config.timing_offset_s)
        if not math.isfinite(timing) or not 0.0 <= timing < 1.0 / rs_value:
            raise ValueError("Le calage doit être dans [0, 1/Rs[.")
    if config.cfo_hz is not None:
        cfo = float(config.cfo_hz)
        if not math.isfinite(cfo) or abs(cfo) > 0.1 * rs_value:
            raise ValueError("Le CFO doit être dans [-0,1·Rs, +0,1·Rs].")
    if not math.isfinite(float(config.esn0_db)):
        raise ValueError("Es/N0 doit être fini.")
    if not 0.0 <= float(config.rolloff) <= 1.0:
        raise ValueError("Le roll-off doit être dans [0, 1].")
    if not 0 <= int(config.pl) < GOLD_PERIOD:
        raise ValueError(f"PL doit être dans [0, {GOLD_PERIOD - 1}].")
    if not 0.0 <= float(config.dummy_probability) <= 1.0:
        raise ValueError("La probabilité DUMMY doit être dans [0, 1].")
    if config.content_mode not in _CONTENT_MODES:
        raise ValueError(f"Mode de contenu inconnu : {config.content_mode!r}")
    if config.content_mode == "text" and not config.text:
        raise ValueError("La chaîne répétée ne peut pas être vide.")
    get_modcod(config.modcod)
    # Valide aussi les combinaisons normale/court et pilotes interdites.
    frame_geometry((config.modcod, int(config.short), int(config.pilots)))
    target_symbols = int(math.ceil(float(config.duration) * float(config.rs)))
    if target_symbols < HEADER_LEN:
        raise ValueError(
            f"La durée doit contenir au moins {HEADER_LEN} symboles de PLHEADER."
        )


def validate_synthetic_config(config: SyntheticConfig) -> None:
    """Valide une configuration avant de la transmettre à un worker GUI."""
    _validate_config(config)


def _delay_waveform(waveform: np.ndarray, delay_samples: float) -> np.ndarray:
    """Retarde une forme d'onde complexe par interpolation spectrale."""
    if delay_samples == 0.0:
        return waveform
    # Le padding évite qu'un décalage circulaire réinjecte la fin de la capture
    # au début.  L'interpolation spectrale conserve les delays fractionnaires.
    pad = int(math.ceil(abs(delay_samples))) + 64
    padded = np.pad(waveform, (pad, pad))
    frequencies = np.fft.fftfreq(padded.size)
    spectrum = np.fft.fft(padded)
    delayed = np.fft.ifft(
        spectrum * np.exp(-2j * np.pi * frequencies * delay_samples)
    )
    return delayed[pad:pad + waveform.size]


def _write_iq_and_descriptor(
    config: SyntheticConfig, iq_path: Path, waveform: np.ndarray,
    symbols: np.ndarray, frame_reports: list[dict[str, Any]],
    timing_offset_s: float, cfo_hz: float,
) -> dict[str, Any]:
    iq_path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.empty((waveform.size, 2), dtype="<i2")
    pcm[:, 0] = np.clip(np.rint(waveform.real * 32767.0), -32768, 32767).astype("<i2")
    pcm[:, 1] = np.clip(np.rint(waveform.imag * 32767.0), -32768, 32767).astype("<i2")
    pcm.tofile(iq_path)
    descriptor_path = Path(str(iq_path) + ".json")
    descriptor = {
        "descriptor": "acquisition",
        "version": "1.0",
        "source": "synthetic",
        "sample_format": "int16_le",
        "format": "int16_le",
        "sample_rate_hz": float(config.fs),
        "symbol_rate_hz": float(config.rs),
        "rolloff": float(config.rolloff),
        "esn0_db": float(config.esn0_db),
        "duration_s": float(config.duration),
        "requested_duration_s": float(config.duration),
        "captured_duration_s": float(config.duration),
        "scale": 32767.0,
        "full_scale": 32767.0,
        "n_samples": int(waveform.size),
        "captured_samples": int(waveform.size),
        "requested_samples": int(waveform.size),
        "bandwidth_hz": float(config.fs),
        "center_frequency_hz": 0.0,
        # Le générateur connaît ces paramètres : les consigner rend le fichier
        # auto-suffisant pour le CLI, sans estimation PSD biasée sur une courte
        # capture.  Les options CLI restent prioritaires.
        # Un CFO non nul doit être estimé grossièrement par la PSD avant le
        # filtre adapté (surtout avec les filtres SRRC longs).  Le cas explicitement
        # à CFO zéro conserve une correction nulle.
        "baseband_center_offset_hz": (
            0.0 if config.cfo_hz == 0 else None
        ),
        # Une valeur explicite est une contrainte ; un tirage aléatoire reste
        # nul pour demander une estimation au démodulateur.  La valeur effective
        # est conservée séparément pour reproduire et auditer le signal.
        "timing_offset_s": (
            float(timing_offset_s) if config.timing_offset_s is not None else None
        ),
        "synthetic_timing_offset_s": float(timing_offset_s),
        "gold_code": int(config.pl),
        # Information de reproduction uniquement : le démodulateur estime le
        # CFO au lieu de recevoir cette valeur comme correction grossière.
        "cfo_hz": float(cfo_hz),
        "channel_order": ["I", "Q"],
        "bytes_per_complex_sample": 4,
        "sample_scaling": "complex64 [-1, 1] × 32767 → int16",
        "file_size_bytes": int(iq_path.stat().st_size),
        "complete": True,
        "iq_file": iq_path.name,
        "signal_file": iq_path.name,
        "synthetic": asdict(config),
        "frames_generated": len(frame_reports),
        "complete_useful_frames": sum(
            bool(item["complete"] and not item["dummy"]) for item in frame_reports
        ),
        "complete_dummy_frames": sum(
            bool(item["complete"] and item["dummy"]) for item in frame_reports
        ),
    }
    descriptor_path.write_text(
        json.dumps(descriptor, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return {
        "iq_path": str(iq_path),
        "descriptor_path": str(descriptor_path),
        "n_samples": int(waveform.size),
        "n_symbols": int(symbols.size),
        "frames_generated": len(frame_reports),
        "complete_useful_frames": descriptor["complete_useful_frames"],
        "complete_dummy_frames": descriptor["complete_dummy_frames"],
        "fs": float(config.fs),
        "rs": float(config.rs),
        "rolloff": float(config.rolloff),
        "esn0_db": float(config.esn0_db),
        "timing_offset_s": float(timing_offset_s),
        "cfo_hz": float(cfo_hz),
        "duration": float(config.duration),
        "pl": int(config.pl),
        "modcod": int(config.modcod),
        "short": bool(config.short),
        "pilots": bool(config.pilots),
        "dummy_probability": float(config.dummy_probability),
        "content_mode": config.content_mode,
        "text": config.text,
        "seed": int(config.seed),
        "encode_fec": bool(config.encode_fec),
    }


def generate_synthetic_signal(
    config: SyntheticConfig, iq_path: str | Path,
) -> dict[str, Any]:
    """Génère un fichier I/Q et son descripteur JSON.

    La forme d'onde utilise un filtrage SRRC à 8 échantillons/symbole puis un
    rééchantillonnage FFT vers ``Fs``.  Les trames DUMMY conservent la séquence
    Gold afin que la déduction automatique du PL reste testable.
    """
    validate_synthetic_config(config)
    output = Path(iq_path).expanduser()
    if output.exists() and output.is_dir():
        raise ValueError("Le chemin de sortie I/Q désigne un répertoire.")
    rng = np.random.default_rng(int(config.seed))
    target_symbols = int(math.ceil(float(config.duration) * float(config.rs)))
    frames: list[np.ndarray] = []
    frame_reports: list[dict[str, Any]] = []
    total_symbols = 0
    counter = 0
    fec_encoder: Optional[_FecEncoder] = None
    while total_symbols < target_symbols:
        dummy = bool(rng.random() < float(config.dummy_probability))
        if dummy:
            frame = _make_dummy_frame(config)
        else:
            if config.encode_fec and fec_encoder is None:
                fec_encoder = _FecEncoder(config.modcod, config.short)
            frame, counter = _make_useful_frame(config, rng, counter, fec_encoder)
        complete = total_symbols + frame.size <= target_symbols
        frames.append(frame)
        frame_reports.append({
            "dummy": dummy, "complete": complete, "length": int(frame.size),
        })
        total_symbols += int(frame.size)
    symbols = np.concatenate(frames)[:target_symbols]

    # Les tirages sont faits après la construction des trames afin de ne pas
    # modifier la séquence de contenu produite par une graine existante.
    timing_offset_s = (
        float(config.timing_offset_s) if config.timing_offset_s is not None
        else float(rng.uniform(0.0, 1.0 / float(config.rs)))
    )
    cfo_hz = (
        float(config.cfo_hz) if config.cfo_hz is not None
        else float(rng.uniform(-0.1 * float(config.rs), 0.1 * float(config.rs)))
    )
    symbols = _add_awgn(symbols, float(config.esn0_db), rng)

    # Filtrage SRRC à 8 échantillons/symbole, puis rééchantillonnage vers Fs.
    sps = 8
    taps = srrc_taps(
        sps, recommended_srrc_span(float(config.rolloff)), float(config.rolloff),
    )
    shaped = signal.upfirdn(taps, symbols, up=sps)
    delay = (taps.size - 1) // 2
    needed = symbols.size * sps
    if shaped.size < needed + delay:
        shaped = np.pad(shaped, (0, needed + delay - shaped.size))
    shaped = shaped[delay:delay + needed]
    n_samples = int(round(float(config.duration) * float(config.fs)))
    waveform = signal.resample(shaped, n_samples)

    waveform = _delay_waveform(waveform, timing_offset_s * float(config.fs))
    if cfo_hz != 0.0:
        sample_numbers = np.arange(waveform.size, dtype=np.float64)
        waveform = waveform * np.exp(
            2j * np.pi * cfo_hz * sample_numbers / float(config.fs)
        )
    peak = float(np.max(np.abs(waveform))) if waveform.size else 0.0
    if peak > 0.0:
        waveform = waveform * (0.8 / peak)
    return _write_iq_and_descriptor(
        config, output, waveform, symbols, frame_reports, timing_offset_s, cfo_hz,
    )


__all__ = [
    "SyntheticConfig", "validate_synthetic_config", "generate_synthetic_signal",
]
