from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import demodulate_dvbs2 as demod
from dvbs2_specs import get_constellation, get_fec, interleave_bits


def bch_encode_dvb(message: np.ndarray, gf: object) -> np.ndarray:
    """Encodeur BCH systématique ETSI, utilisé pour les tests aller-retour."""
    message = np.asarray(message, dtype=np.uint8).reshape(-1)
    redundancy = int(gf.n_rdncy)
    g_low = np.asarray(gf.g, dtype=np.uint8).reshape(-1)
    if g_low.size != redundancy + 1 or g_low[-1] != 1:
        raise AssertionError("Polynôme BCH inattendu")
    g_high = g_low[::-1]
    work = np.concatenate((message, np.zeros(redundancy, dtype=np.uint8)))
    for i in range(message.size):
        if work[i]:
            work[i:i + redundancy + 1] ^= g_high
    return np.concatenate((message, work[-redundancy:]))


@unittest.skipUnless(
    os.environ.get("DVBS2_RUN_SLOW_TESTS") == "1",
    "tests FEC exhaustifs : définir DVBS2_RUN_SLOW_TESTS=1",
)
class DVBS2SlowFECTest(unittest.TestCase):
    def test_all_valid_modcod_and_frame_lengths(self) -> None:
        try:
            import aff3ct as af
            import streampu as spu
        except ImportError as error:
            self.skipTest(f"AFF3CT/StreamPU indisponibles : {error}")
        for modcod in range(1, 29):
            for short in (False, True):
                try:
                    fec = get_fec(modcod, short)
                except ValueError:
                    continue
                with self.subTest(modcod=modcod, short=short):
                    self._check_one(af, spu, modcod, short, fec)

    def _check_one(self, af, spu, modcod: int, short: bool, fec) -> None:
        rng = np.random.default_rng(1000 + modcod * 2 + int(short))
        field_n = 16383 if short else 65535
        # Tables 6a/6b ETSI : g1 est aussi le polynôme primitif du corps.
        # AFF3CT utilise un autre polynôme primitif par défaut.
        primitive = (
            [1, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1]
            if short else
            [1, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]
        )
        gf = af.tools.BCH_polynomial_generator(field_n, fec.bch_t, primitive)
        message = rng.integers(0, 2, fec.k_bch, dtype=np.uint8)
        bch_dvb = bch_encode_dvb(message, gf)
        ldpc = af.codec.ldpc(
            fec.k_ldpc, fec.n_ldpc, enc_type="LDPC_DVBS2",
            dec_type="BP_HORIZONTAL_LAYERED", dec_implem="NMS", dec_n_ite=20,
            B=spu.int32, Q=spu.float32,
        )
        cw = ldpc.encoder.encode(
            spu.array(bch_dvb.astype(np.int32), dtype=spu.int32)
        ).numpy[0].astype(np.uint8)
        self.assertEqual(cw.size, fec.n_ldpc)
        constellation = get_constellation(modcod)
        tx = interleave_bits(cw, modcod, short).reshape(-1, constellation.bits_per_symbol)
        lookup = {
            tuple(int(bit) for bit in row): index
            for index, row in enumerate(constellation.labels)
        }
        indices = np.asarray([
            lookup[tuple(int(bit) for bit in row)] for row in tx
        ], dtype=np.int64)
        result = {
            "geometry": demod.frame_geometry((modcod, int(short), 0)),
            "data": constellation.points[indices],
            "decisions_index": indices,
            "n_frames": 1,
            "frames": [{"sof_index": 0}],
        }
        decoded = demod.decode_fec_frames(result, iterations=20, bch_backend="python")
        self.assertEqual(decoded["metadata"]["valid_frames"], 1)
        np.testing.assert_array_equal(decoded["bbframes"][0], message)

    def test_noisy_8psk_bch_uses_ldpc_corrected_decisions(self) -> None:
        """Le BCH ne doit pas réentrer les erreurs corrigées par le LDPC."""
        try:
            import aff3ct as af
            import streampu as spu
        except ImportError as error:
            self.skipTest(f"AFF3CT/StreamPU indisponibles : {error}")
        modcod = 13  # 8PSK 2/3, trame normale
        fec = get_fec(modcod, False)
        rng = np.random.default_rng(1973)
        message = rng.integers(0, 2, fec.k_bch, dtype=np.uint8)
        field_n = 65535
        primitive = [1, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]
        gf = af.tools.BCH_polynomial_generator(field_n, fec.bch_t, primitive)
        bch_dvb = bch_encode_dvb(message, gf)
        ldpc = af.codec.ldpc(
            fec.k_ldpc, fec.n_ldpc, enc_type="LDPC_DVBS2",
            dec_type="BP_HORIZONTAL_LAYERED", dec_implem="NMS", dec_n_ite=50,
            B=spu.int32, Q=spu.float32,
        )
        cw = ldpc.encoder.encode(
            spu.array(bch_dvb.astype(np.int32), dtype=spu.int32)
        ).numpy[0].astype(np.uint8)
        constellation = get_constellation(modcod)
        tx = interleave_bits(cw, modcod, False).reshape(
            -1, constellation.bits_per_symbol
        )
        lookup = {
            tuple(int(bit) for bit in row): index
            for index, row in enumerate(constellation.labels)
        }
        indices = np.asarray([
            lookup[tuple(int(bit) for bit in row)] for row in tx
        ], dtype=np.int64)
        clean = constellation.points[indices]
        noise_rng = np.random.default_rng(999)
        variance = 10.0 ** (-15.0 / 10.0)
        noisy = clean + np.sqrt(variance / 2.0) * (
            noise_rng.standard_normal(clean.size)
            + 1j * noise_rng.standard_normal(clean.size)
        )
        result = {
            "geometry": demod.frame_geometry((modcod, 0, 0)),
            "data": noisy,
            "decisions_index": np.argmin(
                np.abs(noisy[:, None] - constellation.points[None, :]) ** 2,
                axis=1,
            ),
            "n_frames": 1,
            "frames": [{"sof_index": 0}],
        }
        decoded = demod.decode_fec_frames(
            result, iterations=50, bch_backend="python"
        )
        self.assertEqual(decoded["metadata"]["ldpc_valid_frames"], 1)
        self.assertEqual(decoded["metadata"]["bch_valid_frames"], 1)
        self.assertEqual(decoded["metadata"]["valid_frames"], 1)
        np.testing.assert_array_equal(decoded["bbframes"][0], message)


if __name__ == "__main__":
    unittest.main()
