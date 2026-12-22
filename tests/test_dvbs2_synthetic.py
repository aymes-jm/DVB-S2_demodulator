from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import demodulate_dvbs2 as demod
from dvbs2_specs import get_constellation


def make_frame(modcod: int, short: bool, pilots: bool, rng: np.random.Generator):
    """Construit une PLFRAME de test avec des symboles de données aléatoires."""
    geometry = demod.frame_geometry((modcod, int(short), int(pilots)))
    header = demod.pi2_bpsk(np.concatenate((demod.SOF_BITS, demod.encode_pls(modcod, short, pilots))))
    constellation = get_constellation(modcod)
    data = constellation.points[rng.integers(0, constellation.points.size, geometry.data_count)]
    payload = np.zeros(geometry.payload_len, dtype=np.complex128)
    payload[geometry.data_mask()] = data
    for start in geometry.pilot_starts:
        payload[start:start + demod.PILOT_LEN] = demod.PILOT_REFERENCE
    payload *= demod.gold_scrambling(0, geometry.payload_len)
    return np.concatenate((header, payload)), data


def make_dummy_frame() -> np.ndarray:
    """Construit une PLFRAME DUMMY (MODCOD 0, normale, sans pilotes)."""
    geometry = demod.frame_geometry((0, 0, 0))
    header = demod.pi2_bpsk(
        np.concatenate((demod.SOF_BITS, demod.encode_pls(0, False, False)))
    )
    # Les 36 SLOTs de la trame DUMMY sont des porteuses non modulées.
    payload = np.ones(geometry.payload_len, dtype=np.complex128)
    return np.concatenate((header, payload))


class DVBS2SyntheticTest(unittest.TestCase):
    def test_gold_retropropagation_recovers_code(self) -> None:
        x, y = demod._gold_reference_sequences()
        for code in (0, 1, 2, 1973, 12345):
            with self.subTest(code=code):
                indices = np.arange(18, dtype=np.int64)
                z_a = x[(indices + code) % demod.GOLD_PERIOD] ^ y[indices]
                observed_x = z_a ^ y[:18]
                self.assertEqual(demod._gold_retro_code(observed_x), code)

    def test_dummy_gold_estimation_validates_following_frames(self) -> None:
        code = 1973
        geometry = demod.frame_geometry((0, 0, 0))
        header = demod.pi2_bpsk(
            np.concatenate((demod.SOF_BITS, demod.encode_pls(0, False, False)))
        )
        frames = []
        for phase in (0.20, 0.70, 1.10):
            payload = np.exp(1j * math.pi / 4.0) * demod.gold_scrambling(
                code, geometry.payload_len
            )
            frame = np.concatenate((header, payload)) * np.exp(1j * phase)
            frames.append(frame)
        symbols = np.concatenate(frames)
        detection = demod.detect_frames(symbols, pfa=1e-8, max_candidates=100)
        self.assertEqual(
            demod.estimate_gold_from_dummy_frames(symbols, detection), code
        )
        verification = demod.verify_gold_on_dummy_frames(symbols, detection, code)
        self.assertTrue(verification["valid"])
        self.assertEqual(verification["n_frames"], 3)
        self.assertGreater(verification["min_correlation"], 0.99)
        wrong = demod.verify_gold_on_dummy_frames(symbols, detection, 0)
        self.assertFalse(wrong["valid"])

    def test_dummy_only_capture(self) -> None:
        symbols = np.concatenate([make_dummy_frame(), make_dummy_frame()])
        detection = demod.detect_frames(symbols, pfa=1e-8, max_candidates=100)
        self.assertEqual(detection["best"]["key"], (0, 0, 0))
        result = demod.synchronize_detection(
            symbols, np.arange(symbols.size, dtype=float), detection, 1000.0
        )
        self.assertTrue(result["dummy_only"])
        self.assertEqual(result["n_frames"], 2)
        self.assertEqual(result["data"].size, 2 * demod.frame_geometry((0, 0, 0)).payload_len)
        self.assertEqual(len(result["bitstream"]), result["data"].size * 2)
        self.assertEqual(len(result["dummy_bytes"]), 2 * 810)
        self.assertIsNone(result["evm_percent"])
        self.assertEqual(result["geometry"].public()["data_symbols"], 0)
        self.assertTrue(all(frame["dummy"] for frame in result["frames"]))
        self.assertEqual(result["frames"][0]["byte_offset"], 0)
        self.assertEqual(result["frames"][1]["byte_offset"], 810)
        self.assertEqual(result["frames"][0]["symbol_count"], 3240)

    def test_representative_symbol_chains(self) -> None:
        cases = (
            (1, False, False), (1, True, True),
            (12, True, True), (14, False, True),
            (18, True, False), (24, False, False),
            (24, True, True), (28, False, True),
        )
        for modcod, short, pilots in cases:
            with self.subTest(modcod=modcod, short=short, pilots=pilots):
                rng = np.random.default_rng(1234 + modcod * 10 + int(short) * 2 + int(pilots))
                made = [make_frame(modcod, short, pilots, rng) for _ in range(2)]
                symbols = np.concatenate([item[0] for item in made])
                detection = demod.detect_frames(symbols, pfa=1e-8, max_candidates=100)
                self.assertEqual(detection["best"]["key"], (modcod, int(short), int(pilots)))
                result = demod.synchronize_detection(
                    symbols, np.arange(symbols.size, dtype=float), detection, 1000.0
                )
                self.assertEqual(result["n_frames"], 2)
                self.assertEqual(result["data"].size, made[0][1].size * 2)
                self.assertEqual(
                    [frame["symbol_offset"] for frame in result["frames"]],
                    [0, made[0][1].size],
                )
                self.assertTrue(all(not frame["dummy"] for frame in result["frames"]))
                self.assertLess(result["evm_percent"], 2.0)

    def test_mixed_modcod_selection(self) -> None:
        keys = [
            (1, False, False), (14, True, True), (24, False, False),
            (1, False, False), (14, True, True), (24, False, False),
        ]
        rng = np.random.default_rng(442)
        symbols = np.concatenate([make_frame(*key, rng)[0] for key in keys])
        detection = demod.detect_frames(symbols, pfa=1e-8, max_candidates=200)
        result = demod.synchronize_detection(
            symbols, np.arange(symbols.size, dtype=float), detection, 1000.0
        )
        self.assertEqual(result["n_frames"], len(keys))
        self.assertEqual(
            [group["key"] for group in result["data_groups"]], keys
        )

    def test_mixed_useful_and_dummy_display(self) -> None:
        rng = np.random.default_rng(987)
        useful = make_frame(1, False, False, rng)[0]
        symbols = np.concatenate([make_dummy_frame(), useful, make_dummy_frame()])
        detection = demod.detect_frames(symbols, pfa=1e-8, max_candidates=200)
        result = demod.synchronize_detection(
            symbols, np.arange(symbols.size, dtype=float), detection, 1000.0
        )
        self.assertEqual(result["n_frames"], 1)
        self.assertIn("dummy_display", result)
        demod._build_mixed_display(result, result["dummy_display"], None)
        self.assertEqual(result["display_dummy_frames"], 2)
        self.assertEqual(len(result["display_frames"]), 3)
        self.assertEqual(
            sum(frame["dummy"] for frame in result["display_frames"]), 2
        )
        self.assertEqual(len(result["display_bytes"]), 2 * 810)


if __name__ == "__main__":
    unittest.main()
