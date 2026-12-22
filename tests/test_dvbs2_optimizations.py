from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import demodulate_dvbs2 as demod
from dvbs2_specs import get_constellation


class DVBS2OptimizationsTest(unittest.TestCase):
    def test_constellation_words_are_computed_once_and_reused(self) -> None:
        constellation = get_constellation(20)
        self.assertIs(constellation.words, constellation.words)
        self.assertEqual(constellation.words[0], "1100")

    def test_bits_to_text_preserves_arbitrary_lengths(self) -> None:
        rng = np.random.default_rng(42)
        for size in (0, 1, 7, 8, 9, 64, 65):
            with self.subTest(size=size):
                bits = rng.integers(0, 2, size, dtype=np.uint8)
                expected = "".join(str(int(bit)) for bit in bits)
                self.assertEqual(demod._bits_to_text(bits), expected)

    def test_mixed_fec_groups_compatible_frames_and_restores_order(self) -> None:
        keys = [(1, 0, 0), (14, 0, 0), (1, 0, 0)]
        groups = []
        for group_index, key in enumerate(keys):
            geometry = demod.frame_geometry(key)
            groups.append({
                "key": key,
                "geometry": geometry,
                "result": {
                    "geometry": geometry,
                    "data": np.asarray([group_index], dtype=np.complex128),
                    "decisions_index": np.asarray([group_index], dtype=np.int64),
                    "n_frames": 1,
                    "frames": [{"sof_index": 10 * (group_index + 1)}],
                },
            })

        def fake_decode(combined, **kwargs):
            reports = []
            bbframes = []
            for index, frame in enumerate(combined["frames"]):
                valid = frame["sof_index"] != 20
                reports.append({
                    "frame_index": index,
                    "sof_index": frame["sof_index"],
                    "valid": valid,
                })
                if valid:
                    bbframes.append(np.asarray([frame["sof_index"]], dtype=np.uint8))
            return {
                "metadata": {
                    "modcod": combined["geometry"].name,
                    "parameters": {"N": combined["geometry"].data_count},
                    "n_frames": combined["n_frames"],
                    "ldpc_valid_frames": len(bbframes),
                    "bch_valid_frames": len(bbframes),
                    "valid_frames": len(bbframes),
                },
                "frames": reports,
                "bbframes": bbframes,
            }

        with patch.object(demod, "decode_fec_frames", side_effect=fake_decode) as decoder:
            decoded = demod._decode_mixed_fec_frames(
                {"data_groups": groups}, iterations=1, llr_scale=8.0,
                llr_clip=20.0, bch_backend="python",
            )

        self.assertEqual(decoder.call_count, 2)
        combined_calls = [call.args[0] for call in decoder.call_args_list]
        self.assertEqual(
            [[frame["sof_index"] for frame in call["frames"]] for call in combined_calls],
            [[10, 30], [20]],
        )
        self.assertEqual(
            [report["sof_index"] for report in decoded["frames"]], [10, 20, 30]
        )
        self.assertEqual(
            [int(frame[0]) for frame in decoded["bbframes"]], [10, 30]
        )
        self.assertEqual(decoded["metadata"]["n_frames"], 3)
        self.assertEqual(decoded["metadata"]["valid_frames"], 2)
        self.assertEqual(len(decoded["metadata"]["groups"]), 2)

    def test_long_matched_filter_preserves_direct_convolution(self) -> None:
        rng = np.random.default_rng(123)
        iq = (
            rng.normal(size=300000) + 1j * rng.normal(size=300000)
        ).astype(np.complex128)
        fs = 4000.0
        symbol_rate = 1000.0
        sps = 4
        span = 4
        actual, fs_up = demod.matched_filter(
            iq, fs, symbol_rate, 0.35, sps, span,
        )
        n_up = int(round(iq.size * sps * symbol_rate / fs))
        up = signal.resample(iq, n_up)
        taps = demod.srrc_taps(sps, span, 0.35)
        expected = signal.upfirdn(taps, up)
        delay = (taps.size - 1) // 2
        np.testing.assert_allclose(
            actual, expected[delay:delay + up.size], rtol=1e-10, atol=1e-10,
        )
        self.assertEqual(fs_up, fs * n_up / iq.size)

    def test_sof_direct_correlation_matches_fft(self) -> None:
        rng = np.random.default_rng(77)
        symbols = rng.normal(size=4096) + 1j * rng.normal(size=4096)
        numbers = np.arange(symbols.size, dtype=np.float64)
        symbol_rate = 1000.0
        cfo = 1234.5
        phase = 0.3
        actual = demod._sof_normalized_correlation(
            symbols, numbers, symbol_rate, cfo, phase,
        )
        work = demod._derotate_symbols(
            symbols, numbers, symbol_rate, cfo, phase,
        )
        expected = np.abs(signal.correlate(
            work, demod.SOF_REFERENCE, mode="valid", method="fft",
        )) / np.sqrt(
            demod.SOF_LEN * (np.mean(np.abs(work) ** 2) + demod.EPS)
        )
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)

    def test_acquisition_reuses_samples_at_identical_timing(self) -> None:
        geometry = demod.frame_geometry((1, 0, 0))
        item = {"geometry": geometry, "metric": 1.0}
        detection = {"frames": [item], "accepted": [item]}
        candidates = [{
            "cfo": 0.0, "phase": 0.0, "prominence": 10.0,
            "power": 4, "sof_score": 1.0,
        }]
        with (
            patch.object(demod, "sample_symbols", wraps=demod.sample_symbols) as sampler,
            patch.object(demod, "estimate_initial_cfo_candidates", return_value=candidates),
            patch.object(demod, "detect_frames", return_value=detection),
        ):
            demod.acquire_frames(
                np.ones(10000, dtype=np.complex128), 8000.0, 1000.0,
                0.0, refine=False, max_symbols=100,
            )
        self.assertEqual(sampler.call_count, 1)

    def test_acquisition_score_handles_mixed_frame_lengths(self) -> None:
        """Un faux alias ne doit pas gagner à cause des DUMMY intercalés."""
        useful = demod.frame_geometry((13, 0, 0))
        false_alias = demod.frame_geometry((12, 0, 0))

        def item(geometry, start, metric):
            return {
                "geometry": geometry, "start": start, "metric": metric,
                "key": geometry.key,
            }

        # Les trames utiles sont espacées de 21690 + 3330 symboles à cause
        # des DUMMY.  La chaîne historique de même PLS ne voit que les trois
        # premières, alors que la sélection non chevauchante en voit huit.
        correct_frames = [
            item(useful, index * 25020, 0.99) for index in range(8)
        ]
        correct_detection = {
            "best": correct_frames[0],
            "frames": correct_frames[:3],
            "accepted": correct_frames,
            "chain_candidates": [
                {"key": useful.key, "frames": correct_frames[:3]}
            ],
        }
        wrong_frames = [
            item(false_alias, index * 21690, 0.80) for index in range(7)
        ]
        wrong_detection = {
            "best": wrong_frames[0],
            "frames": wrong_frames,
            "accepted": wrong_frames,
            "chain_candidates": [
                {"key": false_alias.key, "frames": wrong_frames}
            ],
        }
        candidates = [
            {
                "cfo": 100.0, "phase": 0.0, "prominence": 50.0,
                "power": 8, "sof_score": 5.0,
            },
            {
                "cfo": -4000.0, "phase": 0.0, "prominence": 8.0,
                "power": 48, "sof_score": 4.9,
            },
        ]
        with (
            patch.object(
                demod, "estimate_initial_cfo_candidates", return_value=candidates
            ),
            patch.object(
                demod, "detect_frames",
                side_effect=[correct_detection, wrong_detection],
            ),
            patch.object(demod, "_sof_phase_coherence", return_value=1.0),
        ):
            acquired = demod.acquire_frames(
                np.ones(10000, dtype=np.complex128), 1000.0, 1000.0,
                0.0, refine=False, max_symbols=100, max_attempts=2,
            )
        self.assertEqual(acquired["fine_cfo"], 100.0)

    def test_text_outputs_are_block_written_and_optional(self) -> None:
        result = {
            "data": np.asarray([1.0 + 1.0j], dtype=np.complex128),
            "decisions_index": np.asarray([0, 1, 2, 3], dtype=np.int64),
            "bitstream": "0" * 120 + "1" * 120 + "01",
            "frames": [],
            "constellation": get_constellation(1),
            "dummy_only": False,
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            full = root / "full"
            demod.write_outputs(full, result, {})
            self.assertEqual(
                (full / "data_bits.txt").read_text(encoding="utf-8"),
                "# bits QPSK DVB-S2, une ligne de 2 bits par symbole, MSB d'abord\n"
                "# mapping ETSI EN 302 307-1, figures 9 à 12\n"
                "00\n10\n11\n01\n",
            )
            self.assertEqual(
                (full / "data_bitstream.txt").read_text(encoding="utf-8"),
                "# flux concaténé des bits démappés, hors en-têtes et pilotes\n"
                + "0" * 120 + "\n" + "1" * 120 + "\n01\n",
            )

            disabled = root / "disabled"
            demod.write_outputs(
                disabled, result, {}, write_text_outputs=False,
            )
            self.assertTrue((disabled / "data_symbols.iq").exists())
            self.assertTrue((disabled / "frames.json").exists())
            self.assertFalse((disabled / "data_bits.txt").exists())
            self.assertFalse((disabled / "data_bitstream.txt").exists())

        args = demod.build_parser().parse_args(["--no-text-outputs"])
        self.assertTrue(args.no_text_outputs)


if __name__ == "__main__":
    unittest.main()
