from __future__ import annotations

from contextlib import redirect_stdout
from dataclasses import replace
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import demodulate_dvbs2 as demod
import synthetic_signal as synthetic
from synthetic_signal import SyntheticConfig, generate_synthetic_signal, validate_synthetic_config


BASE_CONFIG = SyntheticConfig(
    fs=8000,
    rs=1000,
    rolloff=0.35,
    duration=4,
    pl=0,
    modcod=24,
    short=True,
    pilots=False,
    dummy_probability=0.0,
    content_mode="counter",
    encode_fec=False,
    seed=1,
    timing_offset_s=0.0,
    cfo_hz=0.0,
    esn0_db=100.0,  # quasi sans bruit pour les tests de structure historique
)


class SyntheticSignalTest(unittest.TestCase):
    def test_content_modes(self) -> None:
        rng = np.random.default_rng(12)
        data, counter = synthetic._content_bytes("counter", 5, rng, 254, "")
        self.assertEqual(data, bytes((254, 255, 0, 1, 2)))
        self.assertEqual(counter, 3)
        data, _ = synthetic._content_bytes("text", 7, rng, 0, "é")
        self.assertEqual(data, ("é" * 4).encode("utf-8")[:7])
        random_data, _ = synthetic._content_bytes("random", 16, rng, 0, "")
        self.assertEqual(len(random_data), 16)
        with self.assertRaises(ValueError):
            synthetic._content_bytes("text", 1, rng, 0, "")

    def test_text_content_is_continuous_across_frames(self) -> None:
        config = replace(
            BASE_CONFIG, modcod=13, short=False, content_mode="text",
            text="abc", encode_fec=True,
        )
        fec = demod.get_fec(config.modcod, config.short)
        rng = np.random.default_rng(42)
        first, state = synthetic._make_bbframe(fec, config, rng, 0)
        second, state = synthetic._make_bbframe(fec, config, rng, state)
        actual = np.concatenate((first[80:], second[80:]))
        pattern_bits = np.unpackbits(
            np.frombuffer(config.text.encode("utf-8"), dtype=np.uint8),
            bitorder="big",
        )
        expected = pattern_bits[np.arange(actual.size) % pattern_bits.size]
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(state, actual.size)

        # Des blocs non alignés sur les octets conservent aussi la continuité.
        chunks = []
        state = 0
        for size in (5, 7, 13):
            chunk, state = synthetic._content_bits(
                "text", size, rng, state, config.text,
            )
            chunks.append(chunk)
        actual_bits = np.concatenate(chunks)
        expected_bits = pattern_bits[np.arange(actual_bits.size) % pattern_bits.size]
        np.testing.assert_array_equal(actual_bits, expected_bits)
        self.assertEqual(state, actual_bits.size)

    def test_pilots_resolve_residual_cfo_alias(self) -> None:
        config = replace(
            BASE_CONFIG, modcod=13, short=False, pilots=True,
            content_mode="text", encode_fec=False, timing_offset_s=0.0,
            cfo_hz=0.0, esn0_db=100.0,
        )
        frame, _ = synthetic._make_useful_frame(
            config, np.random.default_rng(1973), 0, None,
        )
        numbers = np.arange(frame.size, dtype=np.float64)
        cfo = 1.0  # Au-delà de l'alias inter-blocs à Rs = 1 kHz.
        work = frame * np.exp(1j * (2 * np.pi * cfo * numbers / config.rs + 0.3))
        geometry = demod.frame_geometry((13, 0, 1))
        item = {"start": 0, "geometry": geometry, "metric": 1.0}
        detection = {"best": item, "frames": [item]}
        result = demod.synchronize_and_demap(
            work, numbers, detection,
            demod.gold_scrambling(config.pl, geometry.payload_len), config.rs,
        )
        self.assertAlmostEqual(result["residual_cfo_hz"], cfo, delta=0.01)
        self.assertLess(result["evm_percent"], 1.0e-6)

        without_pilots = replace(config, pilots=False)
        frame, _ = synthetic._make_useful_frame(
            without_pilots, np.random.default_rng(1973), 0, None,
        )
        numbers = np.arange(frame.size, dtype=np.float64)
        work = frame * np.exp(1j * (2 * np.pi * cfo * numbers / config.rs + 0.3))
        geometry = demod.frame_geometry((13, 0, 0))
        item = {"start": 0, "geometry": geometry, "metric": 1.0}
        detection = {"best": item, "frames": [item]}
        reference = demod.synchronize_and_demap(
            work, numbers, detection,
            demod.gold_scrambling(config.pl, geometry.payload_len), config.rs,
        )
        self.assertGreater(reference["evm_percent"], result["evm_percent"] + 1.0)

    def test_pilots_do_not_invent_cfo_at_zero_esn0(self) -> None:
        config = replace(
            BASE_CONFIG, fs=4000000, rs=1000000, modcod=4, short=False,
            pilots=True, content_mode="random", encode_fec=False,
            timing_offset_s=0.0, cfo_hz=0.0, esn0_db=0.0,
        )
        frame, _ = synthetic._make_useful_frame(
            config, np.random.default_rng(1973), 0, None,
        )
        noisy = synthetic._add_awgn(frame, 0.0, np.random.default_rng(999))
        numbers = np.arange(frame.size, dtype=np.float64)
        geometry = demod.frame_geometry((4, 0, 1))
        item = {"start": 0, "geometry": geometry, "metric": 1.0}
        detection = {"best": item, "frames": [item]}
        result = demod.synchronize_and_demap(
            noisy, numbers, detection,
            demod.gold_scrambling(config.pl, geometry.payload_len), config.rs,
        )
        self.assertLess(abs(result["residual_cfo_hz"]), 50.0)

    def test_dummy_carrier_phase_matches_qpsk(self) -> None:
        config = replace(BASE_CONFIG, pl=1493, modcod=4, short=True, pilots=True)
        frame = synthetic._make_dummy_frame(config)
        geometry = demod.frame_geometry((0, 0, 0))
        payload = frame[demod.HEADER_LEN:]
        carrier = payload * np.conj(
            demod.gold_scrambling(config.pl, geometry.payload_len)
        )
        np.testing.assert_allclose(
            carrier, np.exp(1j * np.pi / 4.0), atol=1.0e-12,
        )

        item = {"start": 0, "geometry": geometry, "metric": 1.0}
        result = demod._dummy_only_result(
            [item], frame, np.arange(frame.size, dtype=np.float64),
        )
        points = demod.get_constellation(1).points
        distances = np.min(
            np.abs(result["data"][:, None] - points[None, :]), axis=1,
        )
        self.assertLess(float(np.max(distances)), 1.0e-9)

    def test_configuration_validation(self) -> None:
        for config in (
            replace(BASE_CONFIG, fs=2000),  # Fs/Rs == 2 est interdit
            replace(BASE_CONFIG, dummy_probability=1.1),
            replace(BASE_CONFIG, modcod=11, short=True),  # 9/10 court inexistant
            replace(BASE_CONFIG, pl=demod.GOLD_PERIOD),
            replace(BASE_CONFIG, timing_offset_s=1.0),
            replace(BASE_CONFIG, cfo_hz=101.0),
            replace(BASE_CONFIG, esn0_db=float("nan")),
        ):
            with self.subTest(config=config), self.assertRaises(ValueError):
                validate_synthetic_config(config)

    def test_descriptor_and_raw_demodulation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            iq = root / "raw.iq"
            result = generate_synthetic_signal(BASE_CONFIG, iq)
            descriptor_path = Path(result["descriptor_path"])
            descriptor = json.loads(descriptor_path.read_text(encoding="utf-8"))
            self.assertEqual(descriptor["sample_rate_hz"], 8000.0)
            self.assertEqual(descriptor["symbol_rate_hz"], 1000.0)
            self.assertEqual(descriptor["rolloff"], 0.35)
            self.assertEqual(descriptor["baseband_center_offset_hz"], 0.0)
            self.assertEqual(descriptor["timing_offset_s"], 0.0)
            self.assertEqual(descriptor["synthetic_timing_offset_s"], 0.0)
            self.assertEqual(descriptor["cfo_hz"], 0.0)
            self.assertEqual(descriptor["gold_code"], 0)
            self.assertEqual(descriptor["iq_file"], "raw.iq")
            self.assertEqual(descriptor["n_samples"], 32000)
            self.assertEqual(result["complete_useful_frames"], 1)

            outdir = root / "out"
            with redirect_stdout(io.StringIO()):
                returncode = demod.main([
                    str(iq), "--descriptor", str(descriptor_path),
                    "--outdir", str(outdir), "--no-fec", "--no-text-outputs",
                ])
            self.assertEqual(returncode, 0)
            metadata = json.loads((outdir / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["acquisition_estimation"]["symbol_rate_hz"], 1000.0)
            self.assertEqual(metadata["acquisition_estimation"]["rolloff"], 0.35)
            self.assertEqual(metadata["sync"]["gold_code_source"], "descriptor")
            self.assertLess(metadata["demapping"]["evm_percent"], 5.0)

    def test_auto_gold_on_mixed_dummy_frames(self) -> None:
        config = replace(
            BASE_CONFIG,
            duration=14,
            pl=1973,
            dummy_probability=0.5,
            seed=2,
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            iq = root / "mixed.iq"
            generate_synthetic_signal(config, iq)
            outdir = root / "out"
            with redirect_stdout(io.StringIO()):
                returncode = demod.main([
                    str(iq), "--descriptor", str(iq) + ".json",
                    "--outdir", str(outdir), "--no-fec", "--auto-gold",
                    "--no-text-outputs",
                ])
            self.assertEqual(returncode, 0)
            metadata = json.loads((outdir / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["sync"]["gold_code"], 1973)
            self.assertEqual(
                metadata["sync"]["gold_code_source"], "dummy_retropropagation",
            )
            self.assertGreaterEqual(metadata["sync"]["dummy_frames"], 2)

    def test_low_rolloff_with_cfo(self) -> None:
        config = replace(
            BASE_CONFIG,
            rolloff=0.05,
            timing_offset_s=None,
            cfo_hz=73.0,
            seed=33,
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            iq = root / "low_rolloff.iq"
            generate_synthetic_signal(config, iq)
            outdir = root / "out"
            with redirect_stdout(io.StringIO()):
                returncode = demod.main([
                    str(iq), "--descriptor", str(iq) + ".json",
                    "--outdir", str(outdir), "--no-fec", "--no-text-outputs",
                ])
            self.assertEqual(returncode, 0)
            metadata = json.loads((outdir / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["processing"]["span"], 64)
            self.assertLess(metadata["demapping"]["evm_percent"], 5.0)
            self.assertAlmostEqual(
                metadata["acquisition_estimation"]["total_initial_cfo_hz"],
                73.0, delta=1.0,
            )

    def test_awgn_esn0(self) -> None:
        self.assertEqual(SyntheticConfig().esn0_db, 15.0)
        symbols = np.ones(20000, dtype=np.complex128)
        noisy = synthetic._add_awgn(symbols, 15.0, np.random.default_rng(123))
        repeated = synthetic._add_awgn(symbols, 15.0, np.random.default_rng(123))
        np.testing.assert_array_equal(noisy, repeated)
        noise = noisy - symbols
        expected_variance = 10.0 ** (-15.0 / 10.0)
        self.assertAlmostEqual(
            float(np.mean(np.abs(noise) ** 2)), expected_variance,
            delta=expected_variance * 0.05,
        )
        self.assertFalse(np.array_equal(noisy, synthetic._add_awgn(
            symbols, 15.0, np.random.default_rng(124),
        )))
        with tempfile.TemporaryDirectory() as directory:
            result = generate_synthetic_signal(
                replace(BASE_CONFIG, esn0_db=15.0), Path(directory) / "awgn.iq",
            )
            descriptor = json.loads(
                Path(result["descriptor_path"]).read_text(encoding="utf-8")
            )
            self.assertEqual(result["esn0_db"], 15.0)
            self.assertEqual(descriptor["esn0_db"], 15.0)

    def test_random_impairments_are_reproducible(self) -> None:
        config = replace(BASE_CONFIG, timing_offset_s=None, cfo_hz=None)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = generate_synthetic_signal(config, root / "first.iq")
            second = generate_synthetic_signal(config, root / "second.iq")
            other = generate_synthetic_signal(
                replace(config, seed=2), root / "other.iq",
            )
            self.assertEqual(first["timing_offset_s"], second["timing_offset_s"])
            self.assertEqual(first["cfo_hz"], second["cfo_hz"])
            self.assertNotEqual(
                (first["timing_offset_s"], first["cfo_hz"]),
                (other["timing_offset_s"], other["cfo_hz"]),
            )
            for result in (first, second, other):
                self.assertGreaterEqual(result["timing_offset_s"], 0.0)
                self.assertLess(result["timing_offset_s"], 1.0 / config.rs)
                self.assertLessEqual(abs(result["cfo_hz"]), 0.1 * config.rs)
                descriptor = json.loads(
                    Path(result["descriptor_path"]).read_text(encoding="utf-8")
                )
                self.assertIsNone(descriptor["timing_offset_s"])
                self.assertEqual(
                    descriptor["synthetic_timing_offset_s"], result["timing_offset_s"],
                )
                self.assertEqual(descriptor["cfo_hz"], result["cfo_hz"])
                if result["cfo_hz"] == 0:
                    self.assertEqual(descriptor["baseband_center_offset_hz"], 0.0)
                else:
                    self.assertIsNone(descriptor["baseband_center_offset_hz"])

    def test_demodulation_with_timing_and_cfo(self) -> None:
        config = replace(
            BASE_CONFIG,
            duration=30,
            timing_offset_s=None,
            cfo_hz=None,
            seed=21,
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            iq = root / "impaired.iq"
            generated = generate_synthetic_signal(config, iq)
            outdir = root / "out"
            with redirect_stdout(io.StringIO()):
                returncode = demod.main([
                    str(iq), "--descriptor", str(iq) + ".json",
                    "--outdir", str(outdir), "--no-fec", "--no-text-outputs",
                ])
            self.assertEqual(returncode, 0)
            metadata = json.loads((outdir / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["sync"]["modcod"]["modcod"], 24)
            self.assertLess(metadata["demapping"]["evm_percent"], 5.0)
            self.assertAlmostEqual(
                metadata["acquisition_estimation"]["total_initial_cfo_hz"],
                generated["cfo_hz"], delta=1.0,
            )
            self.assertAlmostEqual(
                metadata["acquisition_estimation"]["timing_offset_s"],
                generated["timing_offset_s"], delta=1.0e-5,
            )

    @unittest.skipUnless(
        os.environ.get("DVBS2_RUN_SLOW_TESTS") == "1",
        "test FEC synthétique : définir DVBS2_RUN_SLOW_TESTS=1",
    )
    def test_fec_roundtrip(self) -> None:
        config = replace(BASE_CONFIG, encode_fec=True)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            iq = root / "fec.iq"
            generate_synthetic_signal(config, iq)
            outdir = root / "out"
            with redirect_stdout(io.StringIO()):
                returncode = demod.main([
                    str(iq), "--descriptor", str(iq) + ".json",
                    "--outdir", str(outdir), "--no-text-outputs",
                ])
            self.assertEqual(returncode, 0)
            metadata = json.loads((outdir / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["fec"]["ldpc_valid_frames"], 1)
            self.assertEqual(metadata["fec"]["bch_valid_frames"], 1)
            self.assertEqual(metadata["fec"]["postprocess"]["crc_valid_frames"], 1)


if __name__ == "__main__":
    unittest.main()
