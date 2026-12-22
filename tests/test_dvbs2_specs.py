from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import demodulate_dvbs2 as demod
from dvbs2_specs import (
    deinterleave_bits,
    get_constellation,
    get_fec,
    get_modcod,
    interleave_bits,
    legal_frame_keys,
)


class DVBS2SpecsTest(unittest.TestCase):
    def test_all_modcod_geometry_and_interleaver_roundtrip(self) -> None:
        for modcod in range(1, 29):
            constellation = get_constellation(modcod)
            self.assertEqual(constellation.points.size, 1 << constellation.bits_per_symbol)
            self.assertAlmostEqual(float(np.mean(np.abs(constellation.points) ** 2)), 1.0, places=10)
            for short in (False, True):
                try:
                    fec = get_fec(modcod, short)
                except ValueError:
                    continue
                geometry = demod.frame_geometry((modcod, int(short), 0))
                self.assertEqual(geometry.data_count * constellation.bits_per_symbol, fec.n_ldpc)
                rng = np.random.default_rng(modcod * 2 + int(short))
                fecframe = rng.integers(0, 2, fec.n_ldpc, dtype=np.uint8)
                transmitted = interleave_bits(fecframe, modcod, short)
                recovered = deinterleave_bits(transmitted, modcod, short)
                np.testing.assert_array_equal(recovered, fecframe)

    def test_short_9_10_is_rejected(self) -> None:
        for modcod in (11, 17, 23, 28):
            with self.assertRaises(ValueError):
                get_fec(modcod, True)
            get_fec(modcod, False)

    def test_reference_mapping_and_legacy_8psk(self) -> None:
        qpsk = get_constellation(1)
        self.assertEqual(qpsk.words, ("00", "10", "11", "01"))
        psk8 = get_constellation(14)
        np.testing.assert_array_equal(psk8.points, demod.PSK8_POINTS)
        np.testing.assert_array_equal(psk8.labels, demod.PSK8_LABELS)
        apsk16 = get_constellation(18)
        self.assertEqual(apsk16.words[:4], ("1100", "1110", "1111", "1101"))
        self.assertEqual(apsk16.words[4], "0100")
        apsk32 = get_constellation(24)
        self.assertEqual(apsk32.words[:4], ("10001", "10101", "10111", "10011"))
        self.assertEqual(apsk32.words[16], "11000")

    def test_pls_roundtrip_for_every_legal_key(self) -> None:
        for key in legal_frame_keys():
            modcod, short, pilots = key
            header = demod.pi2_bpsk(np.concatenate((demod.SOF_BITS, demod.encode_pls(modcod, short, pilots))))
            correlation = np.sum(header[:demod.SOF_LEN] * np.conj(demod.SOF_REFERENCE))
            metric, _, code_index, _ = demod.decode_pls_candidate(header, correlation)
            self.assertEqual(demod.PLS_KEYS[code_index], key)
            self.assertGreater(metric, 0.99)

    def test_sampling_ratio_is_strict(self) -> None:
        self.assertEqual(demod.validate_sampling_ratio(4.0e6, 1.0e6), 1.0e6)
        with self.assertRaisesRegex(ValueError, "Fs/Rs > 2"):
            demod.validate_sampling_ratio(2.0e6, 1.0e6)

    def test_sample_rate_option_aliases(self) -> None:
        parser = demod.build_parser()
        self.assertEqual(
            parser.parse_args(["--sample-rate-hz", "2500000"]).sample_rate_hz,
            2500000.0,
        )
        self.assertEqual(
            parser.parse_args(["--fs-hz", "4000000"]).sample_rate_hz,
            4000000.0,
        )

    def test_dummy_geometry(self) -> None:
        geometry = demod.frame_geometry((0, 0, 0))
        self.assertEqual(geometry.name, "DUMMY")
        self.assertEqual(geometry.frame_len, 90 + 36 * 90)
        with self.assertRaises(ValueError):
            demod.frame_geometry((0, 1, 0))

    def test_prbs_bbheader_and_continuous_payload(self) -> None:
        # DFL=80 bits : le DATA FIELD fait exactement dix octets.
        first9 = bytes([0x42, 0, 0, 0, 0, 80, 0, 0, 0])
        header = first9 + bytes([demod.crc8_dvbs2(first9)])
        payload = bytes(range(10))
        clear = np.unpackbits(np.frombuffer(header + payload, dtype=np.uint8), bitorder="big")
        randomized = clear ^ demod.bb_prbs_sequence(clear.size)
        np.testing.assert_array_equal(demod.bb_descramble(randomized), clear)
        processed = demod.postprocess_bbframes({"bbframes": [randomized]})
        self.assertEqual(processed["postprocess"]["crc_valid_frames"], 1)
        self.assertEqual(processed["payload_bytes"], payload)
        self.assertTrue(processed["bbheader_reports"][0]["bbheader"]["crc_valid"])


if __name__ == "__main__":
    unittest.main()
