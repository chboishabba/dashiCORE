import struct
import unittest
import numpy as np
import gpu_dashi_x369_packet as packet


def wire(shards):
    out = bytearray(b"X369DP01")
    def words(*values):
        out.extend(struct.pack("<" + "I" * len(values), *values))
    words(len(shards))
    for score, decision, pages in shards:
        words(score, decision, len(pages))
        for vocab, digits, prior, rows, requests in pages:
            words(vocab, digits, prior, len(rows), len(requests))
            for row in rows + requests:
                words(*row)
    return bytes(out)


class DiscoveryWireTests(unittest.TestCase):
    def test_exact_words_and_shard_offsets(self):
        rows = [[0, 0xffffffff, 0xffffffff, 0xffffffff, 1, 9]]
        requests = [[0, 1, 0, 0, 1, 0xffffffff, 0xffffffff]]
        raw = wire([(0, 0, [(3, 1, 0, rows, requests)]),
                    (1, 0, [(3, 1, 1, rows, requests)])])
        decoded = packet.decode_history_discovery(raw)
        self.assertEqual(decoded["schema"], "x369.history-discovery-shards.v1")
        for shard in decoded["shards"]:
            np.testing.assert_array_equal(np.asarray(shard["packet"]["rows"]), rows)
            np.testing.assert_array_equal(np.asarray(shard["packet"]["requests"]), requests)
        self.assertEqual(decoded["shards"][1]["packet"]["prior_scores"], 1)

    def test_single_shard_and_reject_truncation_or_trailing_bytes(self):
        raw = wire([(0, 0, [(3, 1, 0, [[1, 2, 3, 4, 5, 6]], [[0]*7])])])
        self.assertEqual(packet.decode_history_discovery(raw)["schema"], "x369.history-discovery.v3")
        for bad in (raw[:-1], raw + b"x", raw[:12]):
            with self.assertRaises(ValueError):
                packet.decode_history_discovery(bad)

if __name__ == "__main__":
    unittest.main()
