#
# This file is part of LiteDRAM.
#
# SPDX-License-Identifier: BSD-2-Clause

import random
import unittest

from migen import *

from litedram.core.dramcapture import _RewindFIFO


class TestRewindFIFO(unittest.TestCase):
    def run_random(self, depth, cycles, seed, p_we=0.6, p_re=0.6, p_commit=0.05, p_rewind=0.03):
        """Random pushes, reads, commits and rewinds against a Python model: every record read is
        the right one, nothing is lost while space remains, and space frees only on commit."""
        rng = random.Random(seed)
        dut = _RewindFIFO(16, depth)
        stats = {"reads": 0, "rewinds": 0, "full": 0}

        def gen():
            data    = []   # every record accepted, in order
            cm = rd = 0    # model pointers into `data`
            pending = []   # writes not yet readable (two-cycle latency is allowed)
            nxt = 0
            for _ in range(cycles):
                we, re = rng.random() < p_we, rng.random() < p_re
                commit, rewind = rng.random() < p_commit, rng.random() < p_rewind
                yield dut.we.eq(we); yield dut.din.eq(nxt & 0xffff)
                yield dut.re.eq(re); yield dut.commit.eq(commit); yield dut.rewind.eq(rewind)
                yield
                # Values seen in the cycle just simulated (before the clock edge).
                writable = (yield dut.writable)
                readable = (yield dut.readable)
                dout     = (yield dut.dout)
                level    = (yield dut.level)
                self.assertEqual(level, len(data) - cm)
                self.assertEqual(writable, int(level < depth))
                if readable:
                    self.assertLess(rd, len(data))
                    self.assertEqual(dout, data[rd] & 0xffff)
                if re and readable and not rewind:
                    rd += 1; stats["reads"] += 1
                if rewind:
                    rd = cm; stats["rewinds"] += 1
                elif commit:
                    cm = rd
                if we and writable:
                    data.append(nxt); nxt += 1
                elif we:
                    stats["full"] += 1
            # Drain: everything not committed is still readable, in order.
            yield dut.we.eq(0); yield dut.commit.eq(0); yield dut.rewind.eq(0); yield dut.re.eq(0)
            yield; yield
            yield dut.re.eq(1)
            while rd < len(data):
                yield
                if (yield dut.readable):
                    self.assertEqual((yield dut.dout), data[rd] & 0xffff)
                    rd += 1
            yield dut.re.eq(0)

        run_simulation(dut, gen())
        return stats

    def test_random_small(self):
        for seed in range(4):
            s = self.run_random(depth=16, cycles=3000, seed=seed)
            self.assertGreater(s["rewinds"], 10)
            self.assertGreater(s["full"], 10)

    def test_random_no_commit_fills(self):
        # Without commits, reads alone never free space: the FIFO fills and stays full.
        s = self.run_random(depth=8, cycles=500, seed=7, p_commit=0, p_rewind=0)
        self.assertGreater(s["full"], 100)

    def test_auto_commit(self):
        s = self.run_random(depth=32, cycles=3000, seed=3, p_commit=1.0, p_rewind=0)
        self.assertGreater(s["reads"], 1000)


if __name__ == "__main__":
    unittest.main()
