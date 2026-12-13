#
# This file is part of LiteDRAM.
#
# SPDX-License-Identifier: BSD-2-Clause

import unittest

from migen import *

from litedram.phy import dfi
from litedram.core.dfimonitor import LiteDRAMDFIMonitor

# (cs_n, ras_n, cas_n, we_n) for each command, active low.
CMDS = {
    "nop": (0, 1, 1, 1),
    "des": (1, 0, 0, 0),  # Deselected: must not count whatever ras/cas/we say.
    "act": (0, 0, 1, 1),
    "rd":  (0, 1, 0, 1),
    "wr":  (0, 1, 0, 0),
    "pre": (0, 0, 1, 0),
    "ref": (0, 0, 0, 1),
    "mrs": (0, 0, 0, 0),
}


class TestDFIMonitor(unittest.TestCase):
    def run_sequence(self, nphases, sequence):
        # sequence: list of cycles; each cycle is a list (one per phase) of (cmd, bank, a10, rden, wren).
        d = dfi.Interface(addressbits=13, bankbits=2, nranks=1, databits=16, nphases=nphases)
        dut = LiteDRAMDFIMonitor(d)
        result = {}

        def set_phase(p, cmd, bank, a10, rden, wren):
            cs_n, ras_n, cas_n, we_n = CMDS[cmd]
            yield p.cs_n.eq(cs_n)
            yield p.ras_n.eq(ras_n)
            yield p.cas_n.eq(cas_n)
            yield p.we_n.eq(we_n)
            yield p.bank.eq(bank)
            yield p.address.eq(a10 << 10)
            yield p.rddata_en.eq(rden)
            yield p.wrdata_en.eq(wren)

        def gen():
            # The CSR's own logic is only elaborated by a CSR bank, so drive its fields directly.
            f = dut.control.fields
            # Commands before enable must not count.
            for p in d.phases:
                yield from set_phase(p, "rd", 0, 0, 1, 0)
            yield
            yield f.reset.eq(1)
            yield
            yield f.reset.eq(0)
            yield f.enable.eq(1)
            for cycle in sequence:
                for p, c in zip(d.phases, cycle):
                    yield from set_phase(p, *c)
                yield
            for p in d.phases:
                yield from set_phase(p, "nop", 0, 0, 0, 0)
            yield
            yield f.enable.eq(0)  # disable -> snapshot
            yield
            # Commands after disable must not count.
            for p in d.phases:
                yield from set_phase(p, "wr", 1, 0, 0, 1)
            for _ in range(4):
                yield
            for n in dut.counter_names:
                result[n] = (yield getattr(dut, n).status)

        run_simulation(dut, gen())
        return result

    def test_single_phase(self):
        seq = [
            [("act", 1, 0, 0, 0)],
            [("rd",  1, 0, 1, 0)],
            [("rd",  1, 1, 1, 0)],   # read + auto-precharge
            [("wr",  2, 0, 0, 1)],
            [("wr",  2, 1, 0, 1)],   # write + auto-precharge
            [("pre", 3, 0, 0, 0)],
            [("pre", 0, 1, 0, 0)],   # precharge all
            [("ref", 0, 0, 0, 0)],
            [("mrs", 0, 0, 0, 0)],
            [("des", 0, 0, 0, 0)],
            [("nop", 0, 0, 0, 0)],
        ]
        r = self.run_sequence(1, seq)
        self.assertEqual(r["reads"], 2)
        self.assertEqual(r["reads_ap"], 1)
        self.assertEqual(r["writes"], 2)
        self.assertEqual(r["writes_ap"], 1)
        self.assertEqual(r["activates"], 1)
        self.assertEqual(r["precharges"], 1)
        self.assertEqual(r["precharge_alls"], 1)
        self.assertEqual(r["refreshes"], 1)
        self.assertEqual(r["mode_regs"], 1)
        self.assertEqual(r["rd_data"], 2)
        self.assertEqual(r["wr_data"], 2)
        self.assertEqual(r["bank1_reads"], 2)
        self.assertEqual(r["bank1_activates"], 1)
        self.assertEqual(r["bank2_writes"], 2)
        self.assertEqual(r["bank0_reads"], 0)
        self.assertEqual(r["cycles"], len(seq) + 1)

    def test_two_phases(self):
        seq = [
            [("act", 0, 0, 0, 0), ("act", 3, 0, 0, 0)],
            [("rd",  0, 0, 1, 0), ("rd",  3, 0, 1, 0)],
            [("rd",  0, 0, 1, 0), ("nop", 0, 0, 0, 0)],
            [("wr",  3, 1, 0, 1), ("ref", 0, 0, 0, 0)],
        ]
        r = self.run_sequence(2, seq)
        self.assertEqual(r["activates"], 2)
        self.assertEqual(r["reads"], 3)
        self.assertEqual(r["writes"], 1)
        self.assertEqual(r["writes_ap"], 1)
        self.assertEqual(r["refreshes"], 1)
        self.assertEqual(r["rd_data"], 3)
        self.assertEqual(r["bank0_reads"], 2)
        self.assertEqual(r["bank3_reads"], 1)
        self.assertEqual(r["bank3_writes"], 1)
        self.assertEqual(r["bank3_activates"], 1)
        self.assertEqual(r["cycles"], len(seq) + 1)


if __name__ == "__main__":
    unittest.main()
