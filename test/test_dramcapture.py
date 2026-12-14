#
# This file is part of LiteDRAM.
#
# SPDX-License-Identifier: BSD-2-Clause

import unittest

from migen import *

from litedram.phy import dfi
from litedram.common import GeomSettings
from litedram.core.dramcapture import LiteDRAMWriteCapture

# (cs_n, ras_n, cas_n, we_n), active low.
CMD = {
    "nop": (0, 1, 1, 1),
    "act": (0, 0, 1, 1),
    "rd":  (0, 1, 0, 1),
    "wr":  (0, 1, 0, 0),
}

# IS42S16160 geometry.
BANKBITS, ROWBITS, COLBITS = 2, 13, 9


def word_addr(row, bank, col):
    return (row << (BANKBITS + COLBITS)) | (bank << COLBITS) | col


class TestWriteCapture(unittest.TestCase):
    def capture(self, script, base=0, bound=0):
        """script: list of (cmd, bank, addr, wrdata, wrdata_en, wrdata_mask). Returns popped records
        as (addr, data, mask), the overflow flag, and the dropped count."""
        geom = GeomSettings(bankbits=BANKBITS, rowbits=ROWBITS, colbits=COLBITS)
        d   = dfi.Interface(addressbits=max(ROWBITS, COLBITS), bankbits=BANKBITS, nranks=1, databits=16, nphases=1)
        dut = LiteDRAMWriteCapture(d, geom, address_align=0, fifo_depth=64)
        recs = []
        ovf  = [0]
        drp  = [0]

        def drive(cmd, bank, addr, wrdata, wren, mask):
            cs_n, ras_n, cas_n, we_n = CMD[cmd]
            p = d.phases[0]
            yield p.cs_n.eq(cs_n); yield p.ras_n.eq(ras_n); yield p.cas_n.eq(cas_n); yield p.we_n.eq(we_n)
            yield p.bank.eq(bank); yield p.address.eq(addr)
            yield p.wrdata.eq(wrdata); yield p.wrdata_en.eq(wren); yield p.wrdata_mask.eq(mask)

        def gen():
            f = dut.control.fields
            yield dut.base.storage.eq(base)
            yield dut.bound.storage.eq(bound)
            yield f.reset.eq(1); yield
            yield f.reset.eq(0); yield f.enable.eq(1)
            for step in script:
                yield from drive(*step); yield
            yield from drive("nop", 0, 0, 0, 0, 0); yield
            yield f.enable.eq(0)
            # Let the (pipelined, buffered) FIFO flush before draining.
            for _ in range(8):
                yield
            # Drain the FIFO.
            for _ in range(400):
                if not (yield dut.status.fields.readable):
                    break
                lo = (yield dut.rd_lo.status)
                hi = (yield dut.rd_hi.status)
                rec = lo | (hi << 32)
                a = rec & ((1 << (BANKBITS + ROWBITS + COLBITS)) - 1)
                dta = (rec >> (BANKBITS + ROWBITS + COLBITS)) & 0xffff
                msk = (rec >> (BANKBITS + ROWBITS + COLBITS + 16)) & 0x3
                recs.append((a, dta, msk))
                yield dut.rd_next.re.eq(1); yield
                yield dut.rd_next.re.eq(0); yield
            ovf[0] = (yield dut.status.fields.overflow)
            drp[0] = (yield dut.dropped.status)

        run_simulation(dut, gen())
        return recs, ovf[0], drp[0]

    def test_basic_write(self):
        # Open row 0x1234 on bank 1, write two words, auto-precharge-style second write.
        recs, ovf, drp = self.capture([
            ("act", 1, 0x1234, 0, 0, 0),
            ("wr",  1, 0x010,  0xbeef, 1, 0b00),
            ("wr",  1, 0x011,  0xf00d, 1, 0b00),
        ])
        self.assertEqual(ovf, 0)
        self.assertEqual(drp, 0)
        self.assertEqual(recs, [
            (word_addr(0x1234, 1, 0x010), 0xbeef, 0b00),
            (word_addr(0x1234, 1, 0x011), 0xf00d, 0b00),
        ])

    def test_multiple_banks(self):
        # Interleaved banks, each with its own open row.
        recs, ovf, drp = self.capture([
            ("act", 0, 0x0001, 0, 0, 0),
            ("act", 2, 0x1abc, 0, 0, 0),
            ("wr",  0, 0x005, 0x1111, 1, 0),
            ("wr",  2, 0x080, 0x2222, 1, 0),
            ("act", 0, 0x0002, 0, 0, 0),   # reopen bank 0 on a new row
            ("wr",  0, 0x005, 0x3333, 1, 0),
        ])
        self.assertEqual(ovf, 0)
        self.assertEqual(drp, 0)
        self.assertEqual(recs, [
            (word_addr(0x0001, 0, 0x005), 0x1111, 0),
            (word_addr(0x1abc, 2, 0x080), 0x2222, 0),
            (word_addr(0x0002, 0, 0x005), 0x3333, 0),
        ])

    def test_mask(self):
        # Masked writes: mask bit high = that byte not written (DFI DM convention).
        recs, ovf, drp = self.capture([
            ("act", 3, 0x0010, 0, 0, 0),
            ("wr",  3, 0x000, 0x00cd, 1, 0b10),   # only low byte written
            ("wr",  3, 0x001, 0xab00, 1, 0b01),   # only high byte written
        ])
        self.assertEqual(ovf, 0)
        self.assertEqual(drp, 0)
        self.assertEqual(recs, [
            (word_addr(0x0010, 3, 0x000), 0x00cd, 0b10),
            (word_addr(0x0010, 3, 0x001), 0xab00, 0b01),
        ])

    def test_filter(self):
        # Only writes whose word address is in [base, bound) are captured.
        base  = word_addr(0x0100, 0, 0)
        bound = word_addr(0x0101, 0, 0)
        recs, ovf, drp = self.capture([
            ("act", 0, 0x00ff, 0, 0, 0),
            ("wr",  0, 0x000, 0xdead, 1, 0),   # row 0x00ff: below base, dropped
            ("act", 0, 0x0100, 0, 0, 0),
            ("wr",  0, 0x001, 0xcafe, 1, 0),   # row 0x0100: in window
            ("act", 0, 0x0101, 0, 0, 0),
            ("wr",  0, 0x002, 0xbabe, 1, 0),   # row 0x0101: at bound, dropped
        ], base=base, bound=bound)
        self.assertEqual(ovf, 0)
        self.assertEqual(drp, 0)
        self.assertEqual(recs, [(word_addr(0x0100, 0, 0x001), 0xcafe, 0)])

    def test_reads_not_captured(self):
        recs, ovf, drp = self.capture([
            ("act", 1, 0x0001, 0, 0, 0),
            ("rd",  1, 0x000, 0, 0, 0),
            ("wr",  1, 0x000, 0x1234, 1, 0),
        ])
        self.assertEqual(ovf, 0)
        self.assertEqual(drp, 0)
        self.assertEqual(recs, [(word_addr(0x0001, 1, 0x000), 0x1234, 0)])

    def test_stream_drain(self):
        # with_stream=True: records come out of the stream endpoint instead of the CSR rd path.
        geom = GeomSettings(bankbits=BANKBITS, rowbits=ROWBITS, colbits=COLBITS)
        d    = dfi.Interface(addressbits=max(ROWBITS, COLBITS), bankbits=BANKBITS, nranks=1, databits=16, nphases=1)
        dut  = LiteDRAMWriteCapture(d, geom, address_align=0, fifo_depth=64, with_stream=True)
        recs = []

        def drive(cmd, bank, addr, wrdata, wren, mask):
            cs_n, ras_n, cas_n, we_n = CMD[cmd]
            p = d.phases[0]
            yield p.cs_n.eq(cs_n); yield p.ras_n.eq(ras_n); yield p.cas_n.eq(cas_n); yield p.we_n.eq(we_n)
            yield p.bank.eq(bank); yield p.address.eq(addr)
            yield p.wrdata.eq(wrdata); yield p.wrdata_en.eq(wren); yield p.wrdata_mask.eq(mask)

        def gen():
            f = dut.control.fields
            yield dut.base.storage.eq(0); yield dut.bound.storage.eq(0)
            yield f.reset.eq(1); yield
            yield f.reset.eq(0); yield f.enable.eq(1)
            for step in [
                ("act", 1, 0x0001, 0, 0, 0),
                ("wr",  1, 0x010, 0xbeef, 1, 0),
                ("wr",  1, 0x011, 0xf00d, 1, 0),
                ("wr",  1, 0x012, 0x0bad, 1, 0b10),
            ]:
                yield from drive(*step); yield
            yield from drive("nop", 0, 0, 0, 0, 0); yield
            yield f.enable.eq(0)
            for _ in range(8): yield
            # Drain via the stream endpoint: read the head, pulse ready one cycle to pop, settle.
            for _ in range(400):
                if (yield dut.source.valid):
                    rec = (yield dut.source.record)
                    a = rec & ((1 << (BANKBITS + ROWBITS + COLBITS)) - 1)
                    dta = (rec >> (BANKBITS + ROWBITS + COLBITS)) & 0xffff
                    msk = (rec >> (BANKBITS + ROWBITS + COLBITS + 16)) & 0x3
                    recs.append((a, dta, msk))
                    yield dut.source.ready.eq(1); yield; yield dut.source.ready.eq(0); yield
                else:
                    yield
                    if len(recs) >= 3:
                        break

        run_simulation(dut, gen())
        self.assertEqual(recs, [
            (word_addr(0x0001, 1, 0x010), 0xbeef, 0),
            (word_addr(0x0001, 1, 0x011), 0xf00d, 0),
            (word_addr(0x0001, 1, 0x012), 0x0bad, 0b10),
        ])

    def test_overflow(self):
        # More in-window writes than the FIFO can hold -> overflow flag set.
        script = [("act", 0, 0x0000, 0, 0, 0)]
        for i in range(70):   # fifo_depth is 64
            script.append(("wr", 0, i & 0x1ff, i, 1, 0))
        recs, ovf, drp = self.capture(script)
        self.assertEqual(ovf, 1)
        # 70 in-window writes, FIFO holds 64 -> at least some dropped, and the drop count is
        # positive and consistent with the overrun (not wrapped to a tiny value).
        self.assertGreater(drp, 0)
        self.assertLessEqual(drp, 70)
        # Records retained never exceed the FIFO capacity (depth + the 1-entry output buffer of
        # SyncFIFOBuffered).
        self.assertLessEqual(len(recs), 65)


if __name__ == "__main__":
    unittest.main()
