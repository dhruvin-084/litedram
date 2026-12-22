#
# This file is part of LiteDRAM.
#
# SPDX-License-Identifier: BSD-2-Clause

import random
import unittest

from migen import *

from litedram.phy import dfi
from litedram.common import GeomSettings
from litedram.core.dramcapture import LiteDRAMWriteCapture, decode_records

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

    def packed_capture(self, writes, pack=1, fifo_depth=64, limit=None, ready_rate=1.0, seed=1,
        gap_markers=False, bursty=False):
        """Feed `writes` = [(addr, data, mask) or None (idle cycle)] one per cycle (opening rows as
        needed) while draining the stream with the given duty cycle. Returns (words, dropped)."""
        rng  = random.Random(seed)
        geom = GeomSettings(bankbits=BANKBITS, rowbits=ROWBITS, colbits=COLBITS)
        d    = dfi.Interface(addressbits=max(ROWBITS, COLBITS), bankbits=BANKBITS, nranks=1, databits=16, nphases=1)
        dut  = LiteDRAMWriteCapture(d, geom, fifo_depth=fifo_depth, with_stream=True, with_pack=True,
            with_gap_markers=gap_markers)
        words, dropped, done = [], [0], [False]

        def drive():
            p, f = d.phases[0], dut.control.fields
            yield p.cs_n.eq(1)
            yield dut.pack.storage.eq(pack)
            if limit is not None:
                yield dut.limit.storage.eq(limit)
            yield f.reset.eq(1); yield
            yield f.reset.eq(0); yield f.enable.eq(1); yield; yield
            rows = {}
            for w in writes:
                if w is None:
                    yield p.cs_n.eq(1); yield
                    continue
                addr, data, mask = w
                col  = addr & (2**COLBITS - 1)
                bank = (addr >> COLBITS) & (2**BANKBITS - 1)
                row  = addr >> (COLBITS + BANKBITS)
                if rows.get(bank) != row:
                    rows[bank] = row
                    yield p.cs_n.eq(0); yield p.ras_n.eq(0); yield p.cas_n.eq(1); yield p.we_n.eq(1)
                    yield p.bank.eq(bank); yield p.address.eq(row); yield p.wrdata_en.eq(0); yield
                yield p.cs_n.eq(0); yield p.ras_n.eq(1); yield p.cas_n.eq(0); yield p.we_n.eq(0)
                yield p.bank.eq(bank); yield p.address.eq(col)
                yield p.wrdata.eq(data); yield p.wrdata_mask.eq(mask); yield p.wrdata_en.eq(1); yield
            yield p.cs_n.eq(1); yield; yield; yield
            # level_sig counts every word not drained yet, including the one being assembled.
            while (yield dut.level_sig):
                yield
            dropped[0] = (yield dut.dropped.status)
            for _ in range(100):
                yield
            done[0] = True

        @passive
        def drain():
            while True:
                if (yield dut.source.valid) and (yield dut.source.ready):
                    words.append((yield dut.source.record))
                if bursty: # Long stalls, then full speed (like an SD write, then card busy).
                    stall = (len(words) // 8) % 2 == 1 and rng.random() > ready_rate
                    yield dut.source.ready.eq(int(not stall))
                else:
                    yield dut.source.ready.eq(int(rng.random() < ready_rate))
                yield

        run_simulation(dut, [drive(), drain()])
        return words, dropped[0]

    def test_pack_line(self):
        # A run of 8 writes takes 3 words, and decodes back.
        writes = [(0x123450 + i, 0x1000 + i, 0) for i in range(8)]
        words, dropped = self.packed_capture(writes)
        self.assertEqual(dropped, 0)
        self.assertEqual(len(words), 3)
        self.assertEqual(decode_records(words), writes)

    def test_pack_disabled(self):
        # pack=0: one word per write, in the unpacked layout.
        writes = [(0x10 + i, i, 0) for i in range(5)]
        words, dropped = self.packed_capture(writes, pack=0)
        self.assertEqual(words, [a | (d << 24) | (m << 40) for a, d, m in writes])

    def random_writes(self, rng, n):
        writes, addr = [], 0
        while sum(w is not None for w in writes) < n:
            if rng.random() < 0.8:
                addr = rng.randrange(2**24 - 64)
            for _ in range(rng.randrange(1, 20)):
                mask = 0 if rng.random() < 0.95 else rng.choice([1, 2])
                writes.append((addr, rng.randrange(2**16), mask))
                addr += 1
                if rng.random() < 0.05:
                    writes += [None]*rng.choice([1, 3, 63, 64, 65, 66, 67, 100])
        return writes

    def test_pack_random(self):
        for seed in range(6):
            writes = self.random_writes(random.Random(seed), 600)
            for pack in [0, 1]:
                words, dropped = self.packed_capture(writes, pack=pack, fifo_depth=1024, seed=seed)
                self.assertEqual(dropped, 0)
                self.assertEqual(decode_records(words), [w for w in writes if w is not None])

    def check_overflow(self, pack, limit):
        # Slow drain, so words get dropped: what is kept must be an exact subsequence of the writes
        # (right data at the right address), and kept + dropped must be the total.
        for seed in range(8):
            writes = self.random_writes(random.Random(100 + seed), 800)
            expect = [w for w in writes if w is not None]
            words, dropped = self.packed_capture(writes, pack=pack, limit=limit,
                ready_rate=0.04 if pack else 0.1, seed=seed)
            got = decode_records(words)
            self.assertGreater(dropped, 0)
            self.assertEqual(len(got) + dropped, len(expect))
            it = iter(expect)
            self.assertTrue(all(w in it for w in got), "kept writes are not a subsequence")

    def test_overflow_raw(self):
        self.check_overflow(pack=0, limit=None)

    def test_overflow_raw_limit(self):
        self.check_overflow(pack=0, limit=24)

    def test_overflow_packed(self):
        self.check_overflow(pack=1, limit=None)

    def test_overflow_packed_limit(self):
        self.check_overflow(pack=1, limit=24)

    # Gap markers ----------------------------------------------------------------------------------

    def check_gaps(self, writes, words, dropped):
        """Every lost write is covered by GAP marker(s) at exactly the place it was lost: walk the
        expected writes; a marker must stand wherever writes are missing, with the right count
        and an address range that holds them, and nowhere else."""
        expect = [w for w in writes if w is not None]
        gaps   = []
        got    = decode_records(words, gaps)
        self.assertEqual(len(got) + dropped, len(expect))
        markers = {}
        for idx, lo, hi, count in gaps:
            self.assertGreater(count, 0)
            self.assertLessEqual(lo, hi)
            markers.setdefault(idx, []).append((lo, hi, count))
        e = 0
        for k in range(len(got) + 1):
            # Writes lost before kept write k.
            lost = []
            if k < len(got):
                while expect[e] != got[k]:
                    lost.append(expect[e]); e += 1
                e += 1
            else:
                lost = expect[e:]
            here = markers.pop(k, [])
            if not lost:
                self.assertEqual(here, [], f"GAP marker with no loss before write {k}")
                continue
            self.assertNotEqual(here, [], f"{len(lost)} writes lost before write {k} with no GAP marker")
            total = sum(c for _, _, c in here)
            if total < 1023:
                self.assertEqual(total, len(lost))
            lo = min(l for l, _, _ in here); hi = max(h for _, h, _ in here)
            for a, _, _ in lost:
                self.assertTrue(lo <= a <= hi, f"lost address 0x{a:x} outside GAP 0x{lo:x}..0x{hi:x}")
        self.assertEqual(markers, {})
        return gaps

    def test_gap_markers(self):
        for pack, limit in [(0, None), (1, None), (0, 24), (1, 24)]:
            for seed in range(6):
                writes = self.random_writes(random.Random(200 + seed), 800)
                words, dropped = self.packed_capture(writes, pack=pack, limit=limit,
                    ready_rate=0.04 if pack else 0.1, seed=seed, gap_markers=True)
                self.assertGreater(dropped, 0)
                self.assertGreater(len(self.check_gaps(writes, words, dropped)), 0)

    def test_gap_markers_bursty(self):
        # Long drain stalls, then full speed: few, large gaps.
        for pack in [0, 1]:
            for seed in range(6):
                writes = self.random_writes(random.Random(300 + seed), 1500)
                words, dropped = self.packed_capture(writes, pack=pack, limit=24, ready_rate=0.02,
                    seed=seed, gap_markers=True, bursty=True)
                self.assertGreater(dropped, 0)
                self.check_gaps(writes, words, dropped)

    def test_gap_count_saturates(self):
        # One huge loss: the marker count saturates at 1023 (the dropped CSR stays exact).
        writes = [(0x1000 + i, i & 0xffff, 0) for i in range(3000)]
        words, dropped = self.packed_capture(writes, pack=0, limit=8, ready_rate=0.0005,
            gap_markers=True)
        gaps = self.check_gaps(writes, words, dropped)
        self.assertGreater(dropped, 1023)
        self.assertIn(1023, [c for _, _, _, c in gaps])

    def test_no_gap_without_loss(self):
        for seed in range(3):
            writes = self.random_writes(random.Random(400 + seed), 600)
            for pack in [0, 1]:
                words, dropped = self.packed_capture(writes, pack=pack, fifo_depth=1024, seed=seed,
                    gap_markers=True)
                self.assertEqual(dropped, 0)
                self.assertEqual([w for w in words if w >> 62 == 3], [])
                self.assertEqual(decode_records(words), [w for w in writes if w is not None])


if __name__ == "__main__":
    unittest.main()
