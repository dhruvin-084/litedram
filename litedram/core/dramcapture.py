#
# This file is part of LiteDRAM.
#
# SPDX-License-Identifier: BSD-2-Clause

"""LiteDRAM write capture.

Passively observes the DFI between the controller and the PHY (the same tap as the DFI monitor)
and records every WRITE as (word address, data, byte mask), so the sequence of writes can be
replayed offline to reconstruct the contents of memory.

A WRITE command on the bus carries only bank + column; the row came from the ACTIVATE that opened
that bank. This module tracks the open row per bank and forms the full word address in hardware, so
each captured record is already a self-contained (addr, data, mask) triple:

    addr = (open_row[bank] << (bankbits + colbits)) | (bank << colbits) | column   (ROW_BANK_COL)

Records go into a FIFO that software drains. An address-range filter keeps only writes into the
region of interest. An overflow flag marks that any record was dropped and a `dropped` counter
counts how many: a dropped write is a hole in the reconstruction, so for a complete image software
must check that dropped reads 0. For an overflow-tolerant sink (e.g. an SD card that cannot always
keep up) software instead records the running `dropped` value so the loss is visible offline.

Scope: implemented for SDR geometry (address_align == 0, colbits <= 10, nphases == 1), which is the
ULX3S IS42S16160 at SDRAM rate 1:1. DDR / rate 1:2 need the burst-align and A10-skip handling of
litedram.core.bankmachine._AddressSlicer and are left for later; the constructor asserts the
assumptions so a mismatch fails loudly at elaboration.
"""

from migen import *
from migen.genlib.fifo import SyncFIFOBuffered
from migen.fhdl.specials import READ_FIRST

from litex.gen import *

from litex.soc.interconnect.csr import *
from litex.soc.interconnect import stream

# Run Packing --------------------------------------------------------------------------------------
#
# Memory writes mostly come in runs of consecutive addresses (cache line write-backs), so repeating
# the address in every record wastes most of the space. With with_pack, the capture stores 64-bit
# words, tagged in bits [62:64]:
#
#   tag 0, RAW  : addr[0:24]  data[24:40]  mask[40:42]         one write (same layout as unpacked)
#   tag 1, START: addr[0:24]  data0[24:40] data1[40:56]        count[56:58] = 1..2 writes
#   tag 2, CONT : data0[0:16] data1[16:32] data2[32:48]        count[56:58] = 1..3 writes, at the
#                 addresses that follow the last write of the previous START/CONT word
#
# START/CONT only hold full (unmasked) writes. An 8-write run takes 3 words instead of 8. When a word
# is dropped (FIFO full) the next one is never a CONT, so a loss cannot shift later addresses.
#
# With with_gap_markers, a loss is also marked in the stream itself, where it happened:
#
#   tag 3, GAP  : lo[0:24] hi[24:48] count[48:58] bits[58:62] = 0
#                 `count` writes (saturating at 1023) were dropped here, all with word addresses in
#                 lo..hi (inclusive). The words before the marker were stored before the loss, the
#                 words after it after the loss.
#
# The marker is stored as soon as there is room again, ahead of any newer word (one more word can
# be dropped while it waits, and is counted in the same marker). The `dropped` CSR stays exact.

TAG_RAW   = 0
TAG_START = 1
TAG_CONT  = 2
TAG_GAP   = 3
GAP_COUNT_MAX = 2**10 - 1

def decode_gap(w):
    """GAP word -> (lo, hi, count)."""
    return (w & 0xffffff, (w >> 24) & 0xffffff, (w >> 48) & 0x3ff)

def decode_records(words, gaps=None):
    """Decode 64-bit capture words into a list of (addr, data, mask). Pad words (mask 0b11) are
    skipped. Works for both unpacked and packed captures. GAP words are appended to `gaps` as
    (index of the next write, lo, hi, count) when a list is given."""
    writes    = []
    next_addr = None
    for w in words:
        tag   = (w >> 62) & 0x3
        count = (w >> 56) & 0x3
        if tag == TAG_RAW:
            mask = (w >> 40) & 0x3
            if mask != 0x3:
                writes.append((w & 0xffffff, (w >> 24) & 0xffff, mask))
                next_addr = None
        elif tag == TAG_START:
            assert 1 <= count <= 2
            next_addr = w & 0xffffff
            for i in range(count):
                writes.append((next_addr, (w >> (24 + 16*i)) & 0xffff, 0))
                next_addr += 1
        elif tag == TAG_CONT:
            assert next_addr is not None, "CONT word without a preceding START/CONT"
            assert 1 <= count <= 3
            for i in range(count):
                writes.append((next_addr, (w >> (16*i)) & 0xffff, 0))
                next_addr += 1
        elif (w >> 58) & 0xf == 0:
            next_addr = None
            if gaps is not None:
                gaps.append((len(writes),) + decode_gap(w))
        else:
            raise ValueError(f"unknown capture word tag: 0x{w:016x}")
    return writes

class _RunPacker(LiteXModule):
    """Merge a stream of writes into tagged words (see above), at up to one write per cycle.

    `space` tells whether an emitted word will fit; if not, it is dropped and `drop_count` writes
    are reported lost. An unfinished word is emitted after `idle_cycles` without a write.
    """
    WIDTH = 60 # Bits stored: 58 payload/count bits + 2 tag bits (expanded to 64 by `expand`).

    def __init__(self, idle_cycles=64):
        self.reset    = Signal()
        self.enable   = Signal() # 0: every write is emitted as a RAW word.
        self.in_valid = Signal()
        self.in_addr  = Signal(24)
        self.in_data  = Signal(16)
        self.in_mask  = Signal(2)
        self.space    = Signal()

        self.out_valid  = Signal()
        self.out_word   = Signal(self.WIDTH)
        self.drop       = Signal()
        self.drop_count = Signal(2)
        self.drop_addr  = Signal(24) # First write address of the dropped word.
        self.pending    = Signal() # A word is being assembled (not emitted yet).

        # # #

        tag       = Signal(2)
        count     = Signal(2)
        payload   = Signal(56)
        chain     = Signal()   # The last write can be continued by a CONT word.
        next_addr = Signal(24)
        idle      = Signal(max=idle_cycles + 1)

        packable = Signal()
        follows  = Signal()
        append   = Signal()
        emit     = Signal()
        timeout  = Signal()
        self.comb += [
            timeout.eq(idle == idle_cycles),
            packable.eq(self.enable & (self.in_mask == 0)),
            follows.eq(packable & chain & (self.in_addr == next_addr)),
            append.eq(self.pending & ~timeout & follows & ( # Not while the word is leaving.
                ((tag == TAG_START) & (count < 2)) |
                ((tag == TAG_CONT)  & (count < 3)))),
            emit.eq(self.pending & ((self.in_valid & ~append) | timeout)),
            self.out_valid.eq(emit & self.space),
            self.out_word.eq(Cat(payload, count, tag)),
            self.drop.eq(emit & ~self.space),
            self.drop_count.eq(count),
        ]
        word_addr = Signal(24)
        self.comb += self.drop_addr.eq(word_addr)
        self.sync += [
            If(emit,
                self.pending.eq(0),
                If(self.drop, chain.eq(0)),
            ),
            If(self.in_valid,
                idle.eq(0),
                next_addr.eq(self.in_addr + 1),
                chain.eq(packable),
                If(append,
                    count.eq(count + 1),
                    If(tag == TAG_START,
                        payload[40:56].eq(self.in_data),
                    ).Elif(count == 1,
                        payload[16:32].eq(self.in_data),
                    ).Else(
                        payload[32:48].eq(self.in_data),
                    )
                ).Else(
                    self.pending.eq(1),
                    count.eq(1),
                    word_addr.eq(self.in_addr),
                    If(follows & ~self.drop,
                        tag.eq(TAG_CONT),
                        payload.eq(self.in_data),
                    ).Elif(packable,
                        tag.eq(TAG_START),
                        payload.eq(Cat(self.in_addr, self.in_data)),
                    ).Else(
                        tag.eq(TAG_RAW),
                        payload.eq(Cat(self.in_addr, self.in_data, self.in_mask)),
                    )
                )
            ).Elif(self.pending & ~emit,
                idle.eq(idle + 1),
            ).Else(
                idle.eq(0),
            ),
            If(self.reset,
                self.pending.eq(0),
                chain.eq(0),
                idle.eq(0),
            ),
        ]

    @staticmethod
    def expand(word):
        """Stored word -> 64-bit capture word. The count is only defined for tagged words."""
        tag = word[58:60]
        return Cat(word[:56], Mux(tag == TAG_RAW, 0, word[56:58]), C(0, 4), tag)

# Write Capture ------------------------------------------------------------------------------------

# Rewindable FIFO ---------------------------------------------------------------------------------

class _RewindFIFO(Module):
    """Block RAM FIFO whose reads can be undone.

    Reads (`re`) advance a read pointer but do not free space; `commit` frees everything read so
    far, `rewind` moves the read pointer back to the last commit so those records are read again.
    A drain that writes records to a medium that can fail commits only once the write is known
    good, and rewinds and retries on a failure: a failed write costs time, not records.

    `level` = records held (written, not committed): it decides `writable`. `avail` = records that
    can be read now. Same port names as SyncFIFOBuffered (first-word-fall-through `dout`).
    """
    def __init__(self, width, depth):
        assert depth >= 2 and (depth & (depth - 1)) == 0, "_RewindFIFO: depth must be a power of 2"
        n = log2_int(depth)
        self.we       = Signal()
        self.din      = Signal(width)
        self.writable = Signal()
        self.re       = Signal()
        self.readable = Signal()
        self.dout     = Signal(width)
        self.level    = Signal(n + 1)
        self.avail    = Signal(n + 1)
        self.commit   = Signal()
        self.rewind   = Signal()

        # # #

        mem   = Memory(width, depth)
        wport = mem.get_port(write_capable=True)
        rport = mem.get_port(async_read=False, mode=READ_FIRST)
        self.specials += mem, wport, rport

        wr      = Signal(n + 1) # Next slot to write.
        wr_d    = Signal(n + 1) # wr one cycle late: a slot is readable only once its write has
                                # landed (the read port is read-first).
        rd      = Signal(n + 1) # Next slot to read.
        cm      = Signal(n + 1) # Oldest slot not yet committed.
        rd_next = Signal(n + 1)
        do_we   = Signal()
        do_re   = Signal()
        self.comb += [
            self.level.eq(wr - cm),
            self.avail.eq(wr_d - rd),
            self.writable.eq(self.level < depth),
            self.readable.eq(self.avail != 0),
            do_we.eq(self.we & self.writable),
            do_re.eq(self.re & self.readable),
            rd_next.eq(Mux(self.rewind, cm, rd + do_re)),
            wport.adr.eq(wr[:n]),
            wport.dat_w.eq(self.din),
            wport.we.eq(do_we),
            # The read port is addressed with the next read pointer, so dout is the head record
            # on the cycle the pointer gets there.
            rport.adr.eq(rd_next[:n]),
            self.dout.eq(rport.dat_r),
        ]
        self.sync += [
            wr.eq(wr + do_we),
            wr_d.eq(wr),
            rd.eq(rd_next),
            If(self.commit & ~self.rewind, cm.eq(rd_next)),
        ]

# Write Capture ------------------------------------------------------------------------------------

class LiteDRAMWriteCapture(LiteXModule):
    """Capture (word address, data, mask) of every WRITE on a DFI interface.

    Parameters
    ----------
    dfi : dfi.Interface
        DFI to observe (typically `phy.dfi`). Only read, never driven.
    geom_settings : GeomSettings
        SDRAM geometry (bankbits, rowbits, colbits); the controller's `module.geom_settings`.
    address_align : int
        Burst alignment (log2 of burst length); 0 for SDR.
    fifo_depth : int
        Records (words with with_pack) held on chip.
    with_pack : bool
        Store tagged 64-bit words that can hold several consecutive writes (see Run Packing). Adds
        the `pack` CSR (0 = one write per word) and the `limit` CSR (usable FIFO depth).

    CSRs
    ----
    control  : enable (capture while set), reset (pulse: clear the FIFO and the overflow flag).
    base, bound : only writes with base <= addr < bound are captured (word addresses). bound==0
        means "no upper limit".
    status   : overflow (a record was dropped), readable (FIFO not empty), level (records waiting).
    dropped  : number of records dropped because the FIFO was full (cleared by reset).
    rd_lo, rd_hi : the record at the head of the FIFO (addr|data|mask packed, low/high 32 bits).
    rd_next  : pulse to drop the head and advance to the next record.
    """
    def __init__(self, dfi, geom_settings, address_align=0, fifo_depth=16384, with_stream=False, with_pack=False,
        with_gap_markers=False):
        bankbits = geom_settings.bankbits
        rowbits  = geom_settings.rowbits
        colbits  = geom_settings.colbits
        assert address_align == 0, "LiteDRAMWriteCapture: only SDR (address_align==0) supported"
        assert colbits <= 10,      "LiteDRAMWriteCapture: only colbits<=10 supported (no A10 skip)"
        assert len(dfi.phases) == 1, "LiteDRAMWriteCapture: only nphases==1 (SDRAM rate 1:1) supported"

        addrbits = bankbits + rowbits + colbits
        databits = len(dfi.phases[0].wrdata)
        maskbits = len(dfi.phases[0].wrdata_mask)
        recbits  = addrbits + databits + maskbits
        if with_pack:
            assert (addrbits, databits, maskbits) == (24, 16, 2), "with_pack: 24-bit word address, 16-bit data only"
            assert fifo_depth < 2**16 - 4
            recbits = 64
        assert with_pack or not with_gap_markers, "with_gap_markers needs with_pack"
        self.addrbits = addrbits
        self.databits = databits
        self.maskbits = maskbits
        self.recbits  = recbits
        # Record stream output for an autonomous hardware drain (no CPU). One endpoint field holds
        # the packed record; the sequencer reads live level/dropped/overflow to pace bursts and to
        # write loss metadata. Enabled only when with_stream, so the CSR-drained path is unchanged.
        if with_stream:
            self.source = stream.Endpoint([("record", recbits)])
            # Rewindable drain: while `hold` is set, records read from `source` stay in the FIFO
            # (still using space) until `commit`; `rewind` makes the uncommitted ones readable again.
            # With `hold` low every read is committed at once (a plain FIFO).
            self.hold   = Signal()
            self.commit = Signal()
            self.rewind = Signal()
        self.level_sig    = Signal(max=fifo_depth + 4)
        self.dropped_sig  = Signal(32)
        self.overflow_sig = Signal()

        self.control = CSRStorage(fields=[
            CSRField("enable", size=1, offset=0, description="Capture writes while set."),
            CSRField("reset",  size=1, offset=1, pulse=True, description="Clear the FIFO and overflow flag."),
        ])
        self.base    = CSRStorage(addrbits, description="Capture window low word address (inclusive).")
        self.bound   = CSRStorage(addrbits, description="Capture window high word address (exclusive); 0 = no limit.")
        self.status  = CSRStatus(fields=[
            CSRField("overflow", size=1, description="A record was dropped (FIFO was full)."),
            CSRField("readable", size=1, description="A record is available to read."),
            CSRField("level",    size=16, description="Records waiting in the FIFO."),
        ])
        self.dropped = CSRStatus(32, description="Records dropped because the FIFO was full (cleared by reset).")
        self.rd_lo   = CSRStatus(32, description="Head record, low 32 bits (addr in [0+], then data, mask).")
        self.rd_hi   = CSRStatus(32, description="Head record, high 32 bits.")
        self.rd_next = CSR()  # pulse: pop the head record
        self.geom    = CSRStatus(32, reset=(bankbits << 16) | (rowbits << 8) | colbits,
            description="Geometry: bankbits<<16 | rowbits<<8 | colbits.")

        if with_pack:
            self.pack  = CSRStorage(1, reset=0, description="1 = pack runs of consecutive writes.")
            self.limit = CSRStorage(16, reset=fifo_depth, description="Usable FIFO depth in words "
                "(capped to the built depth); a few words less are usable in practice.")

        # # #

        p       = dfi.phases[0]
        enable  = self.control.fields.enable
        nbanks  = 2**bankbits

        # The capture is a passive recorder, so latency is free: the write-record path is pipelined
        # (decode+row-mux+address -> register -> window+FIFO) to keep each stage short and meet
        # timing. Throughput stays one record per cycle.

        # Command decode (active-low, as on the bus). --------------------------------------------
        cs  = Signal(); ras = Signal(); cas = Signal(); we = Signal()
        self.comb += [
            cs.eq(~p.cs_n[0] if len(p.cs_n) == 1 else (p.cs_n != (2**len(p.cs_n) - 1))),
            ras.eq(~p.ras_n), cas.eq(~p.cas_n), we.eq(~p.we_n),
        ]
        is_act = Signal(); is_wr = Signal(); col = Signal(colbits)
        self.comb += [
            is_act.eq(cs &  ras & ~cas & ~we),
            is_wr.eq( cs & ~ras &  cas &  we & p.wrdata_en),
            col.eq(p.address[:colbits]),
        ]

        # Per-bank open-row tracking. ------------------------------------------------------------
        open_row = Array(Signal(rowbits, reset_less=True) for _ in range(nbanks))
        self.sync += If(is_act, open_row[p.bank].eq(p.address[:rowbits]))

        # Stage 1: form the full word address (ROW_BANK_COL) and register it with data/mask/valid.
        # This puts the open-row mux and the address OR into their own pipeline stage.
        addr_comb = Signal(addrbits)
        self.comb += addr_comb.eq(
            (open_row[p.bank] << (bankbits + colbits)) | (p.bank << colbits) | col)
        s1_valid = Signal()
        s1_addr  = Signal(addrbits)
        s1_data  = Signal(databits)
        s1_mask  = Signal(maskbits)
        self.sync += [
            s1_valid.eq(enable & is_wr),
            s1_addr.eq(addr_comb),
            s1_data.eq(p.wrdata),
            s1_mask.eq(p.wrdata_mask),
        ]

        # Stage 2: address-range filter and FIFO push. -------------------------------------------
        in_window = Signal()
        self.comb += in_window.eq(
            (s1_addr >= self.base.storage) &
            ((self.bound.storage == 0) | (s1_addr < self.bound.storage)))

        # SyncFIFOBuffered reads its memory synchronously, so it maps to block RAM (a plain
        # SyncFIFO reads asynchronously and would be built from ~48k LUTs for this depth). One extra
        # cycle of read latency, which does not matter for a passive recorder.
        fifo_width = _RunPacker.WIDTH if with_pack else recbits
        if with_stream:
            fifo = ResetInserter()(_RewindFIFO(fifo_width, fifo_depth))
        else:
            fifo = ResetInserter()(SyncFIFOBuffered(fifo_width, fifo_depth))
        self.submodules.fifo = fifo
        push = Signal()
        self.comb += [
            push.eq(s1_valid & in_window),
            fifo.reset.eq(self.control.fields.reset),
        ]
        drop       = Signal()
        drop_count = Signal(2)
        self.gaps_sig = Signal(32) # GAP words stored (with_gap_markers).
        if with_pack:
            self.packer = packer = _RunPacker()
            # `space` is registered and the packed word takes one more cycle to reach the FIFO, so it
            # keeps a margin for the words in flight: a word accepted here always fits.
            margin = 4
            word_valid = Signal()
            word       = Signal(_RunPacker.WIDTH)
            space      = Signal()
            self.sync += space.eq(
                ((fifo.level + margin) <= self.limit.storage) &
                ((fifo.level + margin) <= fifo_depth))
            gap_pending = Signal()
            if with_gap_markers:
                # Collect the losses into one GAP word, stored as soon as there is room (ahead of
                # newer words: the packer sees no room until then, so its words count as lost too).
                gap_lo    = Signal(24)
                gap_hi    = Signal(24)
                gap_count = Signal(10)
                gap_write = Signal()
                gaps      = Signal(32)
                d_lo = packer.drop_addr
                d_hi = packer.drop_addr + packer.drop_count - 1
                self.comb += [
                    packer.space.eq(space & ~gap_pending),
                    gap_write.eq(gap_pending & space),
                    self.gaps_sig.eq(gaps),
                ]
                self.sync += [
                    If(gap_write,
                        gaps.eq(gaps + 1),
                        gap_pending.eq(drop),
                        gap_lo.eq(d_lo),
                        gap_hi.eq(d_hi),
                        gap_count.eq(drop_count),
                    ).Elif(drop,
                        gap_pending.eq(1),
                        If(~gap_pending | (d_lo < gap_lo), gap_lo.eq(d_lo)),
                        If(~gap_pending | (d_hi > gap_hi), gap_hi.eq(d_hi)),
                        If(~gap_pending,
                            gap_count.eq(drop_count),
                        ).Elif(gap_count + drop_count >= GAP_COUNT_MAX,
                            gap_count.eq(GAP_COUNT_MAX),
                        ).Else(
                            gap_count.eq(gap_count + drop_count),
                        ),
                    ),
                    If(self.control.fields.reset,
                        gap_pending.eq(0),
                        gaps.eq(0),
                    ),
                ]
                gap_word = Cat(gap_lo, gap_hi, gap_count, C(TAG_GAP, 2))
            else:
                self.comb += packer.space.eq(space)
                gap_write = 0
                gap_word  = 0
            self.comb += [
                packer.reset.eq(self.control.fields.reset),
                packer.enable.eq(self.pack.storage),
                # Fully masked writes change nothing in memory (and mask 0b11 marks padding).
                packer.in_valid.eq(push & (s1_mask != 0b11)),
                packer.in_addr.eq(s1_addr),
                packer.in_data.eq(s1_data),
                packer.in_mask.eq(s1_mask),
                drop.eq(packer.drop),
                drop_count.eq(packer.drop_count),
                fifo.we.eq(word_valid),
                fifo.din.eq(word),
            ]
            self.sync += [
                word_valid.eq((packer.out_valid | gap_write) & ~self.control.fields.reset),
                word.eq(Mux(gap_write, gap_word, packer.out_word)),
            ]
            head  = _RunPacker.expand(fifo.dout)
            # Words still in the pipeline count as waiting, so a drain cannot stop before them.
            level = (fifo.avail if with_stream else fifo.level) + word_valid + packer.pending + gap_pending
        else:
            self.comb += [
                fifo.din.eq(Cat(s1_addr, s1_data, s1_mask)),
                fifo.we.eq(push),
                drop.eq(push & ~fifo.writable),
                drop_count.eq(1),
            ]
            head  = fifo.dout
            level = fifo.avail if with_stream else fifo.level

        # Overflow: a push that could not be accepted. A sticky flag says "some record was lost";
        # the dropped counter says how many writes, so the loss is quantifiable from a stored capture.
        # The counter saturates rather than wraps, so a huge overrun still reads as "many", not a
        # small wrapped value.
        overflow = Signal()
        dropped  = Signal(32)
        self.sync += [
            If(self.control.fields.reset,
                overflow.eq(0),
                dropped.eq(0),
            ).Elif(drop,
                overflow.eq(1),
                If(dropped < (2**32 - 4), dropped.eq(dropped + drop_count)),
            ),
        ]

        # Read side. -----------------------------------------------------------------------------
        self.comb += [
            self.status.fields.overflow.eq(overflow),
            self.dropped.status.eq(dropped),
            self.status.fields.readable.eq(fifo.readable),
            self.status.fields.level.eq(level),
            self.rd_lo.status.eq(head[:32]),
            self.rd_hi.status.eq(head[32:]),
            # Live signals for a hardware drain sequencer.
            self.level_sig.eq(level),
            self.dropped_sig.eq(dropped),
            self.overflow_sig.eq(overflow),
        ]
        if with_stream:
            # Stream drains the FIFO (first-word-fall-through): record valid when readable, popped
            # when accepted. The CSR rd_lo/rd_hi mirror still reads the head (harmless).
            self.comb += [
                self.source.valid.eq(fifo.readable),
                self.source.record.eq(head),
                fifo.re.eq(self.source.valid & self.source.ready),
                fifo.commit.eq(~self.hold | self.commit),
                fifo.rewind.eq(self.hold & self.rewind),
            ]
        else:
            self.comb += fifo.re.eq(self.rd_next.re & fifo.readable)
