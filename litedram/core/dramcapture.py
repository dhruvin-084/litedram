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

from litex.gen import *

from litex.soc.interconnect.csr import *
from litex.soc.interconnect import stream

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
        Records held on chip.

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
    def __init__(self, dfi, geom_settings, address_align=0, fifo_depth=16384, with_stream=False):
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
        self.addrbits = addrbits
        self.databits = databits
        self.maskbits = maskbits
        self.recbits  = recbits
        # Record stream output for an autonomous hardware drain (no CPU). One endpoint field holds
        # the packed record; the sequencer reads live level/dropped/overflow to pace bursts and to
        # write loss metadata. Enabled only when with_stream, so the CSR-drained path is unchanged.
        if with_stream:
            self.source = stream.Endpoint([("record", recbits)])
        self.level_sig    = Signal(max=fifo_depth + 2)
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
        fifo = ResetInserter()(SyncFIFOBuffered(recbits, fifo_depth))
        self.submodules.fifo = fifo
        push = Signal()
        self.comb += [
            push.eq(s1_valid & in_window),
            fifo.din.eq(Cat(s1_addr, s1_data, s1_mask)),
            fifo.we.eq(push),
            fifo.reset.eq(self.control.fields.reset),
        ]

        # Overflow: a push that could not be accepted. A sticky flag says "some record was lost";
        # the dropped counter says how many, so the loss is quantifiable from a stored capture. The
        # counter saturates rather than wraps, so a huge overrun still reads as "many", not a small
        # wrapped value.
        overflow = Signal()
        dropped  = Signal(32)
        drop     = Signal()
        self.comb += drop.eq(push & ~fifo.writable)
        self.sync += [
            If(self.control.fields.reset,
                overflow.eq(0),
                dropped.eq(0),
            ).Elif(drop,
                overflow.eq(1),
                If(dropped != (2**32 - 1), dropped.eq(dropped + 1)),
            ),
        ]

        # Read side. -----------------------------------------------------------------------------
        self.comb += [
            self.status.fields.overflow.eq(overflow),
            self.dropped.status.eq(dropped),
            self.status.fields.readable.eq(fifo.readable),
            self.status.fields.level.eq(fifo.level),
            self.rd_lo.status.eq(fifo.dout[:32]),
            self.rd_hi.status.eq(fifo.dout[32:]),
            # Live signals for a hardware drain sequencer.
            self.level_sig.eq(fifo.level),
            self.dropped_sig.eq(dropped),
            self.overflow_sig.eq(overflow),
        ]
        if with_stream:
            # Stream drains the FIFO (first-word-fall-through): record valid when readable, popped
            # when accepted. The CSR rd_lo/rd_hi mirror still reads the head (harmless).
            self.comb += [
                self.source.valid.eq(fifo.readable),
                self.source.record.eq(fifo.dout),
                fifo.re.eq(self.source.valid & self.source.ready),
            ]
        else:
            self.comb += fifo.re.eq(self.rd_next.re & fifo.readable)
