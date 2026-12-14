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
region of interest, and an overflow flag marks any dropped record (a dropped write means a wrong
reconstruction, so software must check it reads 0).

Scope: implemented for SDR geometry (address_align == 0, colbits <= 10, nphases == 1), which is the
ULX3S IS42S16160 at SDRAM rate 1:1. DDR / rate 1:2 need the burst-align and A10-skip handling of
litedram.core.bankmachine._AddressSlicer and are left for later; the constructor asserts the
assumptions so a mismatch fails loudly at elaboration.
"""

from migen import *
from migen.genlib.fifo import SyncFIFO

from litex.gen import *

from litex.soc.interconnect.csr import *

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
    rd_lo, rd_hi : the record at the head of the FIFO (addr|data|mask packed, low/high 32 bits).
    rd_next  : pulse to drop the head and advance to the next record.
    """
    def __init__(self, dfi, geom_settings, address_align=0, fifo_depth=8192):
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
        self.rd_lo   = CSRStatus(32, description="Head record, low 32 bits (addr in [0+], then data, mask).")
        self.rd_hi   = CSRStatus(32, description="Head record, high 32 bits.")
        self.rd_next = CSR()  # pulse: pop the head record
        self.geom    = CSRStatus(32, reset=(bankbits << 16) | (rowbits << 8) | colbits,
            description="Geometry: bankbits<<16 | rowbits<<8 | colbits.")

        # # #

        p       = dfi.phases[0]
        enable  = self.control.fields.enable
        nbanks  = 2**bankbits

        # Command decode (active-low, as on the bus). --------------------------------------------
        cs  = Signal(); ras = Signal(); cas = Signal(); we = Signal()
        self.comb += [
            cs.eq(~p.cs_n[0] if len(p.cs_n) == 1 else (p.cs_n != (2**len(p.cs_n) - 1))),
            ras.eq(~p.ras_n), cas.eq(~p.cas_n), we.eq(~p.we_n),
        ]
        is_act = Signal(); is_wr = Signal()
        self.comb += [
            is_act.eq(cs &  ras & ~cas & ~we),
            is_wr.eq( cs & ~ras &  cas &  we & p.wrdata_en),
        ]

        # Per-bank open-row tracking. ------------------------------------------------------------
        open_row = Array(Signal(rowbits, reset_less=True) for _ in range(nbanks))
        self.sync += If(is_act, open_row[p.bank].eq(p.address[:rowbits]))

        # Full word address of this write (ROW_BANK_COL). ----------------------------------------
        col  = Signal(colbits)
        addr = Signal(addrbits)
        self.comb += [
            col.eq(p.address[:colbits]),
            addr.eq((open_row[p.bank] << (bankbits + colbits)) | (p.bank << colbits) | col),
        ]

        # Address-range filter. ------------------------------------------------------------------
        in_window = Signal()
        self.comb += in_window.eq(
            (addr >= self.base.storage) &
            ((self.bound.storage == 0) | (addr < self.bound.storage)))

        # FIFO. ----------------------------------------------------------------------------------
        fifo = ResetInserter()(SyncFIFO(recbits, fifo_depth))
        self.submodules.fifo = fifo
        record = Cat(addr, p.wrdata, p.wrdata_mask)
        push   = Signal()
        self.comb += [
            push.eq(enable & is_wr & in_window),
            fifo.din.eq(record),
            fifo.we.eq(push),
            fifo.reset.eq(self.control.fields.reset),
        ]

        # Overflow: a push that could not be accepted. -------------------------------------------
        overflow = Signal()
        self.sync += [
            If(self.control.fields.reset,
                overflow.eq(0)
            ).Elif(push & ~fifo.writable,
                overflow.eq(1)
            ),
        ]

        # Read side. -----------------------------------------------------------------------------
        self.comb += [
            self.status.fields.overflow.eq(overflow),
            self.status.fields.readable.eq(fifo.readable),
            self.status.fields.level.eq(fifo.level),
            self.rd_lo.status.eq(fifo.dout[:32]),
            self.rd_hi.status.eq(fifo.dout[32:]),
            fifo.re.eq(self.rd_next.re & fifo.readable),
        ]
