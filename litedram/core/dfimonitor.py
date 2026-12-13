#
# This file is part of LiteDRAM.
#
# SPDX-License-Identifier: BSD-2-Clause

"""LiteDRAM DFI command monitor.

Counts the commands the DRAM actually receives, by decoding the DFI between the controller (or
the DFI injector) and the PHY. Unlike `Bandwidth`, which counts READ/WRITE over fixed windows,
counting is started, stopped and reset by software, so a workload can be wrapped:

    reset -> enable -> run workload -> disable (snapshot) -> read counters

All phases are decoded, so half-rate (1:2) and quarter-rate PHYs are covered: a counter can
increase by up to `nphases` per system clock.
"""

from migen import *

from litex.gen import *

from litex.soc.interconnect.csr import *

# Helpers ------------------------------------------------------------------------------------------

def _popcount(bits):
    # Sum of a list of 1-bit signals (nphases is small, an adder tree is fine).
    r = 0
    for b in bits:
        r = r + b
    return r

# DFI Monitor --------------------------------------------------------------------------------------

class LiteDRAMDFIMonitor(LiteXModule):
    """Counts DRAM commands seen on a DFI interface.

    Parameters
    ----------
    dfi : dfi.Interface
        DFI to observe (typically `phy.dfi`). Only read, never driven.
    counter_bits : int
        Width of each counter (default 64: no wrap in practice).
    with_per_bank : bool
        Also count READ/WRITE/ACTIVATE per bank.

    CSRs
    ----
    control : enable (counting on while 1), reset (pulse: clear all counters), snapshot (pulse:
        copy all counters to the status registers, consistent set). Clearing `enable` also takes a
        snapshot, so after a stop the status registers hold the final values.
    <name> : CSRStatus(counter_bits) per counter, the last snapshot.
    """
    def __init__(self, dfi, counter_bits=64, with_per_bank=True):
        self.control = CSRStorage(fields=[
            CSRField("enable",   size=1, offset=0, description="Count while set; clearing it takes a snapshot."),
            CSRField("reset",    size=1, offset=1, pulse=True, description="Clear all counters."),
            CSRField("snapshot", size=1, offset=2, pulse=True, description="Copy counters to the status registers."),
        ])
        self.nphases = CSRStatus(8, reset=len(dfi.phases), description="DFI phases (commands per clock, max).")

        # # #

        phases   = dfi.phases
        nbanks   = 2**len(phases[0].bank)
        enable   = self.control.fields.enable
        enable_d = Signal()
        self.sync += enable_d.eq(enable)
        snapshot = self.control.fields.snapshot | (enable_d & ~enable)

        # Command decode per phase (all DFI command signals are active low). ----------------------
        dec = {k: [] for k in ["act", "rd", "wr", "rd_ap", "wr_ap", "pre", "prea", "ref", "mrs", "rd_en", "wr_en"]}
        bank_dec = {k: [[] for _ in range(nbanks)] for k in ["rd", "wr", "act"]}
        for p in phases:
            cs  = Signal()
            ras = Signal()
            cas = Signal()
            we  = Signal()
            a10 = Signal()
            self.comb += [
                cs.eq(~p.cs_n[0] if len(p.cs_n) == 1 else (p.cs_n != (2**len(p.cs_n) - 1))),
                ras.eq(~p.ras_n),
                cas.eq(~p.cas_n),
                we.eq( ~p.we_n),
                a10.eq(p.address[10] if len(p.address) > 10 else 0),
            ]
            act  = Signal(); rd   = Signal(); wr  = Signal()
            pre  = Signal(); ref  = Signal(); mrs = Signal()
            self.comb += [
                act.eq(cs &  ras & ~cas & ~we),
                rd.eq( cs & ~ras &  cas & ~we),
                wr.eq( cs & ~ras &  cas &  we),
                pre.eq(cs &  ras & ~cas &  we),
                ref.eq(cs &  ras &  cas & ~we),
                mrs.eq(cs &  ras &  cas &  we),
            ]
            dec["act"].append(act)
            dec["rd"].append(rd)
            dec["wr"].append(wr)
            dec["rd_ap"].append(rd & a10)
            dec["wr_ap"].append(wr & a10)
            dec["pre"].append(pre & ~a10)
            dec["prea"].append(pre & a10)
            dec["ref"].append(ref)
            dec["mrs"].append(mrs)
            dec["rd_en"].append(p.rddata_en)
            dec["wr_en"].append(p.wrdata_en)
            if with_per_bank:
                for b in range(nbanks):
                    hit = Signal()
                    self.comb += hit.eq(p.bank == b)
                    bank_dec["rd"][b].append(rd & hit)
                    bank_dec["wr"][b].append(wr & hit)
                    bank_dec["act"][b].append(act & hit)

        # Counters. -------------------------------------------------------------------------------
        events = [
            ("cycles",         [1],            "System clock cycles counted."),
            ("reads",          dec["rd"],      "READ commands (incl. auto-precharge)."),
            ("writes",         dec["wr"],      "WRITE commands (incl. auto-precharge)."),
            ("reads_ap",       dec["rd_ap"],   "READ with auto-precharge (A10=1)."),
            ("writes_ap",      dec["wr_ap"],   "WRITE with auto-precharge (A10=1)."),
            ("activates",      dec["act"],     "ACTIVATE (row open) commands."),
            ("precharges",     dec["pre"],     "Single-bank PRECHARGE commands."),
            ("precharge_alls", dec["prea"],    "PRECHARGE ALL commands."),
            ("refreshes",      dec["ref"],     "AUTO REFRESH commands."),
            ("mode_regs",      dec["mrs"],     "LOAD MODE REGISTER commands."),
            ("rd_data",        dec["rd_en"],   "Phases with read data enabled (rddata_en)."),
            ("wr_data",        dec["wr_en"],   "Phases with write data enabled (wrdata_en)."),
        ]
        if with_per_bank:
            for b in range(nbanks):
                events += [
                    (f"bank{b}_reads",     bank_dec["rd"][b],  f"READ commands to bank {b}."),
                    (f"bank{b}_writes",    bank_dec["wr"][b],  f"WRITE commands to bank {b}."),
                    (f"bank{b}_activates", bank_dec["act"][b], f"ACTIVATE commands to bank {b}."),
                ]
        self.counter_names = [name for name, _, _ in events]

        for name, bits, desc in events:
            count  = Signal(counter_bits)
            status = CSRStatus(counter_bits, name=name, description=desc)
            setattr(self, name, status)
            inc = Signal(max=len(phases) + 2)
            self.comb += inc.eq(_popcount(bits))
            self.sync += [
                If(self.control.fields.reset,
                    count.eq(0)
                ).Elif(enable,
                    count.eq(count + inc)
                ),
                If(snapshot,
                    status.status.eq(count)
                ),
            ]
