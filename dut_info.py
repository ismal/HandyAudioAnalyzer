"""The device under test (Amplifier tab) as comment rows for the top of every CSV export."""


def dut_rows(setup):
    """['# Device', name] and ['# Notes', notes] from the Amplifier tab, when filled in.
    `setup` is the Amplifier tab (or None)."""
    if setup is None or not hasattr(setup, "dut_name"):
        return []
    rows = []
    if setup.dut_name():
        rows.append(["# Device", setup.dut_name()])
    if setup.dut_notes():
        rows.append(["# Notes", setup.dut_notes()])
    return rows
