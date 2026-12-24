"""Nineteenth review, Hum & noise tab (HB19-1 .. HB19-4, and OD19-3 in its files).

HB19-1  crackle hunter: a disturbance that swells in, or comes in pieces, and reaches both
        channels is "both", also where the weaker channel sees it later and for less long;
        the number in both channels does not depend on the side it is counted on.
HB19-2  B+ ripple map: component values with units and as 4k7; a cell that cannot be read is
        marked, and a stage whose verdict needs a missing value has none.
HB19-3  crackle hunter: events in step with the mains are pulses (a rectifier's switching, a
        dimmer), not a crackling part; hours of events fill neither memory nor page; a pop in
        both channels stays "both" when its half in the channel with the pulses is in step.
HB19-4  hum & noise: a record of a few converter codes gives no hum, noise or S/N figures.

Simulated devices only, no HS3, no window. The cases marked "guard" passed before the change
too.
"""
import csv
import gc
import math
import os
import sys
import time
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np                                                    # noqa: E402
import pytest                                                         # noqa: E402
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox  # noqa: E402

import bplus                                                          # noqa: E402
import bplus_analysis as ba                                           # noqa: E402
import crackle                                                        # noqa: E402
import crackle_analysis as ca                                         # noqa: E402
import hum_analysis as ha                                             # noqa: E402
import hum_tab                                                        # noqa: E402
import settings_store                                                 # noqa: E402

FS, N = crackle.FS, crackle.N
L = N / FS                                  # one record, 0.67 s
PER = L + crackle.SIM_DEAD                  # ... and the dead time after it
NOISE = 50e-6


@pytest.fixture(scope="module", autouse=True)
def app():
    a = QApplication.instance() or QApplication([])
    gc.disable()
    yield a
    gc.enable()


@pytest.fixture(autouse=True)
def _sandbox(monkeypatch, tmp_path):
    from PySide6.QtCore import QSettings
    import theme
    for name in ("warning", "critical", "information"):
        monkeypatch.setattr(QMessageBox, name, staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(settings_store, "_documents", lambda: str(tmp_path))
    monkeypatch.setattr(settings_store, "default_folder", lambda: str(tmp_path))
    monkeypatch.setattr(theme, "QSettings", lambda *a, **k: QSettings(
        str(tmp_path / "q.ini"), QSettings.IniFormat))
    monkeypatch.setattr(crackle, "SIM_TIME", 0.0)


@pytest.fixture
def log(monkeypatch):
    """log(n_rec, f, seed): (records, events) of a two-channel log of n_rec records of 50 µV
    noise plus f(tt, rng), a list of one signal per channel, 16 bit at ±0.8 V, recorded and
    analysed by the worker. No hum figures: they are not used."""
    monkeypatch.setattr(ca.ha, "analyze", lambda *a, **k: SimpleNamespace(
        hum_rms=1e-4, noise_rms=5e-5, mains=50.0))

    def run(n_rec, f, seed):
        rng = np.random.default_rng(seed)

        class Play(crackle.SimCrackle):
            def capture(self, should_stop=None):
                tt = self.t + np.arange(N) / FS
                self.t += PER
                xs = [x + rng.normal(0.0, NOISE, N) for x in f(tt, rng)]
                q = 1.6 / 2 ** 16
                return [np.clip(np.round(x / q) * q, -0.8, 0.8 - q) for x in xs]

        monkeypatch.setattr(crackle, "SimCrackle", Play)
        w = crackle.CrackleWorker(SimpleNamespace(
            simulate=True, channels=[0, 1], range=0.8, duration=n_rec * PER - 0.01,
            factor=8.0, mains=50.0, run=1, open_timeout=1.0, seed=0))
        recs, failed = [], []
        w.record.connect(recs.append)
        w.failed.connect(failed.append)
        w.run()
        assert not failed and len(recs) == n_rec
        return recs, [e for r in recs for e in r["events"]]

    return run


def _lines(records, events, channels=(0, 1), **k):
    return [t for _, t in ca.verdict(ca.summarize(records, events, list(channels), **k),
                                     list(channels))]


def _ev(t, dur=2e-4, ch=0, peak=2e-3, both=False):
    return dict(t=float(t), dur=float(dur), ch=ch, peak=float(peak), both=both,
                kind="click" if dur < 2e-3 else "burst", clipped=False, ratio=20.0)


def _stats(mains=None):
    return dict(dc=1e-3, hum=2e-3, noise=3e-4, sigma=NOISE, level=None, held=False,
                clipped=False, mains=mains or 50.0, mains_found=mains is not None, tail=0)


def _records(seconds, mains=None, channels=(0, 1)):
    return [dict(run=1, t=k * PER, dur=L, ch={ch: _stats(mains) for ch in channels})
            for k in range(int(math.ceil(seconds / PER)))]


# ------------------------------------------------------------------------ HB19-1
@pytest.mark.parametrize("attack", [0.05, 0.2])
def test_hb19_1_shared_frying_that_swells_in_is_both(log, attack):
    """1.2 s of frying noise that swells in over 50 or 200 ms, 40 x the noise in CH1 and 14 x
    in CH2 (seen there tens of ms later, for less long): both channels at once, and no verdict
    that blames one channel (before: "frying or dense crackle of its own")."""
    for seed in range(3):
        t0 = 2 * PER + 0.1 + 0.1 * seed

        def f(tt, rng):
            up = np.clip((tt - t0) / attack, 0, 1) * np.clip((t0 + 1.2 - tt) / attack, 0, 1)
            x = np.where((tt > t0) & (tt < t0 + 1.2), up, 0.0) * rng.normal(0.0, 1.0, N)
            x *= np.exp(0.4 * np.interp(tt % 0.5, np.arange(0, 0.51, 0.02), lv))
            return [40 * NOISE * x, 14 * NOISE * x]

        lv = np.random.default_rng(seed).normal(0.0, 1.0, 26)
        recs, ev = log(6, f, seed)
        assert {e["ch"] for e in ev} == {0, 1}
        assert all(e["both"] for e in ev), [(e["ch"], e["t"], e["dur"], e["both"]) for e in ev]
        said = _lines(recs, ev)
        assert not any("own" in t for t in said) and any("both channels" in t for t in said)


def test_hb19_1_the_part_seen_in_the_weaker_channel_lies_inside_the_other():
    """What is marked, by the events' times: one inside the other covering half of it or more;
    the one in several pieces; in either channel's favour."""
    for a, b in ((0, 1), (1, 0)):
        for weak in ([(10.05, 0.8)], [(10.1, 0.3), (10.45, 0.4)], [(10.02, 1.1)]):
            ev = [_ev(10.0, 1.0, a)] + [_ev(t, d, b) for t, d in weak]
            ca.mark_both(ev)
            assert all(e["both"] for e in ev), weak


def test_hb19_1_guard_crackle_inside_the_other_channels_frying_stays_its_own():
    """guard: clicks of one channel in the other's own frying, frying that only half overlaps
    the other channel's, and frying next to it are not one disturbance."""
    for a, b in ((0, 1), (1, 0)):
        for other in ([(10.2, 2e-4), (10.6, 0.01)], [(10.7, 1.0)], [(11.02, 1.0)],
                      [(9.0, 0.9)]):
            ev = [_ev(10.0, 1.0, a)] + [_ev(t, d, b) for t, d in other]
            ca.mark_both(ev)
            assert not any(e["both"] for e in ev), other
    near = ca.mark_both([_ev(5.0), _ev(5.0025, ch=1), _ev(6.0), _ev(6.004, ch=1)])
    assert [e["both"] for e in near] == [True, True, False, False]


def test_hb19_1_guard_independent_channels_are_not_both_by_chance():
    """guard: two channels that crackle independently, 1 pop per second each (0.02-20 ms) and
    two spells of frying a minute (0.2-3 s) in each: 1 % of the events are both by chance."""
    rng = np.random.default_rng(1)
    ev = []
    for ch in (0, 1):
        t = np.sort(rng.uniform(0, 3600, 3600))
        t = t[np.r_[True, np.diff(t) > 0.03]]
        ev += [_ev(x, d, ch) for x, d in zip(t, np.exp(rng.uniform(
            math.log(2e-5), math.log(0.02), len(t))))]
        t = np.arange(0, 3600, 30) + rng.uniform(0, 25, 120)
        ev += [_ev(x, d, ch) for x, d in zip(t, rng.uniform(0.2, 3.0, len(t)))]
    ca.mark_both(ev)
    assert sum(e["both"] for e in ev) < 0.015 * len(ev)


def test_hb19_1_an_event_waits_for_a_stretch_that_overlaps_it():
    """A long event is held back while a stretch in the other channel that began inside it
    waits for the next record; the marks of what was given out before still count."""
    long, stretch = _ev(10.0, 0.6, 0), _ev(10.2, 0.4, 1)
    assert ca.hold_back([long, _ev(9.0)], [stretch])[1] == [long]
    out, kept = ca.hold_back([_ev(9.0), _ev(10.5, 0.1, 1)], [stretch])
    assert len(out) == 2 and not kept                   # the same channel, or long before
    # CH2's first piece was given out before: it still counts for the marks
    ca.mark_both([long, _ev(10.45, 0.2, 1)], [_ev(10.05, 0.3, 1)])
    assert long["both"]


def test_hb19_1_the_number_in_both_channels_does_not_depend_on_the_side():
    """One disturbance, whole in one channel and in three pieces in the other: 1, whichever
    channel comes first (before: 1 or 3)."""
    for a, b in ((0, 1), (1, 0)):
        ev = ca.mark_both([_ev(10.0, 0.9, a), _ev(10.0, 0.3, b), _ev(10.35, 0.2, b),
                           _ev(10.6, 0.3, b), _ev(20.0, ch=a), _ev(20.001, ch=b)])
        assert all(e["both"] for e in ev)
        for chs in ([0, 1], [1, 0]):
            assert ca.summarize(_records(60), ev, chs)["n_both"] == 2


# ------------------------------------------------------------------------ HB19-3
def _train(seconds, hz, share=1.0, jitter=5e-5, seed=0, ch=0, peak=1e-3):
    """Pulses at hz as the log sees them: share of them, records with their dead time."""
    rng = np.random.default_rng(seed)
    t = np.arange(0.004, seconds, 1 / hz)
    t = t[(rng.uniform(size=len(t)) < share) & (t % PER < L)]
    return [_ev(x, ch=ch, peak=peak * p) for x, p in zip(
        t + rng.normal(0.0, jitter, len(t)), rng.uniform(0.8, 1.2, len(t)))]


def _pops(seconds, rate, seed, ch=0):
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(0, seconds, rng.poisson(rate * seconds)))
    t = t[(t % PER < L) & np.r_[True, np.diff(t) > 0.01]]
    return [_ev(x, d, ch, p) for x, d, p in zip(
        t, np.exp(rng.uniform(math.log(2e-5), math.log(5e-3), len(t))),
        np.exp(rng.uniform(math.log(1e-3), math.log(3e-2), len(t))))]


def test_hb19_3_rectifier_spikes_through_the_worker(log):
    """1 mV spikes (9 kHz, 0.12 ms) at 100.04 Hz in CH1, 6 records: pulses in step with the
    mains (before: "CH1 crackles on its own (5960 per minute)", a carbon plate resistor)."""
    def f(tt, rng):
        q = np.mod(tt - 0.002, 1 / 100.04)
        return [1e-3 * np.exp(-q / 1.2e-4) * np.sin(2 * np.pi * 9e3 * q), 0 * tt]

    recs, ev = log(6, f, 3)
    assert len(ev) > 350
    said = _lines(recs, ev)
    assert len(said) == 1 and "Pulses at 100 Hz" in said[0] and "rectifier" in said[0]


@pytest.mark.parametrize("hz, mains, text", [
    (100.06, 50.03, "100 Hz"), (119.92, 59.96, "120 Hz"), (49.98, 49.98, "50 Hz"),
    (60.02, 60.02, "60 Hz"), (100.06, None, "100 Hz"), (119.92, None, "120 Hz")])
@pytest.mark.parametrize("share", [1.0, 0.6, 0.05])
def test_hb19_3_pulses_in_step_with_the_mains(hz, mains, text, share):
    """One or two a cycle, the mains some hundredths of a Hz off (measured from the hum, or no
    hum: None), 0.1 ms of jitter, 0, 40 or 95 % of them below the threshold: all named, and
    no crackle."""
    ev = _train(30.0, hz, share, 1e-4)
    recs = _records(30.0, mains)
    c = ca.summarize(recs, ev, [0, 1])["ch"][0]
    assert c["n_pulse"] == c["n"] == len(ev) and c["n_only"] == 0
    said = _lines(recs, ev)
    assert len(said) == 1 and f"Pulses at {text}" in said[0]


@pytest.mark.parametrize("rate", [0.3, 3.0])
def test_hb19_3_crackle_on_top_of_the_pulses_is_still_named(rate):
    """Random pops of 1-30 mV among 1 mV pulses at 100 Hz: most stay events of the channel (a
    few fall in step), and the verdict has both lines."""
    train, pops = _train(60.0, 100.04), _pops(60.0, rate, 5)
    train = [e for e in train if all(abs(e["t"] - p["t"]) > 0.006 for p in pops)]
    recs = _records(60.0, 50.02)
    said = _lines(recs, train + pops)
    assert any("Pulses at 100 Hz" in t for t in said)
    assert any("CH1 crackles on its own" in t for t in said)
    assert sum(not e["pulse"] for e in pops) > 0.7 * len(pops)
    assert all(e["pulse"] for e in train)


@pytest.mark.parametrize("rate", [0.5, 5.0, 60.0])
@pytest.mark.parametrize("mains", [50.02, None])
def test_hb19_3_guard_random_crackle_is_no_pulse(rate, mains):
    """guard: random crackle, sparse or dense, is still the channel's own."""
    said = _lines(_records(60.0, mains), _pops(60.0, rate, 7))
    assert not any("Pulses" in t for t in said)
    assert any("CH1 crackles on its own" in t for t in said)


@pytest.mark.parametrize("every", [0.73, 0.415, 0.233])
def test_hb19_3_guard_something_else_that_ticks_is_no_pulse(every):
    """guard: a regular tick, also every so many half cycles of the mains (0.73 s)."""
    ev = [_ev(t) for t in np.arange(0.1, 60.0, every) if t % PER < L]
    assert not any("Pulses" in t for t in _lines(_records(60.0, 50.02), ev))


def _pops_on_pulses(share, both=True, seconds=40.0):
    """1 mV pulses at 100.04 Hz in CH1 (share of them) and a pop every 1.7 s where one of them
    is, at 1.8 - 2.5 x its peak or 1 ms longer in CH1, 0.4 ms later in CH2; both=False: in CH2
    only. (records, pulses, pops in CH1, pops in CH2), marked as the worker does."""
    rng = np.random.default_rng(4)
    train = _train(seconds, 100.04, share)
    at = [train[np.searchsorted([e["t"] for e in train], t)]
          for t in np.arange(1.0, seconds - 0.5, 1.7)]
    ch1 = [_ev(e["t"], 3e-4, 0, 1e-3 * rng.uniform(1.8, 2.5)) if k % 2 else
           _ev(e["t"], 1.3e-3, 0, 1e-3) for k, e in enumerate(at)] if both else []
    ch2 = [_ev(e["t"] + 4e-4, 8e-4, 1, 3e-3) for e in at]
    if both:
        train = [e for e in train if not any(e is a for a in at)]
    ca.mark_both(sorted(train + ch1 + ch2, key=lambda e: e["t"]))
    assert all(e["both"] for e in ch1 + ch2)
    return _records(seconds, 50.02), train, ch1, ch2


@pytest.mark.parametrize("share", [1.0, 0.2])
def test_hb19_3_a_pop_in_both_channels_on_top_of_a_pulse_stays_both(share):
    """Its half in the channel with the pulses, clearly larger or longer than they are, is no
    pulse (before: a pulse there, and a click of its own in the other channel)."""
    recs, train, ch1, ch2 = _pops_on_pulses(share)
    said = _lines(recs, train + ch1 + ch2)
    assert all(e["both"] and not e["pulse"] for e in ch1 + ch2)
    assert all(e["pulse"] == 100 for e in train)
    assert ca.summarize(recs, train + ch1 + ch2, [0, 1])["n_both"] == len(ch2)
    assert len(said) == 2 and "Pulses at 100 Hz" in said[0]
    assert f"{len(ch2)} events in both channels at once" in said[1]


def test_hb19_3_a_pop_in_both_channels_is_not_renamed_later():
    """Few pulses in CH1 and 20 clicks a second in CH2 only: the 10 s in which pulses are
    looked for go past the pop's half in CH2 first; the other one is still no pulse."""
    recs, train, ch1, ch2 = _pops_on_pulses(0.05, seconds=60.0)
    more = [e for e in _pops(60.0, 20.0, 8, ch=1)
            if all(abs(e["t"] - o["t"]) > 0.01 for o in train + ch1)]
    said = _lines(recs, train + ch1 + ch2 + more)
    assert all(e["pulse"] == 100 for e in train)
    assert not any(e["pulse"] for e in ch1 + ch2) and all(e["both"] for e in ch1 + ch2)
    assert f"{len(ch2)} events in both channels at once" in said[-1]


@pytest.mark.parametrize("share", [1.0, 0.2])
def test_hb19_3_a_pop_in_the_other_channel_only_is_not_both(share):
    """One that starts with an ordinary pulse is that channel's own (before: "both")."""
    recs, train, _, ch2 = _pops_on_pulses(share, both=False)
    said = _lines(recs, train + ch2)
    assert all(e["pulse"] == 100 for e in train)
    assert not any(e["both"] or e["pulse"] for e in ch2)
    assert any("CH2 crackles on its own" in t for t in said)
    assert not any("CH1 crackles" in t or "both channels" in t for t in said)


@pytest.mark.parametrize("seen", [1.0, 0.3, 0.04])
def test_hb19_3_pulses_in_both_channels_stay_pulses(seen):
    """Pulses of very different heights (1 in 20 at twice the usual one) in CH1, and CH2 sees
    all, 30 or 4 % of them (it takes seconds to tell there): no pop in both."""
    rng = np.random.default_rng(6)
    ch1 = _train(40.0, 100.04)
    for e in ch1:
        e["peak"] *= math.exp(rng.normal(0.0, 0.4))
    ch2 = [_ev(e["t"] + 1e-4, ch=1, peak=0.6 * e["peak"]) for e in ch1
           if rng.uniform() < seen]
    ev = ca.mark_both(sorted(ch1 + ch2, key=lambda e: e["t"]))
    said = _lines(_records(40.0, 50.02), ev)
    assert all(e["pulse"] == 100 for e in ev)
    assert len(said) == 1 and "Pulses at 100 Hz" in said[0]


def test_hb19_3_a_pop_in_both_channels_among_pulses_through_the_worker(log):
    """1.2 mV pops (3 kHz, 0.6 ms) in both channels on 1 mV rectifier spikes in CH1."""
    def f(tt, rng):
        q = np.mod(tt - 0.002, 1 / 100.04)
        p = tt - 0.002 - (20 + 40 * np.round((tt * 100.04 - 20) / 40)) / 100.04
        pop = 1.2e-3 * np.where(p >= 0, np.exp(-np.maximum(p, 0) / 6e-4), 0.0) * np.cos(
            2 * np.pi * 3e3 * p)
        return [1e-3 * np.exp(-q / 1.2e-4) * np.sin(2 * np.pi * 9e3 * q) + pop, 0.8 * pop]

    recs, ev = log(6, f, 3)
    said = _lines(recs, ev)
    ch2 = [e for e in ev if e["ch"] == 1]
    assert len(ch2) >= 8 and all(e["both"] for e in ch2)
    assert ca.summarize(recs, ev, [0, 1])["n_both"] == len(ch2)
    assert len(said) == 2 and "Pulses at 100 Hz" in said[0] and "both channels" in said[1]


def _page(app):
    page = crackle.CracklePage()
    page.clear([0, 1], None)
    return page


def _feed(page, events, seconds, mains=50.02):
    for r in _records(seconds, mains):
        page.add_record(dict(r, events=[e for e in events
                                        if r["t"] <= e["t"] < r["t"] + PER]))
        page._timer.stop()


def test_hb19_3_the_page_names_pulses_also_those_shown_before(app, tmp_path):
    """Pulses of which one in ten passes the threshold: the first are shown as clicks until
    there are enough; then the table's rows, the summary and the CSV say mains pulse."""
    page = _page(app)
    ev = _train(12.0, 100.04, 0.1, seed=2)
    first = [e for e in ev if e["t"] < PER]
    _feed(page, first, PER)
    page.flush()
    assert first and page.table.item(0, 4).text() == "click"
    for r in _records(12.0, 50.02)[1:]:
        page.add_record(dict(r, events=[e for e in ev if r["t"] <= e["t"] < r["t"] + PER]))
    page.flush()
    assert page.table.rowCount() == len(ev) == len(page.events)
    assert {page.table.item(i, 4).text() for i in range(len(ev))} == {"mains pulse"}
    assert f"{len(ev)} mains pulses; 0 in this channel only" in page.summary.text()
    path = str(tmp_path / "log.csv")
    crackle.write_csv(path, page)
    rows = list(csv.reader(open(path, encoding="utf-8")))
    i = rows.index(crackle.EVENT_HEADER)
    assert len(rows) - i - 1 == len(ev) and {r[3] for r in rows[i + 1:]} == {"mains pulse"}
    page.close()


def test_hb19_3_hours_of_events_fill_neither_memory_nor_page(app, tmp_path, monkeypatch):
    """Of 200 s of pulses in both channels and 5 pops a second in CH1 the page keeps the first
    100 pulses and 150 pops, then one every 10 s; the counts, the rate, the biggest and the
    number in both channels are those of all of them, and the summary and the CSV say so
    (before: every event kept, 40 MB and seconds per redraw after an hour)."""
    monkeypatch.setattr(crackle, "MAX_PULSES", 100, raising=False)
    monkeypatch.setattr(crackle, "MAX_EVENTS", 150, raising=False)
    pops = _pops(200.0, 5.0, 11)
    pulses = [e for ch in (0, 1) for e in _train(200.0, 100.04, 0.3, ch=ch)]
    pulses = [e for e in pulses if all(abs(e["t"] - p["t"]) > 0.006 for p in pops)]
    ev = ca.mark_both(sorted(pops + pulses, key=lambda e: e["t"]))
    big = max(ev, key=lambda e: e["peak"])
    page = _page(app)
    _feed(page, ev, 200.0)
    page.flush()
    assert len(page.events) < 100 + 150 + 3 * 20 + 80
    assert max(e["t"] for e in page.events) > 185.0             # the time line goes on
    assert all("events" not in r for r in page.records)
    s = ca.summarize(page.records, page.events, [0, 1], more=page.more)
    assert [s["ch"][ch]["n"] for ch in (0, 1)] == [sum(e["ch"] == ch for e in ev)
                                                   for ch in (0, 1)]
    assert s["ch"][0]["biggest"]["peak"] == big["peak"]
    full = ca.summarize(page.records, ev, [0, 1])
    assert full["n_both"] == s["n_both"]
    # (a pop in step by chance can be named later, with more pulses to tell by: only a listed
    # one then changes its name)
    for q in ("n_pulse", "n_only", "n_click", "n_burst"):
        assert s["ch"][0][q] == pytest.approx(full["ch"][0][q], abs=15)
    c = s["ch"][0]
    assert c["n"] == c["n_pulse"] + c["n_click"] + c["n_burst"]
    said = f"{len(page.events)} of the {len(ev)} events are listed one by one"
    assert page.summary.text().count(said) == 1
    path = str(tmp_path / "log.csv")
    crackle.write_csv(path, page)
    rows = list(csv.reader(open(path, encoding="utf-8")))
    assert sum(said in r[0] for r in rows if r) == 1
    ch1 = next(r for r in rows if r and r[0] == "CH1")
    assert int(ch1[2]) == s["ch"][0]["n"] and int(ch1[-1]) == s["ch"][0]["n_pulse"]
    assert len(rows) - rows.index(crackle.EVENT_HEADER) - 1 == len(page.events)
    page.close()


def test_hb19_3_guard_a_log_below_the_limit_keeps_every_event(app):
    """guard: nothing is left out of an ordinary log, and nothing said about it."""
    page = _page(app)
    ev = _pops(60.0, 2.0, 3)
    _feed(page, ev, 60.0)
    page.flush()
    assert page.events == ev and "one by one" not in page.summary.text()
    page.close()


# ------------------------------------------------------------------------ HB19-2
@pytest.mark.parametrize("cell, text, value", [
    ("R", "4.7k", 4700.0), ("R", "4,7k", 4700.0), ("R", "4k7", 4700.0),
    ("R", "4.7 kΩ", 4700.0), ("R", "4.7 k\u2126", 4700.0), ("R", "4700 ohm", 4700.0),
    ("R", "4.7 kOhms", 4700.0), ("R", "470R", 470.0), ("R", "4R7", 4.7), ("R", "1M5", 1.5e6),
    ("R", "1 Meg", 1e6), ("R", "4700", 4700.0), ("L", "10", 10.0), ("L", "10 H", 10.0),
    ("L", "2H5", 2.5), ("L", "500 mH", 0.5), ("C", "47", 47.0), ("C", "47 uF", 47.0),
    ("C", "47uF", 47.0), ("C", "47µF", 47.0), ("C", "47 \u03bcF", 47.0), ("C", "47 UF", 47.0),
    ("C", "40 MFD", 40.0), ("C", "100n", 0.1), ("C", "100 nF", 0.1), ("C", "4µ7", 4.7),
    ("C", "2n2", 0.0022), ("C", "47000p", 0.047), ("C", "0,47", 0.47)])
def test_hb19_2_component_values_as_they_are_written(cell, text, value):
    assert bplus._num(text, cell) == pytest.approx(value)


@pytest.mark.parametrize("cell, text", [
    ("R", "10 H"), ("R", "47 µF"), ("R", "4.7k 2W"), ("R", "1,000"), ("R", "0"), ("R", "-5"),
    ("L", "4.7k"), ("L", "10 Ω"), ("C", "47/450"), ("C", "47 µF 450V"), ("C", "47 F"),
    ("C", "47 mF"), ("C", "10 H"), ("C", ""), ("C", "?")])
def test_hb19_2_other_texts_are_not_guessed(cell, text):
    assert bplus._num(text, cell) is None


def _meas(dc, v2):
    v = {k: 0.0 for k in range(1, 7)}
    v[1], v[2] = 0.05 * v2, v2
    return dict(dc=dc, total=v2, mains=50.0, mains_found=True, lines=v,
                present={k: v[k] > 0 for k in v}, upper={k: 1e-5 for k in v}, simulated=True)


@pytest.fixture
def ripple(app):
    """The table with a reservoir (3 V of ripple) and an RC stage of 4.7 kΩ whose 47 µF works
    as 10 µF: 29.4 dB."""
    page = bplus.RipplePage()
    page.table.cellWidget(1, bplus.C_KIND).setCurrentIndex(ba.RC)
    page.meas[0] = _meas(420.0, 3.0)
    page.meas[1] = _meas(350.0, 3.0 / math.hypot(1, 2 * math.pi * 100 * 4700 * 10e-6))

    def enter(r_text, c_text):
        page.table.item(1, bplus.C_VAL).setText(r_text)
        page.table.item(1, bplus.C_CAP).setText(c_text)
        page.recompute()                        # (the same texts again: no signal)
        return page.table.item(1, bplus.C_VERD).text()

    yield page, enter
    page.close()


@pytest.mark.parametrize("r_text, c_text", [("4k7", "47"), ("4.7 kΩ", "47 µF"),
                                            ("4,7k", "47uF"), ("4.7k", "47")])
def test_hb19_2_a_dried_out_capacitor_is_a_fault_however_its_value_is_written(
        ripple, r_text, c_text):
    """(the last case is a guard). It read OK in green with every other one."""
    page, enter = ripple
    assert enter(r_text, c_text) == "fault"
    assert "10 µF of the 47 µF" in page.report.text()


def test_hb19_2_a_cell_that_cannot_be_read_is_marked_and_gives_no_verdict(ripple):
    page, enter = ripple
    red = ba.LEVEL_COLORS["bad"].lower()
    cell = page.table.item(1, bplus.C_CAP)
    assert enter("4.7k", "47/450") == "can't read C"
    assert cell.foreground().color().name() == red and "Can't read" in cell.toolTip()
    assert page.table.item(1, bplus.C_VAL).foreground().color().name() != red
    assert "can't read C “47/450”" in page.report.text() and page.res[1]["level"] is None
    assert ba.LEVEL_COLORS["ok"] not in page.report.text().split("choke")[1]
    # a choke's value in an RC stage; it is one once the stage is an LC stage
    assert enter("10 H", "47") == "can't read R"
    page.table.cellWidget(1, bplus.C_KIND).setCurrentIndex(ba.LC)
    assert page.res[1]["expected_db"] == pytest.approx(45.3, abs=0.1)
    page.table.cellWidget(1, bplus.C_KIND).setCurrentIndex(ba.RC)
    assert enter("4.7k", "47") == "fault"                       # corrected
    assert cell.foreground().color().name() != red and cell.toolTip() == ""


def test_hb19_2_a_stage_without_a_value_says_which_and_is_not_ok(ripple):
    page, enter = ripple
    assert enter("", "") == "R and C missing"
    assert enter("4.7k", "") == "C missing"
    assert enter("", "47") == "R missing"
    assert "enter R for the expected attenuation" in page.report.text()
    page.table.cellWidget(1, bplus.C_KIND).setCurrentIndex(ba.LC)
    assert page.table.item(1, bplus.C_VERD).text() == "L missing"


def test_hb19_2_guard_what_needs_no_value_is_still_judged(ripple):
    """guard: a node with no filter given goes by its attenuation, also with a text that is no
    value in its cells; under 6 dB and more ripple than before are said without values."""
    page, enter = ripple
    page.table.cellWidget(1, bplus.C_KIND).setCurrentIndex(ba.OTHER)
    assert enter("", "") == enter("", "47/450") == "OK"
    page.table.cellWidget(1, bplus.C_KIND).setCurrentIndex(ba.RC)
    for v2, level in ((2.0, "warn"), (4.0, "bad")):
        page.meas[1] = _meas(350.0, v2)
        enter("", "")
        assert page.res[1]["level"] == level


def test_hb19_2_guard_the_texts_are_kept_as_typed(ripple, app):
    """guard: the settings files hold the cells as typed, also one that cannot be read."""
    page, enter = ripple
    enter("4k7", "47/450")
    other = bplus.RipplePage()
    assert other.set_rows_text(page.rows_text())
    assert other.rows_text() == page.rows_text() and "47/450" in other.rows_text()
    other.close()


# ------------------------------------------------------------------------ HB19-4
@pytest.mark.parametrize("noise, hum, want", [
    (0.0, 0.0, "flat"), (0.1, 0.0, ("few", "flat")), (0.1, 0.3, "few"), (0.3, 0.3, "few"),
    (0.8, 0.0, ""), (0.8, 0.3, ""), (0.1, 3.0, ""), (9.0, 0.0, "")])
def test_hb19_4_too_few_converter_codes(noise, hum, want):
    """Noise and hum in converter steps (rms), whatever the DC is between two of them. From
    0.8 step of noise on, or with hum of several steps, the figures can be used."""
    t = np.arange(65536) / 97656.25
    for seed in range(6):
        rng = np.random.default_rng(seed)
        x = [np.round(rng.uniform(-0.5, 0.5) + rng.normal(0.0, noise, len(t))
                      + hum * math.sqrt(2) * np.sin(2 * np.pi * 50.03 * t)) for _ in range(3)]
        assert ha.few_steps(x) in ((want,) if isinstance(want, str) else want)
        if want == "few":                   # a pop in one of the captures changes nothing
            x[1][1000:3000] += np.round(rng.normal(0.0, 50.0, 2000))
            assert ha.few_steps(x) == "few"


@pytest.fixture
def quiet(app, monkeypatch):
    """quiet(range index, floor, dead) -> the tab after one result in Simulate: 40 µV of hum
    and 30 µV of noise in both channels, 0.9 mV of DC in CH1 (or inputs shorted, or CH1
    dead)."""
    tabs = []

    def run(i_range, shorted=False, dead=False):
        class Quiet(hum_tab.SimBackend):
            def capture(self, should_stop=None):
                if shorted:
                    self.shorted = True
                    return super().capture(should_stop)
                t = np.arange(self.n) / self.fs
                out = []
                for ch in self.chs:
                    q = 2 * self.range[ch] / 2 ** 16
                    x = (self.rng.normal(0.0, 30e-6, self.n) + (0.0 if ch else 0.9e-3)
                         + 40e-6 * math.sqrt(2) * np.sin(2 * np.pi * 50.02 * t))
                    out.append(np.full(self.n, 1.5 * q) if dead and ch == 0 else
                               np.round(x / q) * q)
                return out

        monkeypatch.setattr(hum_tab.time, "sleep", lambda s: None)
        monkeypatch.setattr(hum_tab, "SimBackend", Quiet)
        tab = hum_tab.HumTab()
        tabs.append(tab)
        tab.simulate.setChecked(True)
        tab.n_avg.setValue(1)
        tab.range.setCurrentIndex(i_range)
        tab.start(False)
        end = time.monotonic() + 60
        while (tab.is_running() or tab.last is None) and time.monotonic() < end:
            app.processEvents()
        assert not tab.is_running() and tab.last is not None, tab.status.text()
        return tab

    yield run
    for tab in tabs:
        tab.shutdown()
        tab.close()


def _range_index(v):
    return hum_tab.HS3_RANGES.index(v) + 1              # after Auto


def test_hb19_4_no_figures_from_a_few_converter_steps(quiet, tmp_path, monkeypatch):
    """±8 V for 50 µV: "–" for hum, noise and S/N, the reason in the status, no lines in the
    table, no figures in the CSV (before: hum 58 µV and none, S/N 92 and 111 dB, "Done")."""
    tab = quiet(_range_index(8))
    for ch in ("CH1", "CH2"):
        assert (f"⚠ {ch} stays below the converter's steps on ±8 V: choose a smaller range "
                "or Auto") in tab.status.text()
    for key in ("hum", "noise", "a", "total", "sn"):
        text = tab.tiles[key][0].text() + tab.tiles[key][1].text()
        assert "–" in text and "dB" not in text and "V<" not in text, text
    assert {tab.table.item(0, j).text() for j in range(2, 6)} == {"–"}
    path = str(tmp_path / "hum.csv")
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (path, "")))
    tab.export_csv()
    rows = [r for r in csv.reader(open(path, encoding="utf-8")) if r]
    assert sum(r[0] == "Not measured" for r in rows) == 2
    assert not any(r[0].startswith(("Hum", "Noise", "S/N", "Mains")) for r in rows)
    assert any(r[0] == "DC" for r in rows)


def test_hb19_4_a_flat_channel_says_so(quiet):
    """One constant code: no S/N of 733 dB, but no signal; the other channel as measured."""
    tab = quiet(_range_index(0.2), dead=True)
    assert "⚠ CH1 is flat on ±0.2 V: no signal arrives" in tab.status.text()
    assert "CH2" not in tab.status.text()
    ch1, ch2 = tab.tiles["sn"][0].text().split("<br>")
    assert ch1.endswith(">–</span>") and "dB" in ch2
    assert tab.table.item(0, 2).text() == "–" and "µV" in tab.table.item(0, 4).text()


@pytest.mark.parametrize("shorted", [False, True])
def test_hb19_4_guard_auto_range_never_warns(quiet, shorted):
    """guard: Auto on the quiet amplifier, and with the inputs shorted: figures, no ⚠."""
    tab = quiet(0, shorted=shorted)
    assert "⚠" not in tab.status.text()
    assert all(x["range"] == 0.2 for x in tab.last["chans"])
    assert "V" in tab.tiles["noise"][0].text() and "dB" in tab.tiles["sn"][0].text()


# ------------------------------------------------------------------------ OD19-3
@pytest.mark.parametrize("fmt", [crackle.fmt_v, bplus.fmt_v])
@pytest.mark.parametrize("v, text", [(0.9997, "1 V"), (0.9994, "999 mV"), (0.9996e-3, "1 mV"),
                                     (0.9994e-3, "999 µV"), (-0.9999, "-1 V")])
def test_od19_3_the_unit_is_that_of_the_rounded_value(fmt, v, text):
    """(0.9994 cases: guards). 0.9997 V read "1e+03 mV"."""
    assert fmt(v) == text


def test_od19_3_microfarads():
    assert ba.fmt_uf(999.7) == "1000 µF" and ba.fmt_uf(12.04) == "12 µF"
