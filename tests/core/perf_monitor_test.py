from reachaq.core import perf_monitor
from reachaq.core.perf_monitor import PerfMonitor


def test_after_a_gap_the_monitor_reports_once_per_window_again(monkeypatch):
    # After a gap longer than the window, every call reported, at a rate
    # spread over the whole gap (B5-24).
    now = [0.0]
    monkeypatch.setattr(perf_monitor.time, "perf_counter", lambda: now[0])
    monitor = PerfMonitor(name="test", report_window=1, enable_log=False)
    monitor.add_cycle()

    now[0] = 100.0
    assert monitor.add_cycle() is True
    reports = []
    for step in range(1, 26):  # 2.5 s at 10 Hz
        now[0] = 100.0 + step * 0.1
        reports.append(monitor.add_cycle())

    assert sum(reports) == 2
    assert monitor.cps > 5.0
