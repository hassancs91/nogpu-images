"""Measures what this program itself uses, CPU and RAM, five times a second."""

import collections
import threading
import time

import psutil

EVERY = 0.2  # seconds; Windows counts CPU time in steps of 0.016, so shorter would jump around
KEPT = 300  # readings, one minute
GB = 10**9


class Meter:
    """Each reading: t (seconds), cpu (% of the whole CPU), ram (GB), making (a picture or not)."""

    def __init__(self):
        self.process = psutil.Process()
        self.readings = collections.deque(maxlen=KEPT)
        self.making = False

    def start(self):
        threading.Thread(target=self.run, daemon=True).start()

    def cpu_seconds(self):
        spent = self.process.cpu_times()
        return spent.user + spent.system

    @staticmethod
    def percent(cpu_seconds, seconds):
        return min(100.0, 100 * cpu_seconds / psutil.cpu_count() / seconds)

    def run(self):
        last, spent = time.perf_counter(), self.cpu_seconds()
        while True:
            time.sleep(EVERY)
            now, total = time.perf_counter(), self.cpu_seconds()
            self.readings.append(
                {
                    "t": round(now, 3),
                    "cpu": round(self.percent(total - spent, now - last), 1),
                    "ram": round(self.process.memory_info().rss / GB, 3),
                    "making": self.making,
                }
            )
            last, spent = now, total

    def after(self, t):
        return [r for r in list(self.readings) if r["t"] > t]

    def top_ram(self, since):
        """The most RAM held from that moment until now, in GB."""
        seen = [r["ram"] for r in self.after(since)]
        return round(max([*seen, self.process.memory_info().rss / GB]), 2)
