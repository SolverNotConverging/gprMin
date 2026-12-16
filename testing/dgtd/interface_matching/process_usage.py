"""Comparable peak *host* resident memory for the research drivers."""

import sys


def peak_rss_kib():
    if sys.platform == "win32":
        import psutil

        return psutil.Process().memory_info().peak_wset // 1024

    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak // 1024 if sys.platform == "darwin" else peak
