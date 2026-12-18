# Comparing measurements

How to tell whether one version of a program really uses less energy than another. For the options
of `monitor` and `analyze`, see the [README](../README.md).

## Before the workload

Start `monitor` at least 10 seconds before the workload. Its own startup uses energy and CPU time:
on a 4-core i5-4460S it caused about 40 J in the first 10 seconds, and about 0.5 W on average after
that.

## What to compare

- **Compare `dyn`, not `total`.** The idle share of a process depends on what else is running, so
  it can change although the program did not.
- **Select the workload** with `--cmdline`, `--pids` or `--cgroup`. The whole run also contains
  METRION itself.
- **Record the run time as well.** If energy and run time rise together, the workload took longer,
  and the cause is probably there and not in the measurement.
- **DRAM `dyn` needs a memory counter.** It is shared out by the reads that miss the L3 cache,
  `CPU_CORE_PID_MEM_LOAD_L3_MISS_LOCAL_DRAM` and, with several sockets, `..._REMOTE_DRAM`. They are
  off by default. Without them DRAM `dyn` is zero, and the DRAM energy above idle is not in the
  report.

## Repeat, and alternate

One run of each version is not enough: a program can need a different amount of work each time it
starts. Two common causes are Python's random hash seed and the random memory layout of Linux
(ASLR).

As an example, the same Python loop, about 15 s long, ran 15 times on the i5-4460S, spread over
three `monitor` runs. The table shows the standard deviation as a percentage of the mean:

| | CPU `dyn` | Run time |
|---|---|---|
| Hash seed and memory layout random | 3.9% | 4.3% |
| Hash seed fixed | 2.2% | 2.9% |
| Both fixed | 0.8% | 0.1% |

Most of the spread came from the program, not from the measurement. Therefore:

- **To compare two versions,** leave both random, run each version many times, alternate between
  them, and compare medians as well as means. With both fixed, one version can win only because its
  one layout happens to be good.
- **To check the measurement itself,** fix both, so that every run does the same work:

  ```bash
  PYTHONHASHSEED=0 setarch -R python3 workload.py
  ```

These numbers are for one machine and one CPU-bound, single-threaded program. Measure the spread of
your own workload before you rely on a small difference.
