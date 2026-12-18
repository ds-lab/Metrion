# Comparing measurements

How to tell whether one version of a program really uses less energy than another. For the options
of `monitor` and `analyze`, see the [README](../README.md).

## In short

Measuring the energy of a program is like timing a journey. One trip by each route does not tell you
which is faster, because traffic differs from day to day. You make each trip several times, under
similar conditions, and check that the difference is larger than the usual variation.

It is the same here:

1. Start METRION first and let it settle.
2. Run the old and the new version in turn, several times each.
3. Compare the energy their own work used, and how long they took.
4. Trust a difference only if it is clearly larger than the variation between identical runs.

The rest of this page explains each step.

## Before the workload

Start `monitor` at least 10 seconds before the workload. Its own startup uses energy and CPU time:
on a 4-core i5-4460S it caused about 40 J in the first 10 seconds, and about 0.5 W on average after
that.

## What to compare

METRION splits the energy of a program into two parts. Think of a shared office: the heating is on
whether anyone works or not, and is divided among the people present. That is **idle**. What each
person's own equipment uses on top is **dyn**, short for dynamic. If a colleague leaves, your share
of the heating goes up, although you did nothing differently.

- **Compare `dyn`, not `total`.** The idle share of a process depends on what else is running, so
  it can change although the program did not. `dyn` is closest to what the program itself caused.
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
starts, even with the same input. Two common causes:

- **Python's hash seed.** Python picks a random number at each start, which decides how it arranges
  some of its data internally. Some arrangements are quicker to search than others.
- **The memory layout.** For security, Linux places a program at different memory addresses each time
  (ASLR). Some placements suit the processor better than others.

Neither changes the result of the program, only how much work it takes to get there.

As an example, the same Python loop, about 15 s long, ran 15 times on the i5-4460S, spread over
three `monitor` runs. The table shows how much the runs differed from each other, as the standard
deviation in percent of the mean. At 0.8%, most runs are within about 1% of the average; at 3.9%,
differences of several percent between identical runs are normal:

| | CPU `dyn` | Run time |
|---|---|---|
| Hash seed and memory layout random | 3.9% | 4.3% |
| Hash seed fixed | 2.2% | 2.9% |
| Both fixed | 0.8% | 0.1% |

Most of the spread came from the program, not from the measurement. Therefore:

- **To compare two versions,** leave both random, run each version many times, alternate between
  them, and compare medians as well as means. The median is the middle value, so one unusually slow
  run hardly affects it. Alternating (old, new, old, new) keeps a slow change, such as the machine
  warming up, from counting against only one version. With both fixed, one version can win only
  because its one layout happens to be good.
- **To check the measurement itself,** fix both, so that every run does the same work:

  ```bash
  PYTHONHASHSEED=0 setarch -R python3 workload.py
  ```

These numbers are for one machine and one CPU-bound, single-threaded program. Measure the spread of
your own workload before you rely on a small difference: run the same version several times, and see
how far apart the results are. If identical runs differ by 4%, a single pair of runs that shows a 3%
saving proves nothing.
