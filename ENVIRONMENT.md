# Environment

All timing numbers in `results/timing/` were measured on this machine, with nothing else heavy running.

| Item | Value |
| ---- | ----- |
| Machine | MacBook Air (Mac14,2) |
| CPU | Apple M2, 8 cores (4 performance + 4 efficiency), arm64 |
| RAM | 8 GB |
| OS | macOS 26.5.2 (build 25F84) |
| Python | 3.13.11 (virtual environment) |
| Packages | numpy 2.5.5, matplotlib 3.11.2, pytest 9.2.0 (`requirements.txt`) |

All runs are single-threaded and CPU-only. Timings come from `time.perf_counter_ns` around each policy's `act` call. They will differ on other machines; compare policies only within one machine's run.

Set up:

```bash
python3 -m venv ~/.venvs/cs238 && source ~/.venvs/cs238/bin/activate   # outside the repo
pip install -r requirements.txt
```
