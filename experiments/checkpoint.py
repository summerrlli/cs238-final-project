"""Crash-safe parallel episode runs for the long solver evaluations.

Each finished row is appended to a JSON-lines file right away.
If a run dies, or hangs after the OS kills a worker, rerun the same command.
It skips the jobs already saved. Each job seeds its own episode,
so a resumed run gives the same rows as an uninterrupted one.
"""

import json
import time
from multiprocessing import Pool


def load_rows(path):
    """Load the rows saved so far.

    A last line cut off mid-write is deleted from the file, and that job reruns."""
    if not path.exists():
        return []
    text = path.read_text()
    complete, _, partial = text.rpartition("\n")
    if partial:
        path.write_text(complete + "\n" if complete else "")
    return [json.loads(line) for line in complete.split("\n") if line.strip()]


def run_resumable(fn, jobs, job_key, row_key, path, workers=8, every=100):
    """Run fn over jobs in worker processes and return every job's row in job order.

    job_key(job) and row_key(row) must give the same key for a job and its row."""
    done = {row_key(row): row for row in load_rows(path)}
    todo = [j for j in jobs if job_key(j) not in done]
    print(f"{path.name}: {len(jobs) - len(todo)} of {len(jobs)} already done", flush=True)
    if todo:
        start = time.time()
        # maxtasksperchild limits how much memory one worker can build up.
        with Pool(workers, maxtasksperchild=50) as pool, open(path, "a") as f:
            for i, row in enumerate(pool.imap_unordered(fn, todo), 1):
                f.write(json.dumps(row) + "\n")
                f.flush()
                done[row_key(row)] = row
                if i % every == 0 or i == len(todo):
                    rate = (time.time() - start) / i
                    print(f"  {i}/{len(todo)} done, ETA {rate * (len(todo) - i) / 60:.0f} min", flush=True)
    return [done[job_key(j)] for j in jobs]
