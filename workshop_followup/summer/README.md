# Workshop urgency figure and results

These files use the exact planner's four urgency trace cells committed at
`dd92024a67399a6747a57d1c66fdc2de4bb7fb8c`. Every curve and hedge-event rate
uses all 500 matched episodes per cell. The outcome table shows raw counts,
including zero-count terminal categories. It treats a return after cancellation
as its own terminal outcome.

From the repository root, use Python with Matplotlib 3.6 or newer.

```sh
python workshop_followup/summer/plot_urgency.py
```

The script reads the existing `workshop_followup/audit/urgency_audit_episodes.csv`
and writes a vector figure, a PNG preview, and the counts table under
`workshop_followup/summer/assets/`. Use `--output-dir` to select a different
destination.

For the paper, add `urgency_workshop.pdf` and `urgency_results.tex` beside the
main LaTeX source, load `graphicx`, and include the results fragment where
appropriate. The fragment uses a full-width figure suitable for a
two-column draft.

[Trace audit and one-query control](../README.md)
