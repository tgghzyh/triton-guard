# Contributing a regression

Start with one observable disagreement. Explain what one row represents, which
view the kernel receives, and how the kernel reaches the next row. Include a
link to a public fix and its merged commit. Keep model inputs and machine logs
out of fixtures.

1. Add a small entry to [cases.json](src/triton_guard/cases.json) and describe
   the reduction in [cases.md](docs/cases.md). Use element counts throughout.
2. Keep the physical layout identical across the pair. Change the pitch or
   product width. Write down the first failing coordinate by hand.
3. Include a passing control and a test against an independent reference.
   If the case requires another model, explain that before adding a new rule.
4. Run the wheel tests, the demo and the available examples. Update the
   documented counts when adding a fixture. Separate interpreter runs from
   GPU runs and report skipped steps.

```sh
python -m pip install .
python -m unittest discover -s tests -v
triton-guard demo
python benchmarks/check.py
```

A useful pull request shows what failed before the change, what passes now
and which assumptions remain. For a Rattle change include the toolchain
revision and a negative control with the expected diagnostic.
