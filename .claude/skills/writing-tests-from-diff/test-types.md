# Test types — reference

What is known about each type, and what applies to a data + ML pipeline tested with pytest.

## Unit (most important, most numerous)

Tests **one function** with small hand-made inputs and checks the exact output.

- *Solitary* (dependencies replaced by doubles/mocks) vs *sociable* (real dependencies). In data
  pipelines use **sociable** almost always: the function calls the real helper, not a mock. Mock only
  slow or external things (network, GPU, API).
- The best target is row-by-row logic (one row → one value): stable, independent of the real data.
  Example in this repo: Bitext template fix `"<statio>"` → `"station"`.
- Use `pytest.mark.parametrize` for the edges:

```python
@pytest.mark.parametrize("text, expected", [
    ("", ""),                      # empty
    ("go to <statio>", "go to station"),  # template fix
    ("no placeholder", "no placeholder"), # unchanged
])
def test_template_fix(text, expected): ...
```

## Integration (second most important)

Tests **several pieces together**: the new piece wired into the rest of the pipeline.

- *Narrow*: run the real code on fake, tiny files, fast, in the same pytest run. This is what we want.
  *Broad* (end-to-end / system test): needs everything real (full data, services); rare, slow, only
  as a final smoke test.
- Pattern: create tiny files in `tmp_path`, run the step (e.g. a `run()` in `scripts/NN_*.py`), read
  what comes out. Each invented record exists to test **one** rule, with a comment saying which.
- Assert properties, not whole tables: "no message is in both train and test", "same seed gives the
  same split", "running twice gives identical output". Giant exact values break on every legitimate change.
- `@pytest.fixture(scope="module")` to run the pipeline once and share the result.

## Regression

A bug was fixed → a test that reproduces it (fails before the fix, passes after). It stays forever.
Bug fixes go through `pstack:tdd`, not this skill.

## Property (property-based, `hypothesis`)

Instead of hand-picked examples, generate hundreds of inputs and check a rule that always holds.
Example: "for any message, normalising twice gives the same text as normalising once". Useful when
the rule is easy to state and the inputs are many. Optional; does not replace examples.

## Data checks (not tests)

Rules about the **real** data of each run (no nulls, unique ids, 23 intents present) live **inside the
pipeline** (the checks that write `results/data_report.json`), because they run every time the
pipeline runs. Tests on the real generated file skip if it does not exist.

## ML model tests (when the diff touches training or prediction)

- **Training smoke test**: train 1–2 steps on a tiny batch with a tiny model; check it runs, shapes
  match and the loss goes down. Catches wiring errors without a GPU.
- **Overfit one batch**: with 8 examples the model must reach ~100% on those 8. If not, the training
  pipeline has a bug (swapped labels, wrong loss).
- **Behavioural tests (CheckList, Ribeiro et al. 2020)**, on the trained model:
  - *MFT* (minimum functionality): simple cases with a known answer ("I want to book a room" → `book_hotel`).
  - *INV* (invariance): changing something irrelevant does not change the prediction (letter case, a name).
  - *DIR* (directional expectation): changing something relevant moves the prediction the expected way.
- The evaluation metric (accuracy, F1) is evaluation, not a test: it goes in the report, not in pytest.

## Sources

- Martin Fowler, *IntegrationTest* (narrow vs broad): https://martinfowler.com/bliki/IntegrationTest.html
- Martin Fowler, *On the Diverse and Fantastical Shapes of Testing* (solitary vs sociable, pyramid):
  https://martinfowler.com/articles/2021-test-shapes.html
- Eugene Yan, *Writing Robust Tests for Data & Machine Learning Pipelines*:
  https://eugeneyan.com/writing/testing-pipelines/
- Ribeiro et al., *Beyond Accuracy: Behavioral Testing of NLP Models with CheckList* (ACL 2020):
  https://arxiv.org/abs/2005.04118
