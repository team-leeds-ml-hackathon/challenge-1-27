# Team working agreements

Team repo for ML for Microscopy Hackathon challenge 1.27, "Trust the Fill":
uncertainty-aware inpainting of AFM, PFM, KPFM and STEM images. The challenge
is described in supplied_materials/Introduction.md.

Setup: `pip install -r requirements.txt` from the repo root installs our code
as the `trustfill` package in editable mode (`pip install -e ".[dev]"`); then
`pre-commit install`. Shared code lives in src/trustfill/; run `pytest` after
changing it. Dependencies and their versions are listed in pyproject.toml.

## Always
- Work on a branch and open a PR into main; never commit to main.
- Shared code (src/trustfill/, notebooks/) changes via a reviewed PR. Personal work goes
  in experiments/<your-name>/; don't edit other people's experiment folders.
- Never commit data/, results/, .env, API keys, model weights or checkpoints.
- Never edit supplied_materials/ (organisers' files) or src/trustfill/_vendor/
  (exact copies of them, checked by tests/test_vendor.py).
- The scoring server is for evaluation only: use its metrics to compare
  methods, but never use images from its responses (the error maps contain
  ground truth) for training or tuning. Tune locally with self-supervised checks.
- Training data can be the challenge's masked data or our own/external data
  (used with permission) with added masks. Record where external data came
  from, keep it out of the repo, and split by image, never by pixel or patch.
- Use file and folder names that work on Windows: no : ? * < > | " and no
  trailing spaces or dots.
- Run code before claiming it works. Explain changes in plain language;
  not everyone on the team codes.
- If a pre-commit hook fails, fix the cause; never bypass hooks with --no-verify.

## Prefer
- Start new methods from the templates (search for template_*.py) and keep
  to their interfaces; if a method doesn't fit, raise it in a PR rather than
  working around the pipeline.
- Keep PRs small and say what changed and how it scored.
- Heavy dependencies (torch etc.) go in the `ml` extra in pyproject.toml
  (installed by requirements-ml.txt), imported only
  inside ML modules; pick the device automatically and still run on CPU.
- Put reusable code in modules, long training in scripts, and clear
  notebook outputs before committing.
- Set seeds and note key settings.
- Add type hints to every function in src/trustfill/ (plain types:
  np.ndarray, str, float, list[...], our dataclasses). Optional in experiments/.
