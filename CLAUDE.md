# Team working agreements

## Always
- Work on a branch and open a PR into main; never commit to main.
- Shared code (src/, shared notebooks) changes via a reviewed PR.
  Don't edit other people's experiment folders.
- Never commit data/, results/, .env, API keys, model weights or checkpoints.
- Never edit supplied_materials/ (organisers' files; later _vendor/).
- The scoring server is for evaluation only: never train or tune per pixel on
  what it returns (its error maps contain ground truth).
- Training data can be the challenge's masked data or our own/external data
  with added masks. Record where external data came from, keep it out of
  the repo, and split by image, never by pixel or patch.
- Run code before claiming it works. Explain changes in plain language;
  not everyone on the team codes.

## Prefer
- Start new methods from the templates (search for template_*.py) and keep
  to their interfaces; if a method doesn't fit, raise it in a PR rather than
  working around the pipeline.
- Keep PRs small and say what changed and how it scored.
- Heavy dependencies (torch etc.) go in requirements-ml.txt, imported only
  inside ML modules; pick the device automatically and still run on CPU.
- Put reusable code in modules, long training in scripts, and clear
  notebook outputs before committing.
- Set seeds and note key settings.
