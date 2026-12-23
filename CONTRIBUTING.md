Run `python -m pytest tests/ -q` before opening a PR.
Before changing engines, models or decoding, compare `python3 scripts/eval_set.py score --label <name>` with the previous run. References are private: they live in `~/Documents/transcribe-eval` and never go into git.
Use `scripts/ship <branch> "<commit message>"` to test, open a PR, wait for CI, squash-merge, and reinstall locally.
