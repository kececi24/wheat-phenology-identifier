# Labeling backend (issue #7)

Build the account, progress, and storage APIs behind `/labeling` on branch `dataset-reviewer/labeling-backend`. Follow `dataset_review/labeling-api.md`. Phase 2 (consensus, exclusion lists, physical moves) is out of scope.

Preflight passed with Python 3.11, Pillow, SQLite, and Node.

Decisions:
- Students use a new `labeler` role. Role checks run on every request, so a labeler cannot reach the gallery or moves by signing in elsewhere. Existing `reviewer` accounts keep their move-proposal workflow.
- Image IDs are a hash of the path relative to the dataset root. They survive restarts and state migration. Station order is the sorted relative path.
- Labels and bookmarks live in the existing SQLite database and are written in the session's transaction. The per-labeler CSV is rebuilt from SQLite after each save and on admin download, so a failed write is retried.
- Saving is allowed only for the reviewer's current image; anything else is stale and changes nothing.
- `bad` and `irrelevant` labels may have no stage, because the stage is often not observable in those frames. `good` and `unsure` still need one stage or two consecutive stages. The frontend, its tests, and the contract were updated with this rule.

Validation: `dataset_review/test_labeling_backend.py` exercises every acceptance criterion through the real HTTP handler with a scratch dataset, plus leases, stale saves, CSV retry, and previews. Deliberately breaking the labeler route check or the stage rule fails the tests. CI now installs Pillow and runs these tests with the Node UI tests.

Remaining: open the PR, run the page against a real dataset with the interface owner, then Phase 2.
