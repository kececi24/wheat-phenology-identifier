# Dataset review app

The Turkish phenology labeling interface is available at `/labeling`. It uses the separate labeling APIs documented in the [integration contract](labeling-api.md).

Labeling uses `labeler` accounts. Admins create them on the labeling page, or with `--create-labeler USERNAME`. A labeler can only open stations, view the current station's images, and save labels; dataset listings, the gallery and moves return 403. Each labeler has one current label per image and a resume position in SQLite. The server also writes `labels/<user-id>.csv` in the state directory after every save. If that write fails, the label is still saved and the next save or admin download rewrites the CSV from SQLite. Image IDs are derived from the path relative to the dataset root, so they survive restarts and state migration. Station leases apply to labelers in the same way as reviewers; a labeler claims a station only by opening it. Image IDs change when an admin moves a file, so avoid approving moves in a station while it is being labeled. `/api/labeling/reviewers` lists labeler usernames without a session so the page can show the picker; keep the server behind SSH or a trusted network if that list should stay private. Run the backend tests with `python -m unittest dataset_review.test_labeling_backend` (needs Pillow only).

## QNAP and team deployment

Mount the QNAP dataset on the Linux app server first. NFSv4 and SMB can use the same folder layout as the existing project. The app accepts an already mounted share. An SSHFS mount is also configurable, but use it for moves only after verifying cross-folder hard links and undo on that share. Keep each image and its allowed destinations on the same filesystem. Store the account database, actions, and audit progress on local disk.

Copy [config.example.toml](config.example.toml) to a deployment config and set the paths, mount source, and filesystem type. On Linux, use `findmnt -n -o SOURCE,FSTYPE --mountpoint /srv/tarbil/images` to confirm the source and type. Test moving a scratch image between camera folders, quarantining it, and undoing each move before giving the app write access to production images. For systemd, configure a dedicated service account and `RequiresMountsFor=/srv/tarbil/images`. Keep the underlying unmounted directory unwritable to that account.

```bash
python -m dataset_review.image_viewer --config /etc/tarbil-review/review.toml --create-admin admin
python -m dataset_review.image_viewer --config /etc/tarbil-review/review.toml --create-reviewer reviewer1
python -m dataset_review.image_viewer --config /etc/tarbil-review/review.toml
```

For team access, set `server.public_origin` to the full internal HTTPS origin and forward that origin to the app port through a reverse proxy. Preserve the external `Host` header and forward the request `Origin` unchanged. Include the browser-visible port in the origin if it is nondefault. For direct HTTPS, also configure `server.host`, `server.tls_cert`, and `server.tls_key`. Without a public origin, use the existing localhost and SSH forwarding workflow.

To migrate existing accounts and history, resolve pending and interrupted moves on the old dataset, stop the old viewer and worker, and back up the state directory. Copy the state directory to the configured local path and verify that the mounted dataset has the expected content. Archive any old `audit/` directory separately. Run `python -m dataset_review.image_viewer --config /etc/tarbil-review/review.toml --migrate-state-from /old/absolute/dataset/root` before starting the viewer. This revokes existing sessions and retains the old action history for reference. Undo is available for moves applied after migration.

With station leases enabled, a reviewer loads a station or subfolder to claim it. The browser renews the claim while open. Loading a different station switches the claim, and **Release station**, logout, or expiry makes it available to another reviewer. The server enforces the claim for folder listings, previews, and new proposals. Admins can review and approve across stations. Set `station_lease_seconds = 0` to disable this behavior.

### Local AI audits over MCP

Start a local OpenAI-compatible vision endpoint and set its URL and model in `[audit]`. Keep the endpoint on a trusted host because the worker sends image previews to it. Install the [MCP SDK dependency](requirements-mcp.txt) into the agent tool's Python environment. The worker needs the project's Pillow and NumPy dependencies.

```bash
python -m pip install -r dataset_review/requirements-mcp.txt
python -m dataset_review.audit_worker --config /etc/tarbil-review/review.toml
```

Configure the local agent to spawn `python -m dataset_review.mcp_server --config /etc/tarbil-review/review.toml` using MCP stdio, with the working directory at the repo root. An agent on another machine can launch the same command on the app server over `ssh -T`, with the repo root as the remote working directory. Both processes use the same config and local state. The MCP tools can queue an audit, list jobs, check status, page through flags, and resume a paused audit. Run the worker with read-only dataset access when deploying it under a separate identity. Give it write access to the local audit state only.

Start with `start_audit(folder="01.01", limit=1000, mode="triage")`. Triage uses the existing cleaner and optionally an ensemble CSV to select model candidates. `mode="all"` sends decodable images to the model. Camera and magnification suggestions require configured reference frames. The worker records progress and flags in local SQLite. Admins can inspect flags in **AI flags**, submit them to the **Approval queue**, and apply them through the existing workflow. Model reads produce no human view log entries.

## Local and SSH access

Run these commands on the machine holding the dataset, from the repository root, with Python and Pillow installed. The input is a station folder or dataset root. Create the admin and individual reviewer accounts before starting the server. Passwords are entered at a prompt.

```bash
python -m dataset_review.image_viewer /path/to/data --create-admin admin
python -m dataset_review.image_viewer /path/to/data --create-reviewer reviewer1
python -m dataset_review.image_viewer /path/to/data --port 8765
```

The default state directory is a hidden sibling named after the dataset, such as `/path/to/.data-review`. Use the same `--state-dir /private/review-state` for account management and server startup if you specify one. The state directory belongs to one dataset root. State stores account and session records in `accounts.sqlite3`. The operator can use `--reset-password USERNAME` or `--disable-user USERNAME`. Both revoke existing sessions. Use one server per dataset and keep its state directory accessible only to the server operator.

Existing launch commands using `python -m dataset_cleaner.image_viewer` also work.

The server binds to `127.0.0.1`. To access it from your computer, run this command on your computer and keep the SSH session open. Replace `user@remote-host` with your SSH destination.

```bash
ssh -N -L 8765:127.0.0.1:8765 user@remote-host
```

Open `http://127.0.0.1:8765` in your local browser. If local port 8765 is occupied, use `-L 8766:127.0.0.1:8765` and open local port 8766. VS Code Remote SSH users can also forward remote port 8765 through the Ports panel.

Choose 1, 4, or 8 images per page. Select an image with its radio button or by clicking its tile, then use the move buttons on that image. Previous and Next and the left and right arrow shortcuts browse one page at a time. Inside form controls, arrow keys use the browser's normal behavior. The Folder field selects a folder within the configured root, such as `01.01/2015/K1/1X`. Use `.` for the whole configured root. Quarantine directories are excluded.

Reviewers propose moves to `bad_images`, `1X`, `10X`, `K1`, or `K2`. Each pending tile shows the proposed destination. Reviewers can cancel a proposal from the gallery or **My pending moves**. **Undo last proposal** cancels their newest pending proposal. Outcomes are visible in **My activity**.

Admins use **Approval queue** to preview proposals and apply or reject selected rows. Admin gallery moves take effect immediately. All moves preserve filenames and either change the requested folder or retain the station-relative path inside `bad_images`. Apply checks the source identity and destination before moving. **Undo last move** restores the most recent applied move when the original path is free and the moved file still matches.

The server stores each user's proposals and outcomes in `actions/<user-id>.json`. A separate `views/<user-id>.jsonl` records the username, UTC timestamp, and relative path for each successful reviewer preview request. The log includes previews with no proposal and repeat requests. In grid mode, the browser may request nearby previews before they scroll into view.

For approval to govern dataset changes, give write access to the server operator and keep reviewer SSH access limited to forwarding or otherwise read-only for the dataset. Each reviewer signs in with their own viewer account.

Previews are resized in memory for browser display. A missing JPEG end marker can be supplied in memory for preview decoding. Source image bytes are preserved during viewing. Users can still propose quarantine for files that cannot be previewed. Stop the server with Ctrl+C.

The automated magnification model retains its CSV audit and apply workflow.
