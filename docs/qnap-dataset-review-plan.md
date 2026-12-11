# QNAP deployment plan for the dataset review app

Run one `dataset_review` service on the local Linux server. The server mounts a dedicated QNAP share for the images and serves the existing login and gallery to reviewers. Keep accounts, sessions, proposals, and reviewer view logs on the server's local disk.

| Component | Location | Responsibility |
| --- | --- | --- |
| Reviewers and admins | Browser on the internal network | Sign in, browse, propose, and review moves. |
| Review app | Local Linux server, behind an internal HTTPS proxy | Enforce roles, render previews, write logs, and execute approved moves. |
| Review state | Private local directory such as `/var/lib/tarbil-review` | Store `accounts.sqlite3`, `actions/<user-id>.json`, and `views/<user-id>.jsonl`. |
| Dataset | One QNAP share mounted at a fixed path such as `/srv/tarbil/images` | Store the existing station, year, camera, and magnification folders, including each station's `bad_images`. |

## 1. Provision and verify the QNAP share

- Confirm the application server OS, QNAP model and firmware, share or export name, and which dataset tree is authoritative. Use a small scratch dataset on the intended share for the pilot.
- Prefer NFSv4 on a trusted Linux storage network if the installed QNAP firmware supports it and the filesystem tests pass. Restrict the export to the application server and give the app's dedicated non-root identity the required access. Verify UID/GID mapping, root squash, and permissions as that identity. If the site uses SMB, test SMB3 with a dedicated share account scoped to the dataset. Reviewer access goes through the app. Anyone with direct write access to the share can bypass its approval process. [QNAP Linux NFS setup](https://www.qnap.com/en-as/how-to/faq/article/how-to-know-whether-the-nas-shared-folder-is-opened-for-access-via-nfs) · [QNAP share permissions](https://www.qnap.com/en/how-to/faq/article/how-can-i-restrict-user-access-to-a-subfolder-of-a-shared-folder)
- Keep each move's source and destination on the same mounted filesystem. The current Linux move helper creates a hard link before unlinking the source. Test link creation across the actual camera and quarantine directories, collision handling, undo, and disconnect behavior. If that protocol or share cannot support the helper, validate an atomic same-filesystem move that refuses to replace an existing file before enabling writes. [Current move helper](../dataset_files.py)

## 2. Run the app as a local service

- Configure the mounted dataset root and pass an explicit local `--state-dir /var/lib/tarbil-review`. The current default places state beside the dataset root and can put it on the NAS with some mount layouts. Keep SQLite on the app server's disk because database locking depends on the filesystem. Use a single writer service for this dataset. [Review state implementation](../dataset_review/review_store.py) · [SQLite network filesystem guidance](https://www.sqlite.org/useovernet.html)
- Use a systemd mount dependency and verify the expected export at startup. Give the service account no write access to the bare mountpoint when the share is absent. Check mount identity and availability before apply, undo, or recovery. Report storage unavailability in the interface and leave affected proposals pending or in recovery until the share is verified again. Use bounded filesystem workers so stalled NAS reads cannot occupy all login and history requests. [systemd mount dependencies](https://www.freedesktop.org/software/systemd/man/latest/systemd.unit.html#RequiresMountsFor=)
- Keep the Python listener on loopback. For team access, put an internal HTTPS reverse proxy in front of it and choose one canonical URL. Update the app to validate that configured external host and HTTPS origin for proxied requests, keep its CSRF checks, and set `Secure` on HTTPS session cookies. The existing localhost mode can still be used over SSH during the pilot. A reverse proxy alone will currently fail host or origin checks. [Viewer HTTP handler](../dataset_review/image_viewer.py)

## 3. Preserve roles and adapt move recovery

- **Reviewer** can sign in, browse, propose a camera, magnification, or quarantine move, and cancel their own pending proposals. Successful preview requests continue to log the reviewer, time, and relative path locally, even when there is no proposal.
- **Admin** can preview, apply, or reject pending proposals, make direct moves, and undo the latest applied move. The server computes destinations, preserves filenames, serializes changes, and checks the file identity and destination before writing to the NAS.
- **Storage outage** is a separate outcome from a confirmed missing or changed file. The current matcher can treat I/O errors as a mismatch. Change recovery to defer when reads fail or the mount is unverified. Journal intent locally before a move and check both paths once storage is healthy. A verified source-only state can be retried. A verified destination-only state can be finalized. If both paths exist or identity is ambiguous, pause that action for operator inspection.
- **File identity across remounts** needs explicit handling. The current fingerprint includes `st_dev` and `st_ino`. Test it through remounts and restarts, and version new NAS proposal fingerprints with a configured dataset identity and a content hash recorded at proposal time. Recheck against the verified share before applying or undoing. Treat older proposals as requiring revalidation when their stored identity can't be verified. [Proposal and recovery implementation](../dataset_review/actions.py)

## 4. Migrate, pilot, and cut over

1. Take a QNAP snapshot or verified backup if available and back up the local review state. Pilot on scratch data with separate state and one admin and two reviewers.
2. If keeping existing accounts and history, stop the old viewer before copying state. Preserve user IDs together with their actions and view logs. Use an explicit migration for the SQLite dataset root, which currently rejects a different absolute path. When moving the image tree to QNAP, resolve existing pending moves before cutover or hold them for manual revalidation with the new file identity. Carry historical records forward and require fresh sign-in on the new endpoint.
3. Test sign-in and role isolation, simultaneous proposals for the same image, view logging without a proposal, apply and undo, preexisting destination files, NAS loss during a move, wrong or missing mounts, remount and service restart, and representative four- and eight-image pages. Confirm reviewers cannot write directly to the share.
4. Point the production service at the verified share after the pilot passes. Keep the old writer stopped. If rollback is required after NAS writes begin, stop the new writer and reconcile the action history with the NAS before switching paths or restoring state.

Implementation inputs are the app server OS and host, QNAP model and firmware, export name and allowed protocol, the internal HTTPS hostname and certificate source, and whether to migrate the current `data_new` review state.
