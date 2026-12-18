# Labeling interface API contract

Contract for issues #7 and #8, implemented by `dataset_review/labeling.py`. The existing review gallery is available at `/` and the labeling interface at `/labeling`. The frontend uses the existing session cookie, `/api/login`, `/api/session`, `/api/logout`, and the `X-Viewer-Token` header for authenticated writes.

| Method and path | Request and successful response |
| --- | --- |
| GET `/api/labeling/reviewers` | Before login, list active reviewer accounts as `{"reviewers":[{"username":"can","display_name":"Can"}]}`. |
| POST `/api/labeling/open` | Send `{"station":null}` to resume or `{"station":"01.01"}` to open that station. Claim the selected station when leases are enabled. Return the work object below, with `stations` containing the available station folders. |
| POST `/api/labeling/labels` | Accept `{"image_id":"opaque-id","quality":"good","magnification":"10X","stages":[4,5]}`. Store one label for an image in the current gallery and update the bookmark in the same transaction. Return the refreshed work object. |
| GET `/api/labeling/admin/reviewers` | Return `{"total_users":3,"reviewers":[{"id":2,"username":"can","display_name":"Can","labeled_count":10}]}`. |
| POST `/api/labeling/admin/reviewers` | Accept `username`, `display_name`, and `password`. Return a successful JSON response after creation. |
| GET `/api/labeling/admin/csv?user_id=2` | Return that user's CSV as an attachment. |

A work response has this shape.

```json
{
  "stations": ["01.01", "02.03"],
  "station": "01.01",
  "position": 12,
  "total": 240,
  "image": {
    "image_id": "opaque-id",
    "path": "01.01/2015/K1/10X/frame.jpeg",
    "preview_url": "/image?id=preview-id"
  },
  "label": null,
  "images": [
    {
      "image_id": "opaque-id",
      "path": "01.01/2015/K1/10X/frame.jpeg",
      "preview_url": "/image?id=preview-id",
      "position": 12,
      "label": null
    }
  ]
}
```

`image_id` identifies the persistent dataset image. It may differ from a temporary preview ID. It is derived from the image's path relative to the dataset root, so it survives restarts and state migration but changes when an admin moves the file (for example from `10X` to `1X`). A moved image then appears as a new, unlabeled image, and its earlier label keeps the old ID and path. The preview URL uses the same origin and either `/image` or `/api/labeling/preview`. Use a null `image` when a station is complete or when no station has been selected. `label` is null or the existing label with `quality`, `magnification`, and `stages`. The save response may omit `stations`.

- `images` contains up to eight ordered images from the bookmark, each with its own position and label. The UI displays the first one, four, or eight. A save can target any image in this window. Saving ahead preserves the earliest unfinished image as the bookmark. Advancing the bookmark skips images the reviewer already labeled.
- Quality codes are `bad`, `irrelevant`, `good`, and `unsure`. Magnification is `1X` or `10X`. Stages are sorted integers from 1 to 7, with one value or two distinct consecutive values. For `bad` and `irrelevant` the stage list may also be empty, because the stage often cannot be observed in those images.
- Return an HTTP error with `{"error":"..."}` for failures. An invalid, stale, or unauthorized save must leave the bookmark unchanged. Calculate reviewer and role from the session.
- If `/api/session` reports `station_lease_seconds`, the page renews the current station using `POST /api/station-lease` with `{"operation":"renew","folder":"01.01"}`. Logout releases the lease through the existing endpoint.
- Keep account creation, CSV access, and file moves protected on the server. The labeling page sends no move requests. Reviewer access to legacy move routes during labeling is part of #7.

The **Bilgi** guide includes a [station 02.02 example for each stage](stage_examples/README.md). The phase-two consensus queue and station charts can use separate admin endpoints.

Run the frontend checks with `node --test dataset_review/labeling.test.mjs`.
