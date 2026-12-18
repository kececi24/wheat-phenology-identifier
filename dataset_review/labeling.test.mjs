import assert from "node:assert/strict";
import test from "node:test";
import {galleryImages, labelPayload, safePreviewURL, saveAndAdvance, stageExamples, stages} from "./labeling.mjs";

test("uses the seven project stages and serializes a consecutive pair in order", () => {
  assert.deepEqual(stages.map(([code]) => code), [1, 2, 3, 4, 5, 6, 7]);
  assert.deepEqual(labelPayload("stable-id", "good", "10X", [5, 4]), {
    image_id: "stable-id", quality: "good", magnification: "10X", stages: [4, 5],
  });
  assert.deepEqual(labelPayload("stable-id", "unsure", "1X", [7]).stages, [7]);
});

test("bad and irrelevant images may omit the stage, other qualities may not", () => {
  assert.deepEqual(labelPayload("image", "bad", "1X", []).stages, []);
  assert.deepEqual(labelPayload("image", "irrelevant", "10X", []).stages, []);
  assert.deepEqual(labelPayload("image", "bad", "1X", [3]).stages, [3]);
  assert.throws(() => labelPayload("image", "unsure", "1X", []), /evre/);
  assert.throws(() => labelPayload("image", "bad", "1X", [4, 7]), /ardışık/);
});

test("rejects invalid quality, magnification and stage choices before saving", () => {
  for (const invalid of [[], [4, 7], [4, 4], [1, 2, 3], [0], [8], ["4"]]) {
    assert.throws(() => labelPayload("image", "good", "1X", invalid), /evre/);
  }
  assert.throws(() => labelPayload("image", "", "1X", [1]), /kalitesi/);
  assert.throws(() => labelPayload("image", "good", "2X", [1]), /kamera açısı/);
});

test("a successful response advances to the server-selected image and sends no user ID", async () => {
  const label = labelPayload("first", "good", "1X", [1]);
  let displayed = "first";
  await saveAndAdvance(async payload => {
    assert.equal(payload.image_id, "first");
    assert.equal(Object.hasOwn(payload, "user_id"), false);
    return {image: {image_id: "second"}};
  }, label, work => { displayed = work.image.image_id; });
  assert.equal(displayed, "second");
});

test("a failed save leaves the current image and selected labels intact", async () => {
  const label = labelPayload("first", "bad", "10X", [4, 5]);
  let displayed = "first";
  await assert.rejects(saveAndAdvance(async () => {
    throw new Error("Save failed");
  }, label, () => { displayed = "second"; }), /Save failed/);
  assert.equal(displayed, "first");
  assert.deepEqual(label.stages, [4, 5]);
});

test("previews are restricted to same-origin image endpoints", () => {
  const origin = "https://review.internal";
  assert.equal(safePreviewURL("/image?id=abc", origin), "/image?id=abc");
  assert.equal(safePreviewURL(origin + "/api/labeling/preview?id=123", origin), "/api/labeling/preview?id=123");
  for (const path of ["https://other.example/image", "/api/actions", "javascript:alert(1)"]) {
    assert.throws(() => safePreviewURL(path, origin), /geçersiz/);
  }
});

test("gallery shows 1, 4 or 8 ordered images and adapts to a short or legacy response", () => {
  const images = Array.from({length: 8}, (_, i) => ({image_id: String(i), position: i + 1, label: null}));
  for (const size of [1, 4, 8]) {
    assert.deepEqual(galleryImages({images}, size), images.slice(0, size));
  }
  assert.deepEqual(galleryImages({images: images.slice(6)}, 8), images.slice(6));
  assert.deepEqual(galleryImages({image: {image_id: "0"}, position: 1, label: null}, 8), [images[0]]);
  assert.deepEqual(galleryImages({image: null}, 4), []);
});

test("each guide stage has a capture date", () => {
  assert.equal(stageExamples.length, stages.length);
  for (const date of stageExamples) assert.match(date, /^\d{4}-\d{2}-\d{2}$/);
});
