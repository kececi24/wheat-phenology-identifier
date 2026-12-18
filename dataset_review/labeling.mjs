export const qualities = [
  ["bad", "Kötü / bulanık", "Bulanıklık, yoğun sis, parlama veya engel bitki ayrıntılarının görülmesini önlüyor."],
  ["irrelevant", "İlgisiz sahne", "Görüntü, etiketlenen tarlayı veya ilgili ekini göstermiyor."],
  ["good", "İyi / kullanılabilir", "İlgili tarla ve değerlendirme için gerekli bitki ayrıntıları görülebiliyor."],
  ["unsure", "Emin değilim", "Görüntünün kullanılabilirliği konusunda karar vermek için yeterli kanıt yok."],
];

export const magnifications = [
  ["1X", "1X", "Geniş açı. Tarlanın büyük bir bölümü ve çevresi görünür."],
  ["10X", "10X", "Yakın çekim. Yaprak, sap veya başak gibi bitki ayrıntıları daha belirgindir."],
];

// A stage cannot be observed in these images, so the stage may be left empty.
export const stagelessQualities = ["bad", "irrelevant"];

export const stages = [
  [1, "Ekim sonrası çimlenme", "Toprak çoğunlukla açıktır. İlk sürgünler henüz görünmüyor veya toprak yüzeyine yeni çıkıyor olabilir."],
  [2, "Çıkış ve yaprak gelişimi", "Fideler görünür ve ilk yapraklar açılmaya başlar."],
  [3, "Kardeşlenme", "Ana sürgünün tabanından yan sürgünler çıkar. Yalnız yaprak sayısına bakmayın."],
  [4, "Sapa kalkma", "Gövdeler dikleşir ve uzar. Sap boğumları belirginleşir."],
  [5, "Başaklanma", "Başak, bayrak yaprağı kınından çıkmaya başlar."],
  [6, "Çiçeklenme ve dane dolumu", "Başak üzerinde anterler görülebilir. Daha sonra daneler süt ve hamur dönemlerinden geçer."],
  [7, "Olgunlaşma", "Daneler sertleşir ve bitkinin yeşil rengi azalır. Sararma tek başına yeterli kanıt değildir."],
];

export const stageExamples = [
  "2014-12-13", "2015-02-04", "2015-02-26", "2015-04-03",
  "2015-05-13", "2015-05-22", "2015-06-10",
];

export function labelPayload(imageId, quality, magnification, selectedStages) {
  if (!qualities.some(([code]) => code === quality)) throw new Error("Bir görüntü kalitesi seçin.");
  if (!magnifications.some(([code]) => code === magnification)) throw new Error("Bir kamera açısı seçin.");
  const ordered = [...selectedStages].sort((a, b) => a - b);
  if (ordered.length === 0 && stagelessQualities.includes(quality)) {
    return {image_id: imageId, quality, magnification, stages: []};
  }
  if (ordered.length < 1 || ordered.length > 2 ||
      ordered.some(stage => !Number.isInteger(stage) || stage < 1 || stage > 7)) {
    throw new Error("Bir evre veya iki ardışık evre seçin.");
  }
  if (ordered.length === 2 && ordered[1] - ordered[0] !== 1) {
    throw new Error("İki evre seçildiğinde evreler ardışık olmalı.");
  }
  return {image_id: imageId, quality, magnification, stages: ordered};
}

export async function saveAndAdvance(send, payload, advance) {
  const result = await send(payload);
  advance(result);
}

export function safePreviewURL(value, origin) {
  const url = new URL(value, origin);
  if (url.origin !== origin || !["/image", "/api/labeling/preview"].includes(url.pathname)) {
    throw new Error("Görüntü adresi geçersiz.");
  }
  return url.pathname + url.search;
}

export function galleryImages(work, size) {
  const images = work.images ?? (work.image
    ? [{...work.image, position: work.position, label: work.label}] : []);
  return images.slice(0, size);
}

async function init(document, fetch, location) {
  const el = id => document.getElementById(id);
  let session;
  let work;
  let selected;
  const drafts = new Map();
  const pageSize = () => Number(el("page-size").value);
  let busy = false;
  let heartbeat;
  const status = message => { el("status").textContent = message; };
  const showError = error => {
    el("error").textContent = error?.message || "";
    el("error").hidden = !error;
  };

  async function request(path, payload) {
    const options = payload === undefined ? {} : {
      method: "POST",
      headers: {"Content-Type": "application/json", "X-Viewer-Token": session?.csrf || ""},
      body: JSON.stringify(payload),
    };
    const response = await fetch(path, options);
    if (response.status === 404) throw new Error("Etiketleme servisi henüz hazır değil.");
    if (response.status === 401) {
      const error = new Error("Oturum açın veya oturum bilgilerinizi kontrol edin.");
      error.status = 401;
      throw error;
    }
    const body = await response.json();
    if (!response.ok) throw new Error(body.error || "İşlem tamamlanamadı.");
    return body;
  }

  async function run(task) {
    if (busy) return;
    busy = true;
    el("page-size").disabled = true;
    el("label-form").inert = true;
    showError(null);
    for (const button of document.querySelectorAll("button[data-lock], form button[type=submit]")) button.disabled = true;
    try {
      await task();
    } catch (error) {
      showError(error);
    } finally {
      busy = false;
      for (const button of document.querySelectorAll("button[data-lock], form button[type=submit]")) button.disabled = false;
      el("page-size").disabled = false;
      el("label-form").inert = false;
      el("save").disabled = !selected;
    }
  }

  for (const [id, name, entries, type] of [
    ["quality-options", "quality", qualities, "radio"],
    ["magnification-options", "magnification", magnifications, "radio"],
    ["stage-options", "stages", stages, "checkbox"],
  ]) {
    for (const [code, title] of entries) {
      const label = document.createElement("label");
      const input = document.createElement("input");
      input.type = type;
      input.name = name;
      input.value = code;
      label.append(input, name === "stages" ? code + ". " + title : title);
      el(id).append(label);
    }
  }

  for (const [heading, entries] of [
    ["Görüntü kalitesi", qualities], ["Kamera açısı", magnifications], ["Fenolojik evre", stages],
  ]) {
    const title = document.createElement("h3");
    title.textContent = heading;
    const list = document.createElement("dl");
    for (const [code, name, description] of entries) {
      const term = document.createElement("dt");
      const definition = document.createElement("dd");
      term.textContent = Number.isInteger(code) ? code + ". " + name : name;
      definition.textContent = description;
      if (Number.isInteger(code)) {
        const example = document.createElement("figure");
        const photo = document.createElement("img");
        photo.src = "/labeling/examples/" + code + ".jpg";
        photo.alt = name + " evresi için buğday tarlası örneği";
        photo.loading = "lazy";
        const caption = document.createElement("figcaption");
        caption.textContent = "İstasyon 02.02 · K1 · 10X · " + stageExamples[code - 1];
        example.append(photo, caption);
        definition.append(example);
      }
      list.append(term, definition);
    }
    el("guide").append(title, list);
  }

  function option(value, name) {
    const item = document.createElement("option");
    item.value = value;
    item.textContent = name;
    return item;
  }

  function setManual(manual) {
    el("picker-label").hidden = manual;
    el("reviewer-picker").disabled = manual;
    el("username-label").hidden = !manual;
    el("username").disabled = !manual;
    el("username").required = manual;
    el("manual-login").textContent = manual ? "Öğrenci listesi" : "Admin girişi";
  }

  async function picker() {
    el("signin").hidden = false;
    status("");
    try {
      const {reviewers} = await request("/api/labeling/reviewers");
      for (const reviewer of reviewers) {
        el("reviewer-picker").append(option(reviewer.username, reviewer.display_name));
      }
    } catch (error) {
      showError(error);
    }
  }

  function readDraft() {
    const data = new FormData(el("label-form"));
    return {quality: data.get("quality"), magnification: data.get("magnification"),
            stages: data.getAll("stages").map(Number)};
  }

  function selectImage(image) {
    selected = image;
    for (const button of el("gallery").children) {
      button.setAttribute("aria-pressed", String(button.dataset.imageId === image?.image_id));
    }
    el("image-name").textContent = image?.path ?? "";
    el("progress").textContent = image ? image.position + " / " + work.total : "";
    const form = el("label-form");
    form.reset();
    const label = image && (drafts.get(image.image_id) ?? image.label);
    if (label) {
      for (const input of form.querySelectorAll("input")) {
        input.checked = input.name === "stages"
          ? label.stages.includes(Number(input.value))
          : label[input.name] === input.value;
      }
    }
    for (const fieldset of form.querySelectorAll("fieldset")) fieldset.disabled = !image;
    el("save").disabled = busy || !image;
  }

  function renderWork(next, prefer = () => false) {
    const visible = galleryImages(next, pageSize());
    const previews = visible.map(image => safePreviewURL(image.preview_url, location.origin));
    work = next;
    el("station").value = next.station ?? "";
    const empty = el("gallery-empty");
    empty.hidden = Boolean(visible.length);
    empty.textContent = next.station ? "Bu istasyonda sıradaki görüntü yok." : "Başlamak için bir istasyon seçin.";

    const gallery = el("gallery");
    gallery.dataset.size = pageSize();
    const existingCards = new Map([...gallery.children].map(card => [card.dataset.imageId, card]));
    gallery.replaceChildren(...visible.map((image, index) => {
      let card = existingCards.get(image.image_id);
      if (!card) {
        card = document.createElement("button");
        card.type = "button";
        card.className = "gallery-card";
        card.dataset.lock = "";
        card.dataset.imageId = image.image_id;

        const photo = document.createElement("img");
        photo.alt = "";
        const name = document.createElement("span");
        name.className = "gallery-name";
        name.textContent = image.path.split("/").at(-1);
        const saved = document.createElement("span");
        saved.textContent = "Etiketlendi";
        card.append(photo, name, saved);
      }
      card.disabled = busy;
      const photo = card.firstElementChild;
      if (photo.getAttribute("src") !== previews[index]) photo.src = previews[index];
      card.lastElementChild.hidden = !image.label;
      card.onclick = () => {
        if (busy || image === selected) return;
        if (selected) drafts.set(selected.image_id, readDraft());
        selectImage(image);
        showError(null);
        status("");
      };
      return card;
    }));
    selectImage(visible.find(prefer) ?? visible[0]);
  }

  function renewLease() {
    clearInterval(heartbeat);
    if (!session.station_lease_seconds) return;
    heartbeat = setInterval(async () => {
      if (busy || !work?.station || !work.image) return;
      const active = work;
      try {
        await request("/api/station-lease", {operation: "renew", folder: active.station});
      } catch (error) {
        if (work === active && !busy) {
          renderWork({...active, image: null, images: []});
          el("gallery-empty").textContent = "Devam etmek için istasyonu yeniden açın.";
          showError(error);
        }
      }
    }, session.station_lease_seconds * 1000 / 3);
  }

  async function loadAdmin() {
    const summary = await request("/api/labeling/admin/reviewers");
    el("total-users").textContent = "Toplam kullanıcı: " + summary.total_users;
    const rows = el("reviewer-rows");
    rows.replaceChildren();
    for (const reviewer of summary.reviewers) {
      const row = document.createElement("tr");
      for (const text of [reviewer.display_name + " (" + reviewer.username + ")", reviewer.labeled_count]) {
        const cell = document.createElement("td");
        cell.textContent = text;
        row.append(cell);
      }
      const cell = document.createElement("td");
      const link = document.createElement("a");
      link.href = "/api/labeling/admin/csv?" + new URLSearchParams({user_id: reviewer.id});
      link.textContent = "CSV indir";
      cell.append(link);
      row.append(cell);
      rows.append(row);
    }
  }

  async function openStation(station = null) {
    const next = await request("/api/labeling/open", {station});
    if (next.stations) {
      el("station").replaceChildren(option("", "İstasyon seçin"),
        ...next.stations.map(name => option(name, name)));
    }
    if (work?.station !== next.station) drafts.clear();
    else if (selected) drafts.set(selected.image_id, readDraft());
    renderWork(next);
    renewLease();
  }

  async function enter() {
    session = await request("/api/session");
    el("signin").hidden = true;
    el("switch-user").hidden = false;
    el("account").textContent = session.username;
    if (session.role === "admin") {
      el("admin").hidden = false;
      await loadAdmin();
    } else {
      el("review").hidden = false;
      await openStation();
    }
  }

  el("show-info").onclick = () => el("info").showModal();
  el("manual-login").onclick = () => setManual(el("username").disabled);
  el("login-form").onsubmit = event => {
    event.preventDefault();
    return run(async () => {
      const username = el("username").disabled ? el("reviewer-picker").value : el("username").value.trim();
      try {
        await request("/api/login", {username, password: el("password").value});
        await enter();
      } finally {
        el("password").value = "";
      }
    });
  };
  el("switch-user").onclick = () => run(async () => {
    await request("/api/logout", {});
    clearInterval(heartbeat);
    location.reload();
  });
  el("station-form").onsubmit = event => {
    event.preventDefault();
    return run(() => openStation(el("station").value));
  };
  el("page-size").onchange = () => {
    if (!work) return;
    const previous = selected?.image_id;
    if (selected) drafts.set(previous, readDraft());
    renderWork(work, image => image.image_id === previous);
  };
  el("label-form").onsubmit = event => {
    event.preventDefault();
    if (!selected) return;
    return run(async () => {
      const {image_id, position} = selected;
      const {quality, magnification, stages} = readDraft();
      const payload = labelPayload(image_id, quality, magnification, stages);
      await saveAndAdvance(body => request("/api/labeling/labels", body), payload, next => {
        drafts.delete(image_id);
        renderWork(next, image => image.position > position && !image.label);
      });
      status("Etiket kaydedildi.");
    });
  };
  el("create-reviewer").onsubmit = event => {
    event.preventDefault();
    const form = event.currentTarget;
    return run(async () => {
      await request("/api/labeling/admin/reviewers", {
        display_name: el("new-name").value.trim(),
        username: el("new-username").value.trim(),
        password: el("new-password").value,
      });
      form.reset();
      status("Kullanıcı eklendi.");
      await loadAdmin();
    });
  };

  await run(async () => {
    try {
      await enter();
    } catch (error) {
      if (error.status !== 401) throw error;
      await picker();
    }
  });
}

if (typeof document !== "undefined") init(document, fetch, location);
