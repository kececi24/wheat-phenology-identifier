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

async function init(document, fetch, location) {
  const el = id => document.getElementById(id);
  let session;
  let work;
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
    showError(null);
    for (const button of document.querySelectorAll("button[data-lock], form button[type=submit]")) button.disabled = true;
    try {
      await task();
    } catch (error) {
      showError(error);
    } finally {
      busy = false;
      for (const button of document.querySelectorAll("button[data-lock], form button[type=submit]")) button.disabled = false;
      el("save").disabled = !work?.image;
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

  function renderWork(next) {
    const image = next.image;
    const preview = image ? safePreviewURL(image.preview_url, location.origin) : "";
    work = next;
    const form = el("label-form");
    form.reset();
    el("station").value = next.station ?? "";
    el("frame").hidden = !image;
    if (image) el("frame").src = preview;
    else el("frame").removeAttribute("src");
    el("image-name").textContent = image ? image.path
      : (next.station ? "Bu istasyonda sıradaki görüntü yok." : "Başlamak için bir istasyon seçin.");
    el("progress").textContent = image ? next.position + " / " + next.total : "";
    const label = next.label;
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
          work = {...active, image: null};
          el("save").disabled = true;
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
  el("label-form").onsubmit = event => {
    event.preventDefault();
    if (!work?.image) return;
    return run(async () => {
      const data = new FormData(event.currentTarget);
      const payload = labelPayload(work.image.image_id, data.get("quality"), data.get("magnification"),
                                   data.getAll("stages").map(Number));
      await saveAndAdvance(body => request("/api/labeling/labels", body), payload, renderWork);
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
