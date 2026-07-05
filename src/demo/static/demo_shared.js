const state = { models: [], samples: [] };

function $(selector) {
  return document.querySelector(selector);
}

function setText(selector, value) {
  const node = $(selector);
  if (node) node.textContent = value;
}

function fillSelect(selector, items, fallbackLabel) {
  const select = $(selector);
  if (!select) return;
  select.innerHTML = "";
  if (!items.length) {
    const option = document.createElement("option");
    option.value = "";
    option.textContent = fallbackLabel;
    select.appendChild(option);
    return;
  }
  items.forEach((item) => {
    const option = document.createElement("option");
    option.value = item.id;
    option.textContent = item.label;
    option.disabled = item.disabled;
    select.appendChild(option);
  });
  const firstReady = Array.from(select.options).find((option) => !option.disabled);
  if (firstReady) select.value = firstReady.value;
}

function renderFields(fields) {
  const box = $(".js-fields");
  if (!box) return;
  box.innerHTML = "";
  if (!Array.isArray(fields) || fields.length === 0) {
    box.textContent = "No extracted fields";
    return;
  }
  fields.slice(0, 12).forEach((field) => {
    const row = document.createElement("div");
    row.className = "field-row";
    const left = document.createElement("span");
    left.textContent = field.question || field.label || field.type || "field";
    const right = document.createElement("b");
    right.textContent = field.answer || field.text || field.value || "-";
    row.append(left, right);
    box.appendChild(row);
  });
}

async function loadData() {
  try {
    const [modelsRes, samplesRes] = await Promise.all([fetch("/api/models"), fetch("/api/samples")]);
    state.models = await modelsRes.json();
    state.samples = await samplesRes.json();
    fillSelect(".js-model", state.models.map((model) => ({
      id: model.id,
      label: model.name || model.id,
      disabled: model.disabled,
    })), "No models");
    fillSelect(".js-sample", state.samples.map((sample) => ({
      id: sample.id,
      label: sample.name || sample.id,
      disabled: false,
    })), "No samples");
    setText(".js-status", "Ready");
  } catch (error) {
    setText(".js-status", "Load error");
    const json = $(".js-json");
    if (json) json.textContent = String(error);
  }
}

async function runDemo() {
  const model = $(".js-model")?.value;
  const sample = $(".js-sample")?.value;
  const file = $(".js-file")?.files?.[0];
  if (!model) {
    setText(".js-status", "Choose model");
    return;
  }
  const body = new FormData();
  body.append("model", model);
  if (file) {
    body.append("file", file);
  } else if (sample) {
    body.append("sample_id", sample);
  }
  setText(".js-status", "Running");
  const button = $(".js-run");
  if (button) button.disabled = true;
  try {
    const response = await fetch("/api/predict", { method: "POST", body });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "Request failed");
    setText(".js-status", "Done");
    const image = $(".js-image");
    if (image) {
      image.src = data.visualized_image_url || data.original_image_url || "";
      image.hidden = !image.src;
      if (image.nextElementSibling) image.nextElementSibling.hidden = Boolean(image.src);
    }
    renderFields(data.fields);
    const json = $(".js-json");
    if (json) json.textContent = JSON.stringify(data, null, 2);
  } catch (error) {
    setText(".js-status", "Error");
    const json = $(".js-json");
    if (json) json.textContent = String(error);
  } finally {
    if (button) button.disabled = false;
  }
}

window.addEventListener("DOMContentLoaded", () => {
  loadData();
  $(".js-run")?.addEventListener("click", runDemo);
});
