const form = document.querySelector("#convert-form");
const input = document.querySelector("#image-input");
const dropZone = document.querySelector("#drop-zone");
const dropTitle = document.querySelector("#drop-title");
const dropSubtitle = document.querySelector("#drop-subtitle");
const convertButton = document.querySelector("#convert-button");
const statusMessage = document.querySelector("#status");
const result = document.querySelector("#result");
const preview = document.querySelector("#preview-image");
const sourcePreview = document.querySelector("#source-image");
const comparisonFrame = document.querySelector(".comparison-frame");
const comparisonSlider = document.querySelector("#comparison-slider");
const resultDetails = document.querySelector("#result-details");
const downloadLink = document.querySelector("#download-link");
const modelStatus = document.querySelector("#model-status");
const modelIndicator = document.querySelector("#model-indicator");
const modelSelect = document.querySelector("#model-select");
let modelAvailability = {};
let modelErrors = {};
let deviceName = "";

comparisonSlider.addEventListener("input", () => {
  comparisonFrame.style.setProperty("--split", `${comparisonSlider.value}%`);
});

function chooseFile(file) {
  if (!file) return;
  input.files = createFileList(file);
  dropTitle.textContent = file.name;
  dropSubtitle.textContent = `${(file.size / (1024 * 1024)).toFixed(2)} MB · ready to convert`;
  convertButton.disabled = !isSelectedModelReady();
  statusMessage.textContent = "";
  result.hidden = true;
}

function isSelectedModelReady() {
  return Boolean(modelAvailability[modelSelect.value]);
}

function updateModelStatus() {
  const ready = isSelectedModelReady();
  modelStatus.textContent = ready
    ? `${modelSelect.value.toUpperCase()} MODEL READY · ${deviceName}`
    : modelErrors[modelSelect.value]
      ? `${modelSelect.value.toUpperCase()} MODEL UNAVAILABLE`
      : `${modelSelect.value.toUpperCase()} MODEL NOT TRAINED`;
  modelIndicator.classList.toggle("offline-dot", !ready);
  if (!ready) {
    statusMessage.textContent = modelErrors[modelSelect.value]
      || `${modelSelect.options[modelSelect.selectedIndex].text} is not trained yet.`;
  } else {
    statusMessage.textContent = input.files.length
      ? ""
      : "AI model ready. Choose an image to begin.";
  }
  convertButton.disabled = !ready || input.files.length === 0;
}

async function checkModelStatus() {
  try {
    const response = await fetch("/api/status");
    const data = await response.json();
    if (!response.ok || !data.models) {
      throw new Error(data.error || "Could not load model status.");
    }
    modelAvailability = Object.fromEntries(
      Object.entries(data.models).map(([name, model]) => [name, model.ready]),
    );
    modelErrors = Object.fromEntries(
      Object.entries(data.models)
        .filter(([, model]) => model.error)
        .map(([name, model]) => [name, model.error]),
    );
    deviceName = data.device.toUpperCase();
    updateModelStatus();
  } catch {
    modelStatus.textContent = "AI MODEL STATUS UNAVAILABLE";
    modelIndicator.classList.add("offline-dot");
    statusMessage.textContent = "Could not check the local AI model. Refresh the page or restart the server.";
  }
}

function createFileList(file) {
  const transfer = new DataTransfer();
  transfer.items.add(file);
  return transfer.files;
}

input.addEventListener("change", () => chooseFile(input.files[0]));
modelSelect.addEventListener("change", updateModelStatus);

dropZone.addEventListener("keydown", (event) => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    input.click();
  }
});

for (const eventName of ["dragenter", "dragover"]) {
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.add("dragging");
  });
}
for (const eventName of ["dragleave", "drop"]) {
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.remove("dragging");
  });
}
dropZone.addEventListener("drop", (event) => chooseFile(event.dataTransfer.files[0]));

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const file = input.files[0];
  if (!file) return;

  const extension = file.name.split(".").pop().toLowerCase();
  if (!["png", "jpg", "jpeg", "webp", "bmp"].includes(extension)) {
    statusMessage.textContent = "Choose a PNG, JPEG, WebP, or BMP image.";
    return;
  }

  const formData = new FormData();
  formData.append("image", file);
  formData.append("model", modelSelect.value);
  convertButton.disabled = true;
  convertButton.classList.add("loading");
  statusMessage.textContent = `Reconstructing HDR with ${modelSelect.options[modelSelect.selectedIndex].text}…`;
  result.hidden = true;

  try {
    const response = await fetch("/api/convert", { method: "POST", body: formData });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Conversion failed.");

    const cacheKey = Date.now();
    preview.src = `${data.preview_url}?t=${cacheKey}`;
    sourcePreview.src = `${data.source_url}?t=${cacheKey}`;
    comparisonSlider.value = "50";
    comparisonFrame.style.setProperty("--split", "50%");
    downloadLink.href = data.download_url;
    downloadLink.download = data.filename;
    resultDetails.textContent = `${data.width.toLocaleString()} × ${data.height.toLocaleString()} · ${data.model.toUpperCase()} · Radiance HDR · predicted peak ${Math.round(data.peak_nits).toLocaleString()} nits`;
    result.hidden = false;
    statusMessage.textContent = "";
    result.scrollIntoView({ behavior: "smooth", block: "nearest" });
  } catch (error) {
    statusMessage.textContent = error.message || "Something went wrong. Please try again.";
  } finally {
    convertButton.disabled = !isSelectedModelReady() || input.files.length === 0;
    convertButton.classList.remove("loading");
  }
});

checkModelStatus();
