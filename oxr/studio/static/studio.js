import { createRenderer, sanitizeMarkup } from "/lib/rendering.js";

const $ = (id) => document.getElementById(id);
const renderer = createRenderer();
let generation = 0;
let pageSignature = "";
let activeView = "markdown";

function sleep(ms) {
    return new Promise((resolve) => setTimeout(resolve, ms));
}

async function readJson(response) {
    let body = null;
    try { body = await response.json(); } catch { body = null; }
    if (!response.ok) {
        const message = body && typeof body.message === "string" ? body.message : `Error ${response.status}`;
        throw new Error(message);
    }
    return body;
}

function setPill(id, state, text) {
    const node = $(id);
    node.dataset.state = state;
    node.textContent = text;
}

function renderStatus(status) {
    const model = status.model || {};
    if (model.ready) {
        const gib = model.nbytes ? `${(model.nbytes / (1024 ** 3)).toFixed(2)} GiB` : "en disco";
        setPill("model-pill", "ready", `Checkpoint listo · ${gib}`);
    } else if ((model.missing || []).length) {
        setPill("model-pill", "down", "Falta descargar el modelo");
    } else {
        setPill("model-pill", "wait", "Checkpoint incompleto");
    }
    const layout = Boolean(status.layout && status.layout.reachable);
    const oxr = Boolean(status.oxr && status.oxr.reachable);
    if (layout && oxr) setPill("service-pill", "ready", "Servicios en línea");
    else if (layout || oxr) setPill("service-pill", "wait", layout ? "Falta vLLM" : "Falta el layout");
    else setPill("service-pill", "down", "Servicios apagados");
    const note = $("foot-note");
    note.textContent = layout && oxr
        ? "La inferencia usa el layout y vLLM de esta máquina."
        : "Sin los servicios solo puedes ver el documento y el ejemplo.";
}

async function refreshStatus() {
    try {
        renderStatus(await readJson(await fetch("/api/status")));
    } catch {
        setPill("model-pill", "down", "Sin estado del modelo");
        setPill("service-pill", "down", "Visor sin respuesta");
    }
}

function setRail(status) {
    const rail = $("rail");
    const order = ["decoding", "inferring", "success"];
    const index = order.indexOf(status);
    rail.hidden = index < 0;
    for (const step of rail.querySelectorAll("li")) {
        const stepIndex = order.indexOf(step.dataset.step);
        const finished = status === "success";
        step.classList.toggle("done", finished ? stepIndex <= index : stepIndex < index);
        step.classList.toggle("active", !finished && stepIndex === index);
    }
}

function renderPages(job, scanning) {
    const pages = job.pages || [];
    const signature = `${job.id}:${pages.map((page) => page.image_url).join("|")}:${scanning ? "scan" : "still"}`;
    if (signature === pageSignature) return;
    pageSignature = signature;
    $("file-title").textContent = job.file_name || "Documento";
    $("page-count").textContent = pages.length ? `${pages.length} ${pages.length === 1 ? "página" : "páginas"}` : "";
    $("dropzone").hidden = pages.length > 0;
    $("sheets").hidden = pages.length === 0;
    const fragment = document.createDocumentFragment();
    pages.forEach((page, index) => {
        const figure = document.createElement("figure");
        figure.className = "sheet";
        if (scanning && index === pages.length - 1) figure.classList.add("scanning");
        figure.style.animationDelay = `${Math.min(index, 8) * 70}ms`;
        const caption = document.createElement("figcaption");
        caption.textContent = `PÁGINA ${page.page_num + 1}`;
        const image = document.createElement("img");
        image.alt = `Página ${page.page_num + 1} de ${job.file_name || "el documento"}`;
        image.src = page.image_url;
        figure.append(caption, image);
        fragment.append(figure);
    });
    $("sheets").replaceChildren(fragment);
}

function escapeHtml(value) {
    return value.replace(/[&<>]/g, (char) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[char]));
}

function highlightJson(value) {
    const raw = JSON.stringify(value, null, 2);
    const pattern = /"(?:\\.|[^"\\])*"|\b(?:true|false|null)\b|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?/g;
    const parts = [];
    let cursor = 0;
    for (const match of raw.matchAll(pattern)) {
        parts.push(escapeHtml(raw.slice(cursor, match.index)));
        const token = match[0];
        const next = raw.slice(match.index + token.length).match(/^\s*:/);
        let cls = "tok-num";
        if (token.startsWith('"')) cls = next ? "tok-key" : "tok-string";
        else if (token === "true" || token === "false" || token === "null") cls = "tok-lit";
        parts.push(`<span class="${cls}">${escapeHtml(token)}</span>`);
        cursor = match.index + token.length;
    }
    parts.push(escapeHtml(raw.slice(cursor)));
    return parts.join("");
}

function summarize(parsed) {
    const counts = new Map();
    const pages = Array.isArray(parsed && parsed.pages) ? parsed.pages : [];
    for (const page of pages) {
        for (const block of page.blocks || []) {
            const type = String(block.type || "Bloque");
            counts.set(type, (counts.get(type) || 0) + 1);
        }
    }
    return { pages: pages.length, counts };
}

function showResult(result, downloadUrl) {
    $("error-banner").hidden = true;
    $("sample-banner").hidden = !result.sample;
    $("markdown-empty").hidden = true;
    const reading = $("markdown-reading");
    reading.hidden = false;
    reading.replaceChildren();
    const markdown = String(result.markdown || "");
    if (!markdown.trim()) {
        const empty = document.createElement("p");
        empty.textContent = "El parseo no devolvió Markdown.";
        reading.append(empty);
    } else {
        try {
            reading.append(sanitizeMarkup(renderer.render(markdown), "studio-"));
        } catch {
            const fallback = document.createElement("pre");
            fallback.textContent = markdown;
            reading.append(fallback);
        }
    }
    const parsed = result.json && typeof result.json === "object" ? result.json : { pages: [] };
    const summary = summarize(parsed);
    const chips = document.createDocumentFragment();
    const pageChip = document.createElement("span");
    pageChip.className = "chip";
    pageChip.textContent = `${summary.pages} ${summary.pages === 1 ? "página" : "páginas"} en JSON`;
    chips.append(pageChip);
    for (const [type, count] of summary.counts) {
        const chip = document.createElement("span");
        chip.className = "chip";
        chip.textContent = `${type} · ${count}`;
        chips.append(chip);
    }
    $("json-summary").replaceChildren(chips);
    $("json-code").innerHTML = highlightJson(parsed);
    const link = $("download-link");
    link.href = downloadUrl;
    link.hidden = false;
    setRail("success");
}

function showError(message) {
    const banner = $("error-banner");
    banner.hidden = false;
    banner.textContent = message || "No se pudo procesar el documento.";
    $("download-link").hidden = true;
    $("rail").hidden = true;
    $("sample-banner").hidden = true;
    $("markdown-empty").hidden = true;
    $("output-body").scrollTop = 0;
}

function resetOutput() {
    $("download-link").hidden = true;
    $("sample-banner").hidden = true;
    $("error-banner").hidden = true;
    $("markdown-empty").hidden = false;
    $("markdown-reading").hidden = true;
    $("markdown-reading").replaceChildren();
    $("json-summary").replaceChildren();
    $("json-code").textContent = "";
}

function selectView(name) {
    activeView = name;
    for (const view of ["markdown", "json"]) {
        const selected = view === name;
        const tab = $(`tab-${view}`);
        tab.classList.toggle("active", selected);
        tab.setAttribute("aria-selected", String(selected));
        tab.tabIndex = selected ? 0 : -1;
        $(`${view}-view`).hidden = !selected;
    }
}

async function watch(job, current) {
    let delay = 350;
    while (current === generation) {
        const status = await readJson(await fetch(`/api/jobs/${encodeURIComponent(job.id)}`));
        if (current !== generation) return;
        renderPages(status, status.status === "decoding" || status.status === "inferring");
        setRail(status.status);
        if (status.status === "failed") {
            showError(status.error);
            return;
        }
        if (status.status === "success") {
            const result = await readJson(await fetch(status.result_url));
            if (current !== generation) return;
            renderPages(status, false);
            showResult(result, status.download_url);
            return;
        }
        await sleep(delay);
        delay = Math.min(1200, Math.round(delay * 1.2));
    }
}

async function upload(file) {
    if (!file) return;
    const current = ++generation;
    pageSignature = "";
    resetOutput();
    $("file-title").textContent = file.name;
    $("page-count").textContent = "leyendo…";
    $("dropzone").hidden = true;
    $("sheets").hidden = false;
    $("sheets").replaceChildren();
    const placeholder = document.createElement("figure");
    placeholder.className = "sheet scanning";
    const caption = document.createElement("figcaption");
    caption.textContent = "LEYENDO";
    const frame = document.createElement("div");
    frame.className = "sheet-ghost";
    placeholder.append(caption, frame);
    $("sheets").append(placeholder);
    setRail("decoding");
    try {
        const form = new FormData();
        form.append("file", file);
        const created = await readJson(await fetch("/api/jobs", { method: "POST", body: form }));
        if (current !== generation) return;
        await watch(created, current);
    } catch (error) {
        if (current !== generation) return;
        showError(error.message || "No se pudo enviar el documento.");
        if (!pageSignature) {
            $("dropzone").hidden = false;
            $("sheets").hidden = true;
        }
    }
}

async function openSample() {
    const current = ++generation;
    pageSignature = "";
    resetOutput();
    setRail("inferring");
    try {
        const job = await readJson(await fetch("/api/sample", { method: "POST" }));
        if (current !== generation) return;
        renderPages(job, false);
        const result = await readJson(await fetch(job.result_url));
        if (current !== generation) return;
        showResult(result, job.download_url);
    } catch (error) {
        if (current !== generation) return;
        showError(error.message || "No se pudo abrir el ejemplo.");
    }
}

$("dropzone").addEventListener("click", () => $("file-input").click());
$("file-input").addEventListener("change", (event) => {
    const file = event.target.files && event.target.files[0];
    event.target.value = "";
    upload(file);
});
$("sample-button").addEventListener("click", openSample);
for (const name of ["markdown", "json"]) {
    $(`tab-${name}`).addEventListener("click", () => selectView(name));
}
document.querySelector(".switch").addEventListener("keydown", (event) => {
    if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
    event.preventDefault();
    const next = activeView === "markdown" ? "json" : "markdown";
    selectView(next);
    $(`tab-${next}`).focus();
});

let dragDepth = 0;
const hasFile = (event) => Array.from(event.dataTransfer?.types || []).includes("Files");
window.addEventListener("dragenter", (event) => {
    if (!hasFile(event)) return;
    event.preventDefault();
    dragDepth += 1;
    $("drag-veil").hidden = false;
});
window.addEventListener("dragover", (event) => {
    if (!hasFile(event)) return;
    event.preventDefault();
});
window.addEventListener("dragleave", () => {
    dragDepth = Math.max(0, dragDepth - 1);
    if (!dragDepth) $("drag-veil").hidden = true;
});
window.addEventListener("drop", (event) => {
    if (hasFile(event) || event.dataTransfer?.files?.length) event.preventDefault();
    dragDepth = 0;
    $("drag-veil").hidden = true;
    upload(event.dataTransfer?.files?.[0]);
});

refreshStatus();
setInterval(refreshStatus, 5000);
