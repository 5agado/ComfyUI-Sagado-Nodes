import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";

const NODE_CLASS = "SGD_Load_Image_Crop";
const PAD = 10;
const HANDLE_SIZE = 10;
const HANDLE_HIT_RADIUS = 12;

const CURSORS = {
    nw: "nwse-resize",
    se: "nwse-resize",
    ne: "nesw-resize",
    sw: "nesw-resize",
    move: "move",
    draw: "crosshair",
};

function parseImageValue(value) {
    if (!value || typeof value !== "string") return null;
    let type = "input";
    let name = value.trim();
    const typeMatch = name.match(/\s+\[(input|output|temp)\]$/);
    if (typeMatch) {
        type = typeMatch[1];
        name = name.slice(0, typeMatch.index);
    }
    const lastSlash = Math.max(name.lastIndexOf("/"), name.lastIndexOf("\\"));
    const subfolder = lastSlash >= 0 ? name.slice(0, lastSlash) : "";
    const filename = lastSlash >= 0 ? name.slice(lastSlash + 1) : name;
    return { filename, subfolder, type };
}

function getImageUrl(value) {
    const parsed = parseImageValue(value);
    if (!parsed || !parsed.filename) return null;
    const params = new URLSearchParams({
        filename: parsed.filename,
        type: parsed.type,
        subfolder: parsed.subfolder,
    });
    return api.apiURL(`/view?${params.toString()}`);
}

function clamp(v, min, max) {
    return Math.max(min, Math.min(max, v));
}

function parseCropData(value) {
    if (!value || typeof value !== "string") return null;
    try {
        const parsed = JSON.parse(value);
        if (parsed && typeof parsed === "object") {
            return {
                x: Number(parsed.x) || 0,
                y: Number(parsed.y) || 0,
                w: Number(parsed.width) || 0,
                h: Number(parsed.height) || 0,
            };
        }
    } catch {
        // Ignore malformed crop_data and fall back to full image
    }
    return null;
}

function getEffectiveCrop(imgW, imgH, cropDataValue) {
    const parsed = parseCropData(cropDataValue);
    if (!parsed) {
        return { x: 0, y: 0, w: imgW, h: imgH };
    }
    const cx = clamp(Math.round(parsed.x), 0, imgW - 1);
    const cy = clamp(Math.round(parsed.y), 0, imgH - 1);
    const cw = parsed.w <= 0 ? imgW - cx : clamp(Math.round(parsed.w), 1, imgW - cx);
    const ch = parsed.h <= 0 ? imgH - cy : clamp(Math.round(parsed.h), 1, imgH - cy);
    return { x: cx, y: cy, w: cw, h: ch };
}

function hideWidget(widget) {
    widget.origType = widget.type;
    widget.type = "hidden";
    widget.hidden = true;
    widget.computeSize = () => [0, -4];
    widget.draw = () => {};
    if (widget.inputEl) {
        widget.inputEl.style.display = "none";
        if (widget.inputEl.parentElement) {
            widget.inputEl.parentElement.style.display = "none";
        }
    }
}

app.registerExtension({
    name: "Sagado.LoadImageCrop",

    nodeCreated(node) {
        if (node.comfyClass !== NODE_CLASS) return;

        const imageWidget = node.widgets?.find((w) => w.name === "image");
        const cropDataWidget = node.widgets?.find((w) => w.name === "crop_data");
        if (!imageWidget || !cropDataWidget) return;

        hideWidget(cropDataWidget);

        // Suppress ComfyUI Nodes 2.0's built-in <NodeContent> image preview below widgets.
        node.hideOutputImages = true;

        // Prevent ComfyUI's legacy canvas image_upload preview from drawing a duplicate image,
        // and sync our preview if upload/paste/drag-drop updates imageWidget.value directly.
        Object.defineProperty(node, "imgs", {
            configurable: true,
            get: () => null,
            set: () => {
                if (typeof loadPreview === "function" && imageWidget.value !== lastLoadedValue) {
                    const changed = lastLoadedValue !== null;
                    loadPreview(imageWidget.value, { resetOnLoad: changed });
                }
            },
        });

        // Build interactive preview DOM widget
        const container = document.createElement("div");
        Object.assign(container.style, {
            display: "flex",
            flexDirection: "column",
            width: "100%",
            height: "100%",
            boxSizing: "border-box",
            background: "#181818",
            border: "1px solid #333",
            borderRadius: "6px",
            overflow: "hidden",
            userSelect: "none",
        });

        const toolbar = document.createElement("div");
        Object.assign(toolbar.style, {
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            padding: "3px 8px",
            background: "#222",
            borderBottom: "1px solid #333",
            fontSize: "11px",
            fontFamily: "monospace",
            color: "#ccc",
            gap: "6px",
            flexShrink: "0",
        });

        const infoLabel = document.createElement("span");
        infoLabel.textContent = "No image";
        Object.assign(infoLabel.style, {
            overflow: "hidden",
            textOverflow: "ellipsis",
            whiteSpace: "nowrap",
        });

        const resetBtn = document.createElement("button");
        resetBtn.type = "button";
        resetBtn.textContent = "Reset";
        Object.assign(resetBtn.style, {
            background: "#333",
            color: "#eee",
            border: "1px solid #555",
            borderRadius: "3px",
            padding: "1px 7px",
            fontSize: "11px",
            cursor: "pointer",
            flexShrink: "0",
        });

        toolbar.appendChild(infoLabel);
        toolbar.appendChild(resetBtn);

        const stage = document.createElement("div");
        Object.assign(stage.style, {
            position: "relative",
            flex: "1",
            minHeight: "160px",
            width: "100%",
            overflow: "hidden",
        });

        const canvas = document.createElement("canvas");
        Object.assign(canvas.style, {
            width: "100%",
            height: "100%",
            display: "block",
            touchAction: "none",
        });
        stage.appendChild(canvas);

        container.appendChild(toolbar);
        container.appendChild(stage);

        const previewWidget = node.addDOMWidget("crop_preview", "custom", container, {
            serialize: false,
            hideOnZoom: false,
        });
        previewWidget.computeSize = (width) => [Math.max(width || 300, 260), 260];

        const ctx = canvas.getContext("2d");
        let loadedImage = null;
        let lastLoadedValue = null;
        let loadToken = 0;
        let dragState = null;

        function setCrop(x, y, w, h) {
            const rx = Math.round(x);
            const ry = Math.round(y);
            const rw = Math.round(w);
            const rh = Math.round(h);
            if (loadedImage && rx === 0 && ry === 0 && rw === loadedImage.naturalWidth && rh === loadedImage.naturalHeight) {
                cropDataWidget.value = "";
            } else {
                cropDataWidget.value = JSON.stringify({ x: rx, y: ry, width: rw, height: rh });
            }
            app.graph.setDirtyCanvas(true, false);
        }

        function getCurrentCrop() {
            if (!loadedImage) return null;
            return getEffectiveCrop(
                loadedImage.naturalWidth,
                loadedImage.naturalHeight,
                cropDataWidget.value,
            );
        }

        function getImageDisplayRect() {
            const cw = canvas.clientWidth;
            const ch = canvas.clientHeight;
            if (!loadedImage || cw <= 2 * PAD || ch <= 2 * PAD) return null;

            const availW = cw - 2 * PAD;
            const availH = ch - 2 * PAD;
            const scale = Math.min(availW / loadedImage.naturalWidth, availH / loadedImage.naturalHeight);
            const w = loadedImage.naturalWidth * scale;
            const h = loadedImage.naturalHeight * scale;
            const x = (cw - w) / 2;
            const y = (ch - h) / 2;
            return { x, y, w, h, scale };
        }

        function getCornerPositions(rx, ry, rw, rh) {
            return {
                nw: [rx, ry],
                ne: [rx + rw, ry],
                sw: [rx, ry + rh],
                se: [rx + rw, ry + rh],
            };
        }

        function hitTest(cx, cy) {
            const imgRect = getImageDisplayRect();
            const crop = getCurrentCrop();
            if (!imgRect || !crop) return null;

            const rx = imgRect.x + crop.x * imgRect.scale;
            const ry = imgRect.y + crop.y * imgRect.scale;
            const rw = crop.w * imgRect.scale;
            const rh = crop.h * imgRect.scale;

            const corners = getCornerPositions(rx, ry, rw, rh);
            for (const key of ["nw", "ne", "sw", "se"]) {
                const [hx, hy] = corners[key];
                if (Math.abs(cx - hx) <= HANDLE_HIT_RADIUS && Math.abs(cy - hy) <= HANDLE_HIT_RADIUS) {
                    return key;
                }
            }

            if (cx >= rx && cx <= rx + rw && cy >= ry && cy <= ry + rh) {
                return "move";
            }
            return "draw";
        }

        function updateInfoLabel() {
            if (!loadedImage) {
                infoLabel.textContent = imageWidget.value ? "Loading..." : "No image";
                return;
            }
            const imgW = loadedImage.naturalWidth;
            const imgH = loadedImage.naturalHeight;
            const crop = getCurrentCrop();
            if (crop.x === 0 && crop.y === 0 && crop.w === imgW && crop.h === imgH) {
                infoLabel.textContent = `Full (${imgW}×${imgH})`;
            } else {
                infoLabel.textContent = `${crop.w}×${crop.h} (${crop.x}, ${crop.y}) / ${imgW}×${imgH}`;
            }
        }

        function draw() {
            const cw = canvas.clientWidth;
            const ch = canvas.clientHeight;
            if (cw <= 0 || ch <= 0) return;

            const dpr = window.devicePixelRatio || 1;
            const targetW = Math.round(cw * dpr);
            const targetH = Math.round(ch * dpr);
            if (canvas.width !== targetW || canvas.height !== targetH) {
                canvas.width = targetW;
                canvas.height = targetH;
            }

            ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
            ctx.clearRect(0, 0, cw, ch);

            updateInfoLabel();

            if (!loadedImage) {
                ctx.fillStyle = "#666";
                ctx.font = "12px sans-serif";
                ctx.textAlign = "center";
                ctx.textBaseline = "middle";
                ctx.fillText(imageWidget.value ? "Unable to load image" : "Select or upload an image", cw / 2, ch / 2);
                return;
            }

            const imgRect = getImageDisplayRect();
            const crop = getCurrentCrop();
            if (!imgRect || !crop) return;

            // Draw full image
            ctx.drawImage(loadedImage, imgRect.x, imgRect.y, imgRect.w, imgRect.h);

            const rx = imgRect.x + crop.x * imgRect.scale;
            const ry = imgRect.y + crop.y * imgRect.scale;
            const rw = crop.w * imgRect.scale;
            const rh = crop.h * imgRect.scale;

            // Darken cropped-out area around the selection
            ctx.fillStyle = "rgba(0, 0, 0, 0.55)";
            // Top
            ctx.fillRect(imgRect.x, imgRect.y, imgRect.w, Math.max(0, ry - imgRect.y));
            // Bottom
            ctx.fillRect(imgRect.x, ry + rh, imgRect.w, Math.max(0, imgRect.y + imgRect.h - (ry + rh)));
            // Left
            ctx.fillRect(imgRect.x, ry, Math.max(0, rx - imgRect.x), rh);
            // Right
            ctx.fillRect(rx + rw, ry, Math.max(0, imgRect.x + imgRect.w - (rx + rw)), rh);

            // Rule-of-thirds grid while dragging
            if (dragState && rw > 24 && rh > 24) {
                ctx.strokeStyle = "rgba(255, 255, 255, 0.28)";
                ctx.lineWidth = 1;
                ctx.beginPath();
                ctx.moveTo(rx + rw / 3, ry);
                ctx.lineTo(rx + rw / 3, ry + rh);
                ctx.moveTo(rx + (2 * rw) / 3, ry);
                ctx.lineTo(rx + (2 * rw) / 3, ry + rh);
                ctx.moveTo(rx, ry + rh / 3);
                ctx.lineTo(rx + rw, ry + rh / 3);
                ctx.moveTo(rx, ry + (2 * rh) / 3);
                ctx.lineTo(rx + rw, ry + (2 * rh) / 3);
                ctx.stroke();
            }

            // Crisp selection border (dark outer + white inner for contrast)
            ctx.strokeStyle = "rgba(0, 0, 0, 0.7)";
            ctx.lineWidth = 3;
            ctx.strokeRect(rx, ry, rw, rh);
            ctx.strokeStyle = "#ffffff";
            ctx.lineWidth = 1.5;
            ctx.strokeRect(rx, ry, rw, rh);

            // Draw 4 draggable corner handles
            const corners = getCornerPositions(rx, ry, rw, rh);
            const half = HANDLE_SIZE / 2;
            ctx.fillStyle = "#ffffff";
            ctx.strokeStyle = "#111111";
            ctx.lineWidth = 1.5;
            for (const [hx, hy] of Object.values(corners)) {
                ctx.fillRect(hx - half, hy - half, HANDLE_SIZE, HANDLE_SIZE);
                ctx.strokeRect(hx - half, hy - half, HANDLE_SIZE, HANDLE_SIZE);
            }
        }

        function resetCrop() {
            cropDataWidget.value = "";
            app.graph.setDirtyCanvas(true, false);
            draw();
        }

        function loadPreview(value, { resetOnLoad = false } = {}) {
            lastLoadedValue = value;
            const url = getImageUrl(value);
            const token = ++loadToken;

            if (!url) {
                loadedImage = null;
                draw();
                return;
            }

            infoLabel.textContent = "Loading...";
            const img = new Image();
            img.onload = () => {
                if (token !== loadToken) return;
                loadedImage = img;
                if (resetOnLoad) {
                    cropDataWidget.value = "";
                    app.graph.setDirtyCanvas(true, false);
                }
                draw();
            };
            img.onerror = () => {
                if (token !== loadToken) return;
                loadedImage = null;
                draw();
            };
            img.src = url;
        }

        function clientToCanvas(e) {
            const rect = canvas.getBoundingClientRect();
            if (rect.width <= 0 || rect.height <= 0) return null;
            return {
                x: ((e.clientX - rect.left) / rect.width) * canvas.clientWidth,
                y: ((e.clientY - rect.top) / rect.height) * canvas.clientHeight,
            };
        }

        function canvasToImage(cx, cy, imgRect) {
            return {
                x: clamp(Math.round((cx - imgRect.x) / imgRect.scale), 0, loadedImage.naturalWidth),
                y: clamp(Math.round((cy - imgRect.y) / imgRect.scale), 0, loadedImage.naturalHeight),
            };
        }

        canvas.addEventListener("pointerdown", (e) => {
            if (e.button !== 0 || !loadedImage) return;
            e.stopPropagation();
            e.preventDefault();

            const pt = clientToCanvas(e);
            const imgRect = getImageDisplayRect();
            const crop = getCurrentCrop();
            if (!pt || !imgRect || !crop) return;

            const mode = hitTest(pt.x, pt.y);
            if (!mode) return;

            const startImgPt = canvasToImage(pt.x, pt.y, imgRect);
            dragState = {
                mode,
                startImgPt,
                startCrop: { ...crop },
            };

            canvas.setPointerCapture(e.pointerId);
            draw();
        });

        canvas.addEventListener("pointermove", (e) => {
            const pt = clientToCanvas(e);
            if (!pt) return;

            if (!dragState) {
                const mode = hitTest(pt.x, pt.y);
                canvas.style.cursor = mode ? CURSORS[mode] : "default";
                return;
            }

            e.stopPropagation();
            e.preventDefault();

            const imgRect = getImageDisplayRect();
            if (!imgRect || !loadedImage) return;

            const imgW = loadedImage.naturalWidth;
            const imgH = loadedImage.naturalHeight;
            const cur = canvasToImage(pt.x, pt.y, imgRect);
            const { mode, startImgPt, startCrop } = dragState;

            let x1 = startCrop.x;
            let y1 = startCrop.y;
            let x2 = startCrop.x + startCrop.w;
            let y2 = startCrop.y + startCrop.h;

            if (mode === "move") {
                const dx = cur.x - startImgPt.x;
                const dy = cur.y - startImgPt.y;
                const nx = clamp(startCrop.x + dx, 0, imgW - startCrop.w);
                const ny = clamp(startCrop.y + dy, 0, imgH - startCrop.h);
                setCrop(nx, ny, startCrop.w, startCrop.h);
                draw();
                return;
            }

            if (mode === "draw") {
                let ax = clamp(startImgPt.x, 0, imgW - 1);
                let ay = clamp(startImgPt.y, 0, imgH - 1);
                let bx = clamp(cur.x, 0, imgW);
                let by = clamp(cur.y, 0, imgH);
                if (e.shiftKey) {
                    const side = Math.min(Math.abs(bx - ax), Math.abs(by - ay));
                    bx = ax + Math.sign(bx - ax || 1) * side;
                    by = ay + Math.sign(by - ay || 1) * side;
                }
                x1 = Math.min(ax, bx);
                y1 = Math.min(ay, by);
                x2 = Math.max(ax, bx);
                y2 = Math.max(ay, by);
                if (x2 <= x1) x2 = Math.min(imgW, x1 + 1);
                if (y2 <= y1) y2 = Math.min(imgH, y1 + 1);
                setCrop(x1, y1, x2 - x1, y2 - y1);
                draw();
                return;
            }

            // Corner resize handles
            if (mode.includes("w")) x1 = clamp(cur.x, 0, x2 - 1);
            if (mode.includes("e")) x2 = clamp(cur.x, x1 + 1, imgW);
            if (mode.includes("n")) y1 = clamp(cur.y, 0, y2 - 1);
            if (mode.includes("s")) y2 = clamp(cur.y, y1 + 1, imgH);

            // Shift-key square lock for corner handles
            if (e.shiftKey) {
                const side = Math.max(1, Math.min(x2 - x1, y2 - y1));
                if (mode.includes("w")) x1 = x2 - side;
                else x2 = x1 + side;
                if (mode.includes("n")) y1 = y2 - side;
                else y2 = y1 + side;
            }

            setCrop(x1, y1, x2 - x1, y2 - y1);
            draw();
        });

        const endDrag = (e) => {
            if (!dragState) return;
            dragState = null;
            if (canvas.hasPointerCapture(e.pointerId)) {
                canvas.releasePointerCapture(e.pointerId);
            }
            draw();
        };
        canvas.addEventListener("pointerup", endDrag);
        canvas.addEventListener("pointercancel", endDrag);

        canvas.addEventListener("dblclick", (e) => {
            e.stopPropagation();
            e.preventDefault();
            resetCrop();
        });

        resetBtn.addEventListener("pointerdown", (e) => {
            e.stopPropagation();
        });
        resetBtn.addEventListener("click", (e) => {
            e.stopPropagation();
            e.preventDefault();
            resetCrop();
        });

        // Hook image dropdown / upload changes
        const origImageCb = imageWidget.callback;
        imageWidget.callback = function (value, ...rest) {
            origImageCb?.apply(this, [value, ...rest]);
            const changed = lastLoadedValue !== null && value !== lastLoadedValue;
            loadPreview(value, { resetOnLoad: changed });
        };

        // Preserve saved crop on workflow load
        const origConfigure = node.onConfigure;
        node.onConfigure = function (info) {
            origConfigure?.apply(this, [info]);
            this.hideOutputImages = true;
            loadPreview(imageWidget.value, { resetOnLoad: false });
        };

        // Keep canvas crisp on node resize
        const resizeObserver = new ResizeObserver(() => draw());
        resizeObserver.observe(stage);

        const origRemoved = node.onRemoved;
        node.onRemoved = function () {
            resizeObserver.disconnect();
            origRemoved?.apply(this);
        };

        // Ensure comfortable default size for freshly created nodes
        const minW = 320;
        const minH = 380;
        if (node.size && (node.size[0] < minW || node.size[1] < minH)) {
            node.setSize([Math.max(node.size[0], minW), Math.max(node.size[1], minH)]);
        }

        // Trigger initial preview after potential synchronous onConfigure
        requestAnimationFrame(() => {
            if (lastLoadedValue !== imageWidget.value) {
                loadPreview(imageWidget.value, { resetOnLoad: false });
            } else {
                draw();
            }
        });
    },
});
