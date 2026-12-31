import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";

const WILDCARD_LABEL = "Select wildcard to insert";
let wildcards_list = null;

function getChooserOptions() {
	return wildcards_list ? [WILDCARD_LABEL, ...wildcards_list] : null;
}

function syncChooserOptions(node) {
	const options = getChooserOptions();
	if (!options) return;
	const chooser = node.widgets?.find(w => w.name === "wildcard_chooser");
	if (chooser?.options) {
		const nextOptions = Object.defineProperties(
			{},
			Object.getOwnPropertyDescriptors(chooser.options),
		);
		nextOptions.values = options;
		chooser.options = nextOptions;
		app.graph?.setDirtyCanvas(true, false);
	}
}

function setWidgetValue(node, name, value) {
	const w = node.widgets?.find(w => w.name === name);
	if (!w) return;
	const prev = w.value;
	w.value = value;
	const isDomWidget = Boolean(w.inputEl || w.element);
	if (w.inputEl && w.inputEl.value !== value) {
		w.inputEl.value = value;
	}
	// DOM widgets invoke w.callback inside their value setter; non-DOM widgets do not.
	if (!isDomWidget && typeof w.callback === "function") {
		w.callback(value, app.canvas, node);
	}
	if (prev !== value && typeof node.onWidgetChanged === "function") {
		node.onWidgetChanged(w.name, value, prev, w);
	}
	app.graph?.setDirtyCanvas(true, false);
}

async function load_wildcards() {
	try {
		const res = await api.fetchApi("/sagado/wildcards/list");
		if (!res.ok) return;
		const data = await res.json();
		if (!Array.isArray(data?.data)) return;
		wildcards_list = data.data;
		for (const node of app.graph?._nodes ?? []) {
			if (node.comfyClass === "SGD_Wildcard_Processor") {
				syncChooserOptions(node);
			}
		}
	} catch (err) {
		console.warn("[Sagado] Failed to load wildcards list:", err);
	}
}

load_wildcards();

// Server resolved the wildcard — update the populated_text widget in the UI
api.addEventListener("sagado/wildcard-feedback", ({ detail }) => {
	const node = app.graph?.getNodeById(detail.node_id)
		?? app.graph?.getNodeById(parseInt(detail.node_id, 10));
	if (!node) return;
	setWidgetValue(node, "populated_text", detail.populated_text);
});

app.registerExtension({
	name: "Sagado.WildcardProcessor",

	nodeCreated(node) {
		if (node.comfyClass !== "SGD_Wildcard_Processor") return;

		// After execution: update populated_text widget and reset mode to populate.
		const origOnExecuted = node.onExecuted?.bind(node);
		node.onExecuted = function(output) {
			origOnExecuted?.(output);
			const resolved = output?.populated_text?.[0];
			if (resolved != null) {
				setWidgetValue(this, "populated_text", resolved);
			}
			const mode = output?.mode?.[0] ?? "populate";
			setWidgetValue(this, "mode", mode);
		};

		// Style legacy DOM textarea if present (Nodes 2.0 renders via Vue using INPUT_TYPES placeholder)
		const populatedWidget = node.widgets?.find(w => w.name === "populated_text");
		if (populatedWidget?.inputEl) {
			populatedWidget.inputEl.readOnly = true;
			populatedWidget.inputEl.placeholder = "Resolved text (populated before execution)";
			populatedWidget.inputEl.style.opacity = "0.75";
			populatedWidget.inputEl.style.cursor = "default";
		}

		// Clean up legacy collapsed-preview properties from older saved workflows
		const origConfigure = node.onConfigure?.bind(node);
		node.onConfigure = function(info) {
			origConfigure?.(info);
			if (this.properties) {
				const hadLegacyCollapsed = "sgd_collapsed_height" in this.properties && !this.properties.sgd_expanded;
				delete this.properties.sgd_preview;
				delete this.properties.sgd_expanded;
				delete this.properties.sgd_collapsed_height;
				if (hadLegacyCollapsed && typeof this.computeSize === "function" && Array.isArray(this.size)) {
					const minSize = this.computeSize();
					if (this.size[1] < minSize[1]) {
						this.setSize([Math.max(this.size[0], minSize[0]), minSize[1]]);
					}
				}
			}
		};

		// --- wildcard chooser ---
		const textWidget = node.widgets?.find(w => w.name === "text");
		const chooserWidget = node.widgets?.find(w => w.name === "wildcard_chooser");
		if (!textWidget || !chooserWidget) return;

		syncChooserOptions(node);

		node._cursor_start = null;
		node._cursor_end = null;

		const getTextEl = () => textWidget.inputEl || textWidget.element;

		const attachCursorTracking = () => {
			const el = getTextEl();
			if (!el || el.dataset?.sgdCursorTracked) return;
			if (el.dataset) el.dataset.sgdCursorTracked = "1";
			const updateCursor = () => {
				if (typeof el.selectionStart === "number") {
					node._cursor_start = el.selectionStart;
					node._cursor_end = el.selectionEnd;
				}
			};
			el.addEventListener("blur", updateCursor);
			el.addEventListener("keyup", updateCursor);
			el.addEventListener("mouseup", updateCursor);
		};
		attachCursorTracking();
		requestAnimationFrame(attachCursorTracking);

		const origChooserCallback = chooserWidget.callback;
		const origOnWidgetChanged = node.onWidgetChanged;
		let isHandlingSelection = false;

		const resetChooser = (prevValue) => {
			const prev = prevValue ?? chooserWidget.value;
			chooserWidget.value = WILDCARD_LABEL;
			if (typeof origChooserCallback === "function") {
				origChooserCallback.call(chooserWidget, WILDCARD_LABEL, app.canvas, node);
			}
			if (prev !== WILDCARD_LABEL && typeof origOnWidgetChanged === "function") {
				origOnWidgetChanged.call(node, chooserWidget.name, WILDCARD_LABEL, prev, chooserWidget);
			}
			app.graph?.setDirtyCanvas(true, false);
		};

		const handleWildcardSelection = (value) => {
			if (isHandlingSelection || !value || value === WILDCARD_LABEL) return;
			isHandlingSelection = true;
			try {
				const current = textWidget.value ?? "";
				const el = getTextEl();
				const start = node._cursor_start;
				const end = node._cursor_end;

				if (el && start !== null && end !== null && typeof el.setSelectionRange === "function") {
					const before = current.slice(0, start);
					const after = current.slice(end);
					setWidgetValue(node, "text", before + value + after);
					const newPos = start + value.length;
					el.focus();
					el.setSelectionRange(newPos, newPos);
					node._cursor_start = newPos;
					node._cursor_end = newPos;
				} else {
					const nextValue = current !== "" ? `${current}, ${value}` : value;
					setWidgetValue(node, "text", nextValue);
				}

				resetChooser(value);
				queueMicrotask(() => {
					if (chooserWidget.value !== WILDCARD_LABEL) resetChooser();
				});
				requestAnimationFrame(() => {
					if (chooserWidget.value !== WILDCARD_LABEL) resetChooser();
				});
			} finally {
				isHandlingSelection = false;
			}
		};

		chooserWidget.callback = function(value, ...args) {
			const result = origChooserCallback?.call(this, value, ...args);
			handleWildcardSelection(value);
			return result;
		};

		node.onWidgetChanged = function(name, value, oldValue, widget) {
			const result = origOnWidgetChanged?.call(this, name, value, oldValue, widget);
			if (name === "wildcard_chooser" && chooserWidget.value === value) {
				handleWildcardSelection(value);
			}
			return result;
		};

		chooserWidget.serializeValue = () => WILDCARD_LABEL;
	},
});
