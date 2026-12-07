# SP_HP_kinetics.py
# Stage 4 Panel: Peak Kinetics Plot, Delay/Bolus Start Control (default=32),
# Editable Peak Table (Add/Remove/Reference), Live AUC Ratios, and CSV Export.

import numpy as np
from matplotlib.figure import Figure

from SP_HP_panels import (
	FigureCanvas,
	NavigationToolbar,
	QT_ALIGN_RIGHT,
	QT_ALIGN_VCENTER,
	QT_HEADER_CONTENTS,
	QT_HEADER_STRETCH,
	QT_ITEM_EDITABLE,
	QT_SELECT_ROWS,
	QT_SINGLE_SEL,
	QT_VERTICAL,
	QtGui,
	QtWidgets,
	Signal,
)
from SP_HP_processing import PEAK_COLOR_CYCLE, get_system_preset

# =============================================================================
# User defaults
# =============================================================================
DEFAULT_AUC_DELAY_FRAMES = 32		# Default start/delay frame for AUC & kinetic models


class KineticsPanel(QtWidgets.QWidget):
	"""Peak kinetics traces, editable peak integration regions, and live AUC ratios."""

	peaksChanged = Signal()
	selectedPeakChanged = Signal(int)
	exportCsvRequested = Signal()

	def __init__(self, initial_preset="pyruvate", parent=None):
		super().__init__(parent)
		self._peaks = []
		self._reference_peak = ""
		self._time_sec = None
		self._kin_result = None
		self._n_frames = DEFAULT_AUC_DELAY_FRAMES
		self._updating_ui = False
		self._center_ppm_provider = None

		self._build_ui()
		self.load_preset(initial_preset, emit=False)

	def _build_ui(self):
		layout = QtWidgets.QVBoxLayout(self)
		layout.setSpacing(4)
		layout.setContentsMargins(4, 4, 4, 4)

		splitter = QtWidgets.QSplitter(QT_VERTICAL)
		layout.addWidget(splitter)

		# --- Top: Kinetic Curves Plot ---
		plot_box = QtWidgets.QWidget()
		plot_layout = QtWidgets.QVBoxLayout(plot_box)
		plot_layout.setSpacing(3)
		plot_layout.setContentsMargins(0, 0, 0, 0)

		self.fig = Figure(figsize=(5.5, 2.3), dpi=100, facecolor="white")
		self.ax = self.fig.add_subplot(111)
		self.fig.subplots_adjust(left=0.14, right=0.97, top=0.86, bottom=0.22)
		self.canvas = FigureCanvas(self.fig)
		self.toolbar = NavigationToolbar(self.canvas, self)

		self.ax.set_xlabel("Time (s)", fontsize=9)
		self.ax.set_ylabel("Integrated real signal", fontsize=9)
		self.ax.set_title("Peak Kinetics (awaiting SVD)", fontsize=9.5, pad=5)
		self.ax.grid(True, alpha=0.3)

		plot_layout.addWidget(self.toolbar)
		plot_layout.addWidget(self.canvas, stretch=1)

		plot_ctrl = QtWidgets.QHBoxLayout()
		self.chk_show_raw = QtWidgets.QCheckBox("Raw (dashed)")
		self.chk_show_raw.setChecked(False)
		self.chk_show_raw.toggled.connect(self._redraw_kinetics)
		plot_ctrl.addWidget(self.chk_show_raw)

		self.chk_norm = QtWidgets.QCheckBox("Normalize")
		self.chk_norm.setChecked(False)
		self.chk_norm.toggled.connect(self._redraw_kinetics)
		plot_ctrl.addWidget(self.chk_norm)

		self.chk_zero_delay = QtWidgets.QCheckBox("t=0 at delay")
		self.chk_zero_delay.setChecked(False)
		self.chk_zero_delay.setToolTip("Shift plotted time axis so the delay frame aligns at 0 s.")
		self.chk_zero_delay.toggled.connect(self._redraw_kinetics)
		plot_ctrl.addWidget(self.chk_zero_delay)

		plot_ctrl.addStretch(1)

		plot_ctrl.addWidget(QtWidgets.QLabel("Delay (fr):"))
		self.spin_frame_start = QtWidgets.QSpinBox()
		self.spin_frame_start.setRange(1, 10000)
		self.spin_frame_start.setValue(DEFAULT_AUC_DELAY_FRAMES)
		self.spin_frame_start.setFixedWidth(56)
		self.spin_frame_start.setKeyboardTracking(False)
		self.spin_frame_start.setToolTip(
			"Start/delay frame for AUC integration and kinetic modeling (1-based)."
		)
		self.spin_frame_start.valueChanged.connect(self._on_frame_range_changed)
		plot_ctrl.addWidget(self.spin_frame_start)

		plot_ctrl.addWidget(QtWidgets.QLabel("End:"))
		self.spin_frame_end = QtWidgets.QSpinBox()
		self.spin_frame_end.setRange(1, 10000)
		self.spin_frame_end.setValue(DEFAULT_AUC_DELAY_FRAMES)
		self.spin_frame_end.setFixedWidth(56)
		self.spin_frame_end.setKeyboardTracking(False)
		self.spin_frame_end.valueChanged.connect(self._on_frame_range_changed)
		plot_ctrl.addWidget(self.spin_frame_end)

		plot_layout.addLayout(plot_ctrl)
		splitter.addWidget(plot_box)

		# --- Bottom: Peak Controls + Editable Table with Live AUC Ratios ---
		tbl_box = QtWidgets.QWidget()
		tbl_layout = QtWidgets.QVBoxLayout(tbl_box)
		tbl_layout.setSpacing(4)
		tbl_layout.setContentsMargins(0, 2, 0, 0)

		bar = QtWidgets.QHBoxLayout()
		self.btn_add_peak = QtWidgets.QPushButton("+ Add Peak")
		self.btn_add_peak.clicked.connect(self._on_add_peak)
		bar.addWidget(self.btn_add_peak)

		self.btn_remove_peak = QtWidgets.QPushButton("- Remove")
		self.btn_remove_peak.clicked.connect(self._on_remove_peak)
		bar.addWidget(self.btn_remove_peak)

		bar.addWidget(QtWidgets.QLabel("Ref Peak:"))
		self.combo_ref_peak = QtWidgets.QComboBox()
		self.combo_ref_peak.setMinimumWidth(115)
		self.combo_ref_peak.currentTextChanged.connect(self._on_ref_peak_changed)
		bar.addWidget(self.combo_ref_peak)

		bar.addStretch(1)

		self.btn_export_csv = QtWidgets.QPushButton("Export Kinetics && AUC CSV...")
		self.btn_export_csv.setEnabled(False)
		self.btn_export_csv.clicked.connect(self.exportCsvRequested.emit)
		bar.addWidget(self.btn_export_csv)
		tbl_layout.addLayout(bar)

		self.table = QtWidgets.QTableWidget(0, 6)
		self.table.setHorizontalHeaderLabels([
			"Peak (editable)",
			"ppm min",
			"ppm max",
			"AUC (Den)",
			"Ratio (Den)",
			"Ratio (Raw)",
		])
		self.table.setSelectionBehavior(QT_SELECT_ROWS)
		self.table.setSelectionMode(QT_SINGLE_SEL)
		self.table.verticalHeader().setVisible(False)

		header = self.table.horizontalHeader()
		header.setSectionResizeMode(0, QT_HEADER_STRETCH)
		for col in range(1, 6):
			header.setSectionResizeMode(col, QT_HEADER_CONTENTS)

		self.table.itemChanged.connect(self._on_table_item_changed)
		self.table.itemSelectionChanged.connect(self._on_selection_changed)
		tbl_layout.addWidget(self.table, stretch=1)

		splitter.addWidget(tbl_box)
		splitter.setStretchFactor(0, 3)
		splitter.setStretchFactor(1, 2)

	# =========================================================================
	# Public API
	# =========================================================================
	def set_add_peak_center_provider(self, provider_fn):
		"""Register a callback returning a default ppm center when adding a new peak."""
		self._center_ppm_provider = provider_fn

	def load_preset(self, preset_key, emit=True):
		preset = get_system_preset(preset_key)
		self._peaks = preset["peaks"]
		self._reference_peak = preset["reference_peak"]
		self._rebuild_table(select_row=0 if self._peaks else -1)
		self._refresh_ref_combo()
		if emit:
			self.peaksChanged.emit()

	def get_peaks(self):
		return [dict(pk) for pk in self._peaks]

	def get_reference_peak(self):
		return str(self._reference_peak)

	def get_frame_range(self):
		f_start = int(self.spin_frame_start.value())
		f_end = int(self.spin_frame_end.value())
		return (min(f_start, f_end), max(f_start, f_end))

	def get_selected_peak_index(self):
		rows = self.table.selectionModel().selectedRows()
		if rows:
			return int(rows[0].row())
		return -1

	def get_selected_peak_name(self):
		idx = self.get_selected_peak_index()
		if 0 <= idx < len(self._peaks):
			return self._peaks[idx]["name"]
		return ""

	def set_n_frames(self, n_frames, reset_range=True):
		self._n_frames = max(1, int(n_frames))
		self._updating_ui = True
		self.spin_frame_start.setMaximum(self._n_frames)
		self.spin_frame_end.setMaximum(self._n_frames)
		if reset_range:
			self.spin_frame_start.setValue(min(DEFAULT_AUC_DELAY_FRAMES, self._n_frames))
			self.spin_frame_end.setValue(self._n_frames)
		else:
			self.spin_frame_start.setValue(min(self.spin_frame_start.value(), self._n_frames))
			self.spin_frame_end.setValue(min(self.spin_frame_end.value(), self._n_frames))
		self._updating_ui = False

	def update_selected_peak_bounds(self, ppm_min, ppm_max):
		"""Update the selected peak's [ppm_min, ppm_max] from a Panel 3 drag span."""
		if not self._peaks:
			return
		row = self.get_selected_peak_index()
		if row < 0 or row >= len(self._peaks):
			row = 0
			self.table.selectRow(0)

		lo = round(min(float(ppm_min), float(ppm_max)), 2)
		hi = round(max(float(ppm_min), float(ppm_max)), 2)
		self._peaks[row]["ppm_min"] = lo
		self._peaks[row]["ppm_max"] = hi

		self._updating_ui = True
		self.table.item(row, 1).setText(f"{lo:.2f}")
		self.table.item(row, 2).setText(f"{hi:.2f}")
		self._updating_ui = False

		self.peaksChanged.emit()

	def clear_results(self):
		self._time_sec = None
		self._kin_result = None
		self.btn_export_csv.setEnabled(False)
		self._updating_ui = True
		for r in range(self.table.rowCount()):
			for c in (3, 4, 5):
				item = self.table.item(r, c)
				if item is not None:
					item.setText("-")
		self._updating_ui = False
		self.ax.clear()
		self.ax.set_xlabel("Time (s)", fontsize=9)
		self.ax.set_ylabel("Integrated real signal", fontsize=9)
		self.ax.set_title("Peak Kinetics (awaiting SVD)", fontsize=9.5, pad=5)
		self.ax.grid(True, alpha=0.3)
		self.canvas.draw_idle()

	def update_kinetics(self, time_sec, kin_result):
		self._time_sec = time_sec
		self._kin_result = kin_result
		self.btn_export_csv.setEnabled(len(self._peaks) > 0)

		rows_by_name = {row["peak"]: row for row in kin_result["auc_rows"]}
		self._updating_ui = True
		for r, pk in enumerate(self._peaks):
			res = rows_by_name.get(pk["name"])
			if res is None:
				continue
			self.table.item(r, 3).setText(f"{res['auc_denoised']:.3e}")
			r_den = res["ratio_denoised"]
			r_raw = res["ratio_raw"]
			self.table.item(r, 4).setText(f"{r_den:.4f}" if np.isfinite(r_den) else "nan")
			self.table.item(r, 5).setText(f"{r_raw:.4f}" if np.isfinite(r_raw) else "nan")
		self._updating_ui = False

		self._redraw_kinetics()

	# =========================================================================
	# Internal Table & Control Handlers
	# =========================================================================
	def _make_swatch_icon(self, color_hex):
		pix = QtGui.QPixmap(11, 11)
		pix.fill(QtGui.QColor(color_hex))
		return QtGui.QIcon(pix)

	def _unique_name(self, base_name, exclude_row=-1):
		existing = {pk["name"] for idx, pk in enumerate(self._peaks) if idx != exclude_row}
		if base_name not in existing:
			return base_name
		suffix = 2
		while f"{base_name} ({suffix})" in existing:
			suffix += 1
		return f"{base_name} ({suffix})"

	def _next_color(self):
		used = {pk.get("color") for pk in self._peaks}
		for color in PEAK_COLOR_CYCLE:
			if color not in used:
				return color
		return PEAK_COLOR_CYCLE[len(self._peaks) % len(PEAK_COLOR_CYCLE)]

	def _rebuild_table(self, select_row=-1):
		self._updating_ui = True
		self.table.setRowCount(len(self._peaks))

		for r, pk in enumerate(self._peaks):
			name_item = QtWidgets.QTableWidgetItem(pk["name"])
			name_item.setIcon(self._make_swatch_icon(pk.get("color", "#1f77b4")))
			self.table.setItem(r, 0, name_item)

			lo_item = QtWidgets.QTableWidgetItem(f"{float(pk['ppm_min']):.2f}")
			lo_item.setTextAlignment(QT_ALIGN_RIGHT | QT_ALIGN_VCENTER)
			self.table.setItem(r, 1, lo_item)

			hi_item = QtWidgets.QTableWidgetItem(f"{float(pk['ppm_max']):.2f}")
			hi_item.setTextAlignment(QT_ALIGN_RIGHT | QT_ALIGN_VCENTER)
			self.table.setItem(r, 2, hi_item)

			for c in (3, 4, 5):
				ro_item = QtWidgets.QTableWidgetItem("-")
				ro_item.setFlags(ro_item.flags() & ~QT_ITEM_EDITABLE)
				ro_item.setTextAlignment(QT_ALIGN_RIGHT | QT_ALIGN_VCENTER)
				self.table.setItem(r, c, ro_item)

		self._updating_ui = False

		if 0 <= select_row < len(self._peaks):
			self.table.selectRow(select_row)
		elif len(self._peaks) > 0:
			self.table.selectRow(0)
		else:
			self.selectedPeakChanged.emit(-1)

	def _refresh_ref_combo(self):
		names = [pk["name"] for pk in self._peaks]
		if self._reference_peak not in names:
			self._reference_peak = names[0] if names else ""

		self._updating_ui = True
		self.combo_ref_peak.clear()
		self.combo_ref_peak.addItems(names)
		if self._reference_peak:
			self.combo_ref_peak.setCurrentText(self._reference_peak)
		self._updating_ui = False

	def _on_add_peak(self):
		center = 175.0
		if self._center_ppm_provider is not None:
			center = float(self._center_ppm_provider())

		name = self._unique_name(f"Peak {len(self._peaks) + 1}")
		new_pk = {
			"name": name,
			"ppm_min": round(center - 1.5, 2),
			"ppm_max": round(center + 1.5, 2),
			"color": self._next_color(),
		}
		self._peaks.append(new_pk)
		new_row = len(self._peaks) - 1
		self._rebuild_table(select_row=new_row)
		self._refresh_ref_combo()
		self.peaksChanged.emit()

	def _on_remove_peak(self):
		row = self.get_selected_peak_index()
		if row < 0 or row >= len(self._peaks):
			return
		self._peaks.pop(row)
		next_row = min(row, len(self._peaks) - 1)
		self._rebuild_table(select_row=next_row)
		self._refresh_ref_combo()
		self.peaksChanged.emit()

	def _on_ref_peak_changed(self, text):
		if self._updating_ui:
			return
		self._reference_peak = str(text)
		self.peaksChanged.emit()

	def _on_frame_range_changed(self):
		if self._updating_ui:
			return
		self.peaksChanged.emit()

	def _on_selection_changed(self):
		if self._updating_ui:
			return
		self.selectedPeakChanged.emit(self.get_selected_peak_index())

	def _on_table_item_changed(self, item):
		if self._updating_ui:
			return

		row = item.row()
		col = item.column()
		if row < 0 or row >= len(self._peaks) or col not in (0, 1, 2):
			return

		pk = self._peaks[row]
		text = item.text().strip()

		if col == 0:
			if not text:
				self._updating_ui = True
				item.setText(pk["name"])
				self._updating_ui = False
				return
			old_name = pk["name"]
			clean_name = self._unique_name(text, exclude_row=row)
			pk["name"] = clean_name
			if self._reference_peak == old_name:
				self._reference_peak = clean_name
			if clean_name != text:
				self._updating_ui = True
				item.setText(clean_name)
				self._updating_ui = False
			self._refresh_ref_combo()
			self.selectedPeakChanged.emit(row)
			self.peaksChanged.emit()
			return

		try:
			val = float(text)
		except ValueError:
			self._updating_ui = True
			prev = pk["ppm_min"] if col == 1 else pk["ppm_max"]
			item.setText(f"{float(prev):.2f}")
			self._updating_ui = False
			return

		if col == 1:
			pk["ppm_min"] = val
		else:
			pk["ppm_max"] = val

		if pk["ppm_min"] > pk["ppm_max"]:
			pk["ppm_min"], pk["ppm_max"] = pk["ppm_max"], pk["ppm_min"]
			self._updating_ui = True
			self.table.item(row, 1).setText(f"{pk['ppm_min']:.2f}")
			self.table.item(row, 2).setText(f"{pk['ppm_max']:.2f}")
			self._updating_ui = False

		self.peaksChanged.emit()

	# =========================================================================
	# Kinetics Plot Rendering
	# =========================================================================
	def _redraw_kinetics(self):
		ax = self.ax
		ax.clear()

		if self._time_sec is None or self._kin_result is None or not self._peaks:
			ax.set_xlabel("Time (s)", fontsize=9)
			ax.set_ylabel("Integrated real signal", fontsize=9)
			ax.set_title("Peak Kinetics (awaiting SVD)", fontsize=9.5, pad=5)
			ax.grid(True, alpha=0.3)
			self.canvas.draw_idle()
			return

		t_sec = self._time_sec
		traces_den = self._kin_result["traces_denoised"]
		traces_raw = self._kin_result["traces_raw"]
		f_start = self._kin_result["frame_start"]
		f_end = self._kin_result["frame_end"]
		show_raw = self.chk_show_raw.isChecked()
		normalize = self.chk_norm.isChecked()
		zero_at_delay = self.chk_zero_delay.isChecked()

		t_delay = float(t_sec[f_start - 1])
		t_plot = (t_sec - t_delay) if zero_at_delay else t_sec
		x_delay = 0.0 if zero_at_delay else t_delay
		x_end = float(t_plot[f_end - 1])

		# Shade active [delay, end] AUC integration window and mark delay onset
		ax.axvspan(x_delay, x_end, color="#e6f2ff", alpha=0.55, zorder=0)
		ax.axvline(x_delay, color="#444444", lw=1.0, ls=":", zorder=2)

		for pk in self._peaks:
			name = pk["name"]
			color = pk.get("color", "#1f77b4")
			y_den = traces_den.get(name)
			y_raw = traces_raw.get(name)
			if y_den is None:
				continue

			scale = 1.0
			if normalize:
				max_abs = float(np.max(np.abs(y_den)))
				if max_abs > 0:
					scale = max_abs

			is_ref = name == self._reference_peak
			label = f"{name} (ref)" if is_ref else name
			ax.plot(t_plot, y_den / scale, color=color, lw=1.6 if is_ref else 1.25, label=label)
			if show_raw and y_raw is not None:
				ax.plot(t_plot, y_raw / scale, color=color, lw=0.8, ls="--", alpha=0.55)

		ax.axhline(0.0, color="#888888", lw=0.6, ls="--")
		ax.set_xlabel("Time since delay (s)" if zero_at_delay else "Time (s)", fontsize=9)
		ax.set_ylabel("Normalized signal" if normalize else "Integrated real signal", fontsize=9)
		ax.set_title(
			f"Peak Kinetics | Delay: fr {f_start} ({t_delay:.1f}s) – fr {f_end} (ref: {self._reference_peak})",
			fontsize=9.5,
			pad=5,
		)
		ax.grid(True, alpha=0.3)
		ax.legend(loc="upper right", fontsize=7.5, ncol=2, framealpha=0.9)
		self.canvas.draw_idle()