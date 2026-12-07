# -*- coding: utf-8 -*-
"""
Created on Sun Dec  6 22:14:42 2026
# SP_HP_panels.py
# Modular Qt/Matplotlib plot panels for HP-13C MRS processing:
#   - PhasingPanel (Panel 1)
#   - ScreePanel (Panel 2)
#   - DenoisedSpectrumPanel (Panel 3, with peak spans & interactive SpanSelector)
#   - DynamicHeatmapPanel, Surface3DPanel & TemporalFactorsPanel (Panel 4 Tabs)
"""
import numpy as np

# =============================================================================
# Qt backend auto-detection (shared by SP_HP_kinetics.py and SP_HP_gui.py)
# =============================================================================
try:
	from PyQt5 import QtCore, QtGui, QtWidgets
	QT_BACKEND = "PyQt5"
except ImportError:
	try:
		from PySide6 import QtCore, QtGui, QtWidgets
		QT_BACKEND = "PySide6"
	except ImportError:
		from PyQt6 import QtCore, QtGui, QtWidgets
		QT_BACKEND = "PyQt6"

try:
	from matplotlib.backends.backend_qtagg import (
		FigureCanvasQTAgg as FigureCanvas,
		NavigationToolbar2QT as NavigationToolbar,
	)
except ImportError:
	from matplotlib.backends.backend_qt5agg import (
		FigureCanvasQTAgg as FigureCanvas,
		NavigationToolbar2QT as NavigationToolbar,
	)

from matplotlib.colors import Normalize, SymLogNorm
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MaxNLocator
from matplotlib.widgets import SpanSelector
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (registers '3d' projection)

from SP_HP_processing import apply_phase


def _qt_enum(parent, name, group_name):
	"""Safe PyQt5 / PySide6 / PyQt6 enum resolver (handles 0-valued flags)."""
	if hasattr(parent, name):
		return getattr(parent, name)
	return getattr(getattr(parent, group_name), name)


Signal = QtCore.pyqtSignal if hasattr(QtCore, "pyqtSignal") else QtCore.Signal

QT_HORIZONTAL = _qt_enum(QtCore.Qt, "Horizontal", "Orientation")
QT_VERTICAL = _qt_enum(QtCore.Qt, "Vertical", "Orientation")
QT_ALIGN_CENTER = _qt_enum(QtCore.Qt, "AlignCenter", "AlignmentFlag")
QT_ALIGN_TOP = _qt_enum(QtCore.Qt, "AlignTop", "AlignmentFlag")
QT_ALIGN_RIGHT = _qt_enum(QtCore.Qt, "AlignRight", "AlignmentFlag")
QT_ALIGN_VCENTER = _qt_enum(QtCore.Qt, "AlignVCenter", "AlignmentFlag")
QT_SCROLL_OFF = _qt_enum(QtCore.Qt, "ScrollBarAlwaysOff", "ScrollBarPolicy")
QT_SCROLL_AUTO = _qt_enum(QtCore.Qt, "ScrollBarAsNeeded", "ScrollBarPolicy")
QT_ITEM_EDITABLE = _qt_enum(QtCore.Qt, "ItemIsEditable", "ItemFlag")
QT_SELECT_ROWS = _qt_enum(QtWidgets.QAbstractItemView, "SelectRows", "SelectionBehavior")
QT_SINGLE_SEL = _qt_enum(QtWidgets.QAbstractItemView, "SingleSelection", "SelectionMode")
QT_HEADER_STRETCH = _qt_enum(QtWidgets.QHeaderView, "Stretch", "ResizeMode")
QT_HEADER_CONTENTS = _qt_enum(QtWidgets.QHeaderView, "ResizeToContents", "ResizeMode")


# =============================================================================
# Formatting & decimation helpers
# =============================================================================
def _make_symlog_ticks(vmax, linthresh):
	"""Return sparse, non-overlapping symmetric log ticks."""
	if vmax <= 0 or not np.isfinite(vmax):
		return [0.0]

	p_min = int(np.ceil(np.log10(max(linthresh, vmax * 1e-6))))
	p_max = int(np.floor(np.log10(vmax)))

	if p_max >= p_min:
		all_pows = list(range(p_min, p_max + 1))
		if len(all_pows) > 3:
			step = int(np.ceil(len(all_pows) / 3.0))
			pos_pows = all_pows[::step]
			if all_pows[-1] not in pos_pows:
				pos_pows[-1] = all_pows[-1]
		else:
			pos_pows = all_pows
		pos_vals = [10.0 ** p for p in pos_pows]
	else:
		pos_vals = [vmax]

	return [-v for v in reversed(pos_vals)] + [0.0] + pos_vals


def _format_compact_sci(val, _pos=None):
	"""Format tick labels concisely (e.g. '0', '1e7', '-2e6')."""
	if abs(val) < 1e-12:
		return "0"
	exp = int(np.floor(np.log10(abs(val))))
	mant = val / (10.0 ** exp)
	if abs(exp) >= 3:
		if abs(abs(mant) - 1.0) < 0.05:
			sign = "-" if val < 0 else ""
			return f"{sign}1e{exp}"
		return f"{mant:.1f}e{exp}"
	return f"{val:.3g}"


def _decimate_surface_grid(mat, ppm, t_sec, ppm_limits, max_ppm, max_time):
	"""
	Crop to ppm_limits (if set) and downsample to (<=max_ppm, <=max_time)
	using peak-preserving selection along ppm so narrow 13C peaks are never skipped.
	"""
	if ppm_limits is not None:
		lo = min(float(ppm_limits[0]), float(ppm_limits[1]))
		hi = max(float(ppm_limits[0]), float(ppm_limits[1]))
		mask = (ppm >= lo) & (ppm <= hi)
		if int(np.count_nonzero(mask)) >= 2:
			ppm_sub = ppm[mask]
			mat_sub = mat[mask, :]
		else:
			ppm_sub = ppm
			mat_sub = mat
	else:
		ppm_sub = ppm
		mat_sub = mat

	n_ppm, n_time = mat_sub.shape

	# Peak-preserving decimation along chemical shift axis
	if n_ppm > max_ppm:
		edges = np.linspace(0, n_ppm, max_ppm + 1, dtype=int)
		row_idx = []
		for i in range(max_ppm):
			a, b = int(edges[i]), int(edges[i + 1])
			if b <= a:
				continue
			block = mat_sub[a:b, :]
			peak_scores = np.max(np.abs(block), axis=1)
			row_idx.append(a + int(np.argmax(peak_scores)))
		row_idx = np.asarray(row_idx, dtype=int)
		ppm_out = ppm_sub[row_idx]
		mat_out = mat_sub[row_idx, :]
	else:
		ppm_out = ppm_sub
		mat_out = mat_sub

	# Smooth uniform decimation along time axis
	if n_time > max_time:
		col_idx = np.unique(np.linspace(0, n_time - 1, max_time).round().astype(int))
		t_out = t_sec[col_idx]
		mat_out = mat_out[:, col_idx]
	else:
		t_out = t_sec

	return t_out, ppm_out, mat_out


# =============================================================================
# Panel 1: Interactive Phasing (Summed Spectrum)
# =============================================================================
class PhasingPanel(QtWidgets.QGroupBox):
	"""Summed spectrum viewer with live p0/p1 phasing controls and zoom preservation."""

	phaseChanged = Signal(float, float)
	applySvdRequested = Signal()

	def __init__(self, parent=None):
		super().__init__("1. Interactive Phasing (Summed Spectrum)", parent)
		self._updating = False
		self._ppm = None
		self._summed_spectrum = None
		self._noise_window = None
		self._noise_span = None
		self._build_ui()

	def _build_ui(self):
		layout = QtWidgets.QVBoxLayout(self)
		layout.setSpacing(4)

		self.fig = Figure(figsize=(6.0, 3.4), dpi=100, facecolor="white")
		self.ax = self.fig.add_subplot(111)
		self.fig.subplots_adjust(left=0.13, right=0.97, top=0.86, bottom=0.19)
		self.canvas = FigureCanvas(self.fig)
		self.toolbar = NavigationToolbar(self.canvas, self)

		(self.line_real,) = self.ax.plot([], [], "k-", lw=1.1, label="Real")
		(self.line_imag,) = self.ax.plot([], [], "r-", lw=0.75, alpha=0.7, label="Imag")
		self.ax.axhline(0.0, color="#888888", lw=0.6, ls="--")
		self.ax.set_xlabel("Chemical shift (ppm)", fontsize=9)
		self.ax.set_ylabel("Summed amplitude", fontsize=9)
		self.ax.set_title("Load a Bruker dataset to phase summed spectrum", fontsize=9.5, pad=6)
		self.ax.grid(True, alpha=0.3)
		self.ax.legend(loc="upper right", fontsize=8)

		layout.addWidget(self.toolbar)
		layout.addWidget(self.canvas, stretch=1)

		ctrl_grid = QtWidgets.QGridLayout()
		ctrl_grid.setSpacing(5)

		ctrl_grid.addWidget(QtWidgets.QLabel("p0 (deg):"), 0, 0)
		self.slider_p0 = QtWidgets.QSlider(QT_HORIZONTAL)
		self.slider_p0.setRange(-1800, 1800)
		self.slider_p0.setValue(0)
		self.slider_p0.valueChanged.connect(self._on_p0_slider)
		ctrl_grid.addWidget(self.slider_p0, 0, 1)

		self.spin_p0 = QtWidgets.QDoubleSpinBox()
		self.spin_p0.setRange(-180.0, 180.0)
		self.spin_p0.setDecimals(1)
		self.spin_p0.setSingleStep(1.0)
		self.spin_p0.setValue(0.0)
		self.spin_p0.setFixedWidth(74)
		self.spin_p0.valueChanged.connect(self._on_p0_spin)
		ctrl_grid.addWidget(self.spin_p0, 0, 2)

		ctrl_grid.addWidget(QtWidgets.QLabel("p1 (deg):"), 1, 0)
		self.slider_p1 = QtWidgets.QSlider(QT_HORIZONTAL)
		self.slider_p1.setRange(-7200, 7200)
		self.slider_p1.setValue(0)
		self.slider_p1.valueChanged.connect(self._on_p1_slider)
		ctrl_grid.addWidget(self.slider_p1, 1, 1)

		self.spin_p1 = QtWidgets.QDoubleSpinBox()
		self.spin_p1.setRange(-720.0, 720.0)
		self.spin_p1.setDecimals(1)
		self.spin_p1.setSingleStep(5.0)
		self.spin_p1.setValue(0.0)
		self.spin_p1.setFixedWidth(74)
		self.spin_p1.valueChanged.connect(self._on_p1_spin)
		ctrl_grid.addWidget(self.spin_p1, 1, 2)
		layout.addLayout(ctrl_grid)

		btn_row = QtWidgets.QHBoxLayout()
		self.chk_show_imag = QtWidgets.QCheckBox("Show Imag")
		self.chk_show_imag.setChecked(True)
		self.chk_show_imag.toggled.connect(self._on_toggle_imag)
		btn_row.addWidget(self.chk_show_imag)

		self.btn_reset_zoom = QtWidgets.QPushButton("Reset Zoom")
		self.btn_reset_zoom.clicked.connect(self.reset_zoom)
		btn_row.addWidget(self.btn_reset_zoom)

		self.btn_reset_phase = QtWidgets.QPushButton("Reset Phase")
		self.btn_reset_phase.clicked.connect(self._on_reset_phase)
		btn_row.addWidget(self.btn_reset_phase)

		btn_row.addStretch(1)

		self.btn_apply_svd = QtWidgets.QPushButton("Apply Phase && Run SVD")
		self.btn_apply_svd.setMinimumHeight(28)
		self.btn_apply_svd.setEnabled(False)
		self.btn_apply_svd.clicked.connect(self.applySvdRequested.emit)
		btn_row.addWidget(self.btn_apply_svd)

		layout.addLayout(btn_row)

	def get_phase(self):
		return float(self.spin_p0.value()), float(self.spin_p1.value())

	def set_phase(self, p0_deg, p1_deg, emit=False):
		self._updating = True
		self.slider_p0.setValue(int(round(p0_deg * 10.0)))
		self.spin_p0.setValue(float(p0_deg))
		self.slider_p1.setValue(int(round(p1_deg * 10.0)))
		self.spin_p1.setValue(float(p1_deg))
		self._updating = False
		self._redraw(reset_view=False)
		if emit:
			self.phaseChanged.emit(float(p0_deg), float(p1_deg))

	def set_apply_enabled(self, enabled):
		self.btn_apply_svd.setEnabled(bool(enabled))

	def set_svd_dirty(self, dirty):
		if dirty and self.btn_apply_svd.isEnabled():
			self.btn_apply_svd.setStyleSheet(
				"QPushButton { font-weight: bold; background-color: #1f77b4; color: white; padding: 4px 10px; }"
			)
		else:
			self.btn_apply_svd.setStyleSheet("")

	def get_xlim(self):
		return self.ax.get_xlim()

	def update_spectrum(self, ppm, summed_spectrum, noise_window, reset_view=False):
		self._ppm = ppm
		self._summed_spectrum = summed_spectrum
		self._noise_window = noise_window
		self._redraw(reset_view=reset_view)

	def update_noise_window(self, noise_window):
		self._noise_window = noise_window
		self._draw_noise_span()
		self.canvas.draw_idle()

	def reset_zoom(self):
		self._redraw(reset_view=True)

	def _on_p0_slider(self, val_tenths):
		if self._updating:
			return
		self._updating = True
		self.spin_p0.setValue(val_tenths / 10.0)
		self._updating = False
		self._redraw(reset_view=False)
		self.phaseChanged.emit(*self.get_phase())

	def _on_p0_spin(self, val_deg):
		if self._updating:
			return
		self._updating = True
		self.slider_p0.setValue(int(round(val_deg * 10.0)))
		self._updating = False
		self._redraw(reset_view=False)
		self.phaseChanged.emit(*self.get_phase())

	def _on_p1_slider(self, val_tenths):
		if self._updating:
			return
		self._updating = True
		self.spin_p1.setValue(val_tenths / 10.0)
		self._updating = False
		self._redraw(reset_view=False)
		self.phaseChanged.emit(*self.get_phase())

	def _on_p1_spin(self, val_deg):
		if self._updating:
			return
		self._updating = True
		self.slider_p1.setValue(int(round(val_deg * 10.0)))
		self._updating = False
		self._redraw(reset_view=False)
		self.phaseChanged.emit(*self.get_phase())

	def _on_toggle_imag(self, checked):
		self.line_imag.set_visible(checked)
		self.canvas.draw_idle()

	def _on_reset_phase(self):
		self.set_phase(0.0, 0.0, emit=True)

	def _draw_noise_span(self):
		if self._noise_span is not None:
			self._noise_span.remove()
			self._noise_span = None
		if self._noise_window is None:
			return
		lo = min(self._noise_window[0], self._noise_window[1])
		hi = max(self._noise_window[0], self._noise_window[1])
		self._noise_span = self.ax.axvspan(lo, hi, color="#cccccc", alpha=0.35, label="_nolegend_")

	def _redraw(self, reset_view=False):
		if self._ppm is None or self._summed_spectrum is None:
			return
		p0, p1 = self.get_phase()
		phased_sum = apply_phase(self._summed_spectrum, p0, p1)

		self.line_real.set_data(self._ppm, phased_sum.real)
		self.line_imag.set_data(self._ppm, phased_sum.imag)
		self.line_imag.set_visible(self.chk_show_imag.isChecked())
		self._draw_noise_span()

		self.ax.set_title(
			f"Summed Spectrum (p0={p0:.1f}°, p1={p1:.1f}°) | gray = MAD edge",
			fontsize=9.5,
			pad=6,
		)

		if reset_view:
			self.ax.set_xlim(float(np.max(self._ppm)), float(np.min(self._ppm)))
			max_amp = float(np.max(np.abs(phased_sum)))
			if np.isfinite(max_amp) and max_amp > 0:
				self.ax.set_ylim(-1.05 * max_amp, 1.05 * max_amp)
			self.toolbar.update()

		self.canvas.draw_idle()


# =============================================================================
# Panel 2: Scree Plot + Marchenko-Pastur / Gavish-Donoho
# =============================================================================
class ScreePanel(QtWidgets.QGroupBox):
	"""Singular-value scree plot with Marchenko-Pastur bulk and Gavish-Donoho cutoff."""

	def __init__(self, parent=None):
		super().__init__("2. Scree Plot & Marchenko–Pastur / Gavish–Donoho", parent)
		self._svd_result = None
		self._recon_result = None
		self._build_ui()

	def _build_ui(self):
		layout = QtWidgets.QVBoxLayout(self)
		layout.setSpacing(4)

		self.fig = Figure(figsize=(4.8, 3.4), dpi=100, facecolor="white")
		self.ax = self.fig.add_subplot(111)
		self.fig.subplots_adjust(left=0.16, right=0.96, top=0.86, bottom=0.18)
		self.canvas = FigureCanvas(self.fig)
		self.toolbar = NavigationToolbar(self.canvas, self)

		self.ax.set_xlabel("Singular value index", fontsize=9)
		self.ax.set_ylabel("Singular value", fontsize=9)
		self.ax.set_title("Run SVD to inspect singular values", fontsize=9.5, pad=6)
		self.ax.grid(True, which="both", alpha=0.25)

		layout.addWidget(self.toolbar)
		layout.addWidget(self.canvas, stretch=1)

		ctrl_row = QtWidgets.QHBoxLayout()
		ctrl_row.addWidget(QtWidgets.QLabel("Show first:"))
		self.spin_scree_max = QtWidgets.QSpinBox()
		self.spin_scree_max.setRange(5, 1000)
		self.spin_scree_max.setValue(30)
		self.spin_scree_max.setFixedWidth(65)
		self.spin_scree_max.valueChanged.connect(self._redraw)
		ctrl_row.addWidget(self.spin_scree_max)

		self.chk_scree_all = QtWidgets.QCheckBox("Show all")
		self.chk_scree_all.toggled.connect(self._on_toggle_all)
		ctrl_row.addWidget(self.chk_scree_all)

		self.chk_scree_log = QtWidgets.QCheckBox("Log Y")
		self.chk_scree_log.setChecked(True)
		self.chk_scree_log.toggled.connect(self._redraw)
		ctrl_row.addWidget(self.chk_scree_log)

		ctrl_row.addStretch(1)
		layout.addLayout(ctrl_row)

	def set_max_rank(self, max_rank):
		self.spin_scree_max.setMaximum(max(5, int(max_rank)))

	def update_scree(self, svd_result, recon_result):
		self._svd_result = svd_result
		self._recon_result = recon_result
		self._redraw()

	def _on_toggle_all(self, checked):
		self.spin_scree_max.setEnabled(not checked)
		self._redraw()

	def _redraw(self):
		if self._svd_result is None or self._recon_result is None:
			return

		S = self._svd_result["S"]
		n_total = len(S)
		r_used = self._recon_result["rank_used"]
		mp = self._svd_result["mp_info"]
		gd_thresh = self._svd_result["gd_threshold"]
		mp_upper = mp["mp_upper"]
		mp_curve = mp["mp_expected_sv"]

		n_show = n_total if self.chk_scree_all.isChecked() else min(n_total, self.spin_scree_max.value())
		idx = np.arange(1, n_show + 1)
		s_vis = S[:n_show]
		mp_vis = mp_curve[:n_show]

		ax = self.ax
		ax.clear()
		ax.plot(idx, s_vis, color="#bbbbbb", lw=0.9, zorder=1)

		keep_mask = idx <= r_used
		drop_mask = ~keep_mask
		if np.any(keep_mask):
			ax.scatter(idx[keep_mask], s_vis[keep_mask], color="#1f77b4", s=34, zorder=4, label=f"Retained (r={r_used})")
		if np.any(drop_mask):
			ax.scatter(idx[drop_mask], s_vis[drop_mask], color="#888888", s=18, alpha=0.85, zorder=3, label="Discarded")

		if np.any(mp_vis > 0):
			ax.plot(idx, mp_vis, color="#2ca02c", ls="-.", lw=1.1, alpha=0.85, label="MP bulk curve")
		if mp_upper > 0:
			ax.axhline(mp_upper, color="#2ca02c", ls=":", lw=1.2, label=f"MP upper (r={self._svd_result['mp_rank']})")
		if gd_thresh > 0:
			ax.axhline(gd_thresh, color="#d62728", ls="--", lw=1.3, label=f"GD cutoff (r={self._svd_result['gd_rank']})")

		ax.axvline(r_used + 0.5, color="#1f77b4", ls="--", lw=0.9, alpha=0.7)

		if self.chk_scree_log.isChecked():
			ax.set_yscale("log")

		ax.set_xlim(0.5, n_show + 0.5)
		ax.set_xlabel("Singular value index", fontsize=9)
		ax.set_ylabel("Singular value", fontsize=9)
		ax.set_title(f"Scree Plot (1..{n_show} of {n_total} | active r={r_used})", fontsize=9.5, pad=6)
		ax.grid(True, which="both", alpha=0.25)
		ax.legend(loc="upper right", fontsize=7.5, framealpha=0.9)
		self.canvas.draw_idle()


# =============================================================================
# Panel 3: Denoised vs. Raw Summed Spectrum + Peak Integration Spans
# =============================================================================
class DenoisedSpectrumPanel(QtWidgets.QGroupBox):
	"""Real summed spectrum (denoised vs. raw) with colored peak regions and SpanSelector."""

	syncZoomRequested = Signal()
	peakSpanDrawn = Signal(float, float)

	def __init__(self, parent=None):
		super().__init__("3. Denoised vs. Raw Summed Spectrum & Peak Regions", parent)
		self._ppm = None
		self._sum_raw = None
		self._sum_svd = None
		self._rank_used = 0
		self._has_view = False
		self._span_artists = []
		self._peaks = []
		self._selected_peak_idx = -1
		self._active_peak_name = ""
		self._build_ui()

	def _build_ui(self):
		layout = QtWidgets.QVBoxLayout(self)
		layout.setSpacing(4)

		self.fig = Figure(figsize=(5.5, 3.2), dpi=100, facecolor="white")
		self.ax = self.fig.add_subplot(111)
		self.fig.subplots_adjust(left=0.13, right=0.97, top=0.86, bottom=0.19)
		self.canvas = FigureCanvas(self.fig)
		self.toolbar = NavigationToolbar(self.canvas, self)

		(self.line_raw,) = self.ax.plot([], [], color="#aaaaaa", lw=0.9, label="Raw (phased)")
		(self.line_svd,) = self.ax.plot([], [], color="#1f77b4", lw=1.2, label="SVD denoised")
		(self.line_res,) = self.ax.plot([], [], color="#d62728", lw=0.8, alpha=0.8, label="Residual")
		self.line_res.set_visible(False)

		self.ax.axhline(0.0, color="#888888", lw=0.6, ls="--")
		self.ax.set_xlabel("Chemical shift (ppm)", fontsize=9)
		self.ax.set_ylabel("Real amplitude", fontsize=9)
		self.ax.set_title("Awaiting SVD reconstruction", fontsize=9.5, pad=6)
		self.ax.grid(True, alpha=0.3)
		self.ax.legend(loc="upper right", fontsize=8)

		self.span_selector = SpanSelector(
			self.ax,
			self._on_span_selected,
			direction="horizontal",
			useblit=True,
			props=dict(facecolor="#ff7f0e", alpha=0.28),
			interactive=False,
		)
		self.span_selector.set_active(False)

		layout.addWidget(self.toolbar)
		layout.addWidget(self.canvas, stretch=1)

		ctrl_row = QtWidgets.QHBoxLayout()
		self.chk_raw = QtWidgets.QCheckBox("Raw")
		self.chk_raw.setChecked(True)
		self.chk_raw.toggled.connect(self._update_line_visibility)
		ctrl_row.addWidget(self.chk_raw)

		self.chk_res = QtWidgets.QCheckBox("Residual")
		self.chk_res.setChecked(False)
		self.chk_res.toggled.connect(self._update_line_visibility)
		ctrl_row.addWidget(self.chk_res)

		self.chk_spans = QtWidgets.QCheckBox("Peak Spans")
		self.chk_spans.setChecked(True)
		self.chk_spans.toggled.connect(self._redraw_peak_spans)
		ctrl_row.addWidget(self.chk_spans)

		self.btn_drag_span = QtWidgets.QPushButton("Drag Span: OFF")
		self.btn_drag_span.setCheckable(True)
		self.btn_drag_span.setToolTip(
			"Toggle ON, then click-and-drag across the spectrum to set [ppm_min, ppm_max] for the selected peak."
		)
		self.btn_drag_span.toggled.connect(self._on_toggle_drag_span)
		ctrl_row.addWidget(self.btn_drag_span)

		ctrl_row.addStretch(1)

		self.btn_sync_zoom = QtWidgets.QPushButton("Sync X")
		self.btn_sync_zoom.setToolTip("Sync chemical-shift zoom window from Panel 1")
		self.btn_sync_zoom.clicked.connect(self.syncZoomRequested.emit)
		ctrl_row.addWidget(self.btn_sync_zoom)

		self.btn_reset_zoom = QtWidgets.QPushButton("Reset Zoom")
		self.btn_reset_zoom.clicked.connect(self.reset_zoom)
		ctrl_row.addWidget(self.btn_reset_zoom)

		layout.addLayout(ctrl_row)

	def reset_view_state(self):
		self._has_view = False

	def get_visible_center_ppm(self, fallback=175.0):
		if self._ppm is None:
			return float(fallback)
		x0, x1 = self.ax.get_xlim()
		if abs(x1 - x0) < 1e-6:
			return float(fallback)
		return 0.5 * (float(x0) + float(x1))

	def update_spectra(self, ppm, sum_raw, sum_svd, rank_used, ref_xlim=None, reset_view=False):
		self._ppm = ppm
		self._sum_raw = sum_raw
		self._sum_svd = sum_svd
		self._rank_used = int(rank_used)

		self.line_raw.set_data(ppm, sum_raw)
		self.line_svd.set_data(ppm, sum_svd)
		self.line_res.set_data(ppm, sum_raw - sum_svd)
		self.line_raw.set_visible(self.chk_raw.isChecked())
		self.line_res.set_visible(self.chk_res.isChecked())

		self.ax.set_title(f"Summed Real Spectrum (Rank-{self._rank_used} Complex SVD)", fontsize=9.5, pad=6)

		if reset_view or not self._has_view:
			if ref_xlim is not None and abs(ref_xlim[0] - ref_xlim[1]) > 1e-6:
				self.ax.set_xlim(ref_xlim[0], ref_xlim[1])
				self._autoscale_y_for_current_x()
			else:
				self.ax.set_xlim(float(np.max(ppm)), float(np.min(ppm)))
				self._autoscale_y_full()
			self.toolbar.update()
			self._has_view = True

		self._redraw_peak_spans()
		self.canvas.draw_idle()

	def set_xlim_and_autoscale(self, x_hi, x_lo):
		if self._ppm is None or self._sum_svd is None:
			return
		self.ax.set_xlim(x_hi, x_lo)
		self._autoscale_y_for_current_x()
		self._redraw_peak_spans()
		self.canvas.draw_idle()

	def reset_zoom(self):
		if self._ppm is None or self._sum_svd is None:
			return
		self.ax.set_xlim(float(np.max(self._ppm)), float(np.min(self._ppm)))
		self._autoscale_y_full()
		self._redraw_peak_spans()
		self.canvas.draw_idle()

	def set_active_peak_label(self, peak_name):
		self._active_peak_name = str(peak_name or "")
		self._refresh_drag_button_text()

	def update_peak_spans(self, peaks, selected_index=-1):
		self._peaks = list(peaks)
		self._selected_peak_idx = int(selected_index)
		self._redraw_peak_spans()
		self.canvas.draw_idle()

	def _autoscale_y_full(self):
		y_min = float(min(np.min(self._sum_raw), np.min(self._sum_svd)))
		y_max = float(max(np.max(self._sum_raw), np.max(self._sum_svd)))
		pad = 0.10 * max(abs(y_max - y_min), 1.0)
		self.ax.set_ylim(y_min - pad, y_max + pad)

	def _autoscale_y_for_current_x(self):
		x0, x1 = self.ax.get_xlim()
		lo, hi = min(x0, x1), max(x0, x1)
		mask = (self._ppm >= lo) & (self._ppm <= hi)
		if np.any(mask):
			y_min = float(min(np.min(self._sum_raw[mask]), np.min(self._sum_svd[mask])))
			y_max = float(max(np.max(self._sum_raw[mask]), np.max(self._sum_svd[mask])))
			pad = 0.10 * max(abs(y_max - y_min), 1.0)
			self.ax.set_ylim(y_min - pad, y_max + pad)
		else:
			self._autoscale_y_full()

	def _update_line_visibility(self):
		self.line_raw.set_visible(self.chk_raw.isChecked())
		self.line_res.set_visible(self.chk_res.isChecked())
		self.canvas.draw_idle()

	def _refresh_drag_button_text(self):
		if self.btn_drag_span.isChecked():
			target = self._active_peak_name or "Selected Peak"
			self.btn_drag_span.setText(f"Drag: {target}")
			self.btn_drag_span.setStyleSheet(
				"QPushButton { background-color: #ff7f0e; color: white; font-weight: bold; padding: 2px 6px; }"
			)
		else:
			self.btn_drag_span.setText("Drag Span: OFF")
			self.btn_drag_span.setStyleSheet("")

	def _on_toggle_drag_span(self, checked):
		self.span_selector.set_active(bool(checked))
		self._refresh_drag_button_text()

	def _on_span_selected(self, x_min, x_max):
		lo = min(float(x_min), float(x_max))
		hi = max(float(x_min), float(x_max))
		if hi - lo < 1e-4:
			return
		self.peakSpanDrawn.emit(lo, hi)

	def _redraw_peak_spans(self):
		for art in self._span_artists:
			art.remove()
		self._span_artists.clear()

		if not self.chk_spans.isChecked() or self._ppm is None:
			return

		for idx, pk in enumerate(self._peaks):
			lo = min(float(pk["ppm_min"]), float(pk["ppm_max"]))
			hi = max(float(pk["ppm_min"]), float(pk["ppm_max"]))
			color = pk.get("color", "#1f77b4")
			is_sel = idx == self._selected_peak_idx

			span = self.ax.axvspan(
				lo,
				hi,
				facecolor=color,
				edgecolor=color if is_sel else "none",
				alpha=0.26 if is_sel else 0.13,
				lw=1.4 if is_sel else 0.0,
				zorder=0,
			)
			self._span_artists.append(span)

			mid = 0.5 * (lo + hi)
			lbl = self.ax.text(
				mid,
				0.98,
				pk["name"],
				transform=self.ax.get_xaxis_transform(),
				ha="center",
				va="top",
				fontsize=7.5,
				fontweight="bold" if is_sel else "normal",
				color=color,
				clip_on=True,
			)
			self._span_artists.append(lbl)


# =============================================================================
# Panel 4 Tab: Dynamic 2D Heatmap (with non-colliding sparse colorbar ticks)
# =============================================================================
class DynamicHeatmapPanel(QtWidgets.QWidget):
	"""Dynamic real spectrum heatmap (ppm vs. time) with clean Symlog / Linear colorbar."""

	syncPpmRequested = Signal()

	def __init__(self, parent=None):
		super().__init__(parent)
		self._ppm = None
		self._time_sec = None
		self._spectrum_phased = None
		self._svd_result = None
		self._recon_result = None
		self._im = None
		self._has_view = False
		self._build_ui()

	def _build_ui(self):
		layout = QtWidgets.QVBoxLayout(self)
		layout.setSpacing(4)
		layout.setContentsMargins(4, 4, 4, 4)

		self.fig = Figure(figsize=(5.5, 3.0), dpi=100, facecolor="white")
		gs = self.fig.add_gridspec(1, 2, width_ratios=[20, 1], wspace=0.05)
		self.ax = self.fig.add_subplot(gs[0, 0])
		self.cax = self.fig.add_subplot(gs[0, 1])
		self.fig.subplots_adjust(left=0.13, right=0.84, top=0.88, bottom=0.18)

		self.canvas = FigureCanvas(self.fig)
		self.toolbar = NavigationToolbar(self.canvas, self)

		self.ax.set_xlabel("Time (s)", fontsize=9)
		self.ax.set_ylabel("Chemical shift (ppm)", fontsize=9)
		self.ax.set_title("Dynamic Real Spectra (awaiting SVD)", fontsize=9.5, pad=6)
		self.cax.set_visible(False)

		layout.addWidget(self.toolbar)
		layout.addWidget(self.canvas, stretch=1)

		ctrl = QtWidgets.QHBoxLayout()
		ctrl.addWidget(QtWidgets.QLabel("View:"))
		self.combo_mode = QtWidgets.QComboBox()
		self.combo_mode.addItems(["Denoised (Real)", "Raw Phased (Real)", "Residual (Real)"])
		self.combo_mode.currentIndexChanged.connect(lambda: self._redraw(reset_view=False))
		ctrl.addWidget(self.combo_mode)

		self.chk_symlog = QtWidgets.QCheckBox("Symlog color")
		self.chk_symlog.setChecked(True)
		self.chk_symlog.toggled.connect(lambda: self._redraw(reset_view=False))
		ctrl.addWidget(self.chk_symlog)

		ctrl.addStretch(1)

		self.btn_sync = QtWidgets.QPushButton("Sync ppm")
		self.btn_sync.setToolTip("Sync ppm axis range from Panel 1")
		self.btn_sync.clicked.connect(self.syncPpmRequested.emit)
		ctrl.addWidget(self.btn_sync)

		self.btn_reset = QtWidgets.QPushButton("Reset Zoom")
		self.btn_reset.clicked.connect(lambda: self._redraw(reset_view=True))
		ctrl.addWidget(self.btn_reset)
		layout.addLayout(ctrl)

	def reset_view_state(self):
		self._has_view = False

	def update_heatmap(self, ppm, time_sec, spectrum_phased, svd_result, recon_result, reset_view=False):
		self._ppm = ppm
		self._time_sec = time_sec
		self._spectrum_phased = spectrum_phased
		self._svd_result = svd_result
		self._recon_result = recon_result
		self._redraw(reset_view=reset_view)

	def set_ppm_ylim(self, ppm_lo, ppm_hi):
		if self._im is None:
			return
		self.ax.set_ylim(min(ppm_lo, ppm_hi), max(ppm_lo, ppm_hi))
		self.canvas.draw_idle()

	def _redraw(self, reset_view=False):
		if self._ppm is None or self._recon_result is None or self._spectrum_phased is None:
			return

		mode = self.combo_mode.currentIndex()
		if mode == 0:
			mat = self._recon_result["spectrum_svd"].real
			mode_label = f"Denoised Real (rank {self._recon_result['rank_used']})"
		elif mode == 1:
			mat = self._spectrum_phased.real
			mode_label = "Raw Phased Real"
		else:
			mat = self._recon_result["residual"].real
			mode_label = f"Residual Real (rank {self._recon_result['rank_used']})"

		ppm = self._ppm
		t_sec = self._time_sec
		t0 = float(t_sec[0])
		t1 = float(t_sec[-1]) if len(t_sec) > 1 else t0 + 1.0
		extent = [t0, t1, float(ppm[0]), float(ppm[-1])]

		vmax = float(np.max(np.abs(mat)))
		if not np.isfinite(vmax) or vmax <= 0:
			vmax = 1.0

		use_symlog = self.chk_symlog.isChecked()
		if use_symlog:
			sigma_real = float(self._svd_result["noise_info"]["sigma_real"])
			linthresh = max(3.0 * sigma_real, vmax * 1e-3)
			linthresh = min(linthresh, 0.5 * vmax)
			norm = SymLogNorm(linthresh=linthresh, vmin=-vmax, vmax=vmax, base=10)
			cb_ticks = _make_symlog_ticks(vmax, linthresh)
		else:
			norm = Normalize(vmin=-vmax, vmax=vmax)
			cb_ticks = None

		prev_xlim = self.ax.get_xlim()
		prev_ylim = self.ax.get_ylim()

		if self._im is None:
			self._im = self.ax.imshow(
				mat,
				origin="lower",
				aspect="auto",
				extent=extent,
				cmap="RdBu_r",
				norm=norm,
				interpolation="nearest",
			)
			self.cax.set_visible(True)
		else:
			self._im.set_data(mat)
			self._im.set_extent(extent)
			self._im.set_norm(norm)

		self.cax.cla()
		cbar = self.fig.colorbar(self._im, cax=self.cax, ticks=cb_ticks)
		if not use_symlog:
			cbar.locator = MaxNLocator(nbins=5)
		cbar.formatter = FuncFormatter(_format_compact_sci)
		cbar.update_ticks()
		cbar.ax.tick_params(labelsize=7.5, pad=2)

		self.ax.set_xlabel("Time (s)", fontsize=9)
		self.ax.set_ylabel("Chemical shift (ppm)", fontsize=9)
		self.ax.set_title(f"Dynamic Map: {mode_label}", fontsize=9.5, pad=6)

		if reset_view or not self._has_view:
			self.ax.set_xlim(t0, t1)
			self.ax.set_ylim(float(ppm[0]), float(ppm[-1]))
			self.toolbar.update()
			self._has_view = True
		else:
			self.ax.set_xlim(prev_xlim)
			self.ax.set_ylim(prev_ylim)

		self.canvas.draw_idle()


# =============================================================================
# Panel 4 Tab: MATLAB-Style 3D Surface Plot (Lazy-Rendered & Peak-Preserving)
# =============================================================================
class Surface3DPanel(QtWidgets.QWidget):
	"""3D surface plot (Time x ppm x Real amplitude) styled after MATLAB's surf(..., 'FaceLighting', 'phong')."""

	syncPpmRequested = Signal()

	MESH_PRESETS = [
		("Fast (120×80)", 120, 80),
		("Medium (200×120)", 200, 120),
		("Fine (320×180)", 320, 180),
	]
	DEFAULT_ELEV = 28.0
	DEFAULT_AZIM = -55.0

	def __init__(self, parent=None):
		super().__init__(parent)
		self._ppm = None
		self._time_sec = None
		self._spectrum_phased = None
		self._recon_result = None
		self._ppm_limits = None
		self._needs_redraw = False
		self._has_drawn = False
		self._build_ui()

	def _build_ui(self):
		layout = QtWidgets.QVBoxLayout(self)
		layout.setSpacing(4)
		layout.setContentsMargins(4, 4, 4, 4)

		self.fig = Figure(figsize=(5.5, 3.0), dpi=100, facecolor="white")
		self.ax = self.fig.add_subplot(111, projection="3d")
		self.fig.subplots_adjust(left=0.02, right=0.96, top=0.90, bottom=0.04)
		self.canvas = FigureCanvas(self.fig)
		self.toolbar = NavigationToolbar(self.canvas, self)

		self.ax.set_xlabel("Time (s)", fontsize=8.5, labelpad=4)
		self.ax.set_ylabel("Chemical shift (ppm)", fontsize=8.5, labelpad=4)
		self.ax.set_zlabel("Real amp", fontsize=8.5, labelpad=4)
		self.ax.set_title("3D Surface (awaiting SVD)", fontsize=9.5, pad=4)
		self.ax.view_init(elev=self.DEFAULT_ELEV, azim=self.DEFAULT_AZIM)

		layout.addWidget(self.toolbar)
		layout.addWidget(self.canvas, stretch=1)

		ctrl = QtWidgets.QHBoxLayout()
		ctrl.addWidget(QtWidgets.QLabel("View:"))
		self.combo_mode = QtWidgets.QComboBox()
		self.combo_mode.addItems(["Denoised (Real)", "Raw Phased (Real)", "Residual (Real)"])
		self.combo_mode.currentIndexChanged.connect(self._on_control_changed)
		ctrl.addWidget(self.combo_mode)

		ctrl.addWidget(QtWidgets.QLabel("Mesh:"))
		self.combo_mesh = QtWidgets.QComboBox()
		self.combo_mesh.addItems([m[0] for m in self.MESH_PRESETS])
		self.combo_mesh.setCurrentIndex(0)
		self.combo_mesh.currentIndexChanged.connect(self._on_control_changed)
		ctrl.addWidget(self.combo_mesh)

		self.combo_cmap = QtWidgets.QComboBox()
		self.combo_cmap.addItems(["viridis", "turbo", "RdBu_r", "plasma"])
		self.combo_cmap.currentIndexChanged.connect(self._on_control_changed)
		ctrl.addWidget(self.combo_cmap)

		ctrl.addStretch(1)

		self.btn_sync_ppm = QtWidgets.QPushButton("Sync ppm")
		self.btn_sync_ppm.setToolTip("Crop 3D surface Y-axis to Panel 1's current ppm zoom for high peak detail")
		self.btn_sync_ppm.clicked.connect(self.syncPpmRequested.emit)
		ctrl.addWidget(self.btn_sync_ppm)

		self.btn_full_ppm = QtWidgets.QPushButton("Full ppm")
		self.btn_full_ppm.clicked.connect(self._on_full_ppm)
		ctrl.addWidget(self.btn_full_ppm)

		self.btn_reset_cam = QtWidgets.QPushButton("Reset View")
		self.btn_reset_cam.clicked.connect(self._on_reset_camera)
		ctrl.addWidget(self.btn_reset_cam)
		layout.addLayout(ctrl)

	def reset_view_state(self):
		self._ppm_limits = None
		self._has_drawn = False
		self._needs_redraw = False

	def set_data(self, ppm, time_sec, spectrum_phased, recon_result, render_now=False):
		self._ppm = ppm
		self._time_sec = time_sec
		self._spectrum_phased = spectrum_phased
		self._recon_result = recon_result
		self._needs_redraw = True
		if render_now:
			self._redraw(preserve_camera=self._has_drawn)

	def render_if_needed(self):
		if self._needs_redraw and self._ppm is not None and self._recon_result is not None:
			self._redraw(preserve_camera=self._has_drawn)

	def set_ppm_limits(self, ppm_lo, ppm_hi, render_now=True):
		self._ppm_limits = (min(float(ppm_lo), float(ppm_hi)), max(float(ppm_lo), float(ppm_hi)))
		self._needs_redraw = True
		if render_now and self._ppm is not None and self._recon_result is not None:
			self._redraw(preserve_camera=self._has_drawn)

	def _on_control_changed(self):
		if self._ppm is None or self._recon_result is None:
			return
		self._redraw(preserve_camera=self._has_drawn)

	def _on_full_ppm(self):
		self._ppm_limits = None
		if self._ppm is not None and self._recon_result is not None:
			self._redraw(preserve_camera=self._has_drawn)

	def _on_reset_camera(self):
		self.ax.view_init(elev=self.DEFAULT_ELEV, azim=self.DEFAULT_AZIM)
		self.canvas.draw_idle()

	def _redraw(self, preserve_camera=True):
		if self._ppm is None or self._recon_result is None or self._spectrum_phased is None:
			return

		elev = self.ax.elev if preserve_camera else self.DEFAULT_ELEV
		azim = self.ax.azim if preserve_camera else self.DEFAULT_AZIM

		mode = self.combo_mode.currentIndex()
		if mode == 0:
			mat = self._recon_result["spectrum_svd"].real
			mode_label = f"After Rank-{self._recon_result['rank_used']} SVD"
		elif mode == 1:
			mat = self._spectrum_phased.real
			mode_label = "Phased Spectra Before SVD"
		else:
			mat = self._recon_result["residual"].real
			mode_label = f"Residual (Rank-{self._recon_result['rank_used']})"

		_, max_ppm, max_time = self.MESH_PRESETS[self.combo_mesh.currentIndex()]
		t_sub, ppm_sub, z_sub = _decimate_surface_grid(
			mat, self._ppm, self._time_sec, self._ppm_limits, max_ppm, max_time
		)

		ax = self.ax
		ax.clear()

		if z_sub.shape[0] >= 2 and z_sub.shape[1] >= 2:
			T_grid, P_grid = np.meshgrid(t_sub, ppm_sub)
			cmap_name = self.combo_cmap.currentText()
			ax.plot_surface(
				T_grid,
				P_grid,
				z_sub,
				cmap=cmap_name,
				edgecolor="none",
				linewidth=0,
				antialiased=True,
				shade=True,
				rcount=z_sub.shape[0],
				ccount=z_sub.shape[1],
			)
			# Reverse chemical shift axis (matching MATLAB YDir = reverse)
			ax.set_ylim(float(np.max(ppm_sub)), float(np.min(ppm_sub)))

		ax.set_xlabel("Time (s)", fontsize=8.5, labelpad=4)
		ax.set_ylabel("Chemical shift (ppm)", fontsize=8.5, labelpad=4)
		ax.set_zlabel("Real amp", fontsize=8.5, labelpad=4)
		ax.zaxis.set_major_formatter(FuncFormatter(_format_compact_sci))
		ax.zaxis.set_major_locator(MaxNLocator(nbins=5))
		ax.tick_params(labelsize=7.5)
		ax.set_title(f"3D Surface: {mode_label} ({z_sub.shape[0]}×{z_sub.shape[1]})", fontsize=9.5, pad=4)
		ax.view_init(elev=elev, azim=azim)

		self._needs_redraw = False
		self._has_drawn = True
		self.canvas.draw_idle()


# =============================================================================
# Panel 4 Tab: Retained SVD Factors — Spectral Loadings (U_k) & Temporal (V_k)
# =============================================================================
class TemporalFactorsPanel(QtWidgets.QWidget):
	"""Plot retained SVD spectral loadings (U_k * sigma_k vs ppm) and temporal factors (V_k vs time)."""

	syncPpmRequested = Signal()

	def __init__(self, parent=None):
		super().__init__(parent)
		self._time_sec = None
		self._ppm_axis = None
		self._recon_result = None
		self._ppm_xlim = None
		self._default_ppm_xlim = None
		self._updating = False
		self._build_ui()

	def _build_ui(self):
		layout = QtWidgets.QVBoxLayout(self)
		layout.setSpacing(4)
		layout.setContentsMargins(4, 4, 4, 4)

		self.fig = Figure(figsize=(5.5, 4.2), dpi=100, facecolor="white")
		self.ax_spec = self.fig.add_subplot(211)
		self.ax_temp = self.fig.add_subplot(212)
		self.ax = self.ax_temp  # Backward-compatible alias
		self.fig.subplots_adjust(left=0.14, right=0.97, top=0.92, bottom=0.13, hspace=0.46)
		self.canvas = FigureCanvas(self.fig)
		self.toolbar = NavigationToolbar(self.canvas, self)

		self.ax_spec.set_xlabel("Chemical shift (ppm)", fontsize=8.5)
		self.ax_spec.set_ylabel("Spectral U_k", fontsize=8.5)
		self.ax_spec.set_title("Retained SVD Spectral Loadings (awaiting SVD)", fontsize=9.0, pad=4)
		self.ax_spec.grid(True, alpha=0.3)

		self.ax_temp.set_xlabel("Time (s)", fontsize=8.5)
		self.ax_temp.set_ylabel("Temporal V_k", fontsize=8.5)
		self.ax_temp.set_title("Retained SVD Temporal Factors (awaiting SVD)", fontsize=9.0, pad=4)
		self.ax_temp.grid(True, alpha=0.3)

		layout.addWidget(self.toolbar)
		layout.addWidget(self.canvas, stretch=1)

		# Row 1: Display mode, component selector, max curves
		row1 = QtWidgets.QHBoxLayout()
		row1.addWidget(QtWidgets.QLabel("Display:"))
		self.combo_mode = QtWidgets.QComboBox()
		self.combo_mode.addItems(["Real (phase-aligned)", "Magnitude"])
		self.combo_mode.currentIndexChanged.connect(self._redraw)
		row1.addWidget(self.combo_mode)

		row1.addWidget(QtWidgets.QLabel("Component:"))
		self.combo_comp = QtWidgets.QComboBox()
		self.combo_comp.addItem("All", -1)
		self.combo_comp.currentIndexChanged.connect(self._redraw)
		row1.addWidget(self.combo_comp)

		row1.addWidget(QtWidgets.QLabel("Max:"))
		self.spin_max = QtWidgets.QSpinBox()
		self.spin_max.setRange(1, 20)
		self.spin_max.setValue(6)
		self.spin_max.setFixedWidth(50)
		self.spin_max.valueChanged.connect(self._redraw)
		row1.addWidget(self.spin_max)

		row1.addStretch(1)
		layout.addLayout(row1)

		# Row 2: Normalization + ppm zoom helpers
		row2 = QtWidgets.QHBoxLayout()
		self.chk_norm_spec = QtWidgets.QCheckBox("Normalize spectral U_k (in view)")
		self.chk_norm_spec.setChecked(True)
		self.chk_norm_spec.setToolTip(
			"Scale each spectral eigenvector to unit peak within the visible ppm window "
			"so weak components (e.g. V2/V3) are visible alongside V1"
		)
		self.chk_norm_spec.toggled.connect(self._redraw)
		row2.addWidget(self.chk_norm_spec)

		self.btn_sync_ppm = QtWidgets.QPushButton("Sync ppm")
		self.btn_sync_ppm.setToolTip("Match spectral loading ppm limits to Panel 1")
		self.btn_sync_ppm.clicked.connect(self.syncPpmRequested.emit)
		row2.addWidget(self.btn_sync_ppm)

		self.btn_reset_ppm = QtWidgets.QPushButton("Reset ppm")
		self.btn_reset_ppm.setToolTip("Reset spectral loading ppm limits to preset / full range")
		self.btn_reset_ppm.clicked.connect(self._on_reset_ppm)
		row2.addWidget(self.btn_reset_ppm)

		row2.addStretch(1)
		layout.addLayout(row2)

	def reset_view_state(self):
		self._ppm_xlim = self._default_ppm_xlim

	def set_ppm_limits(self, ppm_hi, ppm_lo, as_default=False):
		hi = max(float(ppm_hi), float(ppm_lo))
		lo = min(float(ppm_hi), float(ppm_lo))
		if hi > lo:
			self._ppm_xlim = (hi, lo)
			if as_default:
				self._default_ppm_xlim = (hi, lo)
			if self._recon_result is not None:
				self._redraw()

	def _on_reset_ppm(self):
		self._ppm_xlim = self._default_ppm_xlim
		self._redraw()

	def update_factors(self, time_sec, recon_result, ppm_axis=None):
		self._time_sec = time_sec
		self._recon_result = recon_result
		self._ppm_axis = ppm_axis if ppm_axis is not None else recon_result.get("ppm_axis_out")

		n_comp = recon_result["temporal_factors"].shape[1]
		prev_data = self.combo_comp.currentData()
		self._updating = True
		self.combo_comp.clear()
		self.combo_comp.addItem("All", -1)
		for k in range(n_comp):
			self.combo_comp.addItem(f"Only #{k + 1}", k)
		if isinstance(prev_data, int) and 0 <= prev_data < n_comp:
			self.combo_comp.setCurrentIndex(prev_data + 1)
		else:
			self.combo_comp.setCurrentIndex(0)
		self._updating = False

		self._redraw()

	def _redraw(self):
		if self._updating or self._time_sec is None or self._recon_result is None:
			return

		V_r = self._recon_result["temporal_factors"]
		L_r = self._recon_result.get("spectral_loadings")
		ppm = self._ppm_axis
		n_total = V_r.shape[1]
		n_plot = min(n_total, self.spin_max.value())
		use_mag = self.combo_mode.currentIndex() == 1
		norm_spec = self.chk_norm_spec.isChecked()

		sel_comp = self.combo_comp.currentData()
		if isinstance(sel_comp, int) and 0 <= sel_comp < n_total:
			indices = [sel_comp]
		else:
			indices = list(range(n_plot))

		# Preserve interactive user zoom on the spectral subplot if user zoomed with toolbar
		cur_xlim = self.ax_spec.get_xlim()
		if self._ppm_xlim is not None:
			target_xlim = self._ppm_xlim
		elif cur_xlim != (0.0, 1.0) and cur_xlim != (1.0, 0.0):
			target_xlim = cur_xlim
		elif ppm is not None and len(ppm) >= 2:
			target_xlim = (float(np.max(ppm)), float(np.min(ppm)))
		else:
			target_xlim = None

		self.ax_spec.clear()
		self.ax_temp.clear()

		# Determine visible ppm mask for per-component normalization
		vis_mask = None
		if ppm is not None and target_xlim is not None:
			lo_v, hi_v = min(target_xlim), max(target_xlim)
			m = (ppm >= lo_v) & (ppm <= hi_v)
			if np.any(m):
				vis_mask = m

		for k in indices:
			color = f"C{k % 10}"
			vk = V_r[:, k]
			lk = L_r[:, k] if (L_r is not None and k < L_r.shape[1]) else None

			if use_mag:
				v_trace = np.abs(vk)
				u_trace = np.abs(lk) if lk is not None else None
			else:
				# Apply the SAME phase rotation to L_k and V_k so L_k * V_k^H is invariant
				peak_idx = int(np.argmax(np.abs(vk)))
				rot = np.exp(-1j * np.angle(vk[peak_idx])) if abs(vk[peak_idx]) > 0 else 1.0
				v_trace = np.real(vk * rot)
				u_trace = np.real(lk * rot) if lk is not None else None

			self.ax_temp.plot(self._time_sec, v_trace, color=color, lw=1.2, label=f"V{k + 1}")

			if u_trace is not None and ppm is not None and len(u_trace) == len(ppm):
				if norm_spec:
					ref_vals = u_trace[vis_mask] if vis_mask is not None else u_trace
					scale = float(np.max(np.abs(ref_vals))) if ref_vals.size else 1.0
					if scale > 0.0:
						u_trace = u_trace / scale
				self.ax_spec.plot(ppm, u_trace, color=color, lw=1.15, label=f"U{k + 1}")

		# Format top subplot (Spectral Loadings)
		self.ax_spec.axhline(0.0, color="#888888", lw=0.6, ls="--")
		if target_xlim is not None:
			self.ax_spec.set_xlim(max(target_xlim), min(target_xlim))
		self.ax_spec.set_xlabel("Chemical shift (ppm)", fontsize=8.5)
		spec_ylabel = "|U_k|" if use_mag else "Real U_k"
		if norm_spec:
			spec_ylabel += " (norm.)"
		self.ax_spec.set_ylabel(spec_ylabel, fontsize=8.5)
		comp_desc = f"#{indices[0] + 1}" if len(indices) == 1 else f"1–{len(indices)} of {n_total}"
		self.ax_spec.set_title(f"Spectral Loadings U_k ({comp_desc})", fontsize=9.0, pad=4)
		self.ax_spec.tick_params(labelsize=8)
		self.ax_spec.grid(True, alpha=0.3)
		self.ax_spec.legend(loc="upper right", fontsize=7.5, ncol=3, framealpha=0.88)

		# Format bottom subplot (Temporal Factors)
		self.ax_temp.axhline(0.0, color="#888888", lw=0.6, ls="--")
		self.ax_temp.set_xlabel("Time (s)", fontsize=8.5)
		self.ax_temp.set_ylabel("|V_k|" if use_mag else "Real V_k", fontsize=8.5)
		self.ax_temp.set_title(f"Temporal Factors V_k ({comp_desc})", fontsize=9.0, pad=4)
		self.ax_temp.tick_params(labelsize=8)
		self.ax_temp.grid(True, alpha=0.3)
		self.ax_temp.legend(loc="upper right", fontsize=7.5, ncol=3, framealpha=0.88)

		self.canvas.draw_idle()


# =============================================================================
# Panel 4 Tab: FID Inspector (Raw vs. Pre-Processed vs. SVD / LP-Extended FID)
# =============================================================================
class FIDPanel(QtWidgets.QWidget):
	"""Inspect time-domain FIDs to diagnose group-delay, start, and tail truncation."""

	def __init__(self, parent=None):
		super().__init__(parent)
		self._pre = None
		self._recon = None
		self._strongest_idx = 0
		self._updating = False
		self._build_ui()

	def _build_ui(self):
		layout = QtWidgets.QVBoxLayout(self)
		layout.setSpacing(4)
		layout.setContentsMargins(4, 4, 4, 4)

		self.fig = Figure(figsize=(5.5, 3.0), dpi=100, facecolor="white")
		self.ax = self.fig.add_subplot(111)
		self.fig.subplots_adjust(left=0.14, right=0.97, top=0.86, bottom=0.20)
		self.canvas = FigureCanvas(self.fig)
		self.toolbar = NavigationToolbar(self.canvas, self)

		self.ax.set_xlabel("FID point index", fontsize=9)
		self.ax.set_ylabel("Amplitude", fontsize=9)
		self.ax.set_title("FID Inspector (load data to view)", fontsize=9.5, pad=6)
		self.ax.grid(True, alpha=0.3)

		layout.addWidget(self.toolbar)
		layout.addWidget(self.canvas, stretch=1)

		# Row 1: Frame & component selectors
		row1 = QtWidgets.QHBoxLayout()
		row1.addWidget(QtWidgets.QLabel("Trace:"))
		self.combo_trace = QtWidgets.QComboBox()
		self.combo_trace.addItems(["Strongest FID", "Summed FID", "Frame #"])
		self.combo_trace.currentIndexChanged.connect(self._on_trace_mode_changed)
		row1.addWidget(self.combo_trace)

		self.spin_frame = QtWidgets.QSpinBox()
		self.spin_frame.setRange(1, 10000)
		self.spin_frame.setValue(1)
		self.spin_frame.setFixedWidth(60)
		self.spin_frame.setEnabled(False)
		self.spin_frame.valueChanged.connect(lambda: self._redraw(zoom_mode=None))
		row1.addWidget(self.spin_frame)

		row1.addWidget(QtWidgets.QLabel("Display:"))
		self.combo_comp = QtWidgets.QComboBox()
		self.combo_comp.addItems(["Magnitude |FID|", "Real", "Imag"])
		self.combo_comp.currentIndexChanged.connect(lambda: self._redraw(zoom_mode=None))
		row1.addWidget(self.combo_comp)

		self.chk_show_raw_unshifted = QtWidgets.QCheckBox("Raw (unshifted)")
		self.chk_show_raw_unshifted.setChecked(True)
		self.chk_show_raw_unshifted.setToolTip("Show raw averaged FID before group-delay shift")
		self.chk_show_raw_unshifted.toggled.connect(lambda: self._redraw(zoom_mode=None))
		row1.addWidget(self.chk_show_raw_unshifted)

		row1.addStretch(1)
		layout.addLayout(row1)

		# Row 2: Quick diagnostic zoom buttons
		row2 = QtWidgets.QHBoxLayout()
		self.btn_zoom_start = QtWidgets.QPushButton("Zoom Start (0–160)")
		self.btn_zoom_start.setToolTip("Inspect digital-filter prefix, group delay, and initial points")
		self.btn_zoom_start.clicked.connect(lambda: self._redraw(zoom_mode="start"))
		row2.addWidget(self.btn_zoom_start)

		self.btn_zoom_tail = QtWidgets.QPushButton("Zoom Tail / LP")
		self.btn_zoom_tail.setToolTip("Inspect truncation edge at ft_trunc and any LP-extended tail")
		self.btn_zoom_tail.clicked.connect(lambda: self._redraw(zoom_mode="tail"))
		row2.addWidget(self.btn_zoom_tail)

		self.btn_zoom_full = QtWidgets.QPushButton("Full FID")
		self.btn_zoom_full.clicked.connect(lambda: self._redraw(zoom_mode="full"))
		row2.addWidget(self.btn_zoom_full)

		self.lbl_fid_info = QtWidgets.QLabel("")
		self.lbl_fid_info.setStyleSheet("color: #444; font-size: 10.5px;")
		row2.addWidget(self.lbl_fid_info)
		row2.addStretch(1)
		layout.addLayout(row2)

	def update_data(self, pre_result, recon_result=None, reset_view=False):
		self._pre = pre_result
		self._recon = recon_result

		if pre_result is not None:
			fid_in = pre_result["fid_input"]
			n_frames = fid_in.shape[1]
			norms = np.linalg.norm(fid_in, axis=0)
			self._strongest_idx = int(np.argmax(norms)) if norms.size else 0

			self._updating = True
			self.spin_frame.setMaximum(max(1, n_frames))
			if reset_view:
				self.spin_frame.setValue(self._strongest_idx + 1)
			self._updating = False

		self._redraw(zoom_mode="full" if reset_view else None)

	def _on_trace_mode_changed(self):
		if self._updating:
			return
		self.spin_frame.setEnabled(self.combo_trace.currentIndex() == 2)
		self._redraw(zoom_mode=None)

	def _extract_component(self, fid_1d):
		comp = self.combo_comp.currentIndex()
		if comp == 0:
			return np.abs(fid_1d)
		if comp == 1:
			return np.real(fid_1d)
		return np.imag(fid_1d)

	def _select_1d_trace(self, mat_2d):
		mode = self.combo_trace.currentIndex()
		if mode == 0:
			idx = min(self._strongest_idx, mat_2d.shape[1] - 1)
			return mat_2d[:, idx], f"Strongest (fr {idx + 1})"
		if mode == 1:
			return np.sum(mat_2d, axis=1), "Summed FID"
		idx = max(0, min(self.spin_frame.value() - 1, mat_2d.shape[1] - 1))
		return mat_2d[:, idx], f"Frame {idx + 1}"

	def _redraw(self, zoom_mode=None):
		if self._pre is None:
			return

		ax = self.ax
		prev_xlim = ax.get_xlim()
		has_prev = prev_xlim != (0.0, 1.0)
		ax.clear()

		fid_raw_ave = self._pre["fid_raw_ave"]
		fid_input = self._pre["fid_input"]
		grp_delay = float(self._pre["grp_delay"])
		gd_mode = str(self._pre.get("grp_delay_mode", "circular"))
		ft_trunc = int(self._pre["ft_trunc"])
		n_causal = int(self._pre.get("n_causal_pts", ft_trunc))

		tr_raw, trace_label = self._select_1d_trace(fid_raw_ave)
		tr_pre, _ = self._select_1d_trace(fid_input)
		y_raw = self._extract_component(tr_raw)
		y_pre = self._extract_component(tr_pre)

		max_len = len(y_pre)
		if self.chk_show_raw_unshifted.isChecked():
			ax.plot(np.arange(len(y_raw)), y_raw, color="#bbbbbb", lw=0.9, label="Raw (unshifted)")
			ax.axvline(
				grp_delay,
				color="#ff7f0e",
				ls=":",
				lw=1.1,
				label=f"GRPDLY ({grp_delay:g}, {gd_mode[:4]})",
			)
			max_len = max(max_len, len(y_raw))

		ax.plot(np.arange(len(y_pre)), y_pre, color="#222222", lw=1.1, label="Pre-processed")
		ax.axvline(ft_trunc - 1, color="#d62728", ls="--", lw=0.9, alpha=0.8, label=f"ft_trunc ({ft_trunc})")

		lp_fwd = 0
		if self._recon is not None:
			tr_svd, _ = self._select_1d_trace(self._recon["fid_svd"])
			y_svd = self._extract_component(tr_svd)
			lp_fwd = int(self._recon.get("lp_forward", 0))
			lp_back = int(self._recon.get("lp_backward", 0))
			lbl = f"SVD r={self._recon['rank_used']}"
			if lp_fwd > 0 or lp_back > 0:
				lbl += f" + LP(b={lp_back}, f={lp_fwd})"
			ax.plot(np.arange(len(y_svd)), y_svd, color="#1f77b4", lw=1.2, alpha=0.9, label=lbl)
			max_len = max(max_len, len(y_svd))

		# Diagnostics: peak index on raw unshifted FID & causal tail/peak ratio
		raw_peak_idx = int(np.argmax(np.abs(tr_raw)))
		pre_peak = float(np.max(np.abs(tr_pre[:n_causal]))) if n_causal > 0 else float(np.max(np.abs(tr_pre)))
		tail_end = max(1, min(len(tr_pre), n_causal))
		tail_edge = float(np.mean(np.abs(tr_pre[max(0, tail_end - 8) : tail_end])))
		tail_pct = (100.0 * tail_edge / pre_peak) if pre_peak > 0 else 0.0
		self.lbl_fid_info.setText(
			f"Raw |FID| peak @ pt {raw_peak_idx} | Causal Tail/Peak: {tail_pct:.2f}% ({gd_mode})"
		)

		ax.set_xlabel("FID point index", fontsize=9)
		ax.set_ylabel(self.combo_comp.currentText(), fontsize=9)
		ax.set_title(f"FID Inspector — {trace_label}", fontsize=9.5, pad=6)
		ax.grid(True, alpha=0.3)
		ax.legend(loc="upper right", fontsize=7.5, framealpha=0.9)

		if zoom_mode == "start":
			hi = min(max_len, max(160, int(np.ceil(grp_delay)) + 80))
			ax.set_xlim(0, hi)
		elif zoom_mode == "tail":
			lo = max(0, tail_end - 200)
			hi = max(ft_trunc + 40, ft_trunc + lp_fwd + 20)
			ax.set_xlim(lo, min(max_len + 20, hi))
		elif zoom_mode == "full" or not has_prev:
			ax.set_xlim(0, max_len)
		else:
			ax.set_xlim(prev_xlim)

		self.canvas.draw_idle()
