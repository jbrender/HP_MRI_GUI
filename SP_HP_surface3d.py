# SP_HP_surface3d.py
# Standalone 3D Surface Window with metabolite presets (e.g. Fumarate: 28°, -124°,
# 165-185 ppm), slider + text-box angle controls, right-facing Time/Intensity axes
# (with hide toggle), Z-axis scaling/clipping, and chemical-shift limit boxes.

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MaxNLocator
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (registers '3d' projection)

from SP_HP_panels import (
	FigureCanvas,
	NavigationToolbar,
	QT_HORIZONTAL,
	QtGui,
	QtWidgets,
	Signal,
	_decimate_surface_grid,
	_format_compact_sci,
)
from SP_HP_processing import SYSTEM_PRESETS

# =============================================================================
# Top-of-file defaults and view presets
# =============================================================================
DEFAULT_ELEV = 28.0
DEFAULT_AZIM = -124.0

# Build dropdown presets: Metabolite presets (angle + ppm) followed by generic angles
VIEW_PRESETS = []
for _sys_key, _cfg in SYSTEM_PRESETS.items():
	_s3d = _cfg["surface3d"]
	VIEW_PRESETS.append(
		{
			"key": _sys_key,
			"label": (
				f"{_cfg['label']} ({_s3d['elev']:g}°, {_s3d['azim']:g}°, "
				f"{_s3d['ppm_min']:g}–{_s3d['ppm_max']:g} ppm)"
			),
			"elev": float(_s3d["elev"]),
			"azim": float(_s3d["azim"]),
			"ppm_min": float(_s3d["ppm_min"]),
			"ppm_max": float(_s3d["ppm_max"]),
		}
	)

VIEW_PRESETS.extend(
	[
		{"key": "default_right", "label": "Angle: Right-Front (28°, -60°)", "elev": 28.0, "azim": -60.0, "ppm_min": None, "ppm_max": None},
		{"key": "low_profile",   "label": "Angle: Low Profile (15°, -124°)", "elev": 15.0, "azim": -124.0, "ppm_min": None, "ppm_max": None},
		{"key": "high_overview", "label": "Angle: High Overview (48°, -124°)", "elev": 48.0, "azim": -124.0, "ppm_min": None, "ppm_max": None},
		{"key": "front_spec",    "label": "Angle: Front / Spectrum (18°, -95°)", "elev": 18.0, "azim": -95.0, "ppm_min": None, "ppm_max": None},
	]
)

MESH_PRESETS = [
	("Fast (120×80)", 120, 80),
	("Medium (200×120)", 200, 120),
	("Fine (320×180)", 320, 180),
]

_MPL_VER_PARTS = [int(p) for p in mpl.__version__.split(".")[:2] if p.isdigit()]
MPL_SUPPORTS_3D_AXIS_POS = len(_MPL_VER_PARTS) >= 2 and tuple(_MPL_VER_PARTS) >= (3, 8)

def _format_ppm_tick(val, _pos=None, negated=False):
	"""Format ppm ticks cleanly without '-0.0' artifacts when plotting negated ppm."""
	v = -val if negated else val
	if abs(v) < 1e-9:
		v = 0.0
	return f"{v:.1f}"

class Surface3DWindow(QtWidgets.QMainWindow):
	"""Dedicated resizable popup window for MATLAB-style 3D spectral surfaces."""

	syncPpmRequested = Signal()

	def __init__(self, parent=None):
		super().__init__(parent)
		self.setWindowTitle("3D Spectral Surface — HP-13C MRS")
		self.resize(1120, 790)

		self._ppm = None
		self._time_sec = None
		self._spectrum_phased = None
		self._recon_result = None
		self._t_sub = None
		self._ppm_sub = None
		self._z_sub = None
		self._z_abs_max = 1.0
		self._mode_label = ""

		self._elev = float(DEFAULT_ELEV)
		self._azim = float(DEFAULT_AZIM)
		self._active_system_key = "pyruvate"
		self._has_preset_ppm = False

		self._needs_rebuild = False
		self._has_drawn = False
		self._auto_z_pending = True
		self._updating_controls = False
		self._force_close = False

		self._build_ui()

	# =========================================================================
	# UI Construction
	# =========================================================================
	def _build_ui(self):
		central = QtWidgets.QWidget()
		self.setCentralWidget(central)
		root = QtWidgets.QVBoxLayout(central)
		root.setContentsMargins(6, 6, 6, 6)
		root.setSpacing(6)

		# --- 3D Matplotlib Canvas ---
		self.fig = Figure(figsize=(8.8, 5.6), dpi=100, facecolor="white")
		self.ax = self.fig.add_subplot(111, projection="3d")
		self.fig.subplots_adjust(left=0.02, right=0.94, top=0.92, bottom=0.05)
		self.canvas = FigureCanvas(self.fig)
		self.toolbar = NavigationToolbar(self.canvas, self)

		self.canvas.mpl_connect("button_release_event", self._on_canvas_mouse_release)

		self.ax.set_xlabel("Chemical shift (ppm)", fontsize=9, labelpad=8)
		self.ax.set_ylabel("Time (s)", fontsize=9, labelpad=8)
		self.ax.set_zlabel("Intensity", fontsize=9, labelpad=8)
		self.ax.set_title("3D Surface (run SVD in main window)", fontsize=10, pad=6)
		self.ax.view_init(elev=self._elev, azim=self._azim)

		root.addWidget(self.toolbar)
		root.addWidget(self.canvas, stretch=1)

		# --- Bottom Controls Deck ---
		controls_row = QtWidgets.QHBoxLayout()
		controls_row.setSpacing(8)

		# 1. Display & Chemical Shift Range
		disp_group = QtWidgets.QGroupBox("Display & Chemical Shift Range (ppm)")
		disp_grid = QtWidgets.QGridLayout(disp_group)
		disp_grid.setSpacing(5)

		disp_grid.addWidget(QtWidgets.QLabel("View:"), 0, 0)
		self.combo_mode = QtWidgets.QComboBox()
		self.combo_mode.addItems(["Denoised (Real)", "Raw Phased (Real)", "Residual (Real)"])
		self.combo_mode.currentIndexChanged.connect(self._on_mesh_param_changed)
		disp_grid.addWidget(self.combo_mode, 0, 1, 1, 2)

		disp_grid.addWidget(QtWidgets.QLabel("Mesh:"), 0, 3)
		self.combo_mesh = QtWidgets.QComboBox()
		self.combo_mesh.addItems([m[0] for m in MESH_PRESETS])
		self.combo_mesh.currentIndexChanged.connect(self._on_mesh_param_changed)
		disp_grid.addWidget(self.combo_mesh, 0, 4)

		disp_grid.addWidget(QtWidgets.QLabel("Cmap:"), 1, 0)
		self.combo_cmap = QtWidgets.QComboBox()
		self.combo_cmap.addItems(["viridis", "turbo", "RdBu_r", "plasma"])
		self.combo_cmap.currentIndexChanged.connect(self._on_style_changed)
		disp_grid.addWidget(self.combo_cmap, 1, 1)

		self.chk_rev_ppm = QtWidgets.QCheckBox("Reverse ppm")
		self.chk_rev_ppm.setChecked(True)
		self.chk_rev_ppm.toggled.connect(self._on_style_changed)
		disp_grid.addWidget(self.chk_rev_ppm, 1, 2)

		self.btn_sync_ppm = QtWidgets.QPushButton("Sync ppm (Panel 1)")
		self.btn_sync_ppm.setToolTip("Set chemical-shift limits from Panel 1's current zoom")
		self.btn_sync_ppm.clicked.connect(self.syncPpmRequested.emit)
		disp_grid.addWidget(self.btn_sync_ppm, 1, 3)

		self.btn_full_ppm = QtWidgets.QPushButton("Full ppm")
		self.btn_full_ppm.clicked.connect(self._on_full_ppm)
		disp_grid.addWidget(self.btn_full_ppm, 1, 4)

		disp_grid.addWidget(QtWidgets.QLabel("ppm min:"), 2, 0)
		self.spin_ppm_min = QtWidgets.QDoubleSpinBox()
		self.spin_ppm_min.setRange(-500.0, 500.0)
		self.spin_ppm_min.setDecimals(2)
		self.spin_ppm_min.setSingleStep(1.0)
		self.spin_ppm_min.setValue(158.0)
		self.spin_ppm_min.setKeyboardTracking(False)
		self.spin_ppm_min.valueChanged.connect(self._on_ppm_box_changed)
		disp_grid.addWidget(self.spin_ppm_min, 2, 1)

		disp_grid.addWidget(QtWidgets.QLabel("ppm max:"), 2, 2)
		self.spin_ppm_max = QtWidgets.QDoubleSpinBox()
		self.spin_ppm_max.setRange(-500.0, 500.0)
		self.spin_ppm_max.setDecimals(2)
		self.spin_ppm_max.setSingleStep(1.0)
		self.spin_ppm_max.setValue(186.0)
		self.spin_ppm_max.setKeyboardTracking(False)
		self.spin_ppm_max.valueChanged.connect(self._on_ppm_box_changed)
		disp_grid.addWidget(self.spin_ppm_max, 2, 3, 1, 2)

		controls_row.addWidget(disp_group, stretch=4)

		# 2. Metabolite & Angle Presets + Sliders + Two-Way Text Boxes
		ang_group = QtWidgets.QGroupBox("Metabolite Preset & 3D Angle (deg)")
		ang_grid = QtWidgets.QGridLayout(ang_group)
		ang_grid.setSpacing(5)

		ang_grid.addWidget(QtWidgets.QLabel("Preset:"), 0, 0)
		self.combo_view_preset = QtWidgets.QComboBox()
		self.combo_view_preset.addItems([p["label"] for p in VIEW_PRESETS] + ["Custom"])
		self.combo_view_preset.setCurrentIndex(0)
		self.combo_view_preset.currentIndexChanged.connect(self._on_view_preset_changed)
		ang_grid.addWidget(self.combo_view_preset, 0, 1)

		self.btn_reset_cam = QtWidgets.QPushButton("Reset")
		self.btn_reset_cam.setFixedWidth(64)
		self.btn_reset_cam.setToolTip("Reset to active metabolite's default angle & ppm range")
		self.btn_reset_cam.clicked.connect(self._on_reset_active_preset)
		ang_grid.addWidget(self.btn_reset_cam, 0, 2)

		ang_grid.addWidget(QtWidgets.QLabel("Elevation:"), 1, 0)
		self.slider_elev = QtWidgets.QSlider(QT_HORIZONTAL)
		self.slider_elev.setRange(-90, 90)
		self.slider_elev.setValue(int(round(self._elev)))
		self.slider_elev.valueChanged.connect(self._on_elev_slider)
		ang_grid.addWidget(self.slider_elev, 1, 1)

		self.edit_elev = QtWidgets.QLineEdit(f"{self._elev:.1f}")
		self.edit_elev.setValidator(QtGui.QDoubleValidator(-90.0, 90.0, 1, self))
		self.edit_elev.setFixedWidth(64)
		self.edit_elev.setToolTip("Type elevation angle (-90 to 90 deg) and press Enter")
		self.edit_elev.editingFinished.connect(self._on_elev_text_finished)
		ang_grid.addWidget(self.edit_elev, 1, 2)

		ang_grid.addWidget(QtWidgets.QLabel("Azimuth:"), 2, 0)
		self.slider_azim = QtWidgets.QSlider(QT_HORIZONTAL)
		self.slider_azim.setRange(-180, 180)
		self.slider_azim.setValue(int(round(self._azim)))
		self.slider_azim.valueChanged.connect(self._on_azim_slider)
		ang_grid.addWidget(self.slider_azim, 2, 1)

		self.edit_azim = QtWidgets.QLineEdit(f"{self._azim:.1f}")
		self.edit_azim.setValidator(QtGui.QDoubleValidator(-180.0, 180.0, 1, self))
		self.edit_azim.setFixedWidth(64)
		self.edit_azim.setToolTip("Type azimuth angle (-180 to 180 deg) and press Enter")
		self.edit_azim.editingFinished.connect(self._on_azim_text_finished)
		ang_grid.addWidget(self.edit_azim, 2, 2)

		controls_row.addWidget(ang_group, stretch=4)

		# 3. Intensity (Z) Axis Scale, Clipping & Hide Toggle
		z_group = QtWidgets.QGroupBox("Intensity / Z Axis (% of peak)")
		z_grid = QtWidgets.QGridLayout(z_group)
		z_grid.setSpacing(5)

		z_grid.addWidget(QtWidgets.QLabel("Z max:"), 0, 0)
		self.slider_zmax = QtWidgets.QSlider(QT_HORIZONTAL)
		self.slider_zmax.setRange(5, 1500)		# 0.5% to 150.0%
		self.slider_zmax.setValue(1000)
		self.slider_zmax.valueChanged.connect(self._on_zmax_slider)
		self.slider_zmax.sliderReleased.connect(self._on_z_slider_released)
		z_grid.addWidget(self.slider_zmax, 0, 1)

		self.spin_zmax = QtWidgets.QDoubleSpinBox()
		self.spin_zmax.setRange(0.5, 200.0)
		self.spin_zmax.setDecimals(1)
		self.spin_zmax.setSingleStep(5.0)
		self.spin_zmax.setSuffix("%")
		self.spin_zmax.setValue(100.0)
		self.spin_zmax.setFixedWidth(72)
		self.spin_zmax.setKeyboardTracking(False)
		self.spin_zmax.valueChanged.connect(self._on_zmax_spin)
		z_grid.addWidget(self.spin_zmax, 0, 2)

		z_grid.addWidget(QtWidgets.QLabel("Z min:"), 1, 0)
		self.slider_zmin = QtWidgets.QSlider(QT_HORIZONTAL)
		self.slider_zmin.setRange(-1200, 500)	# -120.0% to +50.0%
		self.slider_zmin.setValue(-100)
		self.slider_zmin.valueChanged.connect(self._on_zmin_slider)
		self.slider_zmin.sliderReleased.connect(self._on_z_slider_released)
		z_grid.addWidget(self.slider_zmin, 1, 1)

		self.spin_zmin = QtWidgets.QDoubleSpinBox()
		self.spin_zmin.setRange(-150.0, 100.0)
		self.spin_zmin.setDecimals(1)
		self.spin_zmin.setSingleStep(5.0)
		self.spin_zmin.setSuffix("%")
		self.spin_zmin.setValue(-10.0)
		self.spin_zmin.setFixedWidth(72)
		self.spin_zmin.setKeyboardTracking(False)
		self.spin_zmin.valueChanged.connect(self._on_zmin_spin)
		z_grid.addWidget(self.spin_zmin, 1, 2)

		z_bottom = QtWidgets.QHBoxLayout()
		self.chk_show_z_axis = QtWidgets.QCheckBox("Show Z axis")
		self.chk_show_z_axis.setChecked(True)
		self.chk_show_z_axis.setToolTip("Show or hide the Intensity axis line, ticks, and label")
		self.chk_show_z_axis.toggled.connect(self._on_toggle_z_axis)
		z_bottom.addWidget(self.chk_show_z_axis)

		self.chk_clip_z = QtWidgets.QCheckBox("Clip Z")
		self.chk_clip_z.setChecked(True)
		self.chk_clip_z.setToolTip("Cap surface values at Z min/max so tall peaks stay inside the 3D box")
		self.chk_clip_z.toggled.connect(self._on_style_changed)
		z_bottom.addWidget(self.chk_clip_z)

		self.lbl_z_range = QtWidgets.QLabel("[-, -]")
		self.lbl_z_range.setStyleSheet("color: #444; font-size: 10px;")
		z_bottom.addWidget(self.lbl_z_range)
		z_bottom.addStretch(1)

		self.btn_auto_z = QtWidgets.QPushButton("Auto Z")
		self.btn_auto_z.clicked.connect(self._on_auto_z)
		z_bottom.addWidget(self.btn_auto_z)

		z_grid.addLayout(z_bottom, 2, 0, 1, 3)
		controls_row.addWidget(z_group, stretch=4)

		root.addLayout(controls_row)

	# =========================================================================
	# Window Lifecycle & Public API
	# =========================================================================
	def force_close(self):
		self._force_close = True
		self.close()

	def closeEvent(self, event):
		if self._force_close:
			event.accept()
		else:
			event.ignore()
			self.hide()

	def show_and_raise(self):
		self.show()
		self.raise_()
		self.activateWindow()
		if self._needs_rebuild and self._ppm is not None and self._recon_result is not None:
			self._rebuild_mesh()

	def reset_view_state(self):
		self._ppm = None
		self._time_sec = None
		self._spectrum_phased = None
		self._recon_result = None
		self._t_sub = None
		self._ppm_sub = None
		self._z_sub = None
		self._has_drawn = False
		self._needs_rebuild = False
		self._auto_z_pending = True

	def apply_metabolite_preset(self, system_key, render_now=None):
		"""Apply a metabolite's default 3D angle and chemical-shift range."""
		key = str(system_key).strip().lower()
		self._active_system_key = key

		preset_idx = -1
		for idx, p in enumerate(VIEW_PRESETS):
			if p["key"] == key:
				preset_idx = idx
				break
		if preset_idx < 0:
			return

		p = VIEW_PRESETS[preset_idx]
		self._elev = p["elev"]
		self._azim = p["azim"]
		self._has_preset_ppm = True

		self._updating_controls = True
		self.combo_view_preset.setCurrentIndex(preset_idx)
		self.slider_elev.setValue(int(round(self._elev)))
		self.edit_elev.setText(f"{self._elev:.1f}")
		self.slider_azim.setValue(int(round(self._azim)))
		self.edit_azim.setText(f"{self._azim:.1f}")
		if p["ppm_min"] is not None and p["ppm_max"] is not None:
			self.spin_ppm_min.setValue(p["ppm_min"])
			self.spin_ppm_max.setValue(p["ppm_max"])
		self._updating_controls = False

		self._needs_rebuild = True
		self._auto_z_pending = True
		should_render = self.isVisible() if render_now is None else bool(render_now)
		if should_render and self._ppm is not None and self._recon_result is not None:
			self._rebuild_mesh()

	def set_data(self, ppm, time_sec, spectrum_phased, recon_result, render_now=None):
		first_load = self._ppm is None
		self._ppm = ppm
		self._time_sec = time_sec
		self._spectrum_phased = spectrum_phased
		self._recon_result = recon_result
		self._needs_rebuild = True

		if first_load and not self._has_preset_ppm:
			self._updating_controls = True
			self.spin_ppm_min.setValue(round(float(np.min(ppm)), 2))
			self.spin_ppm_max.setValue(round(float(np.max(ppm)), 2))
			self._updating_controls = False
			self._auto_z_pending = True

		should_render = self.isVisible() if render_now is None else bool(render_now)
		if should_render:
			self._rebuild_mesh()

	def set_ppm_limits(self, ppm_lo, ppm_hi, render_now=True):
		lo = round(min(float(ppm_lo), float(ppm_hi)), 2)
		hi = round(max(float(ppm_lo), float(ppm_hi)), 2)
		if hi - lo < 1e-3:
			return

		self._updating_controls = True
		self.spin_ppm_min.setValue(lo)
		self.spin_ppm_max.setValue(hi)
		self._sync_preset_dropdown()
		self._updating_controls = False

		self._needs_rebuild = True
		if render_now and self._ppm is not None and self._recon_result is not None:
			self._rebuild_mesh()

	# =========================================================================
	# Presets, Angle Sliders, Text Boxes & Mouse Sync
	# =========================================================================
	def _sync_preset_dropdown(self):
		matched_idx = len(VIEW_PRESETS)		# 'Custom'
		cur_lo = self.spin_ppm_min.value()
		cur_hi = self.spin_ppm_max.value()
		for idx, p in enumerate(VIEW_PRESETS):
			ang_ok = abs(self._elev - p["elev"]) < 0.5 and abs(self._azim - p["azim"]) < 0.5
			if not ang_ok:
				continue
			if p["ppm_min"] is None:
				matched_idx = idx
				break
			if abs(cur_lo - p["ppm_min"]) < 0.2 and abs(cur_hi - p["ppm_max"]) < 0.2:
				matched_idx = idx
				break
		self.combo_view_preset.setCurrentIndex(matched_idx)

	def _set_angles(self, elev, azim, update_camera=True):
		self._elev = max(-90.0, min(90.0, float(elev)))
		self._azim = max(-180.0, min(180.0, float(azim)))

		self._updating_controls = True
		self.slider_elev.setValue(int(round(self._elev)))
		self.edit_elev.setText(f"{self._elev:.1f}")
		self.slider_azim.setValue(int(round(self._azim)))
		self.edit_azim.setText(f"{self._azim:.1f}")
		self._sync_preset_dropdown()
		self._updating_controls = False

		if update_camera:
			self._apply_camera_angle()

	def _on_view_preset_changed(self, idx):
		if self._updating_controls or idx < 0 or idx >= len(VIEW_PRESETS):
			return
		p = VIEW_PRESETS[idx]
		self._elev = p["elev"]
		self._azim = p["azim"]

		ppm_changed = False
		self._updating_controls = True
		self.slider_elev.setValue(int(round(self._elev)))
		self.edit_elev.setText(f"{self._elev:.1f}")
		self.slider_azim.setValue(int(round(self._azim)))
		self.edit_azim.setText(f"{self._azim:.1f}")
		if p["ppm_min"] is not None and p["ppm_max"] is not None:
			self.spin_ppm_min.setValue(p["ppm_min"])
			self.spin_ppm_max.setValue(p["ppm_max"])
			self._has_preset_ppm = True
			ppm_changed = True
		self._updating_controls = False

		if ppm_changed and self._ppm is not None and self._recon_result is not None:
			self._auto_z_pending = True
			self._rebuild_mesh()
		else:
			self._apply_camera_angle()

	def _on_reset_active_preset(self):
		self.apply_metabolite_preset(self._active_system_key, render_now=True)

	def _on_elev_slider(self, val):
		if self._updating_controls:
			return
		self._set_angles(float(val), self._azim, update_camera=True)

	def _on_elev_text_finished(self):
		if self._updating_controls:
			return
		text = self.edit_elev.text().strip()
		if not text or text in ("+", "-", ".", "+.", "-."):
			self.edit_elev.setText(f"{self._elev:.1f}")
			return
		self._set_angles(float(text), self._azim, update_camera=True)

	def _on_azim_slider(self, val):
		if self._updating_controls:
			return
		self._set_angles(self._elev, float(val), update_camera=True)

	def _on_azim_text_finished(self):
		if self._updating_controls:
			return
		text = self.edit_azim.text().strip()
		if not text or text in ("+", "-", ".", "+.", "-."):
			self.edit_azim.setText(f"{self._azim:.1f}")
			return
		self._set_angles(self._elev, float(text), update_camera=True)

	def _on_canvas_mouse_release(self, _event):
		elev = max(-90.0, min(90.0, float(self.ax.elev)))
		azim = ((float(self.ax.azim) + 180.0) % 360.0) - 180.0
		self._set_angles(elev, azim, update_camera=False)
		self._apply_axis_layout()
		self.canvas.draw_idle()

	def _apply_camera_angle(self):
		self.ax.view_init(elev=self._elev, azim=self._azim)
		self._apply_axis_layout()
		self.canvas.draw_idle()

	# =========================================================================
	# Axis Placement & Z-Axis Hide Toggle
	# =========================================================================
	def _apply_axis_layout(self):
		"""Keep axis ticks facing outward cleanly across all azimuth quadrants."""
		ax = self.ax
		show_z = self.chk_show_z_axis.isChecked()

		if MPL_SUPPORTS_3D_AXIS_POS:
			ax.xaxis.set_ticks_position("lower")
			ax.xaxis.set_label_position("lower")
			ax.yaxis.set_ticks_position("lower")
			ax.yaxis.set_label_position("lower")

			if show_z:
				# 'default' anchors Z to the outer right vertical edge at any azimuth (-60°, -124°, etc.)
				ax.zaxis.set_ticks_position("default")
				ax.zaxis.set_label_position("default")
			else:
				ax.zaxis.set_ticks_position("none")
				ax.zaxis.set_label_position("none")

		if show_z:
			ax.zaxis.line.set_alpha(1.0)
			ax.zaxis.set_major_locator(MaxNLocator(nbins=5))
			ax.zaxis.set_major_formatter(FuncFormatter(_format_compact_sci))
			ax.set_zlabel("Intensity", fontsize=9, labelpad=8)
		else:
			ax.zaxis.line.set_alpha(0.0)
			ax.set_zticks([])
			ax.set_zlabel("")

	def _on_toggle_z_axis(self, _checked):
		self._apply_axis_layout()
		self.canvas.draw_idle()

	# =========================================================================
	# Z-Axis Sliders & Clipping
	# =========================================================================
	def _current_z_bounds(self):
		z_lo_pct = float(self.spin_zmin.value())
		z_hi_pct = float(self.spin_zmax.value())
		if z_lo_pct >= z_hi_pct - 0.5:
			z_lo_pct = z_hi_pct - 0.5
		z_lo = (z_lo_pct / 100.0) * self._z_abs_max
		z_hi = (z_hi_pct / 100.0) * self._z_abs_max
		return z_lo, z_hi

	def _update_z_readout(self):
		z_lo, z_hi = self._current_z_bounds()
		self.lbl_z_range.setText(f"[{_format_compact_sci(z_lo)}, {_format_compact_sci(z_hi)}]")

	def _on_zmax_slider(self, val_tenths):
		if self._updating_controls:
			return
		self._updating_controls = True
		pct = val_tenths / 10.0
		self.spin_zmax.setValue(pct)
		if self.spin_zmin.value() >= pct - 0.5:
			new_min = max(-120.0, pct - 0.5)
			self.spin_zmin.setValue(new_min)
			self.slider_zmin.setValue(int(round(new_min * 10.0)))
		self._updating_controls = False
		self._apply_zlim_fast()

	def _on_zmax_spin(self, pct):
		if self._updating_controls:
			return
		self._updating_controls = True
		self.slider_zmax.setValue(max(5, min(1500, int(round(pct * 10.0)))))
		if self.spin_zmin.value() >= pct - 0.5:
			new_min = max(-150.0, pct - 0.5)
			self.spin_zmin.setValue(new_min)
			self.slider_zmin.setValue(max(-1200, min(500, int(round(new_min * 10.0)))))
		self._updating_controls = False
		self._apply_zlim_fast()
		if self.chk_clip_z.isChecked() and self._z_sub is not None:
			self._render_surface()

	def _on_zmin_slider(self, val_tenths):
		if self._updating_controls:
			return
		self._updating_controls = True
		pct = val_tenths / 10.0
		if pct >= self.spin_zmax.value() - 0.5:
			pct = self.spin_zmax.value() - 0.5
			self.slider_zmin.setValue(int(round(pct * 10.0)))
		self.spin_zmin.setValue(pct)
		self._updating_controls = False
		self._apply_zlim_fast()

	def _on_zmin_spin(self, pct):
		if self._updating_controls:
			return
		self._updating_controls = True
		if pct >= self.spin_zmax.value() - 0.5:
			pct = self.spin_zmax.value() - 0.5
			self.spin_zmin.setValue(pct)
		self.slider_zmin.setValue(max(-1200, min(500, int(round(pct * 10.0)))))
		self._updating_controls = False
		self._apply_zlim_fast()
		if self.chk_clip_z.isChecked() and self._z_sub is not None:
			self._render_surface()

	def _apply_zlim_fast(self):
		self._update_z_readout()
		if not self._has_drawn:
			return
		z_lo, z_hi = self._current_z_bounds()
		self.ax.set_zlim(z_lo, z_hi)
		self.canvas.draw_idle()

	def _on_z_slider_released(self):
		if self.chk_clip_z.isChecked() and self._z_sub is not None:
			self._render_surface()

	def _set_auto_z_from_mesh(self):
		if self._z_sub is None or self._z_sub.size == 0:
			return
		z_min = float(np.min(self._z_sub))
		z_max = float(np.max(self._z_sub))
		max_pct = max(1.0, min(150.0, 100.0 * z_max / self._z_abs_max))
		min_pct = max(-120.0, min(max_pct - 1.0, 100.0 * z_min / self._z_abs_max))

		self._updating_controls = True
		self.spin_zmax.setValue(round(max_pct, 1))
		self.slider_zmax.setValue(max(5, min(1500, int(round(max_pct * 10.0)))))
		self.spin_zmin.setValue(round(min_pct, 1))
		self.slider_zmin.setValue(max(-1200, min(500, int(round(min_pct * 10.0)))))
		self._updating_controls = False
		self._update_z_readout()

	def _on_auto_z(self):
		if self._z_sub is None:
			return
		self._set_auto_z_from_mesh()
		self._render_surface()

	# =========================================================================
	# Chemical Shift Boxes & Surface Mesh Rendering
	# =========================================================================
	def _on_ppm_box_changed(self):
		if self._updating_controls:
			return
		lo = self.spin_ppm_min.value()
		hi = self.spin_ppm_max.value()
		if lo > hi:
			self._updating_controls = True
			self.spin_ppm_min.setValue(hi)
			self.spin_ppm_max.setValue(lo)
			self._updating_controls = False
		self._updating_controls = True
		self._sync_preset_dropdown()
		self._updating_controls = False
		if self._ppm is not None and self._recon_result is not None:
			self._rebuild_mesh()

	def _on_full_ppm(self):
		if self._ppm is None:
			return
		self.set_ppm_limits(float(np.min(self._ppm)), float(np.max(self._ppm)), render_now=True)

	def _on_mesh_param_changed(self):
		if self._updating_controls or self._ppm is None or self._recon_result is None:
			return
		self._auto_z_pending = True
		self._rebuild_mesh()

	def _on_style_changed(self):
		if self._updating_controls or self._z_sub is None:
			return
		self._render_surface()

	def _rebuild_mesh(self):
		if self._ppm is None or self._recon_result is None or self._spectrum_phased is None:
			return

		mode = self.combo_mode.currentIndex()
		if mode == 0:
			mat = self._recon_result["spectrum_svd"].real
			self._mode_label = f"After Rank-{self._recon_result['rank_used']} SVD"
		elif mode == 1:
			mat = self._recon_result["spectrum_raw_out"].real
			self._mode_label = "Phased Spectra Before SVD"
		else:
			mat = self._recon_result["residual"].real
			self._mode_label = f"Residual (Rank-{self._recon_result['rank_used']})"

		ppm_limits = (self.spin_ppm_min.value(), self.spin_ppm_max.value())
		_, max_ppm, max_time = MESH_PRESETS[self.combo_mesh.currentIndex()]

		self._t_sub, self._ppm_sub, self._z_sub = _decimate_surface_grid(
			mat, self._ppm, self._time_sec, ppm_limits, max_ppm, max_time
		)

		vmax = float(np.max(np.abs(self._z_sub))) if self._z_sub.size else 1.0
		self._z_abs_max = vmax if (np.isfinite(vmax) and vmax > 0) else 1.0

		if self._auto_z_pending:
			self._set_auto_z_from_mesh()
			self._auto_z_pending = False
		else:
			self._update_z_readout()

		self._needs_rebuild = False
		self._render_surface()

	def _render_surface(self):
		if self._z_sub is None or self._ppm_sub is None or self._t_sub is None:
			return

		z_lo, z_hi = self._current_z_bounds()
		z_plot = np.clip(self._z_sub, z_lo, z_hi) if self.chk_clip_z.isChecked() else self._z_sub

		rev_ppm = self.chk_rev_ppm.isChecked()
		x_raw = -self._ppm_sub if rev_ppm else self._ppm_sub
		x_order = np.argsort(x_raw)
		x_vals = x_raw[x_order]
		z_ordered = z_plot[x_order, :]

		ax = self.ax
		ax.clear()

		if z_ordered.shape[0] >= 2 and z_ordered.shape[1] >= 2:
			X_grid, Y_grid = np.meshgrid(x_vals, self._t_sub, indexing="ij")
			ax.plot_surface(
				X_grid,
				Y_grid,
				z_ordered,
				cmap=self.combo_cmap.currentText(),
				edgecolor="none",
				linewidth=0,
				antialiased=True,
				shade=True,
				rcount=z_ordered.shape[0],
				ccount=z_ordered.shape[1],
			)
			ax.set_xlim(float(x_vals[0]), float(x_vals[-1]))
			ax.set_ylim(float(self._t_sub[0]), float(self._t_sub[-1]))
			ax.set_zlim(z_lo, z_hi)

		ax.xaxis.set_major_formatter(
			FuncFormatter(lambda v, p, neg=rev_ppm: _format_ppm_tick(v, p, negated=neg))
		)
		ax.set_xlabel("Chemical shift (ppm)", fontsize=9, labelpad=8)
		ax.set_ylabel("Time (s)", fontsize=9, labelpad=8)
		ax.tick_params(labelsize=8)
		ax.set_title(
			f"3D Surface: {self._mode_label} ({z_ordered.shape[0]}×{z_ordered.shape[1]} mesh)",
			fontsize=10,
			pad=6,
		)

		ax.view_init(elev=self._elev, azim=self._azim)
		self._apply_axis_layout()

		self._has_drawn = True
		self.canvas.draw_idle()
