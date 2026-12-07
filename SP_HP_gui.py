# SP_HP_gui.py
# Main desktop GUI orchestrating HP-13C MRS loading, live pre-processing,
# interactive phasing, complex SVD / MP / GD denoising, Forward/Backward LP,
# FID inspection, peak kinetics / AUC, standalone 3D surface window, and exports.

from pathlib import Path
import sys
import numpy as np

from bruker_io import (
	read_bruker_fids,
	write_auc_csv,
	write_bruker_dataset,
	write_kinetics_csv,
	write_simpson_fid,
)
from SP_HP_kinetics import KineticsPanel
from SP_HP_panels import (
	DenoisedSpectrumPanel,
	DynamicHeatmapPanel,
	FIDPanel,
	PhasingPanel,
	QT_ALIGN_TOP,
	QT_BACKEND,
	QT_HORIZONTAL,
	QT_SCROLL_AUTO,
	QT_SCROLL_OFF,
	QT_VERTICAL,
	QtWidgets,
	ScreePanel,
	TemporalFactorsPanel,
)
from SP_HP_processing import (
	SYSTEM_PRESETS,
	apply_phase,
	compute_peak_kinetics,
	default_noise_edge_ppm,
	preprocess_fids,
	reconstruct_svd,
	run_svd_analysis,
)
from SP_HP_surface3d import Surface3DWindow

# =============================================================================
# Top-of-file startup parameters (for Spyder workflow)
# =============================================================================
DEFAULT_STARTUP_PATH = ""		# Paste path to fid_proc64 to auto-load on launch
AUTO_LAUNCH_GUI = True			# Set False if importing SP_HP_gui as a module

class HPNMRMainWindow(QtWidgets.QMainWindow):
	"""Main desktop window for non-localized hyperpolarized 13C MRS processing."""

	def __init__(self, initial_path=None):
		super().__init__()
		self.setWindowTitle("HP-13C MRS Denoising & Kinetics")
		self.resize(1540, 940)

		self.raw_fids = None
		self.params = {}
		self.meta_sources = []
		self.pre = None
		self.spectrum_phased = None
		self.svd_result = None
		self.recon_result = None
		self.kin_result = None
		self.applied_phase = (0.0, 0.0)
		self._updating_controls = False

		self._build_ui()

		if initial_path:
			self.load_file(initial_path)

	# =========================================================================
	# UI Construction
	# =========================================================================
	def _build_ui(self):
		central = QtWidgets.QWidget()
		self.setCentralWidget(central)
		root_layout = QtWidgets.QHBoxLayout(central)
		root_layout.setContentsMargins(6, 6, 6, 6)

		main_splitter = QtWidgets.QSplitter(QT_HORIZONTAL)
		root_layout.addWidget(main_splitter)

		# Left scrollable control sidebar
		sidebar_scroll = QtWidgets.QScrollArea()
		sidebar_scroll.setWidgetResizable(True)
		sidebar_scroll.setHorizontalScrollBarPolicy(QT_SCROLL_OFF)
		sidebar_scroll.setVerticalScrollBarPolicy(QT_SCROLL_AUTO)
		sidebar_scroll.setMinimumWidth(295)
		sidebar_scroll.setMaximumWidth(370)
		sidebar_scroll.setWidget(self._build_sidebar())
		main_splitter.addWidget(sidebar_scroll)

		# Right 2x2 workspace
		right_splitter = QtWidgets.QSplitter(QT_VERTICAL)
		top_splitter = QtWidgets.QSplitter(QT_HORIZONTAL)
		bottom_splitter = QtWidgets.QSplitter(QT_HORIZONTAL)

		self.panel_phase = PhasingPanel()
		self.panel_scree = ScreePanel()
		self.panel_denoised = DenoisedSpectrumPanel()
		self.panel_kinetics = KineticsPanel(initial_preset="pyruvate")
		self.panel_fid = FIDPanel()
		self.panel_heatmap = DynamicHeatmapPanel()
		self.panel_factors = TemporalFactorsPanel()

		self.surface_window = Surface3DWindow()
		self.surface_window.apply_metabolite_preset("pyruvate", render_now=False)

		# Panel 4 Tabbed Host + corner button for 3D popup
		panel4_group = QtWidgets.QGroupBox("4. Peak Kinetics, FID Inspector & Dynamic Diagnostics")
		panel4_layout = QtWidgets.QVBoxLayout(panel4_group)
		panel4_layout.setContentsMargins(5, 5, 5, 5)
		self.panel4_tabs = QtWidgets.QTabWidget()
		self.panel4_tabs.addTab(self.panel_kinetics, "Peak Kinetics & AUC")
		self.panel4_tabs.addTab(self.panel_fid, "FID")
		self.panel4_tabs.addTab(self.panel_heatmap, "Dynamic Heatmap")
		self.panel4_tabs.addTab(self.panel_factors, "SVD Factors (U & V)")

		self.btn_open_3d = QtWidgets.QPushButton("3D Surface Window...")
		self.btn_open_3d.setToolTip("Open interactive 3D surface plot in a separate window")
		self.btn_open_3d.clicked.connect(self._on_open_3d_window)
		self.panel4_tabs.setCornerWidget(self.btn_open_3d)
		panel4_layout.addWidget(self.panel4_tabs)

		top_splitter.addWidget(self.panel_phase)
		top_splitter.addWidget(self.panel_scree)
		top_splitter.setStretchFactor(0, 3)
		top_splitter.setStretchFactor(1, 2)

		bottom_splitter.addWidget(self.panel_denoised)
		bottom_splitter.addWidget(panel4_group)
		bottom_splitter.setStretchFactor(0, 1)
		bottom_splitter.setStretchFactor(1, 1)

		right_splitter.addWidget(top_splitter)
		right_splitter.addWidget(bottom_splitter)
		right_splitter.setStretchFactor(0, 1)
		right_splitter.setStretchFactor(1, 1)

		main_splitter.addWidget(right_splitter)
		main_splitter.setStretchFactor(0, 0)
		main_splitter.setStretchFactor(1, 1)

		# Connect inter-panel signals
		self.panel_phase.phaseChanged.connect(self._on_phase_changed)
		self.panel_phase.applySvdRequested.connect(self._on_apply_phase_and_run_svd)
		self.panel_denoised.syncZoomRequested.connect(self._sync_denoised_zoom_from_phase)
		self.panel_denoised.peakSpanDrawn.connect(self._on_peak_span_drawn)
		self.panel_heatmap.syncPpmRequested.connect(self._sync_heatmap_ppm_from_phase)
		self.panel_factors.syncPpmRequested.connect(self._sync_factors_ppm_from_phase)
		self.surface_window.syncPpmRequested.connect(self._sync_surface_ppm_from_phase)

		self.panel_kinetics.set_add_peak_center_provider(
			lambda: self.panel_denoised.get_visible_center_ppm(self.spin_ppm_ref.value())
		)
		self.panel_kinetics.peaksChanged.connect(self._on_peaks_changed)
		self.panel_kinetics.selectedPeakChanged.connect(self._on_selected_peak_changed)
		self.panel_kinetics.exportCsvRequested.connect(self._on_export_kinetics_csv)

		self._on_selected_peak_changed(self.panel_kinetics.get_selected_peak_index())

		self.statusBar().showMessage(f"Ready ({QT_BACKEND}). Click 'Load Bruker Data...' to begin.")

	def closeEvent(self, event):
		if hasattr(self, "surface_window") and self.surface_window is not None:
			self.surface_window.force_close()
		super().closeEvent(event)

	def _build_sidebar(self):
		container = QtWidgets.QWidget()
		layout = QtWidgets.QVBoxLayout(container)
		layout.setAlignment(QT_ALIGN_TOP)
		layout.setSpacing(8)

		# --- Dataset ---
		file_group = QtWidgets.QGroupBox("Dataset")
		file_layout = QtWidgets.QVBoxLayout(file_group)

		self.btn_load = QtWidgets.QPushButton("Load Bruker Data (fid_proc64 / ser)...")
		self.btn_load.setMinimumHeight(30)
		self.btn_load.clicked.connect(self._on_browse_file)
		file_layout.addWidget(self.btn_load)

		self.lbl_meta = QtWidgets.QLabel("No file loaded.")
		self.lbl_meta.setWordWrap(True)
		self.lbl_meta.setStyleSheet("color: #333; font-size: 11px;")
		file_layout.addWidget(self.lbl_meta)
		layout.addWidget(file_group)

		# --- Live Pre-Processing Parameters ---
		pre_group = QtWidgets.QGroupBox("Pre-Processing (Live Update)")
		pre_form = QtWidgets.QFormLayout(pre_group)

		self.spin_grp_delay = QtWidgets.QDoubleSpinBox()
		self.spin_grp_delay.setRange(0.0, 4095.0)
		self.spin_grp_delay.setDecimals(2)
		self.spin_grp_delay.setSingleStep(0.25)
		self.spin_grp_delay.setValue(77.0)
		self.spin_grp_delay.setKeyboardTracking(False)
		self.spin_grp_delay.setToolTip(
			"Bruker digital-filter group delay (GRPDLY / PVM_DigShift, fractional points supported)"
		)
		self.spin_grp_delay.valueChanged.connect(self._on_preproc_param_changed)
		pre_form.addRow("Group delay (pts):", self.spin_grp_delay)

		self.combo_grp_mode = QtWidgets.QComboBox()
		self.combo_grp_mode.addItem("Circular / fractional (Bruker)", "circular")
		self.combo_grp_mode.addItem("Hard left-shift (integer)", "hard")
		self.combo_grp_mode.setCurrentIndex(0)
		self.combo_grp_mode.setToolTip(
			"Circular / fractional preserves the Bruker FIR pre-echo via FFT phase ramp (TopSpin style); "
			"Hard left-shift discards points 0..grp_delay-1"
		)
		self.combo_grp_mode.currentIndexChanged.connect(self._on_preproc_param_changed)
		pre_form.addRow("GRPDLY mode:", self.combo_grp_mode)

		self.spin_fidn = QtWidgets.QSpinBox()
		self.spin_fidn.setRange(1, 1000)
		self.spin_fidn.setValue(1)
		self.spin_fidn.setKeyboardTracking(False)
		self.spin_fidn.valueChanged.connect(self._on_preproc_param_changed)
		pre_form.addRow("Average fidN:", self.spin_fidn)

		self.spin_lb = QtWidgets.QDoubleSpinBox()
		self.spin_lb.setRange(0.0, 200.0)
		self.spin_lb.setDecimals(2)
		self.spin_lb.setSingleStep(0.5)
		self.spin_lb.setValue(1.0)
		self.spin_lb.setKeyboardTracking(False)
		self.spin_lb.valueChanged.connect(self._on_preproc_param_changed)
		pre_form.addRow("Line broadening (Hz):", self.spin_lb)

		self.spin_ft_trunc = QtWidgets.QSpinBox()
		self.spin_ft_trunc.setRange(2, 65536)
		self.spin_ft_trunc.setValue(256)
		self.spin_ft_trunc.setKeyboardTracking(False)
		self.spin_ft_trunc.valueChanged.connect(self._on_preproc_param_changed)
		pre_form.addRow("Truncate (ft_trunc):", self.spin_ft_trunc)
		layout.addWidget(pre_group)

		# --- System Preset ---
		sys_group = QtWidgets.QGroupBox("System Preset (Rank + Peaks + 3D)")
		sys_layout = QtWidgets.QHBoxLayout(sys_group)
		self.radio_pyruvate = QtWidgets.QRadioButton(
			f"Pyruvate (r={SYSTEM_PRESETS['pyruvate']['default_rank']})"
		)
		self.radio_fumarate = QtWidgets.QRadioButton(
			f"Fumarate (r={SYSTEM_PRESETS['fumarate']['default_rank']})"
		)
		self.radio_pyruvate.setChecked(True)

		self.system_btn_group = QtWidgets.QButtonGroup(self)
		self.system_btn_group.addButton(self.radio_pyruvate)
		self.system_btn_group.addButton(self.radio_fumarate)
		self.radio_pyruvate.toggled.connect(self._on_system_preset_changed)
		self.radio_fumarate.toggled.connect(self._on_system_preset_changed)

		sys_layout.addWidget(self.radio_pyruvate)
		sys_layout.addWidget(self.radio_fumarate)
		layout.addWidget(sys_group)

		# --- SVD Rank Selection ---
		rank_group = QtWidgets.QGroupBox("SVD Rank Selection")
		rank_layout = QtWidgets.QVBoxLayout(rank_group)

		self.radio_rank_gd = QtWidgets.QRadioButton("Gavish–Donoho (auto)")
		self.radio_rank_preset = QtWidgets.QRadioButton("Pyruvate Preset (rank 5)")
		self.radio_rank_custom = QtWidgets.QRadioButton("Custom:")
		self.radio_rank_gd.setChecked(True)

		self.rank_btn_group = QtWidgets.QButtonGroup(self)
		self.rank_btn_group.addButton(self.radio_rank_gd)
		self.rank_btn_group.addButton(self.radio_rank_preset)
		self.rank_btn_group.addButton(self.radio_rank_custom)

		self.radio_rank_gd.toggled.connect(self._on_rank_option_changed)
		self.radio_rank_preset.toggled.connect(self._on_rank_option_changed)
		self.radio_rank_custom.toggled.connect(self._on_rank_option_changed)

		rank_layout.addWidget(self.radio_rank_gd)
		rank_layout.addWidget(self.radio_rank_preset)

		custom_row = QtWidgets.QHBoxLayout()
		custom_row.addWidget(self.radio_rank_custom)
		self.spin_custom_rank = QtWidgets.QSpinBox()
		self.spin_custom_rank.setRange(1, 500)
		self.spin_custom_rank.setValue(5)
		self.spin_custom_rank.setEnabled(False)
		self.spin_custom_rank.valueChanged.connect(self._on_rank_option_changed)
		custom_row.addWidget(self.spin_custom_rank)
		custom_row.addStretch(1)
		rank_layout.addLayout(custom_row)

		self.lbl_rank_summary = QtWidgets.QLabel("Run SVD to compute MP / GD rank.")
		self.lbl_rank_summary.setWordWrap(True)
		self.lbl_rank_summary.setStyleSheet("color: #444; font-size: 11px;")
		rank_layout.addWidget(self.lbl_rank_summary)
		layout.addWidget(rank_group)

		# --- Linear Prediction (Applied to SVD Basis FIDs) ---
		lp_group = QtWidgets.QGroupBox("Linear Prediction (SVD Basis)")
		lp_form = QtWidgets.QFormLayout(lp_group)

		self.chk_lp_enable = QtWidgets.QCheckBox("Enable Linear Prediction")
		self.chk_lp_enable.setChecked(False)
		self.chk_lp_enable.setToolTip(
			"Applies stabilized AR Linear Prediction to the retained SVD basis FIDs "
			"to remove tail-truncation sinc wiggles or repair corrupted initial points."
		)
		self.chk_lp_enable.toggled.connect(self._on_lp_option_changed)
		lp_form.addRow(self.chk_lp_enable)

		self.spin_lp_fwd = QtWidgets.QSpinBox()
		self.spin_lp_fwd.setRange(0, 8192)
		self.spin_lp_fwd.setSingleStep(128)
		self.spin_lp_fwd.setValue(512)
		self.spin_lp_fwd.setEnabled(False)
		self.spin_lp_fwd.setKeyboardTracking(False)
		self.spin_lp_fwd.valueChanged.connect(self._on_lp_option_changed)
		lp_form.addRow("Forward extend (pts):", self.spin_lp_fwd)

		self.spin_lp_back = QtWidgets.QSpinBox()
		self.spin_lp_back.setRange(0, 64)
		self.spin_lp_back.setValue(0)
		self.spin_lp_back.setEnabled(False)
		self.spin_lp_back.setKeyboardTracking(False)
		self.spin_lp_back.valueChanged.connect(self._on_lp_option_changed)
		lp_form.addRow("Backward first (pts):", self.spin_lp_back)

		self.spin_lp_order = QtWidgets.QSpinBox()
		self.spin_lp_order.setRange(2, 64)
		self.spin_lp_order.setValue(16)
		self.spin_lp_order.setEnabled(False)
		self.spin_lp_order.setKeyboardTracking(False)
		self.spin_lp_order.valueChanged.connect(self._on_lp_option_changed)
		lp_form.addRow("LP AR order:", self.spin_lp_order)
		layout.addWidget(lp_group)

		# --- Noise Edge Region (MAD) ---
		noise_group = QtWidgets.QGroupBox("Noise Edge Region (MAD)")
		noise_form = QtWidgets.QFormLayout(noise_group)

		self.spin_noise_min = QtWidgets.QDoubleSpinBox()
		self.spin_noise_min.setRange(-500.0, 500.0)
		self.spin_noise_min.setDecimals(2)
		self.spin_noise_min.setValue(225.0)
		self.spin_noise_min.setKeyboardTracking(False)
		self.spin_noise_min.valueChanged.connect(self._on_noise_window_changed)
		noise_form.addRow("Noise min (ppm):", self.spin_noise_min)

		self.spin_noise_max = QtWidgets.QDoubleSpinBox()
		self.spin_noise_max.setRange(-500.0, 500.0)
		self.spin_noise_max.setDecimals(2)
		self.spin_noise_max.setValue(249.0)
		self.spin_noise_max.setKeyboardTracking(False)
		self.spin_noise_max.valueChanged.connect(self._on_noise_window_changed)
		noise_form.addRow("Noise max (ppm):", self.spin_noise_max)
		layout.addWidget(noise_group)

		# --- Acquisition & Axis ---
		acq_group = QtWidgets.QGroupBox("Acquisition / Axis")
		acq_form = QtWidgets.QFormLayout(acq_group)

		self.spin_sw = QtWidgets.QDoubleSpinBox()
		self.spin_sw.setRange(1.0, 500000.0)
		self.spin_sw.setDecimals(2)
		self.spin_sw.setValue(5000.0)
		self.spin_sw.setKeyboardTracking(False)
		self.spin_sw.valueChanged.connect(self._on_preproc_param_changed)
		acq_form.addRow("SW (Hz):", self.spin_sw)

		self.spin_sfo1 = QtWidgets.QDoubleSpinBox()
		self.spin_sfo1.setRange(0.1, 1500.0)
		self.spin_sfo1.setDecimals(6)
		self.spin_sfo1.setValue(32.098111)
		self.spin_sfo1.setKeyboardTracking(False)
		self.spin_sfo1.valueChanged.connect(self._on_preproc_param_changed)
		acq_form.addRow("SFO1 (MHz):", self.spin_sfo1)

		self.spin_ppm_ref = QtWidgets.QDoubleSpinBox()
		self.spin_ppm_ref.setRange(-500.0, 500.0)
		self.spin_ppm_ref.setDecimals(3)
		self.spin_ppm_ref.setValue(179.0)
		self.spin_ppm_ref.setKeyboardTracking(False)
		self.spin_ppm_ref.valueChanged.connect(self._on_preproc_param_changed)
		acq_form.addRow("Center ref (ppm):", self.spin_ppm_ref)

		self.spin_ppm_shift = QtWidgets.QDoubleSpinBox()
		self.spin_ppm_shift.setRange(-200.0, 200.0)
		self.spin_ppm_shift.setDecimals(3)
		self.spin_ppm_shift.setSingleStep(0.1)
		self.spin_ppm_shift.setValue(0.0)
		self.spin_ppm_shift.setKeyboardTracking(False)
		self.spin_ppm_shift.valueChanged.connect(self._on_preproc_param_changed)
		acq_form.addRow("Ref shift (ppm):", self.spin_ppm_shift)

		self.spin_tr = QtWidgets.QDoubleSpinBox()
		self.spin_tr.setRange(0.001, 3600.0)
		self.spin_tr.setDecimals(3)
		self.spin_tr.setSingleStep(0.1)
		self.spin_tr.setValue(1.0)
		self.spin_tr.setKeyboardTracking(False)
		self.spin_tr.valueChanged.connect(self._on_preproc_param_changed)
		acq_form.addRow("TR per raw FID (s):", self.spin_tr)
		layout.addWidget(acq_group)

		# --- Export Processed FIDs ---
		exp_group = QtWidgets.QGroupBox("Export Processed FIDs")
		exp_layout = QtWidgets.QVBoxLayout(exp_group)

		self.combo_export_fmt = QtWidgets.QComboBox()
		self.combo_export_fmt.addItems([
			"Bruker folder (float64 - Mnova)",
			"Bruker folder (int32 - Mnova)",
			"SIMPSON ASCII (.fid)",
		])
		exp_layout.addWidget(self.combo_export_fmt)

		self.btn_export_fids = QtWidgets.QPushButton("Export Denoised FIDs...")
		self.btn_export_fids.setEnabled(False)
		self.btn_export_fids.clicked.connect(self._on_export_fids)
		exp_layout.addWidget(self.btn_export_fids)
		layout.addWidget(exp_group)

		layout.addStretch(1)
		return container

	# =========================================================================
	# Helpers: Active System Preset, Rank & Export Tags
	# =========================================================================
	def _current_system_key(self):
		return "fumarate" if self.radio_fumarate.isChecked() else "pyruvate"

	def _current_preset_rank(self):
		return int(SYSTEM_PRESETS[self._current_system_key()]["default_rank"])

	def _selected_rank(self):
		if self.svd_result is None:
			return self._current_preset_rank()
		if self.radio_rank_gd.isChecked():
			return int(self.svd_result["gd_rank"])
		if self.radio_rank_preset.isChecked():
			return self._current_preset_rank()
		return int(self.spin_custom_rank.value())

	def _refresh_rank_labels(self):
		preset_r = self._current_preset_rank()
		sys_label = SYSTEM_PRESETS[self._current_system_key()]["label"]
		self.radio_rank_preset.setText(f"{sys_label} Preset (rank {preset_r})")
		if self.svd_result is not None:
			self.radio_rank_gd.setText(f"Gavish–Donoho (rank {self.svd_result['gd_rank']})")
		else:
			self.radio_rank_gd.setText("Gavish–Donoho (auto)")

	def _current_export_params(self):
		out_params = dict(self.params)
		out_params["grp_delay"] = 0
		out_params["fidN"] = int(self.spin_fidn.value())
		out_params["lb"] = float(self.spin_lb.value())
		if self.recon_result is not None:
			out_params["ft_trunc"] = int(self.recon_result["fid_svd"].shape[0])
		else:
			out_params["ft_trunc"] = int(self.spin_ft_trunc.value())
		out_params["sw"] = float(self.spin_sw.value())
		out_params["sfo1"] = float(self.spin_sfo1.value())
		out_params["ppm_ref"] = float(self.spin_ppm_ref.value())
		out_params["ppm_shift"] = float(self.spin_ppm_shift.value())
		out_params["tr_sec"] = float(self.spin_tr.value())
		return out_params

	def _export_base_tag(self, exp_params):
		study = (exp_params.get("study_name") or "hp13c").replace(" ", "_")
		expno = exp_params.get("expno") or "exp"
		r_used = self.recon_result["rank_used"]
		lp_tag = ""
		if self.recon_result["lp_forward"] > 0 or self.recon_result["lp_backward"] > 0:
			lp_tag = f"_LPb{self.recon_result['lp_backward']}f{self.recon_result['lp_forward']}"
		return (
			f"{study}_E{expno}_r{r_used}_fidN{exp_params['fidN']}"
			f"_lb{exp_params['lb']:g}_pts{exp_params['ft_trunc']}{lp_tag}"
		)

	# =========================================================================
	# Data Loading & Live Pre-Processing
	# =========================================================================
	def _on_browse_file(self):
		start_dir = ""
		if self.params.get("source_path"):
			start_dir = str(Path(self.params["source_path"]).parent)

		filepath, _ = QtWidgets.QFileDialog.getOpenFileName(
			self,
			"Select Bruker fid_proc64, 2dseq, ser, or rawdata.job0",
			start_dir,
			"Bruker Data (fid_proc64 fid_proc.64 2dseq ser fid rawdata*);;All Files (*)",
		)
		if filepath:
			self.load_file(filepath)

	def load_file(self, filepath):
		raw_fids, params, sources = read_bruker_fids(filepath)

		self.raw_fids = raw_fids
		self.params = params
		self.meta_sources = sources
		self.svd_result = None
		self.recon_result = None
		self.kin_result = None
		self.spectrum_phased = None
		self.btn_export_fids.setEnabled(False)
		self.panel_denoised.reset_view_state()
		self.panel_heatmap.reset_view_state()
		self.panel_factors.reset_view_state()
		self.surface_window.reset_view_state()
		self.panel_kinetics.clear_results()

		n_pts, n_fids = raw_fids.shape

		self._updating_controls = True
		self.spin_grp_delay.setMaximum(float(max(0, n_pts - 1)))
		self.spin_grp_delay.setValue(float(params["grp_delay"]))

		self.spin_fidn.setMaximum(max(1, n_fids))
		self.spin_fidn.setValue(int(params["fidN"]))

		self.spin_lb.setValue(float(params["lb"]))

		self.spin_ft_trunc.setMaximum(n_pts)
		self.spin_ft_trunc.setValue(int(params["ft_trunc"]))

		self.spin_sw.setValue(float(params["sw"]))
		self.spin_sfo1.setValue(float(params["sfo1"]))
		self.spin_ppm_ref.setValue(float(params["ppm_ref"]))
		self.spin_ppm_shift.setValue(float(params["ppm_shift"]))
		self.spin_tr.setValue(float(params["tr_sec"]))

		self.panel_phase.set_phase(
			float(params.get("initial_p0", 0.0)),
			float(params.get("initial_p1", 0.0)),
			emit=False,
		)

		study_text = f"{params.get('study_name', '')} {params.get('scan_name', '')}".lower()
		if "fumar" in study_text:
			self.radio_fumarate.setChecked(True)
		elif "pyruv" in study_text:
			self.radio_pyruvate.setChecked(True)
		self._updating_controls = False

		sys_key = self._current_system_key()
		self.panel_kinetics.load_preset(sys_key, emit=False)
		self.surface_window.apply_metabolite_preset(sys_key, render_now=False)
		self._apply_factors_preset_ppm(sys_key)
		self._on_selected_peak_changed(self.panel_kinetics.get_selected_peak_index())
		self._refresh_rank_labels()

		meta_lines = [
			f"<b>File:</b> {Path(params['source_path']).name} ({params['data_kind']}, {params['dtype']})",
			f"<b>Shape:</b> {n_pts} pts × {n_fids} raw FIDs",
			f"<b>Study:</b> {params.get('study_name') or '-'}",
			f"<b>Subject:</b> {params.get('subject_id') or '-'} | <b>Exp:</b> {params.get('expno') or '-'}",
			f"<b>Scan:</b> {params.get('scan_name') or '-'}",
			f"<b>Metadata:</b> {', '.join(sources) if sources else 'defaults only'}",
		]
		self.lbl_meta.setText("<br>".join(meta_lines))

		self._run_preprocessing(reset_view=True, reset_noise_window=True)
		self.panel_phase.set_apply_enabled(True)
		self.panel_phase.set_svd_dirty(True)

	def _current_grp_delay_mode(self):
		return self.combo_grp_mode.currentData() or "circular"

	def _apply_factors_preset_ppm(self, sys_key):
		preset = SYSTEM_PRESETS.get(sys_key, {})
		s3d = preset.get("surface3d")
		if s3d and "ppm_min" in s3d and "ppm_max" in s3d:
			self.panel_factors.set_ppm_limits(s3d["ppm_max"], s3d["ppm_min"], as_default=True)

	def _on_preproc_param_changed(self):
		if self._updating_controls or self.raw_fids is None:
			return
		self._run_preprocessing(reset_view=False, reset_noise_window=False)
		self.panel_phase.set_svd_dirty(True)

	def _on_noise_window_changed(self):
		if self._updating_controls or self.pre is None:
			return
		self.panel_phase.update_noise_window(
			(self.spin_noise_min.value(), self.spin_noise_max.value())
		)
		self.panel_phase.set_svd_dirty(True)

	def _on_phase_changed(self, _p0, _p1):
		if self.raw_fids is not None:
			self.panel_phase.set_svd_dirty(True)

	def _run_preprocessing(self, reset_view=False, reset_noise_window=False):
		if self.raw_fids is None:
			return

		gd_mode = self._current_grp_delay_mode()
		self.pre = preprocess_fids(
			self.raw_fids,
			grp_delay=self.spin_grp_delay.value(),
			fidN=self.spin_fidn.value(),
			lb=self.spin_lb.value(),
			ft_trunc=self.spin_ft_trunc.value(),
			sw=self.spin_sw.value(),
			sfo1=self.spin_sfo1.value(),
			ppm_ref=self.spin_ppm_ref.value(),
			ppm_shift=self.spin_ppm_shift.value(),
			tr_sec=self.spin_tr.value(),
			grp_delay_mode=gd_mode,
		)

		if reset_noise_window:
			lo, hi = default_noise_edge_ppm(self.pre["ppm_axis"])
			self._updating_controls = True
			self.spin_noise_min.setValue(lo)
			self.spin_noise_max.setValue(hi)
			self._updating_controls = False

		n_pts, n_avg = self.pre["spectrum_input"].shape
		self.panel_kinetics.set_n_frames(n_avg, reset_range=reset_view)
		self.panel_fid.update_data(self.pre, recon_result=None, reset_view=reset_view)

		noise_win = (self.spin_noise_min.value(), self.spin_noise_max.value())
		self.panel_phase.update_spectrum(
			self.pre["ppm_axis"],
			self.pre["summed_spectrum"],
			noise_win,
			reset_view=reset_view,
		)

		self.statusBar().showMessage(
			f"Pre-processed {n_pts} pts × {n_avg} frames "
			f"(GRPDLY={self.spin_grp_delay.value():.2f} [{gd_mode}], fidN={self.spin_fidn.value()}, "
			f"lb={self.spin_lb.value():.2f} Hz). Phase summed spectrum then click 'Apply Phase & Run SVD'."
		)

	# =========================================================================
	# SVD Execution, Rank Switching, LP & Peak Kinetics
	# =========================================================================
	def _on_apply_phase_and_run_svd(self):
		if self.pre is None:
			return

		p0, p1 = self.panel_phase.get_phase()
		noise_window = (self.spin_noise_min.value(), self.spin_noise_max.value())

		self.spectrum_phased = apply_phase(self.pre["spectrum_input"], p0, p1)
		self.svd_result = run_svd_analysis(
			self.spectrum_phased,
			self.pre["ppm_axis"],
			noise_edge_ppm=noise_window,
		)
		self.applied_phase = (p0, p1)
		self.panel_phase.set_svd_dirty(False)

		max_r = int(self.svd_result["max_rank"])
		self._updating_controls = True
		self.spin_custom_rank.setMaximum(max_r)
		if self.spin_custom_rank.value() > max_r:
			self.spin_custom_rank.setValue(max_r)
		self._updating_controls = False

		self.panel_scree.set_max_rank(max_r)
		self._refresh_rank_labels()
		self.btn_export_fids.setEnabled(True)
		self._update_reconstruction()

	def _on_system_preset_changed(self):
		if self._updating_controls:
			return
		sys_key = self._current_system_key()
		self._refresh_rank_labels()
		self.panel_kinetics.load_preset(sys_key, emit=False)
		self.surface_window.apply_metabolite_preset(sys_key)
		self._apply_factors_preset_ppm(sys_key)
		self._on_selected_peak_changed(self.panel_kinetics.get_selected_peak_index())

		if self.svd_result is not None:
			if self.radio_rank_preset.isChecked():
				self._update_reconstruction()
			else:
				self._update_kinetics_and_spans()

	def _on_rank_option_changed(self):
		if self._updating_controls:
			return
		self.spin_custom_rank.setEnabled(self.radio_rank_custom.isChecked())
		if self.svd_result is not None:
			self._update_reconstruction()

	def _on_lp_option_changed(self):
		if self._updating_controls:
			return
		enabled = self.chk_lp_enable.isChecked()
		self.spin_lp_fwd.setEnabled(enabled)
		self.spin_lp_back.setEnabled(enabled)
		self.spin_lp_order.setEnabled(enabled)
		if self.svd_result is not None:
			self._update_reconstruction()

	def _on_open_3d_window(self):
		self.surface_window.show_and_raise()

	def _update_reconstruction(self):
		if self.svd_result is None or self.spectrum_phased is None or self.pre is None:
			return

		rank_req = self._selected_rank()
		lp_enabled = self.chk_lp_enable.isChecked()
		lp_fwd = self.spin_lp_fwd.value() if lp_enabled else 0
		lp_back = self.spin_lp_back.value() if lp_enabled else 0
		lp_order = self.spin_lp_order.value()

		self.recon_result = reconstruct_svd(
			self.spectrum_phased,
			self.svd_result,
			rank_req,
			lp_forward=lp_fwd,
			lp_backward=lp_back,
			lp_order=lp_order,
			ppm_axis=self.pre["ppm_axis"],
			sw=self.pre["sw"],
			sfo1=self.pre["sfo1"],
			ppm_ref=self.pre["ppm_ref"],
			ppm_shift=self.pre["ppm_shift"],
			causal_pts=self.pre.get("n_causal_pts"),
		)
		r_used = self.recon_result["rank_used"]
		ppm_out = self.recon_result["ppm_axis_out"]
		spec_raw_out = self.recon_result["spectrum_raw_out"]

		ni = self.svd_result["noise_info"]
		mp = self.svd_result["mp_info"]
		lp_note = f"<br>LP: back={lp_back}, fwd=+{lp_fwd} (ord {lp_order})" if (lp_fwd or lp_back) else ""
		self.lbl_rank_summary.setText(
			f"<b>Active rank: {r_used}</b> / {self.svd_result['max_rank']}{lp_note}<br>"
			f"GD rank: {self.svd_result['gd_rank']} (τ={self.svd_result['gd_threshold']:.2e})<br>"
			f"MP edge rank: {self.svd_result['mp_rank']} (σ₊={mp['mp_upper']:.2e})<br>"
			f"MAD edge ({ni['n_edge_pts']} pts): σ_C={ni['sigma_complex']:.2e}"
		)

		self.panel_scree.update_scree(self.svd_result, self.recon_result)
		self.panel_fid.update_data(self.pre, recon_result=self.recon_result, reset_view=False)

		sum_raw = np.sum(spec_raw_out, axis=1).real
		sum_svd = self.recon_result["summed_spectrum_svd"].real
		self.panel_denoised.update_spectra(
			ppm_out,
			sum_raw,
			sum_svd,
			r_used,
			ref_xlim=self.panel_phase.get_xlim(),
			reset_view=False,
		)

		self.panel_heatmap.update_heatmap(
			ppm_out,
			self.pre["time_sec"],
			spec_raw_out,
			self.svd_result,
			self.recon_result,
			reset_view=False,
		)

		self.surface_window.set_data(
			ppm_out,
			self.pre["time_sec"],
			spec_raw_out,
			self.recon_result,
		)

		self.panel_factors.update_factors(self.pre["time_sec"], self.recon_result, ppm_axis=ppm_out)
		self._update_kinetics_and_spans()

		self.statusBar().showMessage(
			f"SVD rank {r_used} complete "
			f"(GD={self.svd_result['gd_rank']}, MP={self.svd_result['mp_rank']}, "
			f"LP back={lp_back}/fwd={lp_fwd}, "
			f"p0={self.applied_phase[0]:.1f}°, p1={self.applied_phase[1]:.1f}°)."
		)

	def _update_kinetics_and_spans(self):
		peaks = self.panel_kinetics.get_peaks()
		sel_idx = self.panel_kinetics.get_selected_peak_index()
		self.panel_denoised.update_peak_spans(peaks, selected_index=sel_idx)

		if self.recon_result is None or self.spectrum_phased is None or self.pre is None:
			return

		if not peaks:
			self.kin_result = None
			self.panel_kinetics.clear_results()
			return

		f_start, f_end = self.panel_kinetics.get_frame_range()
		self.kin_result = compute_peak_kinetics(
			self.recon_result["spectrum_svd"],
			self.recon_result["spectrum_raw_out"],
			self.recon_result["ppm_axis_out"],
			self.pre["time_sec"],
			peaks,
			reference_peak=self.panel_kinetics.get_reference_peak(),
			frame_start=f_start,
			frame_end=f_end,
		)
		self.panel_kinetics.update_kinetics(self.pre["time_sec"], self.kin_result)

	def _on_peaks_changed(self):
		self._update_kinetics_and_spans()

	def _on_selected_peak_changed(self, row_idx):
		self.panel_denoised.set_active_peak_label(self.panel_kinetics.get_selected_peak_name())
		self.panel_denoised.update_peak_spans(
			self.panel_kinetics.get_peaks(),
			selected_index=row_idx,
		)

	def _on_peak_span_drawn(self, ppm_min, ppm_max):
		self.panel_kinetics.update_selected_peak_bounds(ppm_min, ppm_max)

	def _sync_denoised_zoom_from_phase(self):
		x_hi, x_lo = self.panel_phase.get_xlim()
		self.panel_denoised.set_xlim_and_autoscale(x_hi, x_lo)

	def _sync_heatmap_ppm_from_phase(self):
		x_hi, x_lo = self.panel_phase.get_xlim()
		self.panel_heatmap.set_ppm_ylim(x_hi, x_lo)

	def _sync_factors_ppm_from_phase(self):
		x_hi, x_lo = self.panel_phase.get_xlim()
		self.panel_factors.set_ppm_limits(x_hi, x_lo, as_default=False)

	def _sync_surface_ppm_from_phase(self):
		x_hi, x_lo = self.panel_phase.get_xlim()
		self.surface_window.set_ppm_limits(x_hi, x_lo, render_now=True)

	# =========================================================================
	# Exports (Denoised FIDs + Peak Kinetics / AUC CSVs)
	# =========================================================================
	def _on_export_fids(self):
		if self.recon_result is None or self.pre is None:
			return

		default_dir = str(Path(self.params.get("source_path", ".")).parent)
		out_root = QtWidgets.QFileDialog.getExistingDirectory(
			self,
			"Select Output Folder for Denoised FIDs",
			default_dir,
		)
		if not out_root:
			return

		exp_params = self._current_export_params()
		tag = self._export_base_tag(exp_params)
		fmt_idx = self.combo_export_fmt.currentIndex()
		out_root_path = Path(out_root)

		if fmt_idx in (0, 1):
			dtype = "float64" if fmt_idx == 0 else "int32"
			dir_2d = write_bruker_dataset(
				self.recon_result["fid_svd"],
				out_root_path / f"{tag}_denoised_2d",
				exp_params,
				dtype=dtype,
			)
			dir_sum = write_bruker_dataset(
				self.recon_result["summed_fid_svd"],
				out_root_path / f"{tag}_summed_1d",
				exp_params,
				dtype=dtype,
			)
			msg = f"Exported Bruker datasets ({dtype}):\n• {dir_2d}\n• {dir_sum}"
		else:
			f_2d = write_simpson_fid(
				self.recon_result["fid_svd"],
				out_root_path / f"{tag}_denoised_2d.fid",
				exp_params,
			)
			f_sum = write_simpson_fid(
				self.recon_result["summed_fid_svd"],
				out_root_path / f"{tag}_summed_1d.fid",
				exp_params,
			)
			msg = f"Exported SIMPSON ASCII FIDs:\n• {f_2d}\n• {f_sum}"

		QtWidgets.QMessageBox.information(self, "FID Export Complete", msg)
		self.statusBar().showMessage(f"Exported denoised FIDs to {out_root_path}")

	def _on_export_kinetics_csv(self):
		if self.kin_result is None or self.pre is None or self.recon_result is None:
			return

		default_dir = str(Path(self.params.get("source_path", ".")).parent)
		out_root = QtWidgets.QFileDialog.getExistingDirectory(
			self,
			"Select Output Folder for Kinetics & AUC CSVs",
			default_dir,
		)
		if not out_root:
			return

		exp_params = self._current_export_params()
		tag = self._export_base_tag(exp_params)
		out_root_path = Path(out_root)

		f_start = self.kin_result["frame_start"]
		t_delay = float(self.pre["time_sec"][f_start - 1])

		combined_traces = {
			"time_rel_sec": self.pre["time_sec"] - t_delay,
		}
		for pk in self.panel_kinetics.get_peaks():
			name = pk["name"]
			combined_traces[f"{name}_denoised"] = self.kin_result["traces_denoised"][name]
			combined_traces[f"{name}_raw"] = self.kin_result["traces_raw"][name]

		kin_path = write_kinetics_csv(
			out_root_path / f"{tag}_kinetics.csv",
			self.pre["frame_indices"],
			self.pre["time_sec"],
			combined_traces,
		)
		auc_path = write_auc_csv(
			out_root_path / f"{tag}_auc_summary.csv",
			self.kin_result["auc_rows"],
			params=exp_params,
		)

		QtWidgets.QMessageBox.information(
			self,
			"CSV Export Complete",
			f"Exported kinetics and AUC tables:\n• {kin_path}\n• {auc_path}",
		)
		self.statusBar().showMessage(f"Exported CSVs to {out_root_path}")

# =============================================================================
# Spyder-safe launcher (closes prior window cleanly on re-runs)
# =============================================================================
_ACTIVE_WINDOW = None

def launch_gui(initial_path=None):
	"""Launch the GUI safely from Spyder, IPython, or standalone Python."""
	global _ACTIVE_WINDOW
	if _ACTIVE_WINDOW is not None:
		_ACTIVE_WINDOW.close()

	app = QtWidgets.QApplication.instance()
	owns_app = app is None
	if owns_app:
		app = QtWidgets.QApplication(sys.argv)

	win = HPNMRMainWindow(initial_path=initial_path)
	win.show()
	_ACTIVE_WINDOW = win

	if owns_app:
		exec_fn = getattr(app, "exec", None) or app.exec_
		exec_fn()
	return win

if AUTO_LAUNCH_GUI:
	win = launch_gui(initial_path=DEFAULT_STARTUP_PATH or None)
