# SP_HP_processing.py
# Core signal-processing, complex SVD / Marchenko-Pastur / Gavish-Donoho
# denoising, stabilized Forward/Backward Linear Prediction on SVD basis FIDs,
# and peak kinetics / AUC engine for hyperpolarized 13C MRS.

from copy import deepcopy
import warnings
import numpy as np

# =============================================================================
# User defaults and metabolite system presets
# =============================================================================
DEFAULT_TEST_PATH = ""		# Paste path to fid_proc64 to test end-to-end in Spyder
RUN_SELF_TEST = False		# Set True to run headless verification on DEFAULT_TEST_PATH

PEAK_COLOR_CYCLE = [
	"#1f77b4",
	"#d62728",
	"#2ca02c",
	"#9467bd",
	"#ff7f0e",
	"#17becf",
	"#e377c2",
	"#8c564b",
	"#bcbd22",
	"#7f7f7f",
]

SYSTEM_PRESETS = {
	"pyruvate": {
		"label": "Pyruvate",
		"default_rank": 5,
		"reference_peak": "Pyruvate",
		"surface3d": {
			"elev": 28.0,
			"azim": -124.0,
			"ppm_min": 158.0,
			"ppm_max": 186.0,
		},
		"peaks": [
			{"name": "Lactate",          "ppm_min": 182.0, "ppm_max": 184.5, "color": "#d62728"},
			{"name": "Pyruvate Hydrate", "ppm_min": 178.0, "ppm_max": 180.5, "color": "#9467bd"},
			{"name": "Alanine",          "ppm_min": 175.3, "ppm_max": 177.8, "color": "#2ca02c"},
			{"name": "Pyruvate",         "ppm_min": 169.5, "ppm_max": 172.5, "color": "#1f77b4"},
			{"name": "Bicarbonate",      "ppm_min": 159.5, "ppm_max": 162.5, "color": "#ff7f0e"},
		],
	},
	"fumarate": {
		"label": "Fumarate",
		"default_rank": 2,
		"reference_peak": "Fumarate",
		"surface3d": {
			"elev": 28.0,
			"azim": -124.0,
			"ppm_min": 165.0,
			"ppm_max": 185.0,
		},
		"peaks": [
			{"name": "Malate",   "ppm_min": 179.5, "ppm_max": 182.8, "color": "#d62728"},
			{"name": "Fumarate", "ppm_min": 173.8, "ppm_max": 176.8, "color": "#1f77b4"},
		],
	},
}

def get_system_preset(name):
	"""Return a deep copy of a named system preset ('pyruvate' or 'fumarate')."""
	key = str(name).strip().lower()
	if key not in SYSTEM_PRESETS:
		raise ValueError(f"Unknown preset {name!r}; expected one of {list(SYSTEM_PRESETS)}.")
	return deepcopy(SYSTEM_PRESETS[key])

def default_noise_edge_ppm(ppm_axis):
	"""Pick a default noise-estimation window 5% to 20% inside the downfield edge."""
	ppm_min = float(np.min(ppm_axis))
	ppm_max = float(np.max(ppm_axis))
	span = ppm_max - ppm_min
	hi = ppm_max - 0.05 * span
	lo = ppm_max - 0.20 * span
	return (round(lo, 2), round(hi, 2))

def make_ppm_axis(n_pts, sw, sfo1, ppm_ref, ppm_shift=0.0):
	"""Build FFT-shifted chemical-shift axis matching MATLAB fftshift convention."""
	n = int(n_pts)
	hz_axis = (np.arange(n, dtype=np.float64) - (n // 2)) * (float(sw) / n)
	return hz_axis / float(sfo1) + float(ppm_ref) + float(ppm_shift)

# =============================================================================
# Pre-processing (group delay, averaging, LB, truncation, FFT)
# =============================================================================
def _circular_fractional_shift(fids_2d, grp_delay):
	"""Shift a 2D FID matrix left by a (possibly fractional) Bruker GRPDLY via FFT phase ramp."""
	n_pts = fids_2d.shape[0]
	if grp_delay == 0.0:
		return fids_2d.copy()
	freqs = np.fft.fftfreq(n_pts)  # [-0.5, 0.5), continuous across DC
	phase_ramp = np.exp(1j * 2.0 * np.pi * freqs * float(grp_delay))[:, np.newaxis]
	return np.fft.ifft(np.fft.fft(fids_2d, axis=0) * phase_ramp, axis=0)


def preprocess_fids(
	fid_matrix,
	grp_delay=77.0,
	fidN=1,
	lb=1.0,
	ft_trunc=None,
	sw=5000.0,
	sfo1=32.098111,
	ppm_ref=179.0,
	ppm_shift=0.0,
	tr_sec=1.0,
	grp_delay_mode="circular",
):
	"""Apply Bruker group-delay removal, block averaging, exponential LB, truncation, and FFT."""
	fids = np.asarray(fid_matrix, dtype=np.complex128)
	if fids.ndim == 1:
		fids = fids[:, np.newaxis]
	if fids.ndim != 2:
		raise ValueError(f"fid_matrix must be 2D (ft_pts, n_fids), got shape {fids.shape}.")

	ft_pts, n_raw_fids = fids.shape
	grp_delay = float(grp_delay)
	grp_delay_mode = str(grp_delay_mode).strip().lower()
	if grp_delay_mode not in ("circular", "hard"):
		raise ValueError(f"grp_delay_mode must be 'circular' or 'hard', got {grp_delay_mode!r}.")
	fidN = int(fidN)
	lb = float(lb)
	ft_trunc = ft_pts if ft_trunc is None else int(ft_trunc)
	sw = float(sw)
	sfo1 = float(sfo1)
	ppm_ref = float(ppm_ref)
	ppm_shift = float(ppm_shift)
	tr_sec = float(tr_sec)

	if ft_pts < 2:
		raise ValueError("ft_pts must be at least 2.")
	if ft_trunc < 2 or ft_trunc > ft_pts:
		raise ValueError(f"ft_trunc ({ft_trunc}) must be between 2 and ft_pts ({ft_pts}).")
	if fidN < 1:
		raise ValueError("fidN must be a positive integer.")
	if grp_delay < 0.0 or grp_delay >= ft_pts:
		raise ValueError(f"grp_delay ({grp_delay}) must be between 0 and ft_pts - 1 ({ft_pts - 1}).")
	if sw <= 0 or sfo1 <= 0:
		raise ValueError("sw (Hz) and sfo1 (MHz) must be positive.")

	# 1. Average every fidN raw FIDs (linear, commutes with shift and LB)
	n_averaged = n_raw_fids // fidN
	if n_averaged < 1:
		raise ValueError(f"Only {n_raw_fids} raw FIDs available; cannot average fidN={fidN}.")

	n_used = n_averaged * fidN
	n_discarded = n_raw_fids - n_used
	if n_discarded > 0:
		warnings.warn(
			f"Discarding {n_discarded} trailing raw FID(s) that do not complete a fidN={fidN} block.",
			stacklevel=2,
		)

	if fidN == 1:
		fid_raw_ave = fids[:, :n_used]
	else:
		fid_raw_ave = np.mean(
			fids[:, :n_used].reshape((ft_pts, fidN, n_averaged), order="F"), axis=1
		)

	# 2 & 3. Group-delay removal + Exponential/Lorentzian line broadening
	idx_full = np.arange(ft_pts, dtype=np.float64)
	if grp_delay_mode == "circular":
		# Bruker circular / fractional GRPDLY removal:
		# Apply LB at post-delay time max(0, n - grp_delay)/sw BEFORE circular shift
		# so the symmetric FIR pre-echo (n < grp_delay) stays unattenuated and wraps cleanly.
		fid_ave = _circular_fractional_shift(fid_raw_ave, grp_delay)
		if lb > 0.0:
			t_eff = np.maximum(0.0, idx_full - grp_delay) / sw
			lb_window = np.exp(-np.pi * lb * t_eff)[:, np.newaxis]
			fid_lb = _circular_fractional_shift(fid_raw_ave * lb_window, grp_delay)
		else:
			fid_lb = fid_ave.copy()
		n_causal_pts = max(2, min(ft_trunc, ft_pts - int(np.ceil(grp_delay))))
	else:
		# Legacy integer hard left-shift (discards pre-echo, zero-fills tail)
		gd_int = int(round(grp_delay))
		if gd_int <= 0:
			fid_ave = fid_raw_ave.copy()
		else:
			fid_ave = np.zeros_like(fid_raw_ave)
			n_valid = ft_pts - gd_int
			fid_ave[:n_valid, :] = fid_raw_ave[gd_int:, :]

		t_sec_full = idx_full / sw
		if lb > 0.0:
			lb_window = np.exp(-np.pi * lb * t_sec_full)[:, np.newaxis]
			fid_lb = fid_ave * lb_window
		else:
			fid_lb = fid_ave.copy()
		n_causal_pts = max(2, min(ft_trunc, ft_pts - gd_int))

	# 4. Truncate FIDs
	fid_input = fid_lb[:ft_trunc, :]

	# 5. Frequency / ppm axis
	hz_axis = (np.arange(ft_trunc, dtype=np.float64) - (ft_trunc // 2)) * (sw / ft_trunc)
	ppm_axis = hz_axis / sfo1 + ppm_ref + ppm_shift

	# 6. FFT to unphased spectra + summed FID/spectrum
	spectrum_input = np.fft.fftshift(np.fft.fft(fid_input, axis=0), axes=0)
	summed_fid = np.sum(fid_input, axis=1)
	summed_spectrum = np.sum(spectrum_input, axis=1)

	frame_indices = np.arange(1, n_averaged + 1, dtype=np.int64)
	dt_frame = tr_sec * fidN
	time_sec = (frame_indices - 1) * dt_frame

	return {
		"fid_raw_ave": fid_raw_ave,
		"fid_ave": fid_ave,
		"fid_input": fid_input,
		"spectrum_input": spectrum_input,
		"summed_fid": summed_fid,
		"summed_spectrum": summed_spectrum,
		"hz_axis": hz_axis,
		"ppm_axis": ppm_axis,
		"frame_indices": frame_indices,
		"time_sec": time_sec,
		"dt_frame": dt_frame,
		"sw": sw,
		"sfo1": sfo1,
		"ppm_ref": ppm_ref,
		"ppm_shift": ppm_shift,
		"grp_delay": grp_delay,
		"grp_delay_mode": grp_delay_mode,
		"n_causal_pts": n_causal_pts,
		"ft_trunc": ft_trunc,
		"n_discarded_fids": n_discarded,
	}

# =============================================================================
# Phasing (p0 / p1)
# =============================================================================
def make_phase_correction(n_pts, p0_deg, p1_deg):
	"""Build complex frequency-domain phase correction vector for an fftshifted spectrum."""
	freq_frac = np.linspace(-0.5, 0.5, int(n_pts), dtype=np.float64)
	phase_rad = np.deg2rad(float(p0_deg)) + np.deg2rad(float(p1_deg)) * freq_frac
	return np.exp(1j * phase_rad)

def apply_phase(spectrum, p0_deg, p1_deg):
	"""Apply p0/p1 phase correction to a 1D spectrum or 2D (n_pts, n_frames) matrix."""
	spec = np.asarray(spectrum, dtype=np.complex128)
	corr = make_phase_correction(spec.shape[0], p0_deg, p1_deg)
	if spec.ndim == 1:
		return spec * corr
	if spec.ndim == 2:
		return spec * corr[:, np.newaxis]
	raise ValueError(f"Expected 1D or 2D spectrum, got shape {spec.shape}.")

# =============================================================================
# Stabilized Forward & Backward Linear Prediction (AR with pole stabilization)
# =============================================================================
def _fit_ar_coefficients(series, order, reg_scale=1e-7):
	"""Fit complex AR(p) coefficients y[n] = sum_{k=1..p} a_k y[n-k] via ridge LS."""
	y = np.asarray(series, dtype=np.complex128)
	n = len(y)
	p = max(1, min(int(order), (n - 1) // 2))
	if n <= p + 1:
		return np.zeros(p, dtype=np.complex128)

	# Design matrix X[i, k] = y[i + p - 1 - k] predicting target[i] = y[i + p]
	n_rows = n - p
	X = np.empty((n_rows, p), dtype=np.complex128)
	for k in range(p):
		X[:, k] = y[p - 1 - k : n - 1 - k]
	target = y[p:]

	gram = X.conj().T @ X
	rhs = X.conj().T @ target
	diag_scale = float(np.real(np.trace(gram))) / p
	if diag_scale <= 0.0 or not np.isfinite(diag_scale):
		return np.zeros(p, dtype=np.complex128)

	gram.flat[:: p + 1] += reg_scale * diag_scale
	try:
		coeffs = np.linalg.solve(gram, rhs)
	except np.linalg.LinAlgError:
		coeffs, _, _, _ = np.linalg.lstsq(X, target, rcond=None)
	return coeffs

def _stabilize_ar_coeffs(coeffs, max_radius, reflect_outside=True):
	"""Stabilize AR polynomial roots so extrapolation never diverges."""
	if len(coeffs) == 0 or not np.any(np.abs(coeffs) > 0):
		return coeffs

	poly = np.concatenate(([1.0 + 0.0j], -coeffs))
	roots = np.roots(poly)
	if roots.size == 0:
		return coeffs

	mags = np.abs(roots)
	unstable = mags > max_radius
	if np.any(unstable):
		if reflect_outside:
			# Reflect outside roots inside the unit circle while preserving frequency angle
			roots[unstable] = (max_radius * max_radius) / np.conj(roots[unstable])
		else:
			# Clamp excessive growth radius for backward LP of decaying signals
			roots[unstable] = max_radius * (roots[unstable] / mags[unstable])

	stable_poly = np.poly(roots)
	return -stable_poly[1:]

def linear_predict_fid(
	fid_1d,
	n_forward=0,
	n_backward=0,
	order=16,
	fit_points=512,
):
	"""
	Apply stabilized Backward LP (replacing first n_backward points) and/or
	Forward LP (extending the tail by n_forward points) to a 1D complex FID.
	"""
	y = np.asarray(fid_1d, dtype=np.complex128).copy()
	n_orig = len(y)
	n_back = max(0, min(int(n_backward), max(0, n_orig - 8)))
	n_fwd = max(0, int(n_forward))

	if n_back == 0 and n_fwd == 0:
		return y

	if float(np.max(np.abs(y))) == 0.0:
		return np.zeros(n_orig + n_fwd, dtype=np.complex128)

	# 1. Backward LP: predict y[:n_back] from the clean initial segment
	if n_back > 0:
		seg_end = min(n_orig, n_back + max(int(fit_points), 4 * int(order)))
		clean_rev = y[n_back:seg_end][::-1]
		p_back = max(1, min(int(order), len(clean_rev) // 3))
		b_coeffs = _fit_ar_coefficients(clean_rev, p_back)
		# Allow gentle backward growth (decays forward in time) while preventing blow-up
		b_stable = _stabilize_ar_coeffs(b_coeffs, max_radius=1.10, reflect_outside=False)

		buf = np.empty(len(clean_rev) + n_back, dtype=np.complex128)
		buf[: len(clean_rev)] = clean_rev
		p_eff = len(b_stable)
		for m in range(n_back):
			idx = len(clean_rev) + m
			buf[idx] = np.dot(b_stable, buf[idx - p_eff : idx][::-1])
		y[:n_back] = buf[len(clean_rev) :][::-1]

	# 2. Forward LP: extend tail by n_fwd points using poles reflected inside |z| < 1
	if n_fwd > 0:
		# Fit on the highest-SNR portion of the FID (tail if long, full FID if short)
		fit_len = min(n_orig, max(int(fit_points), 4 * int(order)))
		fit_seg = y[:fit_len]
		p_fwd = max(1, min(int(order), len(fit_seg) // 3))
		a_coeffs = _fit_ar_coefficients(fit_seg, p_fwd)
		a_stable = _stabilize_ar_coeffs(a_coeffs, max_radius=0.9995, reflect_outside=True)

		out = np.empty(n_orig + n_fwd, dtype=np.complex128)
		out[:n_orig] = y
		p_eff = len(a_stable)
		for m in range(n_fwd):
			idx = n_orig + m
			out[idx] = np.dot(a_stable, out[idx - p_eff : idx][::-1])
		return out

	return y

# =============================================================================
# Noise MAD, Marchenko-Pastur, Gavish-Donoho, Complex SVD
# =============================================================================
def estimate_edge_noise_mad(spectrum_matrix, ppm_axis, noise_edge_ppm=None):
	"""Robustly estimate spectral noise floor via MAD over a ppm edge interval."""
	if noise_edge_ppm is None:
		noise_edge_ppm = default_noise_edge_ppm(ppm_axis)

	lo = min(float(noise_edge_ppm[0]), float(noise_edge_ppm[1]))
	hi = max(float(noise_edge_ppm[0]), float(noise_edge_ppm[1]))
	edge_mask = (ppm_axis >= lo) & (ppm_axis <= hi)
	n_edge_pts = int(np.count_nonzero(edge_mask))

	if n_edge_pts < 4:
		raise ValueError(
			f"Noise edge window [{lo:.2f}, {hi:.2f}] ppm contains only {n_edge_pts} points "
			f"(spectrum spans [{np.min(ppm_axis):.2f}, {np.max(ppm_axis):.2f}] ppm)."
		)

	noise_block = spectrum_matrix[edge_mask, :]
	pooled = np.concatenate([noise_block.real.ravel(), noise_block.imag.ravel()])
	med = float(np.median(pooled))
	mad = float(np.median(np.abs(pooled - med)))
	sigma_real = 1.4826 * mad
	sigma_complex = float(np.sqrt(2.0) * sigma_real)

	return {
		"sigma_real": sigma_real,
		"sigma_complex": sigma_complex,
		"mad": mad,
		"noise_edge_ppm": (lo, hi),
		"n_edge_pts": n_edge_pts,
	}

def gavish_donoho_omega_known_sigma(beta):
	"""Optimal hard-threshold coefficient lambda*(beta) for known noise sigma."""
	b = float(beta)
	if b <= 0.0 or b > 1.0:
		raise ValueError(f"Aspect ratio beta must lie in (0, 1], got {b}.")
	term = 2.0 * (b + 1.0) + (8.0 * b) / ((b + 1.0) + np.sqrt(b * b + 14.0 * b + 1.0))
	return float(np.sqrt(term))

def marchenko_pastur_bulk_curve(m_rows, n_cols, sigma_complex):
	"""Compute theoretical Marchenko-Pastur bulk bounds and expected singular-value curve."""
	big_m = float(max(m_rows, n_cols))
	small_n = int(min(m_rows, n_cols))
	beta = small_n / big_m

	lam_minus = (1.0 - np.sqrt(beta)) ** 2
	lam_plus = (1.0 + np.sqrt(beta)) ** 2

	mp_lower = sigma_complex * np.sqrt(big_m * lam_minus)
	mp_upper = sigma_complex * np.sqrt(big_m * lam_plus)

	if sigma_complex > 0 and lam_plus > lam_minus:
		grid = np.linspace(lam_minus, lam_plus, 4000)
		interior = np.maximum((lam_plus - grid) * (grid - lam_minus), 0.0)
		with np.errstate(divide="ignore", invalid="ignore"):
			pdf = np.where(grid > 0, np.sqrt(interior) / (2.0 * np.pi * beta * grid), 0.0)
		cdf = np.cumsum(pdf)
		if cdf[-1] > 0:
			cdf = cdf / cdf[-1]
			probs = (small_n - np.arange(small_n) - 0.5) / small_n
			lam_expected = np.interp(probs, cdf, grid)
			sv_expected = sigma_complex * np.sqrt(big_m * lam_expected)
		else:
			sv_expected = np.full(small_n, mp_upper, dtype=np.float64)
	else:
		sv_expected = np.zeros(small_n, dtype=np.float64)

	return {
		"beta": beta,
		"big_m": int(big_m),
		"small_n": small_n,
		"mp_lower": float(mp_lower),
		"mp_upper": float(mp_upper),
		"mp_expected_sv": sv_expected,
	}

def run_svd_analysis(
	spectrum_phased,
	ppm_axis,
	noise_edge_ppm=None,
	mask_ppm=None,
):
	"""Run complex thin SVD on phased spectra with MAD edge noise and MP/GD diagnostics."""
	spec = np.asarray(spectrum_phased, dtype=np.complex128)
	n_pts, n_frames = spec.shape
	if n_frames < 2:
		raise ValueError("SVD requires at least 2 averaged FID frames.")

	if mask_ppm is not None:
		m_lo = min(float(mask_ppm[0]), float(mask_ppm[1]))
		m_hi = max(float(mask_ppm[0]), float(mask_ppm[1]))
		excluded_mask = (ppm_axis >= m_lo) & (ppm_axis <= m_hi)
	else:
		excluded_mask = np.zeros(n_pts, dtype=bool)

	fit_mask = ~excluded_mask
	n_fit_rows = int(np.count_nonzero(fit_mask))
	if n_fit_rows < 2:
		raise ValueError("SVD mask leaves fewer than 2 spectral points for fitting.")

	spectrum_fit = spec[fit_mask, :]
	U_fit, S, Vh = np.linalg.svd(spectrum_fit, full_matrices=False)
	V = Vh.conj().T

	noise_info = estimate_edge_noise_mad(spec, ppm_axis, noise_edge_ppm=noise_edge_ppm)
	sigma_c = noise_info["sigma_complex"]

	mp_info = marchenko_pastur_bulk_curve(n_fit_rows, n_frames, sigma_c)
	gd_coeff = gavish_donoho_omega_known_sigma(mp_info["beta"])
	gd_threshold = gd_coeff * np.sqrt(mp_info["big_m"]) * sigma_c

	max_rank = min(n_fit_rows, n_frames)
	gd_rank = max(1, min(int(np.count_nonzero(S > gd_threshold)), max_rank))
	mp_rank = max(1, min(int(np.count_nonzero(S > mp_info["mp_upper"])), max_rank))

	return {
		"U_fit": U_fit,
		"S": S,
		"Vh": Vh,
		"V": V,
		"max_rank": max_rank,
		"excluded_mask": excluded_mask,
		"fit_mask": fit_mask,
		"noise_info": noise_info,
		"mp_info": mp_info,
		"gd_coeff": gd_coeff,
		"gd_threshold": float(gd_threshold),
		"gd_rank": gd_rank,
		"mp_rank": mp_rank,
	}

def reconstruct_svd(
	spectrum_phased,
	svd_result,
	rank,
	preserve_masked=True,
	lp_forward=0,
	lp_backward=0,
	lp_order=16,
	ppm_axis=None,
	sw=None,
	sfo1=None,
	ppm_ref=None,
	ppm_shift=0.0,
	causal_pts=None,
):
	"""
	Reconstruct low-rank denoised spectra and FIDs for a chosen rank, with
	optional Forward/Backward Linear Prediction applied to the r high-SNR
	SVD basis FIDs.
	"""
	spec = np.asarray(spectrum_phased, dtype=np.complex128)
	n_pts, n_frames = spec.shape
	max_rank = int(svd_result["max_rank"])
	rank_use = max(1, min(int(rank), max_rank))

	V_r = svd_result["V"][:, :rank_use]
	Vh_r = svd_result["Vh"][:rank_use, :]

	spectral_loadings = spec @ V_r
	n_fwd = max(0, int(lp_forward))
	n_back = max(0, int(lp_backward))

	if n_fwd == 0 and n_back == 0:
		spectrum_lowrank = spectral_loadings @ Vh_r
		spectrum_svd = spectrum_lowrank.copy()
		excluded_mask = svd_result["excluded_mask"]
		if preserve_masked and np.any(excluded_mask):
			spectrum_svd[excluded_mask, :] = spec[excluded_mask, :]

		fid_svd = np.fft.ifft(np.fft.ifftshift(spectrum_svd, axes=0), axis=0)
		spectrum_raw_out = spec
		ppm_axis_out = ppm_axis
		spectral_loadings_out = spectral_loadings
	else:
		# Apply LP to the r high-SNR temporal basis FIDs, then recombine
		basis_fids = np.fft.ifft(np.fft.ifftshift(spectral_loadings, axes=0), axis=0)
		n_out = n_pts + n_fwd

		# When circular GRPDLY wrapped the FIR pre-echo into the last ~grpdly pts,
		# trim to the causal FID end before Forward LP so LP never fits the pre-echo.
		use_causal = (
			n_fwd > 0
			and causal_pts is not None
			and 4 < int(causal_pts) < n_pts
		)
		fit_len = int(causal_pts) if use_causal else n_pts
		fwd_steps = n_out - fit_len

		basis_fids_lp = np.empty((n_out, rank_use), dtype=np.complex128)
		for k in range(rank_use):
			basis_fids_lp[:, k] = linear_predict_fid(
				basis_fids[:fit_len, k],
				n_forward=fwd_steps,
				n_backward=n_back,
				order=lp_order,
			)

		fid_svd = basis_fids_lp @ Vh_r
		spectral_loadings_out = np.fft.fftshift(np.fft.fft(basis_fids_lp, axis=0), axes=0)
		spectrum_lowrank = np.fft.fftshift(np.fft.fft(fid_svd, axis=0), axes=0)
		spectrum_svd = spectrum_lowrank.copy()

		if n_fwd > 0:
			# Zero-fill raw phased FIDs to n_out so Raw and LP-Denoised share one ppm grid
			fid_raw_phased = np.fft.ifft(np.fft.ifftshift(spec, axes=0), axis=0)
			fid_raw_zf = np.zeros((n_out, n_frames), dtype=np.complex128)
			if use_causal:
				# Preserve wrapped pre-echo at the end of the zero-filled buffer
				n_tail = n_pts - fit_len
				fid_raw_zf[:fit_len, :] = fid_raw_phased[:fit_len, :]
				fid_raw_zf[n_out - n_tail :, :] = fid_raw_phased[fit_len:, :]
			else:
				fid_raw_zf[:n_pts, :] = fid_raw_phased
			spectrum_raw_out = np.fft.fftshift(np.fft.fft(fid_raw_zf, axis=0), axes=0)

			if sw is not None and sfo1 is not None and ppm_ref is not None:
				ppm_axis_out = make_ppm_axis(n_out, sw, sfo1, ppm_ref, ppm_shift)
			elif ppm_axis is not None:
				ppm_axis_out = np.linspace(float(ppm_axis[0]), float(ppm_axis[-1]), n_out)
			else:
				ppm_axis_out = None
		else:
			spectrum_raw_out = spec
			ppm_axis_out = ppm_axis
			excluded_mask = svd_result["excluded_mask"]
			if preserve_masked and np.any(excluded_mask):
				spectrum_svd[excluded_mask, :] = spec[excluded_mask, :]

	residual = spectrum_raw_out - spectrum_svd

	return {
		"rank_used": rank_use,
		"lp_forward": n_fwd,
		"lp_backward": n_back,
		"lp_order": int(lp_order),
		"ppm_axis_out": ppm_axis_out,
		"spectrum_raw_out": spectrum_raw_out,
		"spectrum_svd": spectrum_svd,
		"spectrum_lowrank": spectrum_lowrank,
		"spectral_loadings": spectral_loadings_out,
		"temporal_factors": V_r,
		"residual": residual,
		"fid_svd": fid_svd,
		"summed_spectrum_svd": np.sum(spectrum_svd, axis=1),
		"summed_fid_svd": np.sum(fid_svd, axis=1),
	}

# =============================================================================
# Peak Kinetics Integration & AUC Ratios
# =============================================================================
def compute_peak_kinetics(
	spectrum_svd,
	spectrum_raw,
	ppm_axis,
	time_sec,
	peaks,
	reference_peak=None,
	frame_start=1,
	frame_end=None,
):
	"""Integrate real denoised and raw spectra across peak windows and compute AUC ratios."""
	n_frames = spectrum_svd.shape[1]
	if n_frames == 0:
		raise ValueError("Cannot compute kinetics on an empty spectrum array.")

	f_start = max(1, min(int(frame_start), n_frames))
	f_end = n_frames if frame_end is None else max(f_start, min(int(frame_end), n_frames))
	sl = slice(f_start - 1, f_end)

	dppm = abs(float(ppm_axis[1] - ppm_axis[0])) if len(ppm_axis) > 1 else 1.0
	dt = float(time_sec[1] - time_sec[0]) if len(time_sec) > 1 else 1.0

	traces_denoised = {}
	traces_raw = {}
	auc_denoised_map = {}
	auc_raw_map = {}

	real_svd = np.real(spectrum_svd)
	real_raw = np.real(spectrum_raw)

	for pk in peaks:
		name = str(pk["name"])
		lo = min(float(pk["ppm_min"]), float(pk["ppm_max"]))
		hi = max(float(pk["ppm_min"]), float(pk["ppm_max"]))
		mask = (ppm_axis >= lo) & (ppm_axis <= hi)

		if np.any(mask):
			tr_den = np.sum(real_svd[mask, :], axis=0) * dppm
			tr_raw = np.sum(real_raw[mask, :], axis=0) * dppm
		else:
			tr_den = np.zeros(n_frames, dtype=np.float64)
			tr_raw = np.zeros(n_frames, dtype=np.float64)

		traces_denoised[name] = tr_den
		traces_raw[name] = tr_raw
		auc_denoised_map[name] = float(np.sum(tr_den[sl]) * dt)
		auc_raw_map[name] = float(np.sum(tr_raw[sl]) * dt)

	peak_names = [str(pk["name"]) for pk in peaks]
	if reference_peak not in peak_names:
		reference_peak = peak_names[0] if peak_names else ""

	ref_den = auc_denoised_map.get(reference_peak, np.nan)
	ref_raw = auc_raw_map.get(reference_peak, np.nan)

	auc_rows = []
	for pk in peaks:
		name = str(pk["name"])
		lo = min(float(pk["ppm_min"]), float(pk["ppm_max"]))
		hi = max(float(pk["ppm_min"]), float(pk["ppm_max"]))
		a_den = auc_denoised_map[name]
		a_raw = auc_raw_map[name]

		ratio_den = (a_den / ref_den) if (np.isfinite(ref_den) and abs(ref_den) > 0) else np.nan
		ratio_raw = (a_raw / ref_raw) if (np.isfinite(ref_raw) and abs(ref_raw) > 0) else np.nan

		auc_rows.append(
			{
				"peak": name,
				"ppm_min": lo,
				"ppm_max": hi,
				"frame_start": f_start,
				"frame_end": f_end,
				"auc_denoised": a_den,
				"auc_raw": a_raw,
				"reference_peak": reference_peak,
				"ratio_denoised": float(ratio_den),
				"ratio_raw": float(ratio_raw),
			}
		)

	return {
		"traces_denoised": traces_denoised,
		"traces_raw": traces_raw,
		"auc_rows": auc_rows,
		"reference_peak": reference_peak,
		"frame_start": f_start,
		"frame_end": f_end,
	}

# =============================================================================
# Quick Spyder self-test
# =============================================================================
if RUN_SELF_TEST and DEFAULT_TEST_PATH:
	from bruker_io import read_bruker_fids

	raw_fids, meta, _ = read_bruker_fids(DEFAULT_TEST_PATH)
	pre = preprocess_fids(
		raw_fids,
		grp_delay=meta["grp_delay"],
		fidN=meta["fidN"],
		lb=meta["lb"],
		ft_trunc=meta["ft_trunc"],
		sw=meta["sw"],
		sfo1=meta["sfo1"],
		ppm_ref=meta["ppm_ref"],
		ppm_shift=meta["ppm_shift"],
		tr_sec=meta["tr_sec"],
	)
	spec_phased = apply_phase(pre["spectrum_input"], meta["initial_p0"], meta["initial_p1"])
	svd_res = run_svd_analysis(spec_phased, pre["ppm_axis"])
	recon_lp = reconstruct_svd(
		spec_phased,
		svd_res,
		svd_res["gd_rank"],
		lp_forward=512,
		lp_backward=0,
		lp_order=16,
		ppm_axis=pre["ppm_axis"],
		sw=pre["sw"],
		sfo1=pre["sfo1"],
		ppm_ref=pre["ppm_ref"],
		ppm_shift=pre["ppm_shift"],
	)
	print(f"SVD+LP test: fid_svd shape={recon_lp['fid_svd'].shape}, finite={np.all(np.isfinite(recon_lp['fid_svd']))}")
