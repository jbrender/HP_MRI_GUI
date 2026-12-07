# SP-HP-MRS: Hyperpolarized ¹³C MRS Denoising & Kinetics

A lightweight Python desktop GUI for processing, SVD denoising, and kinetic quantification of non-localized dynamic hyperpolarized ¹³C magnetic resonance spectroscopy (MRS) datasets (e.g., hyperpolarized `[1-¹³C]`pyruvate and `[1,4-¹³C₂]`fumarate).

Built with pure `NumPy`, `Matplotlib`, and `PyQt5`/`PySide6`/`PyQt6` (no `SciPy` dependency).

## Key Features

* **Bruker ParaVision / TopSpin Loader:** Reads `fid_proc64` / `fid_proc.64`, `ser`, `fid`, and `rawdata.job0` (automatically redirecting `2dseq` selections to sibling `fid_proc64`) and walks the study directory (`subject`, `acqp`, `acqus`, `method`, `visu_pars`, `reco`, `meth_reco`, `procs`) to auto-populate acquisition parameters and study metadata.
* **Live Pre-Processing:** Real-time Bruker digital-filter group-delay removal (both TopSpin-style circular/fractional FFT phase ramp and integer hard left-shift), block averaging (`fidN`), exponential line broadening (`lb`), and FID truncation (`ft_trunc`).
* **Interactive Phasing & Complex SVD Denoising:** Zoom-preserving `p0`/`p1` phasing on the summed spectrum, followed by complex thin SVD with MAD edge-region noise estimation, Marchenko–Pastur bulk curve/upper edge diagnostics, and Gavish–Donoho optimal hard-threshold rank selection alongside metabolite presets and custom ranks.
* **SVD-Basis Linear Prediction:** Optional stabilized Forward and Backward AR linear prediction applied directly to the retained high-SNR SVD basis FIDs to suppress truncation ringing or repair distorted initial points.
* **Metabolite Presets, Kinetics & AUC Ratios:** Built-in **Pyruvate** (Lactate, Pyruvate Hydrate, Alanine, Pyruvate, Bicarbonate; preset rank 5) and **Fumarate** (Malate, Fumarate; preset rank 2) presets with an editable peak table (`+ Add` / `- Remove`), draggable spectral integration spans, configurable bolus delay frame (default `32`), and live denoised vs. raw AUC ratios.
* **Diagnostics & Standalone 3D Surface Window:** Includes an FID inspector, dynamic 2D heatmap (`Symlog`/linear), paired SVD spectral loadings ($U_k$) and temporal factors ($V_k$), and a separate resizable 3D surface window with metabolite angle/ppm presets, elevation/azimuth sliders + text boxes, and Z-axis clipping/hide controls.
* **Mnova, SIMPSON & CSV Export:** Exports denoised 2D and summed 1D FIDs as native Bruker folders (`float64` or `int32` with `GRPDLY=0` and intact ppm referencing for MestReNova) or spec-compliant SIMPSON ASCII `.fid` files, plus kinetics (with delay-aligned `time_rel_sec`) and AUC summary CSVs.

## Project Structure

| File | Role |
| :--- | :--- |
| `SP_HP_gui.py` | Main window, sidebar controls, state orchestration, and Spyder-safe launcher |
| `SP_HP_processing.py` | Pure NumPy pre-processing, phasing, complex SVD, MP/GD, AR linear prediction, and AUC calculations |
| `SP_HP_panels.py` | Modular Qt/Matplotlib panels (Phasing, Scree, Denoised Spectrum, Heatmap, SVD $U_k$/$V_k$, FID Inspector) |
| `SP_HP_kinetics.py` | Peak kinetics plot, delay/AUC frame range, editable peak table, and live AUC ratio display |
| `SP_HP_surface3d.py` | Standalone 3D spectral surface window with metabolite presets, angle controls, and Z/ppm limits |
| `bruker_io.py` | Bruker binary reader, JCAMP-DX hierarchy parser, Mnova/SIMPSON exporters, and CSV writers |

## Requirements & Quick Start

```bash
pip install numpy matplotlib PyQt5
python SP_HP_gui.py