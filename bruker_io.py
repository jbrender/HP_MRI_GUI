# io_bruker.py
# Bruker ParaVision / TopSpin FID reader (fid_proc64, ser, fid, rawdata.job0),
# JCAMP-DX hierarchy parser (method, acqp, visu_pars, reco, meth_reco, subject),
# Mnova/SIMPSON exporters, and CSV writers for hyperpolarized 13C MRS.

from pathlib import Path
import csv
import re
import numpy as np

# =============================================================================
# User defaults and Spyder self-test configuration
# =============================================================================
DEFAULT_TEST_PATH = r"C:\Users\jbren\OneDrive\Documents\20261123_090521_Naomi_13CFumarateAdc_B16CD19_112326_MI24_1_27\17\pdata\1\fid_proc.64"
RUN_SELF_TEST = True           # Set True to test loading in Spyder

DEFAULT_PARAMS = {
    "ft_pts": 256,              # Complex points per FID
    "ft_trunc": 256,            # Points retained before FFT/SVD
    "grp_delay": 0.0,           # Applied group delay (fractional pts, Bruker GRPDLY / PVM_DigShift)
    "raw_grp_delay": 77.0,      # Acquisition PVM_DigShift / GRPDLY recorded for reference
    "fidN": 1,                  # Raw FIDs averaged per output frame
    "lb": 1.0,                  # Exponential line broadening (Hz)
    "sw": 5000.0,               # Spectral width (Hz)
    "sfo1": 75.47,              # Spectrometer working frequency (MHz)
    "bf1": 75.47,               # Base frequency at 0 ppm (MHz)
    "ppm_ref": 175.0,           # Nominal spectrum center (ppm)
    "ppm_shift": 0.0,           # Additional display reference offset (ppm)
    "tr_sec": 1.0,              # Repetition time per FID (s)
    "flip_angle": np.nan,       # Excitation flip angle (deg)
    "n_repetitions": 0,         # Expected repetitions from method/acqp
    "n_averages": 1,            # Averages per repetition
    "nuc1": "13C",              # Observed nucleus
    "byte_order": "<",          # "<" little-endian, ">" big-endian
    "dtype": "float64",         # "float64", "float32", "int32", or "int16"
    "data_kind": "unknown",     # "fid_proc64", "rawdata", "ser", or "fid"
    "initial_p0": 0.0,          # Optional phase guess from meth_reco / procs (deg)
    "initial_p1": 0.0,          # Optional 1st-order phase guess (deg)
    "study_name": "",           # Study name from subject file or study folder
    "subject_id": "",           # Subject ID from subject / visu_pars
    "expno": "",                # Experiment number folder (e.g. "17")
    "scan_name": "",            # Scan / protocol name from acqp / visu_pars
    "method_name": "",          # Pulse sequence name (e.g. Bruker:NSPECT)
    "acq_date": "",             # Acquisition timestamp string
    "source_path": "",          # Resolved binary file path actually read
}

BRUKER_SER_BLOCK_BYTES = 1024   # TopSpin pads each 2D ser row to a 1024-byte boundary


# =============================================================================
# JCAMP-DX parser (acqp, method, acqus, visu_pars, reco, meth_reco, subject)
# =============================================================================
def _coerce_jcamp_token(token):
    """Convert a single JCAMP token to int, float, or stripped string."""
    token = token.strip()
    if token.startswith("<") and token.endswith(">"):
        return token[1:-1]
    if re.fullmatch(r"[+-]?\d+", token):
        return int(token)
    if re.fullmatch(r"[+-]?(\d+\.\d*|\.\d+|\d+)([eE][+-]?\d+)?", token):
        return float(token)
    return token


def _first_number(val):
    """Return the first numeric value from a scalar or nested list, else None."""
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    if isinstance(val, list) and val:
        return _first_number(val[0])
    return None


def _first_str(val):
    """Return the first non-empty string from a scalar or list, else ''."""
    if isinstance(val, str):
        return val.strip().strip("<>")
    if isinstance(val, list) and val:
        return _first_str(val[0])
    return ""


def parse_jcamp_file(filepath):
    """Parse ##$KEY= value entries from a Bruker JCAMP-DX parameter file."""
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"Parameter file not found: {path}")

    params = {}
    lines = path.read_text(encoding="latin-1").splitlines()
    idx = 0
    n_lines = len(lines)

    while idx < n_lines:
        line = lines[idx].strip()
        if not line.startswith("##$"):
            idx += 1
            continue

        key_part, sep, val_part = line[3:].partition("=")
        if not sep:
            idx += 1
            continue

        key = key_part.strip()
        val_str = val_part.strip()

        # Array or fixed-length string block: e.g. "( 1 )", "( 65 )", "(0..63)"
        if val_str.startswith("(") and ")" in val_str:
            idx += 1
            data_lines = []
            while idx < n_lines and not lines[idx].startswith("##"):
                stripped = lines[idx].strip()
                if stripped and not stripped.startswith("$$"):
                    data_lines.append(stripped)
                idx += 1

            joined = " ".join(data_lines).strip()
            if not joined:
                params[key] = []
            elif joined.startswith("<"):
                params[key] = re.findall(r"<([^>]*)>", joined)
            else:
                params[key] = [_coerce_jcamp_token(tok) for tok in joined.split()]
            continue

        params[key] = _coerce_jcamp_token(val_str)
        idx += 1

    return params


def _locate_bruker_dirs(data_path):
    """
    Resolve (proc_dir, exp_dir, study_dir) from any file inside a Bruker
    ParaVision or TopSpin directory tree.
    """
    parent = data_path.parent
    if parent.parent.name.lower() == "pdata":
        proc_dir = parent
        exp_dir = parent.parent.parent
        study_dir = exp_dir.parent
    else:
        exp_dir = parent
        candidate_proc = exp_dir / "pdata" / "1"
        proc_dir = candidate_proc if candidate_proc.is_dir() else None
        study_dir = exp_dir.parent

    return proc_dir, exp_dir, study_dir


def _classify_data_file(path):
    """Classify the selected binary file by ParaVision/TopSpin naming convention."""
    name = path.name.lower()
    if name in ("fid_proc64", "fid_proc.64"):
        return "fid_proc64"
    if name.startswith("rawdata"):
        return "rawdata"
    if name == "2dseq":
        return "2dseq"
    if name == "ser":
        return "ser"
    if name == "fid":
        return "fid"
    return "unknown"


def _map_wordtype(wordtype_str):
    """Map Bruker GO_raw_data_format / RECO_wordtype / VisuCoreWordType to dtype."""
    wt = _first_str(wordtype_str).upper()
    if "64BIT" in wt and "FLOAT" in wt:
        return "float64"
    if "32BIT" in wt and "FLOAT" in wt:
        return "float32"
    if "32BIT" in wt and "INT" in wt:
        return "int32"
    if "16BIT" in wt and "INT" in wt:
        return "int16"
    return None


def _map_byte_order(val):
    """Map Bruker byte-order strings or BYTORDA integers to '<' or '>'."""
    if isinstance(val, (int, float)):
        return "<" if int(val) == 0 else ">"
    s = _first_str(val).lower()
    if "little" in s:
        return "<"
    if "big" in s:
        return ">"
    return None

def load_bruker_metadata(data_path):
    """
    Walk the Bruker folder hierarchy (pdata/1, expno, study root) and merge
    available metadata over DEFAULT_PARAMS.
    """
    path = Path(data_path)
    params = dict(DEFAULT_PARAMS)
    params["source_path"] = str(path)
    data_kind = _classify_data_file(path)
    params["data_kind"] = data_kind

    proc_dir, exp_dir, study_dir = _locate_bruker_dirs(path)
    params["expno"] = exp_dir.name
    params["study_name"] = study_dir.name

    sources = []

    def _try_parse(filepath, label):
        if filepath is not None and filepath.is_file():
            sources.append(label)
            return parse_jcamp_file(filepath)
        return {}

    subject = _try_parse(study_dir / "subject", "subject")
    acqp = _try_parse(exp_dir / "acqp", "acqp")
    acqus = _try_parse(exp_dir / "acqus", "acqus")
    method = _try_parse(exp_dir / "method", "method")
    visu = _try_parse(proc_dir / "visu_pars", "visu_pars") if proc_dir else {}
    reco = _try_parse(proc_dir / "reco", "reco") if proc_dir else {}
    meth_reco = _try_parse(proc_dir / "meth_reco", "meth_reco") if proc_dir else {}
    procs = _try_parse(proc_dir / "procs", "procs") if proc_dir else {}

    # --- Study / subject / scan identifiers ---
    if _first_str(subject.get("SUBJECT_study_name")):
        params["study_name"] = _first_str(subject.get("SUBJECT_study_name"))
    elif _first_str(visu.get("VisuStudyId")):
        params["study_name"] = _first_str(visu.get("VisuStudyId"))

    for cand in (
        subject.get("SUBJECT_id"),
        subject.get("SUBJECT_name_string"),
        visu.get("VisuSubjectId"),
        visu.get("VisuSubjectName"),
    ):
        s = _first_str(cand)
        if s:
            params["subject_id"] = s
            break

    for cand in (
        acqp.get("ACQ_scan_name"),
        visu.get("VisuAcquisitionProtocol"),
        acqp.get("ACQ_protocol_name"),
    ):
        s = _first_str(cand)
        if s:
            params["scan_name"] = s
            break

    if _first_str(method.get("Method")):
        params["method_name"] = _first_str(method.get("Method"))

    for cand in (acqp.get("ACQ_time"), visu.get("VisuAcqDate"), acqus.get("DATE")):
        s = _first_str(cand)
        if s:
            params["acq_date"] = s
            break

    # --- Nucleus ---
    for cand in (
        method.get("PVM_Nucleus1Enum"),
        acqp.get("NUC1"),
        acqp.get("ACQ_nucleus"),
        acqus.get("NUC1"),
    ):
        s = _first_str(cand)
        if s and s.lower() != "off":
            params["nuc1"] = s
            break

    # --- Spectral points (ft_pts) ---
    n_pts = _first_number(method.get("PVM_SpecMatrix"))
    if n_pts is None:
        acq_size = _first_number(acqp.get("ACQ_size"))
        if acq_size is not None and acq_size >= 4:
            n_pts = acq_size / 2.0
    if n_pts is None:
        td = _first_number(acqus.get("TD"))
        if td is not None and td >= 4:
            n_pts = td / 2.0
    if n_pts is not None and n_pts >= 2:
        params["ft_pts"] = int(round(n_pts))
        params["ft_trunc"] = int(round(n_pts))

    # --- Spectral width (Hz) ---
    for cand in (method.get("PVM_SpecSWH"), acqp.get("SW_h"), acqus.get("SW_h")):
        val = _first_number(cand)
        if val is not None and val > 0:
            params["sw"] = float(val)
            break

    # --- Frequencies (BF1, SFO1, ppm_ref) ---
    bf1 = _first_number(acqp.get("BF1")) or _first_number(acqus.get("BF1"))
    sfo1 = (
        _first_number(method.get("PVM_FrqWork"))
        or _first_number(acqp.get("SFO1"))
        or _first_number(acqus.get("SFO1"))
    )
    o1 = _first_number(acqp.get("ACQ_O1_list"))
    if o1 is None:
        o1 = _first_number(acqp.get("O1"))
    if o1 is None:
        o1 = _first_number(acqus.get("O1"))

    if bf1 is not None and bf1 > 0:
        params["bf1"] = float(bf1)
    if sfo1 is not None and sfo1 > 0:
        params["sfo1"] = float(sfo1)
    elif bf1 is not None and bf1 > 0:
        params["sfo1"] = float(bf1) + (float(o1) * 1e-6 if o1 is not None else 0.0)

    ppm_offset = _first_number(method.get("PVM_FrqWorkOffsetPpm"))
    if ppm_offset is not None:
        params["ppm_ref"] = float(ppm_offset)
    elif bf1 is not None and bf1 > 0 and o1 is not None:
        params["ppm_ref"] = float(o1) / float(bf1)
    elif bf1 is not None and bf1 > 0 and sfo1 is not None and sfo1 > 0:
        params["ppm_ref"] = ((float(sfo1) - float(bf1)) * 1e6) / float(bf1)

    # --- Timing, repetitions, flip angle ---
    for cand in (
        method.get("PVM_RepetitionTime"),
        acqp.get("ACQ_repetition_time"),
        visu.get("VisuAcqRepetitionTime"),
    ):
        val = _first_number(cand)
        if val is not None and val > 0:
            params["tr_sec"] = float(val) / 1000.0
            break

    for cand in (
        method.get("PVM_ExcPulseAngle"),
        acqp.get("ACQ_flip_angle"),
        visu.get("VisuAcqFlipAngle"),
    ):
        val = _first_number(cand)
        if val is not None and val > 0:
            params["flip_angle"] = float(val)
            break

    for cand in (method.get("PVM_NRepetitions"), acqp.get("NR")):
        val = _first_number(cand)
        if val is not None and val >= 1:
            params["n_repetitions"] = int(round(val))
            break

    n_avg = _first_number(method.get("PVM_NAverages")) or _first_number(acqp.get("NA"))
    if n_avg is not None and n_avg >= 1:
        params["n_averages"] = int(round(n_avg))

    # --- Group delay (prefer exact floating-point GRPDLY when available) ---
    raw_gd = None
    for cand in (
        acqus.get("GRPDLY"),
        acqp.get("GRPDLY"),
        method.get("PVM_DigGroupDelay"),
        method.get("PVM_DigShift"),
    ):
        val = _first_number(cand)
        if val is not None and val >= 0:
            raw_gd = float(val)
            break
    if raw_gd is not None:
        params["raw_grp_delay"] = float(raw_gd)

    # Apply acquisition digital filter shift by default (fid_proc64 retains the prefix)
    params["grp_delay"] = float(params["raw_grp_delay"])

    # --- Optional initial phase estimate from meth_reco or procs ---
    p0_guess = _first_number(meth_reco.get("PVM_SpecRecoPhase0"))
    p1_guess = _first_number(meth_reco.get("PVM_SpecRecoPhase1"))
    if p0_guess is None:
        p0_guess = _first_number(procs.get("PHC0"))
    if p1_guess is None:
        p1_guess = _first_number(procs.get("PHC1"))
    if p0_guess is not None:
        params["initial_p0"] = float(p0_guess)
    if p1_guess is not None:
        params["initial_p1"] = float(p1_guess)

    # --- Binary format (byte order + dtype) ---
    if data_kind == "fid_proc64":
        params["dtype"] = "float64"
        bo = (
            _map_byte_order(reco.get("RECO_byte_order"))
            or _map_byte_order(visu.get("VisuCoreByteOrder"))
            or _map_byte_order(acqp.get("BYTORDA"))
            or "<"
        )
        params["byte_order"] = bo
    else:
        bo = (
            _map_byte_order(acqp.get("BYTORDA"))
            or _map_byte_order(acqus.get("BYTORDA"))
            or "<"
        )
        params["byte_order"] = bo

        dt = _map_wordtype(acqp.get("GO_raw_data_format"))
        if dt is None and "DTYPA" in acqus:
            dtypa = _first_number(acqus.get("DTYPA"))
            dt = "float64" if dtypa == 2 else "int32"
        params["dtype"] = dt if dt is not None else "int32"

    return params, sources


# =============================================================================
# Binary FID / SER / fid_proc64 reader
# =============================================================================
def _numpy_dtype(byte_order, dtype_name):
    """Build an explicit NumPy dtype from endianness and Bruker type name."""
    if byte_order not in ("<", ">"):
        raise ValueError(f"byte_order must be '<' or '>', got {byte_order!r}.")
    mapping = {
        "int16": "i2",
        "int32": "i4",
        "float32": "f4",
        "float64": "f8",
    }
    if dtype_name not in mapping:
        raise ValueError(f"Unsupported dtype {dtype_name!r}; expected one of {list(mapping)}.")
    return np.dtype(byte_order + mapping[dtype_name])


def read_bruker_fids(data_path, ft_pts=None, byte_order=None, dtype=None, prefer_fid_proc=True):
    """
    Read interleaved complex FIDs from a Bruker fid_proc64 / fid_proc.64,
    ser, fid, or rawdata.job0 file.

    If a ParaVision pdata/1/2dseq file is passed and a sibling fid_proc64
    (or fid_proc.64) exists, automatically redirects to fid_proc64 when
    prefer_fid_proc=True.

    Returns:
        fid_matrix : np.ndarray, shape (ft_pts, n_fids), dtype complex128
        params     : dict of merged metadata and defaults
        sources    : list of metadata files parsed
    """
    path = Path(data_path)
    if not path.is_file():
        raise FileNotFoundError(f"Data file not found: {path}")

    # Redirect 2dseq -> sibling fid_proc64 (2dseq is reconstructed image/spectrum, not complex FID)
    if path.name.lower() == "2dseq":
        sibling_fid = None
        for candidate in ("fid_proc64", "fid_proc.64"):
            cand_path = path.parent / candidate
            if cand_path.is_file():
                sibling_fid = cand_path
                break

        if prefer_fid_proc and sibling_fid is not None:
            print(
                f"Selected '2dseq' (reconstructed spectrum/image); "
                f"loading sibling complex FID file '{sibling_fid.name}' instead."
            )
            path = sibling_fid
        else:
            raise ValueError(
                "Selected '2dseq', which stores ParaVision reconstructed image/spectrum data "
                "rather than complex FIDs, and no sibling 'fid_proc64' was found. "
                "Please select 'fid_proc64', 'ser', or 'rawdata.job0'."
            )

    params, sources = load_bruker_metadata(path)

    if ft_pts is not None:
        params["ft_pts"] = int(ft_pts)
        params["ft_trunc"] = min(int(params["ft_trunc"]), int(ft_pts))
    if byte_order is not None:
        params["byte_order"] = byte_order
    if dtype is not None:
        params["dtype"] = dtype

    n_pts = int(params["ft_pts"])
    if n_pts < 2:
        raise ValueError(f"ft_pts must be at least 2, got {n_pts}.")

    np_dt = _numpy_dtype(params["byte_order"], params["dtype"])
    raw_vals = np.fromfile(path, dtype=np_dt).astype(np.float64)

    if raw_vals.size == 0:
        raise ValueError(f"The selected data file is empty: {path}")
    if raw_vals.size % 2 != 0:
        raise ValueError(
            f"Data file has an odd number of values ({raw_vals.size}). "
            "Expected interleaved real/imaginary pairs."
        )

    raw_complex = raw_vals[0::2] + 1j * raw_vals[1::2]

    # Exact unpadded layout (standard for fid_proc64, rawdata.job0, unpadded ser)
    if raw_complex.size % n_pts == 0:
        fid_matrix = raw_complex.reshape((n_pts, -1), order="F")
        return fid_matrix, params, sources

    # Fallback check for TopSpin 1024-byte row padding in 2D ser files
    row_bytes = n_pts * 2 * np_dt.itemsize
    padded_bytes = ((row_bytes + BRUKER_SER_BLOCK_BYTES - 1) // BRUKER_SER_BLOCK_BYTES) * BRUKER_SER_BLOCK_BYTES
    padded_complex = padded_bytes // (2 * np_dt.itemsize)

    if raw_complex.size % padded_complex == 0:
        fid_padded = raw_complex.reshape((padded_complex, -1), order="F")
        fid_matrix = np.ascontiguousarray(fid_padded[:n_pts, :])
        print(
            f"Detected 1024-byte Bruker ser row padding "
            f"({padded_complex} stored complex pts/FID; kept first {n_pts})."
        )
        return fid_matrix, params, sources

    raise ValueError(
        f"File '{path.name}' contains {raw_complex.size} complex points (dtype={params['dtype']}), "
        f"which is not divisible by ft_pts={n_pts} (or 1024-byte padded row size {padded_complex})."
    )


# Backwards-compatible alias
read_bruker_ser = read_bruker_fids


# =============================================================================
# Native Bruker dataset writer (recommended for Mnova)
# =============================================================================
def _format_bruker_acqus(n_pts, n_fids, params, dtypa):
    """Generate a minimal TopSpin-compatible acqus text file for Mnova."""
    sw_h = float(params["sw"])
    sfo1 = float(params["sfo1"])
    center_ppm = float(params["ppm_ref"]) + float(params.get("ppm_shift", 0.0))
    nuc1 = str(params.get("nuc1", "13C")).strip("<>")

    # Enforce exact Bruker relation: SFO1 = BF1 + O1 * 1e-6 and O1 / BF1 = center_ppm
    bf1 = sfo1 / (1.0 + center_ppm * 1e-6)
    o1 = (sfo1 - bf1) * 1e6
    sw_ppm = sw_h / sfo1
    parmode = 1 if n_fids > 1 else 0

    lines = [
        "##TITLE= Parameter file, TopSpin 3.6",
        "##JCAMPDX= 5.0",
        "##DATATYPE= Parameter Values",
        "##ORIGIN= Python HP-NMR Pipeline",
        "##$AQ_mod= 3",
        f"##$BF1= {bf1:.10f}",
        "##$BYTORDA= 0",
        "##$DECIM= 1",
        "##$DIGMOD= 0",
        "##$DSPFVS= 20",
        f"##$DTYPA= {dtypa}",
        "##$GRPDLY= 0",
        "##$NC= 0",
        "##$NS= 1",
        f"##$NUC1= <{nuc1}>",
        f"##$O1= {o1:.6f}",
        f"##$PARMODE= {parmode}",
        f"##$SFO1= {sfo1:.10f}",
        f"##$SW= {sw_ppm:.10f}",
        f"##$SW_h= {sw_h:.10f}",
        f"##$TD= {2 * n_pts}",
        "##END=",
    ]
    return "\n".join(lines) + "\n"


def _format_bruker_acqu2s(n_fids, params, dtypa):
    """Generate a minimal TopSpin-compatible acqu2s file for stacked pseudo-2D ser export."""
    tr_sec = float(params.get("tr_sec", 1.0)) * float(params.get("fidN", 1))
    sw1_h = 1.0 / tr_sec if tr_sec > 0 else 1.0
    sfo1 = float(params["sfo1"])
    nuc1 = str(params.get("nuc1", "13C")).strip("<>")

    lines = [
        "##TITLE= Parameter file, TopSpin 3.6",
        "##JCAMPDX= 5.0",
        "##DATATYPE= Parameter Values",
        "##ORIGIN= Python HP-NMR Pipeline",
        "##$BYTORDA= 0",
        f"##$DTYPA= {dtypa}",
        "##$FnMODE= 0",
        "##$NC= 0",
        f"##$NUC1= <{nuc1}>",
        f"##$SFO1= {sfo1:.10f}",
        f"##$SW= {sw1_h / sfo1:.10f}",
        f"##$SW_h= {sw1_h:.10f}",
        f"##$TD= {n_fids}",
        "##END=",
    ]
    return "\n".join(lines) + "\n"


def write_bruker_dataset(fid_data, out_dir, params, dtype="float64"):
    """
    Write a 1D or stacked 2D complex FID array as a native Bruker dataset folder
    that opens directly in Mnova with intact ppm referencing and GRPDLY=0.
    """
    arr = np.asarray(fid_data, dtype=np.complex128)
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]
    elif arr.ndim != 2:
        raise ValueError(f"fid_data must be 1D or 2D, got shape {arr.shape}.")

    n_pts, n_fids = arr.shape
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if dtype == "float64":
        dtypa = 2
        np_dt = np.dtype("<f8")
        scaled = arr
    elif dtype == "int32":
        dtypa = 0
        np_dt = np.dtype("<i4")
        max_val = max(np.max(np.abs(arr.real)), np.max(np.abs(arr.imag)))
        scale = (0.5 * (2**31 - 1)) / max_val if max_val > 0 else 1.0
        scaled = np.rint(arr.real * scale) + 1j * np.rint(arr.imag * scale)
    else:
        raise ValueError(f"dtype must be 'float64' or 'int32', got {dtype!r}.")

    td = 2 * n_pts
    if n_fids == 1:
        interleaved = np.empty(td, dtype=np_dt)
        interleaved[0::2] = scaled[:, 0].real
        interleaved[1::2] = scaled[:, 0].imag
        interleaved.tofile(out_path / "fid")
    else:
        row_bytes = td * np_dt.itemsize
        padded_bytes = ((row_bytes + BRUKER_SER_BLOCK_BYTES - 1) // BRUKER_SER_BLOCK_BYTES) * BRUKER_SER_BLOCK_BYTES
        padded_td = padded_bytes // np_dt.itemsize

        interleaved = np.zeros((n_fids, padded_td), dtype=np_dt)
        interleaved[:, 0:td:2] = scaled.real.T
        interleaved[:, 1:td:2] = scaled.imag.T
        interleaved.tofile(out_path / "ser")

        acqu2s_text = _format_bruker_acqu2s(n_fids, params, dtypa)
        (out_path / "acqu2s").write_text(acqu2s_text, encoding="ascii")

    acqus_text = _format_bruker_acqus(n_pts, n_fids, params, dtypa)
    (out_path / "acqus").write_text(acqus_text, encoding="ascii")

    return out_path


# =============================================================================
# Fixed SIMPSON ASCII writer
# =============================================================================
def write_simpson_fid(fid_data, out_path, params):
    """Write a 1D or 2D complex FID array to a spec-compliant SIMPSON ASCII file."""
    arr = np.asarray(fid_data, dtype=np.complex128)
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]
    elif arr.ndim != 2:
        raise ValueError(f"fid_data must be 1D or 2D, got shape {arr.shape}.")

    n_pts, n_fids = arr.shape
    sw_h = float(params["sw"])
    tr_sec = float(params.get("tr_sec", 1.0)) * float(params.get("fidN", 1))
    sw1_h = 1.0 / tr_sec if tr_sec > 0 else 1.0

    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="ascii", newline="\n") as fh:
        fh.write("SIMP\n")
        fh.write(f"NP={n_pts}\n")
        fh.write(f"SW={sw_h:.6f}\n")
        if n_fids > 1:
            fh.write(f"NI={n_fids}\n")
            fh.write(f"SW1={sw1_h:.6f}\n")
        fh.write("TYPE=FID\n")
        fh.write("DATA\n")

        for col in range(n_fids):
            re_col = arr[:, col].real
            im_col = arr[:, col].imag
            for row in range(n_pts):
                fh.write(f"{re_col[row]:.8g} {im_col[row]:.8g}\n")

        fh.write("END\n")

    return path


# =============================================================================
# CSV writers for peak kinetics and AUC summary (used in Stage 4)
# =============================================================================
def write_kinetics_csv(out_path, frame_indices, time_sec, peak_traces):
    """Write integrated peak kinetic traces to CSV."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    peak_names = list(peak_traces.keys())

    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["frame", "time_sec"] + peak_names)
        for idx in range(len(frame_indices)):
            row = [int(frame_indices[idx]), float(time_sec[idx])]
            row.extend(float(peak_traces[name][idx]) for name in peak_names)
            writer.writerow(row)

    return path


def write_auc_csv(out_path, auc_rows, params=None):
    """Write peak AUC and ratio-to-reference summary rows (with study metadata) to CSV."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    params = params or {}

    meta_fields = {
        "study_name": params.get("study_name", ""),
        "subject_id": params.get("subject_id", ""),
        "expno": params.get("expno", ""),
        "scan_name": params.get("scan_name", ""),
        "tr_sec": params.get("tr_sec", ""),
        "flip_angle": params.get("flip_angle", ""),
    }

    fieldnames = [
        "study_name",
        "subject_id",
        "expno",
        "scan_name",
        "tr_sec",
        "flip_angle",
        "peak",
        "ppm_min",
        "ppm_max",
        "frame_start",
        "frame_end",
        "auc_denoised",
        "auc_raw",
        "reference_peak",
        "ratio_denoised",
        "ratio_raw",
    ]

    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in auc_rows:
            merged = dict(meta_fields)
            merged.update(row)
            writer.writerow(merged)

    return path


# =============================================================================
# Quick Spyder self-test
# =============================================================================
if RUN_SELF_TEST:
    if DEFAULT_TEST_PATH:
        test_fids, test_params, test_sources = read_bruker_fids(DEFAULT_TEST_PATH)
        print(f"Loaded {test_params['data_kind']}: shape={test_fids.shape}, dtype={test_params['dtype']}")
        print(f"Metadata parsed: {test_sources}")
        print(
            f"Study={test_params['study_name']} | Subject={test_params['subject_id']} | "
            f"Exp={test_params['expno']} | Scan={test_params['scan_name']}"
        )
        print(
            f"sw={test_params['sw']:.2f} Hz | sfo1={test_params['sfo1']:.6f} MHz | "
            f"ppm_ref={test_params['ppm_ref']:.3f} | tr={test_params['tr_sec']:.3f} s | "
            f"grp_delay={test_params['grp_delay']} (raw={test_params['raw_grp_delay']})"
        )
        # Sanity check: find strongest FID and verify finite, reasonable values
        fid_norms = np.linalg.norm(test_fids, axis=0)
        peak_idx = int(np.argmax(fid_norms))
        print(
            f"Finite={np.all(np.isfinite(test_fids))} | "
            f"Strongest FID=#{peak_idx + 1} (max |FID|={np.max(np.abs(test_fids[:, peak_idx])):.4g})"
        )
        print("First 4 complex pts of strongest FID:", np.round(test_fids[:4, peak_idx], 4))
