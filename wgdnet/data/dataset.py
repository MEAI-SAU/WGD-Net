from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


def _try_import_nibabel():
    try:
        import nibabel as nib  # type: ignore
        return nib
    except Exception:
        return None


def _load_json_dict(path: Optional[str | Path]) -> Dict[str, Any]:
    if path is None or str(path).lower() in {"", "none", "null"}:
        return {}
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Dictionary JSON not found: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def read_patient_list(root: str | Path, list_file: Optional[str | Path] = None) -> List[Path]:
    root = Path(root)
    if list_file:
        lines = Path(list_file).read_text(encoding="utf-8").splitlines()
        names = [x.strip() for x in lines if x.strip() and not x.strip().startswith("#")]
        return [Path(x) if Path(x).is_absolute() else root / x for x in names]
    return sorted([p for p in root.iterdir() if p.is_dir()])


def _candidate_names(name: str) -> List[str]:

    if not name:
        return []
    base = [
        name,
        name.lower(),
        name.upper(),
        name.capitalize(),
        name.replace(" ", "_"),
        name.replace("-", "_"),
        name.replace("_", "-"),
    ]
    exts = [".npy", ".nii.gz", ".nii"]
    out: List[str] = []
    for b in base:
        if not b:
            continue
        out.append(b)
        for e in exts:
            out.append(b + e)
    return list(dict.fromkeys(out))


def _normalised_stem(path: Path) -> str:
    name = path.name.lower()
    for suf in (".nii.gz", ".nii", ".npy"):
        if name.endswith(suf):
            name = name[: -len(suf)]
            break
    return name.replace("-", "_")


def find_volume_file(patient_dir: Path, name: str) -> Optional[Path]:
    for cand in _candidate_names(name):
        p = patient_dir / cand
        if p.exists():
            return p
    # fallback: case-insensitive exact stem match, tolerating hyphen/underscore swaps
    low = name.lower().replace("-", "_")
    for p in patient_dir.iterdir():
        if not p.is_file():
            continue
        stem = _normalised_stem(p)
        if stem == low:
            return p
    return None


def find_first_volume_file(patient_dir: Path, names: Sequence[str]) -> Optional[Path]:
    seen = set()
    for name in names:
        if not name or name in seen:
            continue
        seen.add(name)
        p = find_volume_file(patient_dir, name)
        if p is not None:
            return p
    return None


def load_volume(path: Path) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[Tuple[float, float, float]]]:

    suffix = "".join(path.suffixes).lower()
    if suffix.endswith(".npy"):
        arr = np.load(path).astype(np.float32)
        return arr, None, None
    if suffix.endswith(".nii") or suffix.endswith(".nii.gz"):
        nib = _try_import_nibabel()
        if nib is None:
            raise ImportError("nibabel is required to read NIfTI files. Install it with: pip install nibabel")
        img = nib.load(str(path))
        arr = np.asarray(img.get_fdata(dtype=np.float32))
        spacing = tuple(float(x) for x in img.header.get_zooms()[:3])
        return arr.astype(np.float32), np.asarray(img.affine), spacing
    raise ValueError(f"Unsupported volume format: {path}")


def ensure_3d(arr: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.ndim == 4:
        # Accept [1,D,H,W] or [D,H,W,1].
        if arr.shape[0] == 1:
            arr = arr[0]
        elif arr.shape[-1] == 1:
            arr = arr[..., 0]
        else:
            raise ValueError(f"{name} is 4-D with non-singleton channel dimension: {arr.shape}")
    if arr.ndim != 3:
        raise ValueError(f"{name} must be 3-D, got shape {arr.shape}")
    return arr.astype(np.float32)


def crop_or_pad_np(arr: np.ndarray, target_shape: Sequence[int], pad_value: float = 0.0) -> np.ndarray:

    arr = ensure_3d(arr, "volume")
    target = tuple(int(x) for x in target_shape)
    out = arr
    # crop first
    slices = []
    for dim, tgt in zip(out.shape, target):
        if dim > tgt:
            start = (dim - tgt) // 2
            slices.append(slice(start, start + tgt))
        else:
            slices.append(slice(0, dim))
    out = out[tuple(slices)]
    # pad
    pads = []
    for dim, tgt in zip(out.shape, target):
        total = max(0, tgt - dim)
        left = total // 2
        right = total - left
        pads.append((left, right))
    if any(a or b for a, b in pads):
        out = np.pad(out, pads, mode="constant", constant_values=pad_value)
    return out.astype(np.float32)


def random_crop_np(arrays: List[np.ndarray], crop_shape: Sequence[int]) -> List[np.ndarray]:

    crop = tuple(int(x) for x in crop_shape)
    _, d, h, w = arrays[0].shape
    starts = []
    for dim, tgt in zip((d, h, w), crop):
        if dim <= tgt:
            starts.append(0)
        else:
            starts.append(np.random.randint(0, dim - tgt + 1))
    sd, sh, sw = starts
    return [a[:, sd:sd + crop[0], sh:sh + crop[1], sw:sw + crop[2]] for a in arrays]


class WGDDoseDataset(Dataset):

    PTV_SLOTS = {"PTV_High", "PTV_Mid", "PTV_Low"}

    def __init__(
        self,
        root: str | Path,
        patient_list: Optional[str | Path] = None,
        anatomy_names: Sequence[str] = ("CT", "PTV_High", "PTV_Mid", "PTV_Low"),
        psdm_names: Sequence[str] = ("PSDM_PTV_High", "PSDM_PTV_Mid", "PSDM_PTV_Low"),
        beam_name: str = "BF",
        dose_name: str = "dose",
        mask_name: str = "possible_dose_mask",
        target_shape: Optional[Sequence[int]] = (128, 128, 128),
        random_crop_shape: Optional[Sequence[int]] = None,
        ct_clip: Sequence[float] = (0.0, 4095.0),
        dose_scale: float = 70.0,
        psdm_clip_mm: float = 3.0,
        allow_missing_masks: bool = True,
        training: bool = True,
        structure_dict_path: Optional[str | Path] = None,
        ptv_dict_path: Optional[str | Path] = None,
        ptv_name_mode: str = "auto",
        ptv_channel_mode: str = "binary",
        psdm_prefix: str = "PSDM_",
        psdm_suffix: str = "",
        strict_structure_dict: bool = False,
    ):
        self.root = Path(root)
        self.patient_dirs = read_patient_list(self.root, patient_list)
        if not self.patient_dirs:
            raise RuntimeError(f"No patient folders found under {self.root}")
        self.anatomy_names = list(anatomy_names)
        self.psdm_names = list(psdm_names)
        self.beam_name = beam_name
        self.dose_name = dose_name
        self.mask_name = mask_name
        self.target_shape = tuple(int(x) for x in target_shape) if target_shape is not None else None
        self.random_crop_shape = tuple(int(x) for x in random_crop_shape) if random_crop_shape is not None else None
        self.ct_clip = (float(ct_clip[0]), float(ct_clip[1]))
        self.dose_scale = float(dose_scale)
        self.psdm_clip_mm = float(psdm_clip_mm)
        self.allow_missing_masks = bool(allow_missing_masks)
        self.training = bool(training)
        self.structure_dict = _load_json_dict(structure_dict_path)
        self.ptv_dict = _load_json_dict(ptv_dict_path)
        self.ptv_name_mode = str(ptv_name_mode).lower()
        if self.ptv_name_mode not in {"auto", "opt", "struct", "minus", "ring"}:
            raise ValueError("ptv_name_mode must be one of: auto, opt, struct, minus, ring")
        self.ptv_channel_mode = str(ptv_channel_mode).lower()
        if self.ptv_channel_mode not in {"binary", "prescription"}:
            raise ValueError("ptv_channel_mode must be either 'binary' or 'prescription'")
        self.psdm_prefix = psdm_prefix
        self.psdm_suffix = psdm_suffix
        self.strict_structure_dict = bool(strict_structure_dict)
        self._structure_lower = {k.lower(): k for k in self.structure_dict}
        self._ptv_lower = {k.lower(): k for k in self.ptv_dict}

    def __len__(self) -> int:
        return len(self.patient_dirs)

    def _patient_key(self, patient_id: str, mapping: Dict[str, Any], lower_mapping: Dict[str, str]) -> Optional[str]:
        if not mapping:
            return None
        candidates = [
            patient_id,
            patient_id.strip(),
            patient_id.replace("pt_", ""),
            patient_id.replace("PT_", ""),
            patient_id.replace("patient_", ""),
            patient_id.replace("Patient_", ""),
        ]
        for c in candidates:
            if c in mapping:
                return c
            lc = c.lower()
            if lc in lower_mapping:
                return lower_mapping[lc]
        # Conservative substring fallback: require a unique match.
        pid_low = patient_id.lower()
        matches = [k for k in mapping if k.lower() in pid_low or pid_low in k.lower()]
        return matches[0] if len(matches) == 1 else None

    def _patient_structures(self, patient_id: str) -> Optional[List[str]]:
        key = self._patient_key(patient_id, self.structure_dict, self._structure_lower)
        if key is None:
            return None
        val = self.structure_dict.get(key)
        return list(val) if isinstance(val, list) else None

    def _ptv_entry(self, patient_id: str, slot: str) -> Optional[Dict[str, Any]]:
        key = self._patient_key(patient_id, self.ptv_dict, self._ptv_lower)
        if key is None:
            return None
        entry = self.ptv_dict.get(key, {}).get(slot)
        return dict(entry) if isinstance(entry, dict) else None

    def _ptv_candidate_names(self, patient_id: str, slot: str) -> List[str]:
        entry = self._ptv_entry(patient_id, slot)
        if not entry:
            return [slot]
        fields_by_mode = {
            "opt": ["OPTName"],
            "struct": ["StructName"],
            "minus": ["MinusName"],
            "ring": ["RingName"],
            "auto": ["OPTName", "StructName", "MinusName", "RingName"],
        }
        names: List[str] = []
        for field in fields_by_mode[self.ptv_name_mode]:
            value = entry.get(field)
            if value:
                names.append(str(value))
        # Add common fallbacks in case a project used the slot name itself.
        names.append(slot)
        return list(dict.fromkeys(names))

    def _is_available_by_structure_dict(self, patient_id: str, names: Sequence[str]) -> bool:
        if not self.strict_structure_dict:
            return True
        structures = self._patient_structures(patient_id)
        if structures is None:
            return True
        sset = {s.lower().replace("-", "_") for s in structures}
        for name in names:
            if name.lower().replace("-", "_") in sset:
                return True
        return False

    def _resolve_anatomy_candidates(self, patient_id: str, name: str) -> Tuple[List[str], Optional[Dict[str, Any]]]:
        if name in self.PTV_SLOTS:
            entry = self._ptv_entry(patient_id, name)
            return self._ptv_candidate_names(patient_id, name), entry
        return [name], None

    def _resolve_psdm_candidates(self, patient_id: str, psdm_name: str) -> List[str]:
        # Keep the literal name first for backwards compatibility.
        out = [psdm_name]
        logical = psdm_name
        if psdm_name.startswith("PSDM_"):
            logical = psdm_name[len("PSDM_") :]

        if logical in self.PTV_SLOTS:
            base_names = self._ptv_candidate_names(patient_id, logical)
        else:
            base_names = [logical]

        for base in base_names:
            out.extend([
                f"{self.psdm_prefix}{base}{self.psdm_suffix}",
                f"PSDM_{base}",
                f"psdm_{base}",
                f"{base}_PSDM",
                f"{base}_psdm",
                f"SDM_{base}",
                f"{base}_SDM",
            ])
        return list(dict.fromkeys([x for x in out if x]))

    def _load_named(self, patient_dir: Path, names: str | Sequence[str], required: bool = True,
                    fallback_shape: Optional[Tuple[int, int, int]] = None, fill: float = 0.0) -> np.ndarray:
        if isinstance(names, str):
            names_seq = [names]
        else:
            names_seq = list(names)
        p = find_first_volume_file(patient_dir, names_seq)
        if p is None:
            if required:
                raise FileNotFoundError(f"Missing required volume among {names_seq} in {patient_dir}")
            if fallback_shape is None:
                raise FileNotFoundError(f"Missing optional volume among {names_seq} and no fallback shape is known")
            return np.full(fallback_shape, fill, dtype=np.float32)
        arr, _, _ = load_volume(p)
        return ensure_3d(arr, str(names_seq[0]))

    def _normalize_ct(self, ct: np.ndarray) -> np.ndarray:
        lo, hi = self.ct_clip
        ct = np.clip(ct, lo, hi)
        return ((ct - lo) / max(hi - lo, 1e-6)).astype(np.float32)

    def _normalize_psdm(self, psdm: np.ndarray) -> np.ndarray:
        clip = max(self.psdm_clip_mm, 1e-6)
        return np.clip(psdm, -clip, clip).astype(np.float32) / clip

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor | str]:
        patient_dir = self.patient_dirs[index]
        patient_id = patient_dir.name

        # CT is the reference volume for shape.
        ct_name = self.anatomy_names[0]
        ct_candidates, _ = self._resolve_anatomy_candidates(patient_id, ct_name)
        ct = self._load_named(patient_dir, ct_candidates, required=True)
        ref_shape = ct.shape

        anatomy: List[np.ndarray] = []
        for i, name in enumerate(self.anatomy_names):
            candidates, ptv_entry = self._resolve_anatomy_candidates(patient_id, name)
            if i == 0:
                arr = self._normalize_ct(ct)
            else:
                required = not self.allow_missing_masks
                if not self._is_available_by_structure_dict(patient_id, candidates):
                    arr = np.zeros(ref_shape, dtype=np.float32)
                else:
                    arr = self._load_named(patient_dir, candidates, required=required, fallback_shape=ref_shape, fill=0.0)
                    arr = (arr > 0.5).astype(np.float32)
                if ptv_entry is not None and self.ptv_channel_mode == "prescription":
                    pdose = float(ptv_entry.get("PDose", self.dose_scale))
                    arr = arr * (pdose / max(self.dose_scale, 1e-6))
            if self.target_shape is not None:
                arr = crop_or_pad_np(arr, self.target_shape, pad_value=0.0)
            anatomy.append(arr)

        psdms: List[np.ndarray] = []
        for name in self.psdm_names:
            candidates = self._resolve_psdm_candidates(patient_id, name)
            arr = self._load_named(patient_dir, candidates, required=not self.allow_missing_masks,
                                   fallback_shape=ref_shape, fill=0.0)
            arr = self._normalize_psdm(arr)
            if self.target_shape is not None:
                arr = crop_or_pad_np(arr, self.target_shape, pad_value=0.0)
            psdms.append(arr)

        beam_candidates = [self.beam_name, "BF", "bf", "beam_field", "BeamField", "pseudo_beam_prior"]
        beam = self._load_named(patient_dir, beam_candidates, required=True)
        beam = np.clip(beam, 0.0, None)
        if float(beam.max()) > 0:
            beam = beam / float(beam.max())
        if self.target_shape is not None:
            beam = crop_or_pad_np(beam, self.target_shape, pad_value=0.0)

        dose = self._load_named(patient_dir, self.dose_name, required=True)
        dose = dose.astype(np.float32) / max(self.dose_scale, 1e-6)
        if self.target_shape is not None:
            dose = crop_or_pad_np(dose, self.target_shape, pad_value=0.0)

        mask = self._load_named(patient_dir, self.mask_name, required=False, fallback_shape=ref_shape, fill=1.0)
        mask = (mask > 0.5).astype(np.float32)
        if self.target_shape is not None:
            mask = crop_or_pad_np(mask, self.target_shape, pad_value=0.0)

        x_np = np.stack(anatomy, axis=0)
        psdm_np = np.stack(psdms, axis=0) if psdms else np.zeros((0,) + x_np.shape[1:], dtype=np.float32)
        beam_np = beam[None]
        dose_np = dose[None]
        mask_np = mask[None]

        arrays = [x_np, psdm_np, beam_np, dose_np, mask_np]
        if self.training and self.random_crop_shape is not None:
            arrays = random_crop_np(arrays, self.random_crop_shape)
        x_np, psdm_np, beam_np, dose_np, mask_np = arrays

        return {
            "x": torch.from_numpy(x_np),
            "psdm": torch.from_numpy(psdm_np),
            "bf": torch.from_numpy(beam_np),
            "dose": torch.from_numpy(dose_np),
            "mask": torch.from_numpy(mask_np),
            "patient_id": patient_id,
        }


def build_dataset_from_config(cfg: dict, split: str) -> WGDDoseDataset:
    data_cfg = cfg.get("data", {})
    split_cfg = data_cfg.get(split, {})
    common = data_cfg.get("common", {})
    kwargs = {**common, **split_cfg}
    root = kwargs.pop("root")
    patient_list = kwargs.pop("patient_list", None)
    if split.lower() != "train":
        kwargs["training"] = False
        # Deterministic full-volume validation unless explicitly overridden.
        kwargs.setdefault("random_crop_shape", None)
    else:
        kwargs["training"] = True
    return WGDDoseDataset(root=root, patient_list=patient_list, **kwargs)
