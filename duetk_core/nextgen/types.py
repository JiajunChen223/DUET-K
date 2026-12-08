"""Explicit information capabilities. No file/data loading in this module."""
from dataclasses import dataclass
import hashlib
import json
import torch


def digest(value):
    """Deterministic recursive in-memory identity; supports nn extra_state.

    This is used by future runtime checkpoints, never executed during static
    development. Tensor bytes are hashed without writing any file.
    """
    h = hashlib.sha256()
    def frame(tag, payload=b""):
        h.update(tag.encode("utf-8") + b":" + str(len(payload)).encode("ascii") + b":" + payload)
    def visit(item):
        if torch.is_tensor(item):
            if item.is_sparse:
                raise TypeError("Dense tensor state required")
            a = item.detach().cpu().contiguous()
            frame("tensor_dtype", str(a.dtype).encode())
            frame("tensor_shape", json.dumps(list(a.shape)).encode())
            frame("tensor_bytes", a.numpy().tobytes())
        elif isinstance(item, dict):
            frame("dict_start", str(len(item)).encode())
            for key in sorted(item, key=lambda k: (type(k).__name__, str(k))):
                visit(key)
                visit(item[key])
            frame("dict_end")
        elif isinstance(item, (list, tuple)):
            frame(type(item).__name__ + "_start", str(len(item)).encode())
            for part in item:
                visit(part)
            frame(type(item).__name__ + "_end")
        elif item is None or isinstance(item, (str, int, float, bool)):
            frame(type(item).__name__, json.dumps(item, ensure_ascii=False, allow_nan=False).encode())
        else:
            raise TypeError("Unsupported checkpoint identity type: "+str(type(item)))
    visit(value)
    return h.hexdigest()


def require_hash(value, label):
    if (not isinstance(value, str) or len(value) != 64
            or any(c not in "0123456789abcdef" for c in value)):
        raise ValueError("Invalid SHA256: "+label)


@dataclass(frozen=True)
class Observations:
    """No reference, path, target, arbitrary extras or E capability."""
    lr_hsi: torch.Tensor
    hr_msi: torch.Tensor
    dataset_id: str
    role: str
    track: str
    scene_id: str
    source_sha256: str
    manifest_sha256: str

    def validate(self, op):
        if self.role not in ("T", "V") or self.track not in ("RR", "FR"):
            raise PermissionError("Only explicit T/V and RR/FR observations accepted")
        if self.dataset_id != op.dataset_id or not isinstance(self.scene_id, str) or not self.scene_id:
            raise ValueError("Dataset/scene identity differs")
        require_hash(self.source_sha256, "observed source")
        require_hash(self.manifest_sha256, "manifest")
        op.validate_pair(self.lr_hsi, self.hr_msi)
        if self.lr_hsi.requires_grad or self.hr_msi.requires_grad:
            raise ValueError("Input observations must be fixed, detached tensors")

    def identity(self, op):
        self.validate(op)
        return {
            "dataset_id": self.dataset_id, "role": self.role, "track": self.track,
            "scene_id": self.scene_id, "source_sha256": self.source_sha256,
            "manifest_sha256": self.manifest_sha256,
            "lr_shape": list(self.lr_hsi.shape), "ms_shape": list(self.hr_msi.shape),
            "observed_tensor_sha256": digest([self.lr_hsi, self.hr_msi]),
            "operator": op.metadata(), "response_tensor_sha256": digest(op.response),
        }


@dataclass(frozen=True)
class TrainingBatch:
    observations: Observations
    target: torch.Tensor
    draw: int

    def validate(self, op):
        self.observations.validate(op)
        if self.observations.role != "T" or self.observations.track != "RR":
            raise PermissionError("Supervision is confined to T redegradation")
        expected = (self.observations.lr_hsi.shape[0], op.hsi_channels,
                    *self.observations.hr_msi.shape[-2:])
        if (tuple(self.target.shape) != expected or self.target.device != op.response.device
                or self.target.dtype != op.response.dtype or self.target.requires_grad
                or not torch.isfinite(self.target).all()
                or bool((self.target < 0).any() or (self.target > 1).any())):
            raise ValueError("Invalid T observed-HSI target in frozen working units")
        if type(self.draw) is not int or self.draw < 0:
            raise ValueError("Explicit nonnegative sampler draw required")


def require_revision(value):
    if (not isinstance(value, str) or len(value) != 40
            or any(c not in "0123456789abcdef" for c in value)):
        raise ValueError("Explicit source commit SHA required")
    return value


def numerical_policy(op):
    """Record actual numerical environment; do not silently alter global flags."""
    import sys
    import numpy
    import scipy
    device = op.response.device
    if device.type not in ("cpu","cuda"):
        raise ValueError("Candidate runtime plan supports CPU/CUDA; other backends need new gates")
    policy = {
        "python": sys.version, "torch": str(torch.__version__),
        "numpy": numpy.__version__, "scipy": scipy.__version__,
        "cuda_runtime": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "num_threads": torch.get_num_threads(), "num_interop_threads": torch.get_num_interop_threads(),
        "device": str(device), "dtype": str(op.response.dtype),
        "default_dtype": str(torch.get_default_dtype()),
    }
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        policy.update(gpu_name=properties.name, compute_capability=[properties.major,properties.minor])
    return policy
