"""MUSA runtime compatibility helpers for Stormer (torch_musa + PyTorch Lightning)."""

from typing import Any, Dict, List, Optional, Union

import torch

try:
    import torch_musa  # noqa: F401
except ImportError:
    torch_musa = None


def is_musa_available() -> bool:
    return hasattr(torch, "musa") and torch.musa.is_available()


def configure_musa_precision() -> None:
    """Disable muDNN TF32 by default so FP32 convolutions/GEMMs retain full IEEE FP32 accuracy."""
    if hasattr(torch.backends, "mudnn"):
        torch.backends.mudnn.allow_tf32 = False


def get_preferred_device() -> torch.device:
    if is_musa_available():
        return torch.device("musa")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


_LIGHTNING_MUSA_REGISTERED = False


def register_lightning_musa_support() -> None:
    """Register MUSAAccelerator, AMP MixedPrecision('musa'), SingleDeviceStrategy, and MCCL DDP backend in Lightning."""
    global _LIGHTNING_MUSA_REGISTERED
    if _LIGHTNING_MUSA_REGISTERED or not hasattr(torch, "musa"):
        return

    try:
        import lightning.fabric.utilities.distributed as _fabric_dist
        import lightning.pytorch.strategies.ddp as _pl_ddp
        import lightning.pytorch.trainer.connectors.accelerator_connector as _pl_accel_connector
        from lightning.fabric.utilities.device_parser import _check_data_type
        from lightning.pytorch.accelerators import Accelerator, AcceleratorRegistry
        from lightning.pytorch.plugins.precision.amp import MixedPrecision
        from lightning.pytorch.strategies import SingleDeviceStrategy
        from lightning.pytorch.utilities.exceptions import MisconfigurationException
    except ImportError:
        return

    class MUSAAccelerator(Accelerator):
        """PyTorch Lightning Accelerator for Moore Threads MUSA GPUs."""

        def setup_device(self, device: torch.device) -> None:
            if device.type != "musa":
                raise MisconfigurationException(f"Device should be MUSA, got {device} instead")
            idx = device.index if device.index is not None else 0
            torch.musa.set_device(idx)

        def get_device_stats(self, device: Union[str, torch.device]) -> Dict[str, Any]:
            if hasattr(torch.musa, "memory_stats"):
                try:
                    return torch.musa.memory_stats(device)
                except Exception:
                    return {}
            return {}

        def teardown(self) -> None:
            if is_musa_available():
                torch.musa.empty_cache()

        @staticmethod
        def parse_devices(devices: Union[int, str, List[int]]) -> Optional[List[int]]:
            if devices is None or (isinstance(devices, int) and devices == 0):
                return None
            available = list(range(torch.musa.device_count()))
            if devices == "auto":
                return available[:1] if available else None
            if devices == -1 or devices == "-1":
                return available
            if isinstance(devices, int):
                return list(range(devices))
            if isinstance(devices, str):
                if devices.isdigit():
                    return list(range(int(devices)))
                return [int(x.strip()) for x in devices.split(",") if x.strip()]
            _check_data_type(devices)
            return [int(x) for x in devices]

        @staticmethod
        def get_parallel_devices(devices: List[int]) -> List[torch.device]:
            return [torch.device("musa", i) for i in devices]

        @staticmethod
        def auto_device_count() -> int:
            return torch.musa.device_count() if hasattr(torch, "musa") else 0

        @staticmethod
        def is_available() -> bool:
            return is_musa_available()

        @classmethod
        def register_accelerators(cls, accelerator_registry: Any) -> None:
            accelerator_registry.register("musa", cls, description=cls.__name__)

    if "musa" not in AcceleratorRegistry:
        AcceleratorRegistry.register("musa", MUSAAccelerator, description="MUSA GPU Accelerator")

    Connector = _pl_accel_connector._AcceleratorConnector

    orig_choose_auto = Connector._choose_auto_accelerator
    orig_choose_gpu = Connector._choose_gpu_accelerator_backend
    orig_choose_strategy = Connector._choose_strategy
    orig_check_strategy_fallback = Connector._check_strategy_and_fallback
    orig_check_and_init_precision = Connector._check_and_init_precision

    @staticmethod
    def _choose_auto_with_musa() -> str:
        if MUSAAccelerator.is_available():
            return "musa"
        return orig_choose_auto()

    @staticmethod
    def _choose_gpu_with_musa() -> str:
        if MUSAAccelerator.is_available():
            return "musa"
        return orig_choose_gpu()

    def _choose_strategy_with_musa(self: Any) -> Any:
        if isinstance(self._accelerator_flag, MUSAAccelerator) or self._accelerator_flag == "musa":
            if self._num_nodes_flag > 1:
                return "ddp"
            if not self._parallel_devices or len(self._parallel_devices) <= 1:
                dev = self._parallel_devices[0] if self._parallel_devices else torch.device("musa", 0)
                return SingleDeviceStrategy(device=dev)
            return "ddp"
        return orig_choose_strategy(self)

    def _check_strategy_fallback_with_musa(self: Any) -> None:
        if isinstance(self._accelerator_flag, MUSAAccelerator) or self._accelerator_flag == "musa":
            return
        orig_check_strategy_fallback(self)

    def _check_and_init_precision_with_musa(self: Any) -> Any:
        if (
            (isinstance(self.accelerator, MUSAAccelerator) or self._accelerator_flag == "musa")
            and self._precision_plugin_flag is None
            and self._precision_flag in ("16-mixed", "bf16-mixed")
        ):
            self._validate_precision_choice()
            scaler = torch.amp.GradScaler("musa") if self._precision_flag == "16-mixed" else None
            return MixedPrecision(self._precision_flag, device="musa", scaler=scaler)
        return orig_check_and_init_precision(self)

    Connector._choose_auto_accelerator = _choose_auto_with_musa
    Connector._choose_gpu_accelerator_backend = _choose_gpu_with_musa
    Connector._choose_strategy = _choose_strategy_with_musa
    Connector._check_strategy_and_fallback = _check_strategy_fallback_with_musa
    Connector._check_and_init_precision = _check_and_init_precision_with_musa

    # Register MCCL as default distributed backend for MUSA devices
    if hasattr(_fabric_dist, "_DEVICE_TO_BACKEND_MAPPING"):
        _fabric_dist._DEVICE_TO_BACKEND_MAPPING["musa"] = "mccl"
    else:
        orig_get_backend = _fabric_dist._get_default_process_group_backend_for_device

        def _get_backend_with_musa(device: torch.device) -> str:
            if device.type == "musa":
                return "mccl"
            return orig_get_backend(device)

        _fabric_dist._get_default_process_group_backend_for_device = _get_backend_with_musa
        if hasattr(_pl_ddp, "_get_default_process_group_backend_for_device"):
            _pl_ddp._get_default_process_group_backend_for_device = _get_backend_with_musa

    _LIGHTNING_MUSA_REGISTERED = True


configure_musa_precision()
register_lightning_musa_support()
