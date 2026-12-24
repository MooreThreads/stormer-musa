import copy
import os
import sys
import tempfile
from unittest.mock import patch

import h5py
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torchvision.transforms import transforms

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

# Allow xformers to run even if flash-attn has a newer minor/patch version installed in the environment
os.environ.setdefault("XFORMERS_IGNORE_FLASH_VERSION_CHECK", "1")

from stormer.data.multi_step_datamodule import MultiStepDataRandomizedModule
from stormer.models.hub.stormer import Stormer
from stormer.models.hub.weather_embedding import WeatherEmbedding
from stormer.models.iterative_module import GlobalForecastIterativeModule
from stormer.utils.data_utils import WEIGHT_DICT
from stormer.utils.lr_scheduler import LinearWarmupCosineAnnealingLR
from stormer.utils.metrics import (
    lat_weighted_acc,
    lat_weighted_crps,
    lat_weighted_mse,
    lat_weighted_mse_val,
    lat_weighted_rmse,
    lat_weighted_spread_skill_ratio,
)
from stormer.utils.pos_embed import interpolate_channel_embed, interpolate_pos_embed


NORM_DIR = os.path.join(REPO_ROOT, "normalization_constants")

SAMPLE_VARIABLES = [
    "2m_temperature",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "mean_sea_level_pressure",
    "geopotential_500",
    "geopotential_850",
    "u_component_of_wind_500",
    "v_component_of_wind_500",
    "temperature_500",
    "temperature_850",
    "specific_humidity_500",
    "specific_humidity_850",
]


def _get_gpu_device() -> torch.device:
    if hasattr(torch, "musa") and torch.musa.is_available():
        return torch.device("musa")
    if torch.cuda.is_available():
        return torch.device("cuda")
    pytest.fail("Neither CUDA nor MUSA GPU is available for GPU tests.")


def _sync_gpu(device: torch.device) -> None:
    if device.type == "musa" and hasattr(torch, "musa"):
        torch.musa.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def _load_real_transforms(variables, intervals=(6, 12, 24)):
    norm_mean_raw = dict(np.load(os.path.join(NORM_DIR, "normalize_mean.npz")))
    norm_std_raw = dict(np.load(os.path.join(NORM_DIR, "normalize_std.npz")))
    norm_mean = np.concatenate([norm_mean_raw[v] for v in variables], axis=0).astype(np.float32)
    norm_std = np.concatenate([norm_std_raw[v] for v in variables], axis=0).astype(np.float32)
    inp_transform = transforms.Normalize(norm_mean, norm_std)

    diff_transforms = {}
    for interval in intervals:
        diff_std_raw = dict(np.load(os.path.join(NORM_DIR, f"normalize_diff_std_{interval}.npz")))
        diff_std = np.concatenate([diff_std_raw[v] for v in variables], axis=0).astype(np.float32)
        diff_transforms[interval] = transforms.Normalize(np.zeros_like(diff_std), diff_std)
    return inp_transform, diff_transforms


def _reference_sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, attn_bias=None) -> torch.Tensor:
    # Stormer MemEffAttention passes q, k, v with shape (B, N, H, D); SDPA expects (B, H, N, D).
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        attn_mask=attn_bias,
    )
    return out.transpose(1, 2)


def test_gpu_device_available():
    device = _get_gpu_device()
    x = torch.ones((4, 4), device=device)
    y = x @ x
    _sync_gpu(device)
    assert y.device.type == device.type
    assert torch.allclose(y, torch.full((4, 4), 4.0, device=device))


def test_weather_embedding_gpu_forward_backward_and_subset_vars():
    torch.manual_seed(123)
    device = _get_gpu_device()
    variables = SAMPLE_VARIABLES[:6]
    embed = WeatherEmbedding(
        variables=variables,
        img_size=(16, 32),
        patch_size=4,
        embed_dim=64,
        num_heads=4,
    ).to(device)

    # Full variable set forward/backward
    x_full = torch.randn(2, len(variables), 16, 32, device=device, requires_grad=True)
    tokens_full = embed(x_full, variables)
    assert tokens_full.shape == (2, (16 // 4) * (32 // 4), 64)
    assert tokens_full.device.type == device.type
    assert torch.isfinite(tokens_full).all()

    loss = tokens_full.pow(2).mean()
    loss.backward()
    assert x_full.grad is not None and torch.isfinite(x_full.grad).all()
    assert x_full.grad.abs().max().item() > 0.0
    for name, param in embed.named_parameters():
        assert param.grad is not None, f"Missing gradient on {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient on {name}"

    # Variable subset tokenization & cross-attention aggregation
    embed.zero_grad(set_to_none=True)
    subset_vars = [variables[0], variables[3], variables[5]]
    x_sub = torch.randn(2, len(subset_vars), 16, 32, device=device, requires_grad=True)
    tokens_sub = embed(x_sub, subset_vars)
    assert tokens_sub.shape == (2, 32, 64)
    tokens_sub.sum().backward()
    assert embed.token_embeds[0].proj.weight.grad is not None
    assert embed.token_embeds[3].proj.weight.grad is not None
    assert embed.token_embeds[5].proj.weight.grad is not None
    assert embed.token_embeds[1].proj.weight.grad is None


def test_stormer_gpu_vs_cpu_numerical_parity_forward_backward():
    torch.manual_seed(42)
    device = _get_gpu_device()
    variables = SAMPLE_VARIABLES[:4]

    net_cpu = Stormer(
        in_img_size=(16, 32),
        variables=variables,
        patch_size=4,
        hidden_size=128,
        depth=2,
        num_heads=4,
        mlp_ratio=4.0,
    )
    # Stormer uses adaLN-Zero initialization (zeroing head & modulation linear layers).
    # Populate zero-initialized tensors so step-0 numerical verification covers every block & head gradient.
    with torch.no_grad():
        for _, p in net_cpu.named_parameters():
            if p.abs().max().item() == 0.0:
                p.normal_(0.0, 0.02)
    net_cpu.eval()
    net_gpu = copy.deepcopy(net_cpu).to(device).eval()

    x_cpu = torch.randn(2, len(variables), 16, 32, dtype=torch.float32, requires_grad=True)
    t_cpu = torch.tensor([0.6, 1.2], dtype=torch.float32)
    x_gpu = x_cpu.detach().clone().to(device).requires_grad_(True)
    t_gpu = t_cpu.to(device)

    grad_out_cpu = torch.randn(2, len(variables), 16, 32, dtype=torch.float32)
    grad_out_gpu = grad_out_cpu.to(device)

    with patch("stormer.models.hub.stormer.memory_efficient_attention", side_effect=_reference_sdpa):
        out_cpu = net_cpu(x_cpu, variables, t_cpu)
        (out_cpu * grad_out_cpu).sum().backward()

    out_gpu = net_gpu(x_gpu, variables, t_gpu)
    (out_gpu * grad_out_gpu).sum().backward()
    _sync_gpu(device)

    assert torch.isfinite(out_gpu).all()
    assert torch.allclose(out_gpu.cpu(), out_cpu, rtol=1e-3, atol=1e-4), (
        f"Max forward diff: {(out_gpu.cpu() - out_cpu).abs().max().item()}"
    )
    assert x_gpu.grad is not None and torch.isfinite(x_gpu.grad).all()
    assert torch.allclose(x_gpu.grad.cpu(), x_cpu.grad, rtol=1e-3, atol=1e-4), (
        f"Max input grad diff: {(x_gpu.grad.cpu() - x_cpu.grad).abs().max().item()}"
    )

    for (name_cpu, p_cpu), (name_gpu, p_gpu) in zip(
        net_cpu.named_parameters(), net_gpu.named_parameters()
    ):
        assert name_cpu == name_gpu
        assert p_gpu.grad is not None, f"Missing GPU grad for {name_gpu}"
        assert torch.isfinite(p_gpu.grad).all(), f"Non-finite GPU grad for {name_gpu}"
        assert torch.allclose(p_gpu.grad.cpu(), p_cpu.grad, rtol=2e-3, atol=2e-4), (
            f"Grad mismatch on {name_gpu}: max diff {(p_gpu.grad.cpu() - p_cpu.grad).abs().max().item()}"
        )


def test_stormer_adaln_zero_convergence_and_amp_on_gpu():
    torch.manual_seed(7)
    device = _get_gpu_device()
    variables = SAMPLE_VARIABLES[:4]

    net = Stormer(
        in_img_size=(16, 32),
        variables=variables,
        patch_size=4,
        hidden_size=128,
        depth=2,
        num_heads=4,
        mlp_ratio=4.0,
    ).to(device)

    x = torch.randn(2, len(variables), 16, 32, device=device)
    target = torch.randn(2, len(variables), 16, 32, device=device)
    time_interval = torch.tensor([0.6, 1.2], device=device)

    # At initialization, adaLN-Zero forces the output head to zero.
    with torch.no_grad():
        init_out = net(x, variables, time_interval)
        assert torch.allclose(init_out, torch.zeros_like(init_out), atol=1e-7)

    optimizer = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-5)
    scheduler = LinearWarmupCosineAnnealingLR(
        optimizer, warmup_epochs=2, max_epochs=6, warmup_start_lr=5e-4, eta_min=1e-5
    )

    losses = []
    for _ in range(6):
        optimizer.zero_grad(set_to_none=True)
        pred = net(x, variables, time_interval)
        loss = F.mse_loss(pred, target)
        loss.backward()
        optimizer.step()
        scheduler.step()
        losses.append(loss.item())

    _sync_gpu(device)
    assert all(np.isfinite(l) for l in losses)
    assert losses[-1] < losses[0], f"Expected training loss to decrease, got {losses}"
    # Confirm gradients reached interior transformer blocks after unfreezing adaLN-Zero gates
    assert net.blocks[0].attn.qkv.weight.grad is not None
    assert net.blocks[0].attn.qkv.weight.grad.norm().item() > 0.0
    assert net.blocks[0].mlp.fc1.weight.grad is not None
    assert net.blocks[0].mlp.fc1.weight.grad.norm().item() > 0.0

    # Test mixed precision (autocast fp16) forward + backward
    amp_device_type = device.type
    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type=amp_device_type, dtype=torch.float16):
        amp_pred = net(x, variables, time_interval)
        amp_loss = F.mse_loss(amp_pred, target)
    amp_loss.backward()
    _sync_gpu(device)
    assert torch.isfinite(amp_loss)
    assert all(
        torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None
    )


def test_global_forecast_iterative_module_and_metrics_on_gpu():
    torch.manual_seed(99)
    device = _get_gpu_device()
    # Use odd height H=31 with patch_size=4 to exercise top-padding and cropping in GlobalForecastIterativeModule.
    variables = SAMPLE_VARIABLES[:6]

    inp_transform, diff_transforms = _load_real_transforms(variables, intervals=(6, 12, 24))
    lat = np.linspace(-90.0, 90.0, 31, dtype=np.float32)
    lon = np.linspace(0.0, 360.0, 64, endpoint=False, dtype=np.float32)

    net = Stormer(
        in_img_size=(31, 64),
        variables=variables,
        patch_size=4,
        hidden_size=128,
        depth=2,
        num_heads=4,
        mlp_ratio=4.0,
    )
    module = GlobalForecastIterativeModule(net=net, weighted_loss=True, lr=1e-3).to(device)
    module.set_lat_lon(lat, lon)
    module.set_transforms(inp_transform, diff_transforms)
    module.set_base_intervals_and_lead_times([6, 12, 24], [12, 24])

    # Verify replace_constant() zeros out constant variables on GPU
    dummy_yhat = torch.ones(2, 2, 8, 8, device=device)
    replaced = module.replace_constant(dummy_yhat.clone(), ["2m_temperature", "land_sea_mask"])
    assert torch.all(replaced[:, 0] == 1.0)
    assert torch.all(replaced[:, 1] == 0.0)

    bsz, steps, num_vars, h, w = 2, 2, len(variables), 31, 64
    x = torch.randn(bsz, num_vars, h, w, device=device, requires_grad=True)
    gt_diff = torch.randn(bsz, steps, num_vars, h, w, device=device)
    mean_diff = torch.zeros(bsz, num_vars, device=device)
    std_diff = (
        torch.from_numpy(diff_transforms[6].std)
        .to(device=device, dtype=torch.float32)
        .unsqueeze(0)
        .repeat(bsz, 1)
    )
    interval_tensors = torch.full((bsz, steps), 0.6, device=device)

    # Multi-step autoregressive training forward + latitude-weighted loss backward
    norm_diffs = module.forward_train(x, variables, interval_tensors, mean_diff, std_diff)
    assert len(norm_diffs) == steps
    for step_diff in norm_diffs:
        assert step_diff.shape == (bsz, num_vars, h, w)

    pred_flat = torch.stack(norm_diffs, dim=1).flatten(0, 1)
    gt_flat = gt_diff.flatten(0, 1)

    # Weighted loss check on pressure/surface variables in WEIGHT_DICT
    loss_dict = lat_weighted_mse(
        pred_flat,
        gt_flat,
        variables,
        lat,
        weighted=True,
        weight_dict=WEIGHT_DICT,
    )
    loss = loss_dict["w_mse_aggregate"]
    assert torch.isfinite(loss) and loss.item() > 0.0
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    # Multi-step autoregressive validation rollout
    module.eval()
    with torch.no_grad():
        val_pred_6 = module.forward_validation(x.detach(), variables, interval=6, steps=2)
        val_pred_12 = module.forward_validation(x.detach(), variables, interval=12, steps=1)
        assert val_pred_6.shape == (bsz, num_vars, h, w)
        assert val_pred_12.shape == (bsz, num_vars, h, w)
        assert torch.isfinite(val_pred_6).all()
        assert torch.isfinite(val_pred_12).all()

        # Verify evaluation metrics on GPU (MSE, RMSE, ACC, CRPS, Spread-Skill Ratio)
        rev_t_metric = module.reverse_inp_transform
        y_val = torch.randn(bsz, num_vars, h, w, device=device)
        p_val = val_pred_6

        mse_val = lat_weighted_mse_val(
            p_val, y_val, rev_t_metric, variables, lat, "12_hrs", weighted=True, weight_dict=WEIGHT_DICT
        )
        rmse_val = lat_weighted_rmse(
            p_val, y_val, rev_t_metric, variables, lat, "12_hrs", weighted=True, weight_dict=WEIGHT_DICT
        )
        clim = torch.zeros(num_vars, h, w, device=device)
        acc_val = lat_weighted_acc(p_val, y_val, rev_t_metric, variables, lat, clim, "12_hrs")

        ens_pred = torch.stack(
            [
                val_pred_6,
                val_pred_12 + 0.05 * torch.randn_like(p_val),
            ],
            dim=1,
        )  # [B, N=2, V, H, W]
        crps_val = lat_weighted_crps(ens_pred, y_val, rev_t_metric, variables, lat, "12_hrs")
        ssr_val = lat_weighted_spread_skill_ratio(ens_pred, y_val, rev_t_metric, variables, lat, "12_hrs")

        for d in (mse_val, rmse_val, acc_val, crps_val, ssr_val):
            assert len(d) > 0
            for k, v in d.items():
                assert torch.isfinite(v), f"Metric {k} produced non-finite value {v}"


def test_hdf5_datamodule_and_pos_embed_interpolation_pipeline_on_gpu():
    torch.manual_seed(2024)
    device = _get_gpu_device()
    variables = SAMPLE_VARIABLES[:4]
    h, w = 16, 32

    with tempfile.TemporaryDirectory() as tmpdir:
        # Copy real normalization constants & create lat/lon
        for fname in (
            "normalize_mean.npz",
            "normalize_std.npz",
            "normalize_diff_std_6.npz",
            "normalize_diff_std_12.npz",
        ):
            src = os.path.join(NORM_DIR, fname)
            dst = os.path.join(tmpdir, fname)
            with open(src, "rb") as f_src, open(dst, "wb") as f_dst:
                f_dst.write(f_src.read())

        np.save(os.path.join(tmpdir, "lat.npy"), np.linspace(-90.0, 90.0, h, dtype=np.float32))
        np.save(os.path.join(tmpdir, "lon.npy"), np.linspace(0.0, 360.0, w, endpoint=False, dtype=np.float32))

        for split in ("train", "val", "test"):
            split_dir = os.path.join(tmpdir, split)
            os.makedirs(split_dir, exist_ok=True)
            for idx in range(6):
                h5_path = os.path.join(split_dir, f"2020_{idx:04d}.h5")
                with h5py.File(h5_path, "w") as hf:
                    grp = hf.create_group("input")
                    for v in variables:
                        grp.create_dataset(v, data=np.random.randn(h, w).astype(np.float32))

        dm = MultiStepDataRandomizedModule(
            root_dir=tmpdir,
            variables=variables,
            list_train_intervals=[6, 12],
            steps=1,
            val_lead_times=[6, 12],
            data_freq=6,
            batch_size=2,
            val_batch_size=2,
            num_workers=0,
        )
        dm.setup()

        train_batch = next(iter(dm.train_dataloader()))
        inp, gt_diff, mean_diff, std_diff, interval, batch_vars = train_batch
        inp = inp.to(device)
        gt_diff = gt_diff.to(device)
        mean_diff = mean_diff.to(device)
        std_diff = std_diff.to(device)
        interval = interval.to(device)

        net = Stormer(
            in_img_size=(h, w),
            variables=variables,
            patch_size=4,
            hidden_size=64,
            depth=2,
            num_heads=4,
        )
        module = GlobalForecastIterativeModule(net=net, weighted_loss=True).to(device)
        module.set_lat_lon(*dm.get_lat_lon())
        module.set_transforms(*dm.get_transforms())
        module.set_base_intervals_and_lead_times([6, 12], [6, 12])

        pred_diffs = module.forward_train(inp, batch_vars, interval, mean_diff, std_diff)
        loss = lat_weighted_mse(
            torch.stack(pred_diffs, dim=1).flatten(0, 1),
            gt_diff.flatten(0, 1),
            batch_vars,
            module.lat,
            weighted=True,
            weight_dict=WEIGHT_DICT,
        )["w_mse_aggregate"]
        loss.backward()
        _sync_gpu(device)
        assert torch.isfinite(loss)

        # Also test position & channel embedding interpolation utility on GPU tensors
        ckpt_state = {
            "net.embedding.pos_embed": net.embedding.pos_embed.detach().clone(),
            "net.channel_embed": net.embedding.channel_embed.detach().clone(),
        }
        interpolate_pos_embed(net, ckpt_state, new_size=(32, 64))
        interpolate_channel_embed(ckpt_state, new_len=2)
        assert ckpt_state["net.embedding.pos_embed"].shape == (1, (32 // 4) * (64 // 4), 64)
        assert ckpt_state["net.channel_embed"].shape == (1, 2, 64)
