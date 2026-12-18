from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.autograd import Function


class _GradientReverse(Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: float) -> torch.Tensor:
        ctx.alpha = float(alpha)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.alpha * grad_output, None


def gradient_reverse(x: torch.Tensor, alpha: float) -> torch.Tensor:
    return _GradientReverse.apply(x, alpha)


def classifier_head(latent: int, classes: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(latent, 256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, 128),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(128, classes),
    )


def rpm_head(latent: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(latent, 64), nn.ReLU(), nn.Linear(64, 1))


def rpm_adversary(latent: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(latent, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, 4)
    )


class DirectSplitMixin:
    latent_dim = 16
    diagnosis_dim = 8
    context_dim = 8

    @staticmethod
    def split(z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if z.ndim != 2 or z.shape[1] != 16:
            raise ValueError(f"Expected z [B,16], found {tuple(z.shape)}")
        return z[:, :8], z[:, 8:16]


class CNNXCDNEDR2(DirectSplitMixin, nn.Module):
    display_name = "CNN-XCDN-ED-R2"

    def __init__(self, channels: int, length: int, classes: int):
        super().__init__()
        self.channels = channels
        self.length = length
        self.lengths = [length]
        for _ in range(3):
            self.lengths.append((self.lengths[-1] + 1) // 2)
        t1, t2, t3 = self.lengths[1:]
        self.feature_extractor = nn.Sequential(
            nn.Conv1d(channels, 64, 5, 2, 2),
            nn.GroupNorm(8, 64),
            nn.ReLU(),
            nn.Conv1d(64, 32, 5, 2, 2),
            nn.GroupNorm(8, 32),
            nn.ReLU(),
            nn.Conv1d(32, 16, 5, 2, 2),
            nn.GroupNorm(8, 16),
            nn.ReLU(),
            nn.Flatten(),
        )
        self.latent_linear = nn.Linear(16 * t3, 16)
        self.latent_to_decoder = nn.Sequential(nn.Linear(16, 16 * t3), nn.ReLU())

        desired = [t2, t1, length]
        current = [t3, t2, t1]
        output_padding = [target - (2 * source - 1) for source, target in zip(current, desired)]
        if any(value not in (0, 1) for value in output_padding):
            raise ValueError(f"Invalid mirror output padding: {output_padding}")
        self.output_padding = output_padding
        self.decoder = nn.Sequential(
            nn.Unflatten(1, (16, t3)),
            nn.ConvTranspose1d(16, 32, 5, 2, 2, output_padding=output_padding[0]),
            nn.GroupNorm(8, 32),
            nn.ReLU(),
            nn.ConvTranspose1d(32, 64, 5, 2, 2, output_padding=output_padding[1]),
            nn.GroupNorm(8, 64),
            nn.ReLU(),
            nn.ConvTranspose1d(64, channels, 5, 2, 2, output_padding=output_padding[2]),
        )
        self.classifier = classifier_head(8, classes)
        self.rpm_head = rpm_head(8)
        self.rpm_bin_adversary = rpm_adversary(8)
        self.class_adversary = classifier_head(8, classes)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.latent_linear(self.feature_extractor(x))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.latent_to_decoder(z))

    def forward(self, x: torch.Tensor, grl_alpha: float = 0.0, reconstruct: bool = True) -> dict[str, Any]:
        z = self.encode(x)
        z_c, z_d = self.split(z)
        return {
            "z": z,
            "z_c": z_c,
            "z_d": z_d,
            "logits": self.classifier(z_c),
            "rpm_hat": self.rpm_head(z_d).squeeze(1),
            "rpm_bin_logits": self.rpm_bin_adversary(gradient_reverse(z_c, grl_alpha)),
            "reverse_class_logits": self.class_adversary(gradient_reverse(z_d, grl_alpha)),
            "reconstruction": self.decode(z) if reconstruct else None,
        }


class TransformerXCDNEDR2(DirectSplitMixin, nn.Module):
    display_name = "Transformer-XCDN-ED-R2"

    def __init__(self, channels: int, length: int, classes: int):
        super().__init__()
        self.channels = channels
        self.length = length
        self.d_model = 128
        self.input_embedding = nn.Linear(channels, self.d_model)
        self.encoder_positions = nn.Parameter(torch.empty(length, self.d_model))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=4,
            dim_feedforward=256,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=2, norm=nn.LayerNorm(self.d_model)
        )
        self.latent_linear = nn.Linear(self.d_model, 16)
        self.latent_to_memory = nn.Linear(16, 4 * self.d_model)
        self.decoder_queries = nn.Parameter(torch.empty(length, self.d_model))
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=self.d_model,
            nhead=4,
            dim_feedforward=256,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(
            decoder_layer, num_layers=2, norm=nn.LayerNorm(self.d_model)
        )
        self.output_projection = nn.Linear(self.d_model, channels)
        self.classifier = classifier_head(8, classes)
        self.rpm_head = rpm_head(8)
        self.rpm_bin_adversary = rpm_adversary(8)
        self.class_adversary = classifier_head(8, classes)

    def encode_hidden(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = self.input_embedding(x.transpose(1, 2))
        tokens = tokens + self.encoder_positions.unsqueeze(0)
        hidden = self.encoder(tokens)
        pooled = hidden.mean(dim=1)
        return self.latent_linear(pooled), hidden

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        z, _ = self.encode_hidden(x)
        return z

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        batch = z.shape[0]
        memory = self.latent_to_memory(z).reshape(batch, 4, self.d_model)
        target = self.decoder_queries.unsqueeze(0).expand(batch, -1, -1)
        decoded = self.decoder(target, memory)
        return self.output_projection(decoded).transpose(1, 2)

    def forward(self, x: torch.Tensor, grl_alpha: float = 0.0, reconstruct: bool = True) -> dict[str, Any]:
        z = self.encode(x)
        z_c, z_d = self.split(z)
        return {
            "z": z,
            "z_c": z_c,
            "z_d": z_d,
            "logits": self.classifier(z_c),
            "rpm_hat": self.rpm_head(z_d).squeeze(1),
            "rpm_bin_logits": self.rpm_bin_adversary(gradient_reverse(z_c, grl_alpha)),
            "reverse_class_logits": self.class_adversary(gradient_reverse(z_d, grl_alpha)),
            "reconstruction": self.decode(z) if reconstruct else None,
        }


@dataclass
class InitializationRecord:
    name: str
    shape: list[int]
    role: str
    rule: str
    sha256: str


def _tensor_hash(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def initialize_explicit(model: nn.Module, seed: int) -> list[dict[str, Any]]:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    initialized: set[int] = set()
    rules: dict[int, tuple[str, str]] = {}

    def mark(param: nn.Parameter | None, role: str, rule: str) -> None:
        if param is None:
            return
        ident = id(param)
        if ident in initialized:
            raise RuntimeError(f"Parameter initialized twice: {role}")
        initialized.add(ident)
        rules[ident] = (role, rule)

    for module_name, module in model.named_modules():
        if isinstance(module, nn.MultiheadAttention):
            if module.in_proj_weight is not None:
                d = module.embed_dim
                with torch.no_grad():
                    for block in module.in_proj_weight.split(d, dim=0):
                        nn.init.xavier_uniform_(block, gain=1.0, generator=generator)
                mark(module.in_proj_weight, f"{module_name}.qkv_weight", "xavier_uniform_gain_1_independent_qkv_blocks")
            for name in ("in_proj_bias", "bias_k", "bias_v"):
                param = getattr(module, name, None)
                if param is not None:
                    nn.init.zeros_(param)
                    mark(param, f"{module_name}.{name}", "zeros")
        elif isinstance(module, (nn.Linear, nn.Conv1d, nn.ConvTranspose1d)):
            nn.init.xavier_uniform_(module.weight, gain=1.0, generator=generator)
            mark(module.weight, f"{module_name}.weight", "xavier_uniform_gain_1")
            if module.bias is not None:
                nn.init.zeros_(module.bias)
                mark(module.bias, f"{module_name}.bias", "zeros")
        elif isinstance(module, (nn.LayerNorm, nn.GroupNorm)):
            if module.weight is not None:
                nn.init.ones_(module.weight)
                mark(module.weight, f"{module_name}.weight", "ones")
            if module.bias is not None:
                nn.init.zeros_(module.bias)
                mark(module.bias, f"{module_name}.bias", "zeros")

    for name, param in model.named_parameters():
        if id(param) in initialized:
            continue
        if any(token in name for token in ("encoder_positions", "decoder_queries")):
            nn.init.normal_(param, mean=0.0, std=0.02, generator=generator)
            mark(param, name, "normal_mean_0_std_0.02")
        else:
            raise RuntimeError(f"Unregistered initialization rule for {name} {tuple(param.shape)}")

    registry = []
    for name, param in model.named_parameters():
        role, rule = rules[id(param)]
        registry.append(
            InitializationRecord(name, list(param.shape), role, rule, _tensor_hash(param)).__dict__
        )
    if len(initialized) != len(list(model.parameters())):
        raise RuntimeError("Incomplete initialization registry")
    return registry


def build_model(
    backbone: str, channels: int, length: int, classes: int, seed: int
) -> tuple[nn.Module, list[dict[str, Any]]]:
    if backbone == "cnn_ed":
        model: nn.Module = CNNXCDNEDR2(channels, length, classes)
    elif backbone == "transformer_ed":
        model = TransformerXCDNEDR2(channels, length, classes)
    else:
        raise ValueError(backbone)
    return model, initialize_explicit(model, seed)
