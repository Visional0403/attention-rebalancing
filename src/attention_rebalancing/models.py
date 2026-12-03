"""The four backbones and task heads used in the paper."""

from collections import defaultdict
from types import MethodType

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn
from torch.autograd import forward_ad
from torch.nn import functional as F
from transformers import HieraConfig, HieraModel, SegformerConfig, SegformerForSemanticSegmentation
from transformers.models.hiera.modeling_hiera import unroll

from .attention import rebalanced_attention
from .response import endpoint_attention


def _grid(height, width, device=None):
    y, x = torch.meshgrid(torch.arange(height, device=device), torch.arange(width, device=device), indexing="ij")
    return torch.stack((y.flatten(), x.flatten()), dim=1)


def _classify(classifier, value):
    primal, tangent = forward_ad.unpack_dual(value)
    device = value.device.type
    if tangent is None or not torch.is_autocast_enabled(device):
        return classifier(value)
    # Apply the same BF16 pointwise map to the primal and tangent. Its bias has zero slope.
    dtype = torch.get_autocast_dtype(device)
    with torch.autocast(device, enabled=False):
        weight = classifier.weight.to(dtype)
        bias = classifier.bias.to(dtype) if classifier.bias is not None else None
        prediction = F.conv2d(primal.to(dtype), weight, bias)
        slope = F.conv2d(tangent.to(dtype), weight)
    return forward_ad.make_dual(prediction, slope)


class SquareRead:
    """Query-centred support, shifted inwards at the image boundary."""

    def __init__(self, query_pixels, key_grid, side, key_stride, offset=0, key_coordinates=None):
        self.height, self.width = key_grid
        self.shape = min(side // key_stride, self.height), min(side // key_stride, self.width)
        self.query_pixels = query_pixels
        self.key_stride = key_stride
        self.row_major = key_coordinates is None
        if key_coordinates is None:
            key_coordinates = _grid(self.height, self.width, query_pixels.device)
        self.keys = key_coordinates
        self.lower = (query_pixels - side // 2 - offset + key_stride - 1) // key_stride
        self.lower = torch.minimum(self.lower.clamp_min(0), self.lower.new_tensor(key_grid) - self.lower.new_tensor(self.shape))
        self.packed_plans = {}
        self.shared_plans = {}
        self.full_mask = None

    def __call__(self, start, stop):
        full = not self.row_major and start == 0 and stop == len(self.lower)
        if full and self.full_mask is not None:
            return self.full_mask
        lower = self.lower[start:stop, None]
        upper = lower + lower.new_tensor(self.shape)
        mask = ((self.keys >= lower) & (self.keys < upper)).all(dim=-1)
        if full:
            self.full_mask = mask
        return mask

    def groups(self, heads, channels, batch):
        """Pack queries that share a window and keep each score batch bounded."""
        shape = heads, channels, batch
        if shape not in self.packed_plans:
            self.packed_plans[shape] = tuple(self._packed_batches(*shape))
        return self.packed_plans[shape]

    def _packed_batches(self, heads, channels, batch):
        height, width = self.shape
        keys_per_group = height * width
        offsets = (np.arange(height)[:, None] * self.width + np.arange(width)).ravel()
        corners, indices, counts = np.unique(self.lower.cpu().numpy(), axis=0, return_inverse=True, return_counts=True)
        order = np.argsort(indices.reshape(-1), kind="stable")
        starts = np.cumsum(counts) - counts
        key_starts = corners[:, 0] * self.width + corners[:, 1]
        for size in np.unique(counts):
            group_ids = np.flatnonzero(counts == size)
            per_batch = max(1, (1 << 22) // (batch * heads * max(size, channels) * keys_per_group))
            for first in range(0, len(group_ids), per_batch):
                group = group_ids[first:first + per_batch]
                queries = order[starts[group, None] + np.arange(size)]
                keys = key_starts[group, None] + offsets
                yield tuple(torch.as_tensor(x, device=self.lower.device) for x in (queries, keys))

    def shared_groups(self, heads, batch):
        """Group nearby queries and gather their candidate keys once per group."""
        shape = heads, batch
        if shape not in self.shared_plans:
            self.shared_plans[shape] = tuple(self._shared_batches(*shape))
        return self.shared_plans[shape]

    def _shared_batches(self, heads, batch):
        window = np.asarray(self.shape)
        pixels = self.query_pixels.cpu().numpy()
        if self.row_major:
            y, x = (np.unique(axis, return_inverse=True) for axis in pixels.T)
            coordinates = np.column_stack((y[1], x[1]))
            step = (window // 4) * np.array((len(y[0]), len(x[0]))) // (self.height, self.width)
        else:
            coordinates = pixels // self.key_stride
            step = window // 4
        cell = (coordinates - coordinates.min(0)) // np.maximum(step, 1)
        _, labels = np.unique(cell, axis=0, return_inverse=True)
        labels = labels.reshape(-1)
        order = np.argsort(labels, kind="stable")
        cuts = np.flatnonzero(np.diff(labels[order])) + 1

        lower = self.lower.cpu().numpy()
        key_coordinates = self.keys.cpu().numpy()
        key_grid = np.empty((self.height, self.width), dtype=np.int64)
        key_grid[tuple(key_coordinates.T)] = np.arange(len(key_coordinates))
        by_size = defaultdict(list)
        for queries in np.split(order, cuts):
            allowed_from = lower[queries]
            start = allowed_from.min(0)
            stop = allowed_from.max(0) + window
            keys = key_grid[start[0]:stop[0], start[1]:stop[1]].ravel()
            if not self.row_major:
                keys = np.sort(keys)
            coords = key_coordinates[keys]
            shift = coords[None] - allowed_from[:, None]
            allowed = ((0 <= shift) & (shift < window)).all(-1)
            if not self.row_major:
                used = allowed.any(0)
                keys, allowed = keys[used], allowed[:, used]
            by_size[(len(queries), len(keys))].append((queries, keys, allowed))

        for (queries, keys), groups in by_size.items():
            per_batch = max(1, 4_194_304 // (batch * heads * queries * keys))
            for start in range(0, len(groups), per_batch):
                values = zip(*groups[start:start + per_batch])
                yield tuple(torch.as_tensor(np.stack(items), device=self.lower.device) for items in values)


def _read(query, key, value, support, strength, operator, *, regular=True):
    batches, heads, _, channels = query.shape
    if operator is endpoint_attention:
        packed = support.groups(heads, channels, batches) if regular else None
        shared = (lambda: support.shared_groups(heads, batches)) if strength == 0 else None
        return operator(query, key, value, support, strength, packed_groups=packed,
                        shared_groups=shared, masked_sdpa=not regular)
    if operator is rebalanced_attention and not isinstance(strength, torch.Tensor):
        packed = (support.groups(heads, channels, batches) if strength != 1 else ()) if regular else None
        return operator(query, key, value, support, strength, packed_groups=packed, masked_sdpa=not regular)
    return operator(query, key, value, support, strength)


def _segformer_attention(module, state, height, width, output_attentions=False):
    batch, tokens, channels = state.shape
    heads = module.num_attention_heads
    reduction = module.sr_ratio
    context = state
    if reduction > 1:
        context = module.sr(state.transpose(1, 2).reshape(batch, channels, height, width))
        context = module.layer_norm(context.flatten(2).transpose(1, 2))

    def split(tensor):
        return tensor.reshape(batch, -1, heads, channels // heads).transpose(1, 2)

    query, key, value = split(module.query(state)), split(module.key(context)), split(module.value(context))
    support, strength, operator = module.read_settings
    result = _read(query, key, value, support, strength, operator)
    return (result.transpose(1, 2).reshape(batch, tokens, channels),)


class SegFormer(nn.Module):
    def __init__(self, classes):
        super().__init__()
        config = SegformerConfig(num_labels=classes, decoder_hidden_size=256, classifier_dropout_prob=0.1)
        self.net = SegformerForSemanticSegmentation(config)
        self.supports = {}
        for blocks in self.net.segformer.encoder.block:
            for block in blocks:
                layer = block.attention.self
                layer.forward = MethodType(_segformer_attention, layer)

    def forward(self, image, strength, window=512, operator=rebalanced_attention):
        encoder = self.net.segformer.encoder
        features = []
        for stage, (embed, blocks, norm) in enumerate(zip(encoder.patch_embeddings, encoder.block, encoder.layer_norm)):
            image, height, width = embed(image)
            for block in blocks:
                layer = block.attention.self
                reduction = layer.sr_ratio
                key = (stage, height, width, reduction, window, image.device)
                if key not in self.supports:
                    stride = 4 * 2 ** stage
                    self.supports[key] = SquareRead(
                        _grid(height, width, image.device) * stride, (height // reduction, width // reduction),
                        window, stride * reduction, (reduction - 1) * stride // 2)
                layer.read_settings = self.supports[key], strength, operator
                image = block(image, height, width, False)[0]
            image = norm(image).reshape(image.shape[0], height, width, -1).permute(0, 3, 1, 2).contiguous()
            features.append(image)
        head = self.net.decode_head
        target_size = features[0].shape[-2:]
        total = 0
        channels = head.config.decoder_hidden_size
        # Fuse the two pointwise maps before resizing the feature grids.
        for stage, (feature, projection) in enumerate(zip(features, head.linear_c)):
            start = (3 - stage) * channels
            fusion = head.linear_fuse.weight[:, start:start + channels, 0, 0]
            part = F.conv2d(feature, (fusion @ projection.proj.weight)[:, :, None, None], fusion @ projection.proj.bias)
            total = total + F.interpolate(part, target_size, mode="bilinear", align_corners=False)
        return _classify(head.classifier, head.dropout(head.activation(head.batch_norm(total))))


class PatchEmbed(nn.Module):
    def __init__(self, channels, patch):
        super().__init__()
        self.proj = nn.Conv2d(3, channels, patch, stride=patch)

    def forward(self, image):
        return self.proj(image).flatten(2).transpose(1, 2)


class LayerScale(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(channels))

    def forward(self, value):
        return value * self.gamma.to(value.dtype)


class Block(nn.Module):
    def __init__(self, channels, heads, layer_scale=False):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(channels, eps=1e-6)
        self.attn = nn.Module()
        self.attn.qkv = nn.Linear(channels, 3 * channels)
        self.attn.proj = nn.Linear(channels, channels)
        self.norm2 = nn.LayerNorm(channels, eps=1e-6)
        self.mlp = nn.Module()
        self.mlp.fc1 = nn.Linear(channels, 4 * channels)
        self.mlp.fc2 = nn.Linear(4 * channels, channels)
        self.ls1 = LayerScale(channels) if layer_scale else nn.Identity()
        self.ls2 = LayerScale(channels) if layer_scale else nn.Identity()

    def forward(self, state, support, strength, operator):
        batch, count, channels = state.shape
        qkv = self.attn.qkv(self.norm1(state)).reshape(batch, count, 3, self.heads, channels // self.heads)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        message = _read(query, key, value, support, strength, operator)
        state = state + self.ls1(self.attn.proj(message.transpose(1, 2).reshape(batch, count, channels)))
        return state + self.ls2(self.mlp.fc2(F.gelu(self.mlp.fc1(self.norm2(state)))))


class SegmentationHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Conv2d(192, 128, 1)
        self.batch_norm = nn.BatchNorm2d(128)
        self.dropout = nn.Dropout(0.1)
        self.classes = nn.Conv2d(128, 8 * 4 ** 2, 1)

    def forward(self, feature):
        return F.pixel_shuffle(_classify(self.classes, self.dropout(F.gelu(self.batch_norm(self.proj(feature))))), 4)


def _encode(model, image, position, patch, window, strength, operator):
    height, width = (side // patch for side in image.shape[-2:])
    key = (height, width, window, image.device)
    if key not in model.supports:
        model.supports[key] = SquareRead(_grid(height, width, image.device) * patch, (height, width), window, patch)
    support = model.supports[key]
    state = model.patch_embed(image)
    state = state + position.to(state.dtype)
    for block in model.blocks:
        state = block(state, support, strength, operator)
    return model.norm(state).transpose(1, 2).reshape(image.shape[0], -1, height, width)


class DeiTSegmentation(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Module()
        self.net.supports = {}
        self.net.patch_embed = PatchEmbed(192, 16)
        self.net.blocks = nn.ModuleList(Block(192, 3) for _ in range(12))
        self.net.norm = nn.LayerNorm(192, eps=1e-6)
        self.net.decode_head = SegmentationHead()
        self.net.register_buffer("position_2k", torch.zeros(1, 128, 128, 192))

    def forward(self, image, strength, window=512, operator=rebalanced_attention):
        height, width = (size // 16 for size in image.shape[-2:])
        positions = self.net.position_2k[:, :height, :width].reshape(1, -1, 192)
        return self.net.decode_head(_encode(self.net, image, positions, 16, window, strength, operator))


class PatchDepth(nn.Module):
    def __init__(self, image_size, dino=False):
        super().__init__()
        channels, heads, layers, patch = (1024, 16, 24, 14) if dino else (192, 3, 12, 16)
        self.patch = patch
        self.supports = {}
        height, width = ((side + patch - 1) // patch for side in image_size)
        self.patch_embed = PatchEmbed(channels, patch)
        self.blocks = nn.ModuleList(Block(channels, heads, layer_scale=dino) for _ in range(layers))
        self.norm = nn.LayerNorm(channels, eps=1e-6)
        self.head = nn.Sequential(nn.Conv2d(channels, 128, 1), nn.GELU(),
                                  nn.Conv2d(128, patch ** 2, 1), nn.PixelShuffle(patch))
        self.register_buffer("position", torch.zeros(1, height * width, channels))

    def forward(self, image, strength, window=224, operator=rebalanced_attention):
        height, width = image.shape[-2:]
        padding = (0, -width % self.patch, 0, -height % self.patch)
        image = F.pad(image, padding, mode="replicate") if any(padding) else image
        features = _encode(self, image, self.position, self.patch, window, strength, operator)
        return self.head(features)[..., :height, :width].float()


def _hiera_attention(module, state, head_mask=None, output_attentions=False):
    batch, count, _ = state.shape
    qkv = module.qkv(state).reshape(batch, count, 3, module.num_heads, module.head_dim)
    query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
    if module.query_stride > 1:
        query = query.reshape(batch, module.num_heads, module.query_stride, -1, module.head_dim).max(dim=2).values
    support, strength, operator = module.read_settings
    message = _read(query, key, value, support, strength, operator, regular=False)
    return module.proj(message.transpose(1, 2).reshape(batch, -1, module.hidden_size_output)), None


class HieraDepth(nn.Module):
    def __init__(self):
        super().__init__()
        config = HieraConfig(embed_dim=96, depths=[1, 2, 7, 2], num_heads=[1, 2, 4, 8], hidden_size=768,
                             masked_unit_attention=[True, True, False, False], drop_path_rate=0.0,
                             use_separate_position_embedding=False)
        self.net = HieraModel(config)
        self.supports = {}
        self.net.pooler = nn.Identity()
        self.head = nn.Sequential(nn.LayerNorm(768, eps=config.layer_norm_eps), nn.Linear(768, 128),
                                  nn.GELU(), nn.Linear(128, 32 ** 2))
        for stage in self.net.encoder.stages:
            for layer in stage.layers:
                if not layer.attn.use_mask_unit_attn:
                    layer.attn.forward = MethodType(_hiera_attention, layer.attn)

    def forward(self, image, strength, window=224, operator=rebalanced_attention):
        height, width = image.shape[-2:]
        layout = (height, width), self.net.config.patch_stride, self.net.unroll_schedule
        key = (height, width, window, image.device)
        if key not in self.supports:
            self.supports[key] = self._supports(layout, window, image.device)
        for attention, support in self.supports[key]:
            attention.read_settings = support, strength, operator
        embed, _, _ = self.net.embeddings(image, interpolate_pos_encoding=True)
        hidden = self.net.encoder(unroll(embed, *layout), return_dict=False)[0]
        depth = self.head(hidden).transpose(1, 2).reshape(image.shape[0], 32 ** 2, height // 32, width // 32)
        return F.pixel_shuffle(depth, 32).float()

    def _supports(self, layout, window, device):
        height, width = layout[0]
        coordinates = unroll(_grid(height // 4, width // 4, device)[None], *layout)[0]
        stride = 4
        supports = []
        for stage in self.net.encoder.stages:
            for layer in stage.layers:
                attention = layer.attn
                queries = coordinates.reshape(attention.query_stride, -1, 2).amin(0)
                if not attention.use_mask_unit_attn:
                    side = window // stride
                    keys, query = coordinates // (stride // 4), queries // (stride // 4)
                    support = SquareRead(query * stride, (height // stride, width // stride), side * stride,
                                         stride, key_coordinates=keys)
                    supports.append((attention, support))
                coordinates = queries
                stride *= int(attention.query_stride ** 0.5)
        return supports


def load_model(backbone, dataset, weights, device):
    """Construct a task model and load the published tensor state."""
    if backbone == "segformer_b0":
        model = SegFormer(8 if dataset == "uavid" else 6)
    elif backbone == "deit_tiny" and dataset == "uavid":
        model = DeiTSegmentation()
    elif backbone == "hiera_tiny":
        model = HieraDepth()
    elif backbone == "deit_tiny":
        size = (1216, 1936) if dataset == "ddad" else (480, 640)
        model = PatchDepth(size)
    elif backbone == "dinov2_l":
        with torch.device("meta"):
            model = PatchDepth((480, 640), dino=True)
    else:
        raise ValueError(f"Unknown backbone: {backbone}")
    model.load_state_dict(load_file(weights), assign=True)
    return model.to(device).eval()
