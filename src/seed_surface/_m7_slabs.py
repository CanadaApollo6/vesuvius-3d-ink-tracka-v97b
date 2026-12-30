"""Small-memory forward pass for the pinned m7 3d_fullres model.

A 256³ tensor with 32 FP16 channels occupies 1 GiB. Split the convolutions
at that resolution and either keep the long skip on the host or reuse it
as the output buffer in the decoder. Each instance norm still sees the
complete volume. The six CT faces have the same padding in either case.
"""

from __future__ import annotations

import torch


def _ranges(size, block):
    for start in range(0, size, block):
        yield start, min(start + block, size)


def _conv(x, op, start, stop):
    # One output step of context covers a 3³ kernel. Keeping the input
    # start on the stride lattice matters for the first downsampling.
    stride = op.stride[0]
    lower = max(start - 1, 0)
    section = x[:, :, lower * stride : (stop + 1) * stride]
    section = section.contiguous(memory_format=torch.channels_last_3d)
    return op(section)[:, :, start - lower : stop - lower]


def _merge(x, skip, up, op, start, stop):
    # The 2³ transpose has stride 2. Generate an extra pair at each
    # interior boundary for the following 3³ convolution, then trim it.
    i, j = max(start // 2 - 1, 0), stop // 2 + 1
    a = up(x[:, :, i:j].contiguous(memory_format=torch.channels_last_3d))
    b = skip[:, :, 2 * i : 2 * j].to(device=x.device, memory_format=torch.channels_last_3d)
    merged = torch.cat([a, b], dim=1)
    del a, b
    return op(merged)[:, :, start - 2 * i : stop - 2 * i]


def _apply(x, op, block, *, merge=None):
    side = x.size(2) * 2 if merge is not None else x.size(2) // op.stride[0]
    out = x.new_empty((1, op.out_channels, side, side, side))
    for a, b in _ranges(side, block):
        if merge is None:
            out[:, :, a:b].copy_(_conv(x, op, a, b))
        else:
            out[:, :, a:b].copy_(_merge(x, *merge, op, a, b))
    return out


def _replace(x, op, block, *, merge=None):
    """Overwrite a tensor one slab late so that the next convolution can read its halo."""
    dest = x if merge is None else merge[0]
    pending = None
    for a, b in _ranges(dest.size(2), block):
        if merge is None:
            y = _conv(x, op, a, b)
        else:
            y = _merge(x, *merge, op, a, b)
        if pending is not None:
            dest[:, :, a - block : a].copy_(pending)
        pending = y
    dest[:, :, a:b].copy_(pending)
    return dest


def _normalize(x, norm):
    """Instance norms are independent over channels. Reuse all but four at a time."""
    from torch.nn.functional import instance_norm

    for a, b in _ranges(x.size(1), 4):
        part = x[:, a:b]
        part.copy_(instance_norm(part, weight=norm.weight[a:b], bias=norm.bias[a:b], eps=norm.eps))
    return x


def forward(net, x, *, block=12, resident=True):
    """Return logits for a single normalized cube from ct_ink._surface_net."""
    if type(block) is not int or block < 2 or block % 2:
        raise ValueError("Use an even slab depth of at least two voxels")
    if torch.is_grad_enabled() or x.ndim != 5 or x.shape[:2] != (1, 1):
        raise ValueError("Expected one cube with gradients disabled")
    size = x.size(2)
    if size < 64 or size % 32 or x.shape[-2:] != (size, size):
        raise ValueError("Expected a cube with edge length divisible by 32")
    enc, dec = net.encoder, net.decoder
    if net.training or dec.deep_supervision:
        raise ValueError("Expected the inference configuration of m7")

    stem = enc.stem.convs[0]
    first = enc.stages[0].blocks[0]
    y = _apply(x, stem.conv, block)
    y = stem.nonlin(stem.norm(y))
    residual = y if resident else y.cpu()
    y = _apply(y, first.conv1.conv, block)
    if resident:
        y = first.conv1.nonlin(_normalize(y, first.conv1.norm))
        y = _replace(y, first.conv2.conv, block)
        y = _normalize(y, first.conv2.norm)
        y.add_(residual)
    else:
        y = first.conv1.nonlin(first.conv1.norm(y))
        y = _apply(y, first.conv2.conv, block)
        y = first.conv2.norm(y)
        for a, b in _ranges(size, block):
            y[:, :, a:b].add_(residual[:, :, a:b].to(y.device))
    del residual
    y = first.nonlin2(y)

    skip = y if resident else y.cpu()
    down = enc.stages[1].blocks[0]
    residual = down.skip(y)
    y = _apply(y, down.conv1.conv, block)
    y = down.conv1.nonlin(down.conv1.norm(y))
    # At 128³ the input to conv2 alone holds 256 MiB. Release it before
    # instance_norm needs a contiguous copy of the convolution output.
    y = down.conv2.conv(y)
    y = down.conv2.norm(y)
    y = down.nonlin2(y.add_(residual))
    del residual
    for op in list(enc.stages[1].blocks)[1:]:
        # Keep only the skip and the active convolution result live
        # when normalizing a half-resolution residual block.
        residual = op.skip(y)
        y = op.conv1(y)
        y = op.conv2.conv(y)
        y = op.conv2.norm(y)
        y = op.nonlin2(y.add_(residual))
        del residual

    skips = []
    for stage in list(enc.stages)[2:]:
        skips.append(y)
        y = stage(y)
    for stage, up in zip(list(dec.stages)[:-2], list(dec.transpconvs)[:-2], strict=True):
        y = stage(torch.cat([up(y), skips.pop()], dim=1))

    # Join both inputs in the convolution's memory format. A second
    # contiguous 128³ copy of the joined features costs 512 MiB.
    fmt = net.encoder.stem.convs[0].conv.weight
    layout = (torch.channels_last_3d if fmt.is_contiguous(memory_format=torch.channels_last_3d)
              else torch.contiguous_format)
    y = dec.transpconvs[-2](y).contiguous(memory_format=layout)
    y = torch.cat((y, skips.pop().contiguous(memory_format=layout)), dim=1)
    penultimate = dec.stages[-2].convs[0]
    y = penultimate.conv(y)
    y = penultimate.nonlin(penultimate.norm(y))

    head = dec.stages[-1].convs[0]
    decode = _replace if resident else _apply
    y = decode(y, head.conv, block, merge=(skip, dec.transpconvs[-1]))
    del skip
    y = head.nonlin(head.norm(y))
    return _apply(y, dec.seg_layers[-1], block)
