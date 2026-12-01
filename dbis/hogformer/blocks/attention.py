"""Dynamic HOG-guided self-attention (Attention_DHOGSA of the authors' settingIII&IV/net/model.py), einops replaced by
view / permute with the same element order."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Attention_DHOGSA(nn.Module):
    """Half of the channels are sorted inside 8 x 8 patches by a HOG key and get a projected HOG histogram added; then
    q1, k1, q2, k2, v are sorted over the whole map by a gradient key and attend in two groupings (box and interleaved)
    over channels; the outputs are unsorted, multiplied and projected; the first half is unsorted inside its patches."""

    def __init__(self, dim, num_heads, bias, ifBox=True, patch_size=8, clip_limit=1.0, n_bins=9):
        super().__init__()
        self.factor = num_heads
        self.ifBox = ifBox
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.qkv = nn.Conv2d(dim, dim * 5, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim * 5, dim * 5, kernel_size=3, stride=1, padding=1, groups=dim * 5, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.bin_proj = nn.Conv2d(n_bins, dim // 2, kernel_size=1, bias=bias)
        self.patch_size = patch_size
        self.n_bins = n_bins
        # Sobel filters: fixed buffers of the checkpoint (loaded with it, so no data is needed at construction)
        self.register_buffer("sobel_x", torch.empty(dim, 1, 3, 3))
        self.register_buffer("sobel_y", torch.empty(dim, 1, 3, 3))

    @staticmethod
    def softmax_1(x, dim=-1):
        logit = x.exp()
        return logit / (logit.sum(dim, keepdim=True) + 1)

    def reshape_attn(self, q, k, v, box):
        b, cc, n = q.shape
        f, hd = self.factor, self.num_heads
        pad = 0 if n % f == 0 else (n // f + 1) * f - n
        if pad:
            q, k, v = (F.pad(t, [0, pad], "constant", 0) for t in (q, k, v))
        hw = (n + pad) // f
        c = cc // hd

        def fwd(t):        # b (head c) (factor hw) -> b head (c factor) hw ; or (hw factor) when not box
            t = t.reshape(b, hd, c, f, hw) if box else t.reshape(b, hd, c, hw, f).transpose(-1, -2)
            return t.reshape(b, hd, c * f, hw)

        q, k, v = fwd(q), fwd(k), fwd(v)
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = self.softmax_1(attn, dim=-1)
        out = (attn @ v).reshape(b, hd, c, f, hw)
        out = out.reshape(b, cc, f * hw) if box else out.transpose(-1, -2).reshape(b, cc, hw * f)
        return out[:, :, 0:out.shape[-1] - pad]

    def split_into_patches(self, x):
        b, c, h, w = x.shape
        p = self.patch_size
        pad_h, pad_w = (p - h % p) % p, (p - w % p) % p
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h))
        n_h, n_w = (h + pad_h) // p, (w + pad_w) // p
        patches = x.reshape(b, c, n_h, p, n_w, p).permute(0, 2, 4, 1, 3, 5).reshape(b, n_h * n_w, c, p * p)
        return patches, (b, c, h, w, pad_h, pad_w, n_h, n_w)

    def merge_patches(self, patches, shape_info):
        b, c, h, w, pad_h, pad_w, n_h, n_w = shape_info
        p = self.patch_size
        x = patches.reshape(b, n_h, n_w, c, p, p).permute(0, 3, 1, 4, 2, 5).reshape(b, c, n_h * p, n_w * p)
        if pad_h > 0 or pad_w > 0:
            x = x[:, :, :h, :w]
        return x

    def apply_hog_to_patch(self, x_half):
        b, c, h, w = x_half.shape
        gx = F.conv2d(x_half, self.sobel_x[:c], padding=1, groups=c)
        gy = F.conv2d(x_half, self.sobel_y[:c], padding=1, groups=c)
        magnitude = torch.sqrt(gx ** 2 + gy ** 2 + 1e-6)
        orientation = torch.atan2(gy, gx)
        orientation_bin = ((orientation + torch.pi) / (2 * torch.pi) * self.n_bins).long() % self.n_bins
        patches_x, shape_info = self.split_into_patches(x_half)
        patches_mag, _ = self.split_into_patches(magnitude)
        patches_ori, _ = self.split_into_patches(orientation_bin.float())
        b, n_patches, c, _ = patches_x.shape
        sort_values = torch.zeros_like(patches_x)
        hog_features = torch.zeros(b, n_patches, self.n_bins, device=x_half.device)
        for i in range(self.n_bins):
            bin_magnitude = patches_mag * (patches_ori == i).float()
            sort_values += bin_magnitude * (i + 1)
            hog_features[..., i] = bin_magnitude.mean(dim=[-1, -2])
        hog_features = hog_features / (hog_features.sum(dim=-1, keepdim=True) + 1e-8)
        _, sort_indices = sort_values.sum(dim=2, keepdim=True).expand_as(patches_x).sort(dim=-1)
        patches_x_sorted = torch.gather(patches_x, -1, sort_indices)
        return self.merge_patches(patches_x_sorted, shape_info), sort_indices, hog_features, shape_info

    def forward(self, x):
        b, c, h, w = x.shape
        half_c = c // 2
        x_half_processed, idx_patch, hog_features, shape_info = self.apply_hog_to_patch(x[:, :half_c])
        n_h, n_w = shape_info[-2], shape_info[-1]
        hog_map = hog_features.reshape(b, n_h, n_w, self.n_bins).permute(0, 3, 1, 2).contiguous()
        hog_map = F.interpolate(self.bin_proj(hog_map), size=(h, w), mode="bilinear")
        x = torch.cat((x_half_processed + hog_map, x[:, half_c:]), dim=1)

        qkv = self.qkv_dwconv(self.qkv(x))
        q1, k1, q2, k2, v = qkv.chunk(5, dim=1)
        gx = F.conv2d(v, self.sobel_x[:c], padding=1, groups=c)
        gy = F.conv2d(v, self.sobel_y[:c], padding=1, groups=c)
        magnitude = torch.sqrt(gx ** 2 + gy ** 2 + 1e-6).view(b, c, -1)
        orientation = torch.atan2(gy, gx).view(b, c, -1)
        weighted_magnitude = magnitude * ((orientation + torch.pi) / (2 * torch.pi))
        _, idx = weighted_magnitude.sum(dim=1).sort(dim=-1)
        idx = idx.unsqueeze(1).expand(b, c, -1)
        v = torch.gather(v.reshape(b, c, -1), 2, idx)
        q1 = torch.gather(q1.reshape(b, c, -1), 2, idx)
        k1 = torch.gather(k1.reshape(b, c, -1), 2, idx)
        q2 = torch.gather(q2.reshape(b, c, -1), 2, idx)
        k2 = torch.gather(k2.reshape(b, c, -1), 2, idx)

        out1 = self.reshape_attn(q1, k1, v, True)
        out2 = self.reshape_attn(q2, k2, v, False)
        out1 = torch.scatter(out1, 2, idx, out1).view(b, c, h, w)
        out2 = torch.scatter(out2, 2, idx, out2).view(b, c, h, w)
        out = self.project_out(out1 * out2)

        patches_out, shape_info = self.split_into_patches(out[:, :half_c])
        patches_out = torch.scatter(patches_out, -1, idx_patch, patches_out)
        out[:, :half_c] = self.merge_patches(patches_out, shape_info)
        return out
