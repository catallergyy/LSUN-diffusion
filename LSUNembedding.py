import torch
wmark_dim=4096
wmark_m=72000  # 対象層 up_blocks.5.resnets.2.conv2 は 147,456 個。CIFAR-10（36,864 個中 18,000）とほぼ同じ比率（約半分）にする
w_key_seed=0
w_key_seed_2nd=1
wmark_seed=123
wmark_seed_2nd=124
lambda_=0
lr = 1e-4
#透かし用秘密鍵生成
def generate_secret_key(num_weights, watermark_dim, seed, device):
    torch.manual_seed(seed)
    return torch.randn(num_weights, watermark_dim, device=device)
#透かし用正解パターンの生成
def generate_watermark_pattern(watermark_dim, seed, device):
    torch.manual_seed(seed)
    return torch.randint(0, 2, (1, watermark_dim), device=device).float()

def select_indices(grad_order, method, m):
    """GGWE: 1 エポック目の |勾配| の大きい順の並び（grad_order）から、1 次透かしを入れる重みを m 個選ぶ。
    top: 勾配が大きい上位 m 個 / bottom: 勾配が小さい下位 m 個 / strided: 大きい順で 1, 3, 5, …, 2m−1 番目（1 つおき）"""
    if method == "top":
        return grad_order[:m]
    if method == "bottom":
        return grad_order.flip(0)[:m]
    if method == "strided":
        if 2 * m - 1 > len(grad_order):
            raise ValueError(f"strided には 2m−1={2*m-1} 個以上の重みが必要（層は {len(grad_order)} 個）")
        return grad_order[0:2 * m:2]
    raise ValueError(method)


@torch.no_grad()
def watermark_stats(layer, indices, key, wmark):
    """層の重みから透かしを取り出し、(ビットの正解率, λ を掛ける前の BCE) を返す。σ(WX) を 0.5 で切ってビットにする"""
    w = layer.weight.detach().float().view(-1)[indices].view(1, -1)
    z = w @ key
    acc = ((torch.sigmoid(z) > 0.5).float() == wmark).float().mean().item()
    bce = torch.nn.functional.binary_cross_entropy_with_logits(z, wmark).item()  # 学習の loss と同じ計算
    return acc, bce


def generate_ALL0watermark(watermark_dim,seed,device):
    return torch.zeros((1,watermark_dim),device=device).float()

def generate_ALL1watermark(watermark_dim,seed,device):
    return torch.ones((1,watermark_dim),device=device).float()