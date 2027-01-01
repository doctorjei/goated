import pytest
import torch
from exllamav3.ext import exllamav3_ext as ext
from exllamav3.modules.quant import LinearGGUF

COLS, ROWS = 2048, 12345


@pytest.fixture(scope = "module")
def head():
    if not torch.cuda.is_available() or not LinearGGUF.supports(COLS):
        pytest.skip("no kernel for Q6_K products on this device")
    g = torch.Generator().manual_seed(1)
    blocks = torch.randint(-32768, 32768, (ROWS, COLS // 256, 105), dtype = torch.short, generator = g)
    blocks[:, :, 104] = (torch.rand(ROWS, COLS // 256, generator = g) * 1e-4 + 1e-4).half().view(torch.short)  # the blocks' scale
    return LinearGGUF(COLS, ROWS, blocks.view(ROWS, -1).cuda(), torch.float32)


def inputs(head, rows):
    w = head.get_weight_tensor()
    pick = torch.randint(0, ROWS, (rows,), generator = torch.Generator().manual_seed(rows)).cuda()
    x = w[:, pick].T.float()
    return (x / x.std() + 0.3 * torch.randn_like(x)).half(), w


@pytest.mark.parametrize("rows", [1, 2, 8])
@torch.inference_mode()
def test_product(head, rows):
    x, w = inputs(head, rows)
    y = head.forward(x.view(1, rows, COLS), {})[0].float()
    ref = x.double() @ w.double()
    assert (y - ref).abs().max() < 2e-3 * ref.abs().max()


@pytest.mark.parametrize("rows", [1, 2, 8])
@torch.inference_mode()
def test_screen_finds_the_largest(head, rows):
    if head.screen() is None:
        pytest.skip("no screen on this device")
    x, _ = inputs(head, rows)
    out = torch.empty((rows, 1), dtype = torch.long, device = "cuda")
    head.launch_largest(x, out, ROWS, -1)
    assert torch.equal(out[:, 0], head.forward(x.view(1, rows, COLS), {})[0].argmax(-1))
