import torch

from wavelm.config import model_config_from_preset
from wavelm.model import GPT


def tiny_model():
    torch.manual_seed(0)
    cfg = model_config_from_preset("tiny", vocab_size=300, dropout=0.0)
    return GPT(cfg)


def test_forward_shapes_and_loss():
    m = tiny_model()
    x = torch.randint(0, 300, (2, 16))
    logits, loss = m(x, targets=x)
    assert logits.shape == (2, 16, 300)
    assert loss.item() > 0


def test_kv_cache_matches_full_forward():
    m = tiny_model().eval()
    x = torch.randint(0, 300, (1, 10))
    full, _ = m(x, targets=x)  # logits ของทุกตำแหน่ง
    caches = [dict() for _ in m.blocks]
    m(x[:, :6], kv_caches=caches, start_pos=0)
    step, _ = m(x[:, 6:7], kv_caches=caches, start_pos=6)
    assert torch.allclose(step[0, -1], full[0, 6], atol=1e-4)


def test_overfit_tiny_batch():
    m = tiny_model()
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    x = torch.randint(0, 300, (4, 32))
    first = None
    for _ in range(60):
        _, loss = m(x[:, :-1], targets=x[:, 1:])
        first = first or loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < first * 0.5


def test_generate_yields_tokens():
    m = tiny_model()
    out = list(m.generate(torch.tensor([[1, 2, 3]]), max_new_tokens=5))
    assert len(out) == 5


def test_is_looping_detects_repeats():
    from wavelm.model import _is_looping

    assert _is_looping([1, 2, 3, 9, 4, 5, 4, 5, 4, 5])
    assert _is_looping([7] * 6)
    assert not _is_looping([7] * 5)
    assert not _is_looping([1, 2, 3, 4, 5, 6])
