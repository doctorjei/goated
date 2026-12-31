import random
import pytest
import torch
from exllamav3.ext import exllamav3_ext as ext
from exllamav3.util.pinned_arena import PinnedArena

# GoatExpertStore: whatever is routed, evicted, copied ahead or left over from a pass that ended early, the addresses in a
# layer's table hold the experts of that layer

LAYERS, EXPERTS, USED = 5, 32, 4
SIZES = [[4096, 4096, 8192], [4096, 8192, 8192], [4096, 4096, 8192], [8192, 8192, 4096], [4096, 4096, 4096]]
device = torch.device("cuda:0")


def _store(tmp_path, pinned: bool, slots: int):
    gen = torch.Generator().manual_seed(1)
    data = [[torch.randint(0, 256, (EXPERTS, n), dtype = torch.uint8, generator = gen) for n in s] for s in SIZES]
    slot = max(map(sum, SIZES))
    store = ext.GoatExpertStore(0, EXPERTS, USED, SIZES, slots * slot, 0 if pinned else 3)
    assert store.num_slots == slots and store.slot_bytes == slot
    keep = []
    if pinned:
        for i, d in enumerate(data):
            keep.append(PinnedArena(sum(SIZES[i]) * EXPERTS, "test", required = True))
            t = keep[-1].tensor[:sum(SIZES[i]) * EXPERTS]
            t.copy_(torch.cat(d, dim = 1).view(-1))
            store.set_pinned(i, t)
    else:
        path, offset = tmp_path / "experts", 100
        with open(path, "wb") as f:
            f.write(bytes(offset))
            for i, d in enumerate(data):
                offsets = []
                for t in d:
                    offsets.append(offset)
                    f.write(t.numpy().tobytes())
                    offset += t.numel()
                store.set_file(i, str(path), offsets)
    return store, data, keep


def _check(table, layer, ids, data):
    table = table.cpu()
    for e in ids.unique().tolist():
        for p, d in enumerate(data[layer]):
            got = torch.empty(d.shape[1], dtype = torch.uint8)
            ext.cuda_memcpy_async(got.data_ptr(), table[p, e].item(), d.shape[1], 2)
            torch.cuda.synchronize()
            assert torch.equal(got, d[e]), f"layer {layer}, expert {e}, slab {p}"


@pytest.mark.parametrize("pinned", [True, False])
@pytest.mark.parametrize("slots", [32, 70, LAYERS * EXPERTS])
@torch.inference_mode()
def test_goat_expert_store(tmp_path, pinned, slots):
    store, data, keep = _store(tmp_path, pinned, slots)
    rnd, gen = random.Random(2), torch.Generator().manual_seed(3)
    for k in range(60):
        n = rnd.choice([1, 1, 1, 4, 8, 16, 17, 100, 1024, 1500])
        for layer in range(rnd.randrange(1, LAYERS) if k % 5 == 4 else LAYERS):
            logits = torch.randn((n, EXPERTS + 1), generator = gen)
            ids = logits[:, :EXPERTS].topk(USED).indices.int()
            store.routes(layer, ids.to(device), logits.to(device) if n <= 8 else None)
            _check(store.tables(layer), layer, ids, data)
    s = store.stats()
    assert s["hits"] <= s["uses"]
    if slots == LAYERS * EXPERTS:
        # Everything fits and has been routed to by now
        store.reset_stats()
        for layer in range(LAYERS):
            ids = torch.arange(USED * 8).view(8, USED).int() % EXPERTS
            store.routes(layer, ids.to(device))
            store.tables(layer)
        s = store.stats()
        assert s["hits"] == s["uses"] and s["bytes"] == 0
    for i in range(LAYERS):
        store.clear_source(i)
    del store
    for a in keep:
        a.close()


@torch.inference_mode()
def test_goat_expert_store_keeps_used_experts(tmp_path):
    # Experts a decode loop keeps using survive a long prompt that routes to all of them
    store, data, _ = _store(tmp_path, False, 70)
    hot = torch.arange(USED).int().view(1, USED).to(device)
    for _ in range(20):
        for layer in range(LAYERS):
            store.routes(layer, hot)
            store.tables(layer)
    for layer in range(LAYERS):
        ids = torch.stack([torch.randperm(EXPERTS)[:USED] for _ in range(1024)]).int()
        store.routes(layer, ids.to(device))
        _check(store.tables(layer), layer, ids, data)
    store.reset_stats()
    for layer in range(LAYERS):
        store.routes(layer, hot)
        _check(store.tables(layer), layer, hot.cpu(), data)
    s = store.stats()
    assert s["hits"] == s["uses"]
