"""
Stand-ins for driving the generator's Job, Sequence and PageTable logic on the CPU, without a model.

    StubGenerator(max_pages, ...)   what a Job needs of a generator, over a TrackedCache; start_job, prefill_job, decode_one_token
    TrackedCache(max_pages)         a cache that records for each position whose K/V it holds, and every copy
    FakeRecurrentCache()            a dict of stashes, for PageTable, Sequence and audit_recurrent_sync
"""

import torch

from exllamav3.constants import PAGE_SIZE
from exllamav3.generator.job import Job
from exllamav3.generator.pagetable import PageTable

_UNSET = object()


class TrackedCache:
    """In-memory stand-in for Cache that tracks per-token KV ownership and copies."""

    def __init__(self, max_pages: int):
        self.max_num_tokens = max_pages * PAGE_SIZE
        self.num_pages = max_pages
        self.align = 1
        self.model = FakeModel(self)
        # Per-(page, offset) KV provenance: salt_hash (bytes | None) or _UNSET, and token id
        self.owners = [[_UNSET] * PAGE_SIZE for _ in range(max_pages)]
        self.tokens = [[-1] * PAGE_SIZE for _ in range(max_pages)]
        self.copy_log = []

    def copy_align(self) -> int:
        return self.align

    def copy_page(self, dst_cache, src_page: int, dst_page: int, num_tokens: int):
        assert dst_cache is self
        self.copy_log.append((src_page, dst_page, num_tokens))
        self.owners[dst_page][:num_tokens] = self.owners[src_page][:num_tokens]
        self.tokens[dst_page][:num_tokens] = self.tokens[src_page][:num_tokens]

    def rotate(self, rotations: list[int]):
        """Apply PageTable.defrag() rotation encoding to owners/tokens."""
        i = 0
        buf_owners = None
        buf_tokens = None
        while i < len(rotations):
            dst, src = rotations[i], rotations[i + 1]
            i += 2
            if dst == -1:
                buf_owners = list(self.owners[src])
                buf_tokens = list(self.tokens[src])
            elif src == -1:
                self.owners[dst] = buf_owners
                self.tokens[dst] = buf_tokens
            else:
                self.owners[dst] = list(self.owners[src])
                self.tokens[dst] = list(self.tokens[src])

    def write_token(self, page_index: int, offset: int, owner, token_id: int):
        self.owners[page_index][offset] = owner
        self.tokens[page_index][offset] = int(token_id)

    def get_all_tensors(self):
        return [torch.zeros((self.num_pages, PAGE_SIZE), dtype = torch.long)]

    def pages_rewritten(self, pages = None):
        pass


class FakeModel:
    def __init__(self, cache: TrackedCache):
        self.cache = cache
        self.loaded_tp = False
        self.caps = {}
        self.current_salt_hash = _UNSET
        self.prefill_calls = []

    def _run(self, input_ids: torch.Tensor, params: dict):
        assert self.current_salt_hash is not _UNSET, "Test must set model.current_salt_hash before prefill"
        bt = params["block_table"][0].tolist()
        start = int(params["cache_seqlens"][0].item())
        ids = input_ids[0].tolist()
        self.prefill_calls.append((start, len(ids), self.current_salt_hash))
        for i, tok in enumerate(ids):
            pos = start + i
            page_idx = bt[pos // PAGE_SIZE]
            off = pos % PAGE_SIZE
            self.cache.write_token(page_idx, off, self.current_salt_hash, tok)

    def prefill(self, input_ids: torch.Tensor, params: dict):
        self._run(input_ids, params)

    def forward(self, input_ids: torch.Tensor, params: dict):
        self._run(input_ids, params)


class FakeTokenizer:
    def __init__(self):
        self.eos_token_id = 2

    def decode(self, ids: torch.Tensor, decode_special_tokens: bool = False) -> str:
        return " ".join(str(int(x)) for x in ids.view(-1).tolist())

    def get_id_to_piece_list(self, special: bool = False):
        return [f"t{i}" for i in range(16384)]


class FakeDiskTier:
    def __init__(self):
        self.pages = {}

    def has_page(self, phash: bytes) -> bool:
        return phash in self.pages

    def store(self, phash: bytes, prev_hash: bytes | None, tokens: torch.Tensor, owners: list, kv_tokens: list):
        self.pages[phash] = {
            "prev_hash": prev_hash,
            "tokens": tokens.clone(),
            "owners": list(owners),
            "kv_tokens": list(kv_tokens),
        }


class FakeCPUTier:
    """In-memory CPU/disk tier matching PageTable's store/fetch/promote contract."""

    def __init__(self, cache: TrackedCache, disk_tier: FakeDiskTier | None = None):
        self.cache = cache
        self.disk_tier = disk_tier
        self.entries = {}

    def __contains__(self, phash: bytes) -> bool:
        return phash in self.entries

    def store(self, page, serial: int, protect = None):
        if page.phash in self.entries:
            self.entries[page.phash]["access_serial"] = serial
            return
        owners = list(self.cache.owners[page.page_index])
        kv_tokens = list(self.cache.tokens[page.page_index])
        self.entries[page.phash] = {
            "prev_hash": page.prev_hash,
            "access_serial": serial,
            "tokens": page.sequence.clone(),
            "owners": owners,
            "kv_tokens": kv_tokens,
            "from_disk": False,
        }
        if self.disk_tier is not None and page.persistable:
            self.disk_tier.store(page.phash, page.prev_hash, page.sequence, owners, kv_tokens)

    def promote(self, phash: bytes, serial: int, protect = None):
        if self.disk_tier is None or phash not in self.disk_tier.pages:
            return None
        d = self.disk_tier.pages[phash]
        e = {
            "prev_hash": d["prev_hash"],
            "access_serial": serial,
            "tokens": d["tokens"].clone(),
            "owners": list(d["owners"]),
            "kv_tokens": list(d["kv_tokens"]),
            "from_disk": True,
        }
        self.entries[phash] = e
        return e

    def fetch(self, phash: bytes, dst_page_index: int, serial: int):
        e = self.entries.get(phash)
        if e is None:
            return None
        self.cache.owners[dst_page_index] = list(e["owners"])
        self.cache.tokens[dst_page_index] = list(e["kv_tokens"])
        e["access_serial"] = serial
        return e


class FakeRecurrentCache:
    """Minimal RecurrentCache stand-in for PageTable/Sequence/audit_recurrent_sync."""

    def __init__(self):
        self._stashes = {}

    def has(self, phash: bytes) -> bool:
        return phash in self._stashes

    def stash(self, phash: bytes, payload: dict):
        self._stashes[phash] = dict(payload)

    def get_stashed(self, phash: bytes):
        return self._stashes.get(phash)

    def rekey(self, old_hash: bytes, new_hash: bytes):
        if old_hash in self._stashes:
            self._stashes[new_hash] = self._stashes.pop(old_hash)

    def items(self):
        return self._stashes.items()

    def __contains__(self, phash: bytes) -> bool:
        return phash in self._stashes


class StubGenerator:
    """Lightweight Generator stand-in that drives real Job + PageTable logic on CPU."""

    def __init__(
        self,
        max_pages: int = 16,
        max_chunk_size: int = 2048,
        mtp_draft: bool = False,
        with_cpu_tier: bool = False,
        with_disk_tier: bool = False,
        with_recurrent: bool = False,
    ):
        self.cache = TrackedCache(max_pages)
        self.model = self.cache.model
        self.draft_cache = None
        self.draft_model = None
        self.dflash_draft = False
        self.solospec_draft = False
        self.mtp_draft = mtp_draft
        self.pipeline = None
        self.tokenizer = FakeTokenizer()
        self.max_chunk_size = max_chunk_size
        self.max_total_tokens = max_pages * PAGE_SIZE
        self.max_draft_tokens = 0
        self.max_batch_size = 8
        self.padded_vocab_size = 32
        self.ngram_match_min = 0
        self.hybrid_draft_tokens = 0
        self.ngram_corpus = None
        self.prev_ids = 0
        self.enable_defrag = True
        self.recurrent_checkpoint_interval = PAGE_SIZE
        self.disk_page_cache = FakeDiskTier() if with_disk_tier else None
        self.cpu_page_cache = FakeCPUTier(self.cache, self.disk_page_cache) if (with_cpu_tier or with_disk_tier) else None
        self.recurrent_cache = FakeRecurrentCache() if with_recurrent else None
        self.pagetable = PageTable(self, self.cache)
        self.pagetable.cpu_tier = self.cpu_page_cache
        self._serial = 0

    def next_serial(self) -> int:
        self._serial += 1
        return self._serial

    def start_job(
        self,
        input_ids: torch.Tensor,
        *,
        cache_salt: str | None = None,
        max_new_tokens: int = 16,
        max_rq_tokens: int | None = None,
    ) -> Job:
        job = Job(
            input_ids = input_ids,
            max_new_tokens = max_new_tokens,
            max_rq_tokens = max_rq_tokens,
            cache_salt = cache_salt,
        )
        job.prepare_for_queue(self, self.next_serial())
        job.allocate_pages()
        return job

    def prefill_job(self, job: Job, chunk_size: int | None = None) -> list:
        results = []
        self.model.current_salt_hash = job.salt_hash
        try:
            job.prefill(results, chunk_size = chunk_size)
        finally:
            self.model.current_salt_hash = _UNSET
        return results

    def prefill_all(self, job: Job, chunk_size: int | None = None):
        while not job.is_prefill_done():
            self.prefill_job(job, chunk_size = chunk_size)

    def decode_one_token(self, job: Job, next_token_id: int) -> list:
        """Simulate one decode step (mirrors Generator.iterate_gen + Job.receive_token)."""
        seq = job.sequences[0]
        assert job.is_prefill_done()
        pos = seq.kv_position
        page = seq.allocated_pages[pos // PAGE_SIZE]
        assert page.ref_count == 1
        tok_in = int(seq.sequence_ids.torch_slice(pos, pos + 1).item())
        page.sequence[0, page.kv_position] = tok_in
        self.cache.write_token(page.page_index, page.kv_position, job.salt_hash, tok_in)
        page.kv_position += 1
        page.can_revert = False

        if job.time_first_prefill is None:
            job.time_first_prefill = job.time_enqueue
        if job.time_first_token is None:
            job.time_first_token = job.time_first_prefill
        results = []
        job.receive_sample(
            logits = None,
            next_token = torch.tensor([[next_token_id]], dtype = torch.long),
            next_k_tokens = None,
            next_k_probs = None,
            next_prob = None,
            results = results,
        )
        return results

    def assert_job_kv_owned_by_self(self, job: Job):
        """Verify every cached/computed KV slot for `job` belongs exclusively to `job.salt_hash`."""
        seq = job.sequences[0]
        expected_ids = seq.sequence_ids.torch()[0].tolist()
        for pos in range(seq.kv_position):
            page = seq.allocated_pages[pos // PAGE_SIZE]
            off = pos % PAGE_SIZE
            owner = self.cache.owners[page.page_index][off]
            tok = self.cache.tokens[page.page_index][off]
            assert owner == seq.salt_hash, (
                f"Cross-tenant KV leak at pos={pos} (page={page.page_index}, off={off}): "
                f"expected owner {seq.salt_hash!r}, got {owner!r}"
            )
            assert tok == expected_ids[pos], (
                f"KV token mismatch at pos={pos}: expected {expected_ids[pos]}, got {tok}"
            )
