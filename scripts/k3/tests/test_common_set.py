"""K3-H: common set C and the single-domain / resumed MixSampler."""
import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]; ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import train_k3 as T  # noqa: E402


def test_common_set_is_consistent():
    s = json.loads((ROOT / "configs/schema_common.json").read_text())["sets"]["C11_common"]
    names, flip = s["names"], s["flip_idx"]
    assert len(names) == s["n"] == len(flip)
    assert all(flip[flip[i]] == i for i in range(len(flip)))
    for i, n in enumerate(names):
        m = names[flip[i]]
        assert m == (("r_" + n[2:]) if n.startswith("l_") else ("l_" + n[2:]) if n.startswith("r_") else n)
    s37 = json.loads((ROOT / "configs/schema_candidates.json").read_text())["sets"]["S37_master"]["names"]
    assert [s37[i] for i in s["index_in_master"]] == names


def test_sampler_modes():
    real_only = T.MixSampler([], range(100, 200), real_fraction=1.0, epoch_images=40)
    assert len(real_only) == 40 and all(i >= 100 for i in real_only)
    syn_only = T.MixSampler(range(30), [], real_fraction=0.0)
    assert len(syn_only) == 30 and sorted(syn_only) == list(range(30))
    mixed = T.MixSampler(range(30), range(100, 200), real_fraction=0.5)
    assert len(mixed) == 60 and sum(i >= 100 for i in mixed) == 30


def test_sampler_resume_continues_draws():
    a = T.MixSampler(range(30), range(100, 200), 0.5, draw_seed=0)
    full = [list(a) for _ in range(4)]
    b = T.MixSampler(range(30), range(100, 200), 0.5, draw_seed=0); b.epoch = 2     # what on_pretrain_routine_end does on resume
    assert [list(b), list(b)] == full[2:]
