"""CPU tests for LoRA, the joint map, the observation rewriting and the adapted SONIC modules.

Run:  pytest -q tests/test_p3.py      (SONIC_ROOT / SONIC_WEIGHTS env vars locate the code and weights)
"""

from __future__ import annotations

import json
import sys

import pytest
import torch
import torch.nn as nn

from p3.joint_map import JointMap, build_fixed_maps
from p3.lora import LoRALinear, count_params, inject_lora, merge_lora, set_trainable
from p3.obs_layout import apply_plan, make_plan, tokenizer_slices

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import sonic_cpu_fixtures as fx  # noqa: E402

torch.manual_seed(0)


# ---------------------------------------------------------------- LoRA
def _mlp():
    return nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 16), nn.SiLU(), nn.Linear(16, 3))


def test_lora_starts_identical_and_only_lora_trains():
    net = _mlp()
    x = torch.randn(5, 8)
    ref = net(x).detach()
    names = inject_lora(net, ["0", "2", "4"], r=4, alpha=8)
    assert names == ["0", "2", "4"]
    assert torch.equal(net(x), ref)  # B = 0 at init
    set_trainable(net, [r"lora_[AB]$"])
    net(x).sum().backward()
    for n, p in net.named_parameters():
        assert (p.grad is not None) == ("lora_" in n), n


def test_lora_hidden_scope_and_merge():
    net = _mlp()
    names = inject_lora(nn.ModuleDict({"m": net}), [{"prefix": "m", "layers": "hidden"}], r=2, alpha=4)
    assert names == ["m.2"]
    with torch.no_grad():
        net[2].lora_B.normal_()
    x = torch.randn(4, 8)
    y = net(x)
    assert merge_lora(net) == 1 and type(net[2]) is nn.Linear
    assert torch.allclose(net(x), y, atol=1e-5)


def test_lora_keeps_state_dict_keys():
    net = _mlp()
    sd = {k: v.clone() for k, v in net.state_dict().items()}
    inject_lora(net, ["2"], r=2, alpha=4)
    missing, unexpected = net.load_state_dict(sd, strict=False)
    assert unexpected == [] and sorted(missing) == ["2.lora_A", "2.lora_B"]


# ---------------------------------------------------------------- joint map
G1 = json.loads(fx.G1_INFO.read_text())
N = len(G1["joint_names"])


def _identity_mapping(info):
    return {"joints": {n: {"target": n, "sign": 1, "offset": 0.0} for n in info["joint_names"]}}


def _fake_robot(seed=1):
    """A 29-joint robot = G1 with shuffled joint order, flipped axes, other zero offsets,
    other default pose and other action scales.  Returns (info, mapping, perm, sign, off)."""
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(N, generator=g).tolist()               # target joint j <- G1 slot perm[j]
    sign = (torch.randint(0, 2, (N,), generator=g) * 2 - 1).float().tolist()
    off = (torch.rand(N, generator=g) * 0.4 - 0.2).tolist()
    names = [f"t_{G1['joint_names'][k]}" for k in perm]
    d_s = [G1["default_joint_pos"][n] for n in G1["joint_names"]]
    default_t, scale_t = {}, {}
    for j, k in enumerate(perm):
        default_t[names[j]] = sign[k] * d_s[k] + off[k] + float(torch.rand(1, generator=g) * 0.2 - 0.1)
        scale_t[names[j]] = float(torch.rand(1, generator=g) * 0.4 + 0.1)
    info = {"joint_names": names, "default_joint_pos": default_t, "action_scale": scale_t}
    mapping = {"joints": {G1["joint_names"][k]: {"target": names[j], "sign": sign[k], "offset": off[k]}
                          for j, k in enumerate(perm)}}
    return info, mapping, perm, sign, off


def test_identity_map_is_identity():
    jm = JointMap(G1, G1, _identity_mapping(G1))
    x = torch.randn(7, N)
    for kind in ("pos_abs", "pos_rel", "vel", "act"):
        assert torch.allclose(jm.obs(x, kind), x, atol=1e-6), kind
    assert torch.allclose(jm.action(x), x, atol=1e-6)


def test_fake_robot_relations():
    """Check the affine relations of the module docstring joint by joint."""
    info, mapping, perm, sign, off = _fake_robot()
    jm = JointMap(G1, info, mapping)
    names_s = G1["joint_names"]
    for j, k in enumerate(perm):
        s, o = sign[k], off[k]
        d_s, sc_s = G1["default_joint_pos"][names_s[k]], G1["action_scale"][names_s[k]]
        d_t, sc_t = info["default_joint_pos"][info["joint_names"][j]], info["action_scale"][info["joint_names"][j]]
        q_g1 = 0.37
        q_t = s * q_g1 + o
        x = torch.zeros(N)
        x[j] = q_t
        assert abs(jm.obs(x, "pos_abs")[k].item() - q_g1) < 1e-5
        x[j] = q_t - d_t
        assert abs(jm.obs(x, "pos_rel")[k].item() - (q_g1 - d_s)) < 1e-5
        a_g1 = 0.8
        a = torch.zeros(N)
        a[k] = a_g1
        a_t = jm.action(a)[j].item()
        assert abs((d_t + sc_t * a_t) - (s * (d_s + sc_s * a_g1) + o)) < 1e-5   # same joint target
        x = torch.zeros(N)
        x[j] = a_t
        assert abs(jm.obs(x, "act")[k].item() - a_g1) < 1e-5


def test_missing_and_extra_joints():
    names_t = G1["joint_names"][:-2] + ["gripper"]   # drops the two wrist yaw joints, adds a gripper
    info = {"joint_names": names_t,
            "default_joint_pos": {n: G1["default_joint_pos"].get(n, 0.0) for n in names_t},
            "action_scale": {n: G1["action_scale"].get(n, 0.1) for n in names_t}}
    mapping = {"joints": {n: {"target": (n if n in names_t else None)} for n in G1["joint_names"]}}
    jm = JointMap(G1, info, mapping)
    x = torch.randn(len(names_t))
    out = jm.obs(x, "pos_abs")
    assert torch.allclose(out[-2:], torch.tensor([G1["default_joint_pos"][n] for n in G1["joint_names"][-2:]]))
    assert torch.equal(jm.obs(x, "pos_rel")[-2:], torch.zeros(2))
    a = jm.action(torch.randn(N))
    assert a[-1].item() == 0.0                      # gripper held at its default
    assert not bool(jm.target_is_mapped[-1])
    std = jm.action_std(torch.full((N,), 0.3))
    assert abs(std[-1].item() - 1e-3) < 1e-9


def test_bad_mappings_raise():
    m = _identity_mapping(G1)
    del m["joints"][G1["joint_names"][0]]
    with pytest.raises(KeyError):
        build_fixed_maps(G1, G1, m)
    m = _identity_mapping(G1)
    m["joints"][G1["joint_names"][1]]["target"] = G1["joint_names"][0]
    with pytest.raises(ValueError):
        build_fixed_maps(G1, G1, m)


def test_learnable_modes():
    info, mapping, *_ = _fake_robot()
    fixed = JointMap(G1, info, mapping)
    learn = JointMap(G1, info, mapping, mode="learn_map_init")
    rand = JointMap(G1, info, None, mode="learn_random")
    x = torch.randn(3, N)
    for kind in ("pos_abs", "pos_rel", "vel", "act"):
        assert torch.allclose(fixed.obs(x, kind), learn.obs(x, kind))
    assert sum(p.numel() for p in learn.parameters()) == 4 * N * N + 4 * N
    assert sum(p.numel() for p in fixed.parameters()) == 0
    assert any(p.requires_grad for p in rand.parameters())


# ---------------------------------------------------------------- observation plans
def test_plan_sizes():
    cfg = fx.env_config(25)
    pol = make_plan([tuple(s) for s in cfg.obs.term_slices.policy], 25, N)
    assert pol.in_dim == 3 * 10 + 3 * 10 + 3 * 25 * 10 and pol.out_dim == 930
    cri = make_plan([tuple(s) for s in cfg.obs.term_slices.critic], 25, N)
    assert cri.out_dim == 1645
    with pytest.raises(ValueError):
        make_plan([("joint_pos", 0, 31)], 25, N)
    with pytest.raises(ValueError):
        make_plan([("joint_pos_multi_future_wrist_for_smpl", 0, 60)], 25, N)


def test_command_layout_split():
    """command_multi_future = [F pos blocks, F vel blocks]: positions get pos_abs, velocities vel."""
    info, mapping, perm, sign, off = _fake_robot()
    jm = JointMap(G1, info, mapping)
    F = 3
    plan = make_plan([("command_multi_future_nonflat", 0, 2 * F * N)], N, N)
    q_g1 = torch.randn(F, N)
    v_g1 = torch.randn(F, N)
    q_t = torch.empty(F, N)
    v_t = torch.empty(F, N)
    for j, k in enumerate(perm):
        q_t[:, j] = sign[k] * q_g1[:, k] + off[k]
        v_t[:, j] = sign[k] * v_g1[:, k]
    out = apply_plan(torch.cat([q_t.flatten(), v_t.flatten()])[None], plan, jm)[0]
    assert torch.allclose(out, torch.cat([q_g1.flatten(), v_g1.flatten()]), atol=1e-5)


# ---------------------------------------------------------------- adapted SONIC modules (real weights)
needs_sonic = pytest.mark.skipif(not fx.SONIC_WEIGHTS.exists(), reason="SONIC weights not available")


def _to_target(info, mapping, perm, sign, off, g1_obs: dict) -> dict:
    """Rewrite G1-format observations into the fake robot's layout (inverse of the adapter)."""
    jm = JointMap(G1, info, mapping)  # only used for b_rel and k/c (checked independently above)
    b_rel = jm.b_rel
    k_vec = torch.zeros(N)
    c_vec = jm.c.clone()
    for j, k in enumerate(perm):
        k_vec[j] = jm.W_out[j, k]

    def joints(x, kind):  # x[..., N] in G1 slots -> target joints
        y = torch.empty_like(x)
        for j, k in enumerate(perm):
            s = sign[k]
            if kind == "pos_abs":
                y[..., j] = s * x[..., k] + off[k]
            elif kind == "pos_rel":
                y[..., j] = s * (x[..., k] - b_rel[k])
            elif kind == "vel":
                y[..., j] = s * x[..., k]
            elif kind == "act":
                y[..., j] = k_vec[j] * x[..., k] + c_vec[j]
        return y

    def rewrite(x, terms):
        out, s = [], 0
        for name, size, kinds in terms:
            seg = x[..., s:s + size]
            s += size
            if kinds is None:
                out.append(seg)
                continue
            for part, kind in zip(seg.chunk(len(kinds), dim=-1), kinds):
                blocks = part.reshape(*part.shape[:-1], -1, N)
                out.append(joints(blocks, kind).flatten(-2))
        return torch.cat(out, dim=-1)

    kinds = {"joint_pos": ("pos_rel",), "joint_vel": ("vel",), "actions": ("act",),
             "command_multi_future": ("pos_abs", "vel"), "command_multi_future_nonflat": ("pos_abs", "vel")}
    pol = [(n, sz, kinds.get(n)) for n, sz in fx.policy_terms(N)]
    cri = [(n, sz, kinds.get(n)) for n, sz in fx.critic_terms(N)]
    tok = [(n, int(torch.tensor(d).prod()), kinds.get(n)) for n, d in fx.tokenizer_terms(N).items()]
    return {"actor_obs": rewrite(g1_obs["actor_obs"], pol), "critic_obs": rewrite(g1_obs["critic_obs"], cri),
            "tokenizer": rewrite(g1_obs["tokenizer"], tok)}


def _random_obs(B=6):
    cfg = fx.env_config(N)
    tok = torch.randn(B, 1, cfg.obs.obs_dims.tokenizer) * 0.5
    tok[..., 0] = 1.0  # encoder_index: g1
    return {"actor_obs": torch.randn(B, 1, cfg.obs.obs_dims.actor_obs) * 0.5,
            "critic_obs": torch.randn(B, cfg.obs.obs_dims.critic_obs) * 0.5, "tokenizer": tok}


def _p3_cfg(info_path, mapping_path, **over):
    cfg = {"mapping_file": str(mapping_path), "source_info": str(fx.G1_INFO), "target_info": str(info_path),
           "map_mode": "fixed", "sonic_weights": str(fx.SONIC_WEIGHTS), "lora_r": 16, "lora_alpha": 32,
           "actor": {"train": "lora", "lora_targets": [{"prefix": "actor_module.decoders.g1_dyn", "layers": "all"}]},
           "critic": {"train": "lora", "lora_targets": [{"prefix": "critic_module", "layers": "all"}]}}
    cfg.update(over)
    return cfg


@needs_sonic
def test_adapted_modules_match_sonic(tmp_path):
    import yaml
    from p3.adapted_modules import load_sonic_state_dicts

    policy_sd, value_sd = load_sonic_state_dicts(fx.SONIC_WEIGHTS)
    ref_actor = fx.build(fx.actor_cfg(), fx.env_config(N))
    ref_actor.load_state_dict({k: v for k, v in policy_sd.items() if k in ref_actor.state_dict()})
    ref_critic = fx.build(fx.critic_cfg(), fx.env_config(N))
    ref_critic.load_state_dict(value_sd)
    ref_actor.eval()
    ref_critic.eval()

    info, mapping, perm, sign, off = _fake_robot()
    (tmp_path / "fake.json").write_text(json.dumps(info))
    (tmp_path / "map.yaml").write_text(yaml.safe_dump(mapping))
    p3 = _p3_cfg(tmp_path / "fake.json", tmp_path / "map.yaml")
    actor = fx.build(fx.actor_cfg("p3.adapted_modules.AdaptedActor"), fx.env_config(N), p3=p3)
    critic = fx.build(fx.critic_cfg("p3.adapted_modules.AdaptedCritic"), fx.env_config(N), p3=p3)
    actor.eval()
    critic.eval()

    g1_obs = _random_obs()
    t_obs = _to_target(info, mapping, perm, sign, off, g1_obs)
    with torch.no_grad():
        a_g1 = ref_actor(g1_obs)
        a_t = actor(t_obs)
        v_g1 = ref_critic.evaluate({"critic_obs": g1_obs["critic_obs"]})
        v_t = critic.evaluate({"critic_obs": t_obs["critic_obs"]})
    jm = actor.joint_map
    expected = a_g1 @ jm.W_out.T + jm.c
    assert torch.allclose(a_t, expected, atol=1e-4), (a_t - expected).abs().max()
    # the trainer sizes action buffers from num_actions; std must be in target dims too
    assert actor.num_actions == jm.n_target == a_t.shape[-1]
    assert actor.get_std.shape[-1] == jm.n_target
    assert torch.allclose(v_t, v_g1, atol=1e-4), (v_t - v_g1).abs().max()

    # trainable parameters: LoRA + std only (actor), LoRA only (critic)
    for n, p in actor.named_parameters():
        assert p.requires_grad == ("lora_" in n or n == "std"), n
    for n, p in critic.named_parameters():
        assert p.requires_grad == ("lora_" in n), n


@needs_sonic
def test_param_counts(capsys):
    """Print the parameter table of the plan (r=16, all scopes)."""
    import yaml
    tmp = fx.REPO / ".pytest_tmp"
    tmp.mkdir(exist_ok=True)
    (tmp / "map.yaml").write_text(yaml.safe_dump(_identity_mapping(G1)))
    rows = []
    for scope, a_t, c_t in [
        ("S-a", [{"prefix": "actor_module.decoders.g1_dyn", "layers": "hidden"}], None),
        ("S-b", [{"prefix": "actor_module.decoders.g1_dyn", "layers": "all"}], None),
        ("S-c (M1)", [{"prefix": "actor_module.decoders.g1_dyn", "layers": "all"}],
         [{"prefix": "critic_module", "layers": "all"}]),
    ]:
        p3 = _p3_cfg(fx.G1_INFO, tmp / "map.yaml",
                     actor={"train": "lora", "lora_targets": a_t},
                     critic={"train": "lora" if c_t else "frozen", "lora_targets": c_t})
        actor = fx.build(fx.actor_cfg("p3.adapted_modules.AdaptedActor"), fx.env_config(N), p3=p3)
        critic = fx.build(fx.critic_cfg("p3.adapted_modules.AdaptedCritic"), fx.env_config(N), p3=p3)
        at, an = count_params(actor)
        ct, cn = count_params(critic)
        rows.append((scope, at, an, ct, cn))
    with capsys.disabled():
        print("\nscope      actor_total  actor_trainable  critic_total  critic_trainable")
        for r in rows:
            print(f"{r[0]:10s} {r[1]:>11,} {r[2]:>16,} {r[3]:>13,} {r[4]:>17,}")
