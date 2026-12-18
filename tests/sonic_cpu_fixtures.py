"""Build SONIC's actor/critic on CPU with G1 dimensions, without Isaac Lab (for tests and counts).

Dimensions follow the released checkpoint (sonic_release): 10 future frames, 10-step
proprioception history, 29 joints, 14 tracked bodies, FSQ with 32 levels x 2 tokens.
"""

from __future__ import annotations

import copy
import math
import os
from pathlib import Path

from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[1]
SONIC_ROOT = Path(os.environ.get("SONIC_ROOT", REPO / "ext" / "GR00T-WholeBodyControl"))
SONIC_WEIGHTS = Path(os.environ.get("SONIC_WEIGHTS", SONIC_ROOT / "sonic_release" / "last.pt"))
G1_INFO = REPO / "configs" / "robots" / "g1_model_12_dex.json"

F, H, NB = 10, 10, 14  # future frames, history, tracked bodies


def policy_terms(n):
    return [("gravity_dir", 3 * H), ("base_ang_vel", 3 * H), ("joint_pos", n * H),
            ("joint_vel", n * H), ("actions", n * H)]


def critic_terms(n):
    return [("command_multi_future", 2 * F * n), ("motion_anchor_pos_b", 3), ("motion_anchor_ori_b", 6),
            ("body_pos", 3 * NB), ("body_ori", 6 * NB), ("base_lin_vel", 3 * H), ("base_ang_vel", 3 * H),
            ("joint_pos", n * H), ("joint_vel", n * H), ("actions", n * H)]


def tokenizer_terms(n):
    return {"encoder_index": [1], "command_multi_future_nonflat": [F, 2 * n],
            "command_z_multi_future_nonflat": [F, 1], "motion_anchor_ori_b_mf_nonflat": [F, 6]}


def _slices(terms):
    out, s = [], 0
    for name, size in terms:
        out.append([name, s, s + size])
        s += size
    return out, s


def env_config(n_joints: int):
    pol, pol_dim = _slices(policy_terms(n_joints))
    cri, cri_dim = _slices(critic_terms(n_joints))
    tok = tokenizer_terms(n_joints)
    tok_dim = sum(math.prod(v) for v in tok.values())
    cfg = {
        "robot": {"actions_dim": n_joints,
                  "algo_obs_dim_dict": {"actor_obs": pol_dim, "critic_obs": cri_dim, "tokenizer": tok_dim}},
        "obs": {"obs_dims": {"actor_obs": pol_dim, "critic_obs": cri_dim, "tokenizer": tok_dim},
                "group_obs_dims": {"tokenizer": tok}, "group_obs_names": {"tokenizer": list(tok)},
                "term_slices": {"policy": pol, "critic": cri}},
    }
    return OmegaConf.create(cfg)


def algo_config():
    return OmegaConf.create({
        "init_noise_std": 0.05, "use_clampped_std": True, "std_clamp_min": 0.001, "std_clamp_max": 0.5,
    })


def _mlp(hidden, **extra):
    d = {"_target_": "gear_sonic.trl.modules.base_module.BaseModule", "input_dim": None, "output_dim": None,
         "module_config_dict": {"layer_config": {"type": "MLP", "hidden_dims": hidden, "activation": "SiLU"}}}
    d.update(extra)
    return d


def actor_cfg(target="gear_sonic.trl.modules.actor_critic_modules.Actor"):
    return OmegaConf.create({
        "_target_": target, "running_mean_std": False, "input_obs_dict": True, "has_aux_loss": False,
        "backbone": {
            "_target_": "gear_sonic.trl.modules.universal_token_modules.UniversalTokenModule",
            "num_future_frames": F, "proprioception_features": ["actor_obs"],
            "encoder_sample_probs": {"g1": 1.0}, "num_fsq_levels": 32, "fsq_level_list": 32, "max_num_tokens": 2,
            "quantizer": {"_target_": "vector_quantize_pytorch.FSQ"},
            "encoders": {"g1": {"inputs": ["command_multi_future_nonflat", "motion_anchor_ori_b_mf_nonflat"],
                                "params": _mlp([2048, 1024, 512, 512], num_input_temporal_dims=F,
                                               num_output_temporal_dims=2)}},
            "decoders": {
                "g1_dyn": {"inputs": ["token_flattened", "proprioception"], "outputs": ["action"],
                           "has_temporal_dim": False,
                           "params": _mlp([2048, 2048, 1024, 1024, 512, 512], num_input_temporal_dims=None,
                                          num_output_temporal_dims=None)},
                "g1_kin": {"inputs": ["token"], "outputs": ["command_multi_future_nonflat",
                                                            "motion_anchor_ori_b_mf_nonflat"],
                           "has_temporal_dim": True,
                           "params": _mlp([2048, 1024, 512, 512], num_input_temporal_dims=2,
                                          num_output_temporal_dims=F)},
            },
        },
    })


def critic_cfg(target="gear_sonic.trl.modules.actor_critic_modules.Critic"):
    return OmegaConf.create({
        "_target_": target, "running_mean_std": True,
        "backbone": {"_target_": "gear_sonic.trl.modules.base_module.BaseModule", "process_output_dim": True,
                     "module_config_dict": {"type": "MLP", "input_dim": ["critic_obs"], "output_dim": [1],
                                            "layer_config": {"type": "MLP",
                                                             "hidden_dims": [2048, 2048, 1024, 1024, 512, 512],
                                                             "activation": "SiLU"}}},
    })


def build(cfg, env_cfg, **extra):
    from gear_sonic.trl.utils.common import custom_instantiate
    return custom_instantiate(copy.deepcopy(cfg), env_config=env_cfg, algo_config=algo_config(),
                              module_dim_dict={}, _resolve=False, **extra)
