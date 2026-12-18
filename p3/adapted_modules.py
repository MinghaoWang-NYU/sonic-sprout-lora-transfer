"""SONIC Actor/Critic wrapped with an embodiment adapter (joint map) and optional LoRA.

The inner SONIC networks are built with G1-shaped dimensions, so the released G1 checkpoint
loads into them unchanged.  The adapter rewrites the new robot's observations into the G1
layout before the networks and maps the G1-format action back to the new robot after them.

Hydra usage (see configs/sonic/*.yaml):
    algo.config.actor._target_:  p3.adapted_modules.AdaptedActor
    algo.config.critic._target_: p3.adapted_modules.AdaptedCritic
    algo.config.actor.p3 / algo.config.critic.p3: the shared ``p3`` adapter config
"""

from __future__ import annotations

import copy
from pathlib import Path

import torch
from loguru import logger
from omegaconf import DictConfig, OmegaConf

from gear_sonic.trl.modules.actor_critic_modules import Actor, Critic
from p3.joint_map import JointMap, load_mapping, load_robot_info
from p3.lora import count_params, inject_lora, set_trainable
from p3.obs_layout import apply_plan, make_plan, source_term_shape, tokenizer_slices

ACTOR_KEY = "actor_obs"
CRITIC_KEY = "critic_obs"


def _plain(cfg):
    if isinstance(cfg, DictConfig):
        return OmegaConf.to_container(cfg, resolve=True)
    return cfg


def _term_slices(env_config, group: str):
    slices = env_config["obs"].get("term_slices", None)
    if slices is None or group not in slices:
        raise KeyError(
            "env_config.obs.term_slices is missing: apply sonic_patches (p3.sonic_hooks."
            "register_obs_layout must run before the policy is built)"
        )
    return [tuple(s) for s in _plain(slices[group])]


def load_sonic_state_dicts(path) -> tuple[dict, dict]:
    """(policy_state_dict, value_state_dict) from a SONIC checkpoint or a slim weights file."""
    path = Path(path)
    try:
        ck = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:  # full trainer checkpoint: needs SONIC's trl unpickling shims
        import gear_sonic.trl.trainer.ppo_trainer  # noqa: F401
        ck = torch.load(path, map_location="cpu", weights_only=False)
    policy = ck.get("policy_state_dict") or ck.get("actor_model_state_dict")
    return policy, ck.get("value_state_dict")


def _load_pretrained(module: torch.nn.Module, state_dict: dict, what: str) -> None:
    own = module.state_dict()
    usable = {k: v for k, v in state_dict.items() if k in own and own[k].shape == v.shape}
    skipped_shape = [k for k, v in state_dict.items() if k in own and own[k].shape != v.shape]
    unused = [k for k in state_dict if k not in own]
    missing = [k for k in own if k not in usable]
    module.load_state_dict(usable, strict=False)
    logger.info(f"[p3] {what}: loaded {len(usable)} tensors; {len(unused)} checkpoint tensors unused "
                f"(inactive modules); not from checkpoint: {missing}")
    if skipped_shape:
        raise ValueError(f"[p3] {what}: shape mismatch for {skipped_shape}")
    bad = [k for k in missing if not k.startswith("joint_map.")]
    if bad:
        raise ValueError(f"[p3] {what}: checkpoint lacks {bad}")


class _AdapterSetup:
    """Shared construction logic for the adapted actor and critic."""

    def _make_joint_map(self, p3: dict) -> JointMap:
        mapping = load_mapping(p3["mapping_file"]) if p3.get("map_mode", "fixed") != "learn_random" else None
        return JointMap(
            load_robot_info(p3["source_info"]),
            load_robot_info(p3["target_info"]),
            mapping,
            mode=p3.get("map_mode", "fixed"),
            min_std=p3.get("min_std", 1e-3),
            seed=p3.get("seed", 0),
        )

    @staticmethod
    def _g1_env_config(env_config, overrides: dict):
        cfg = copy.deepcopy(env_config)
        if isinstance(cfg, DictConfig):
            OmegaConf.set_struct(cfg, False)
        for dotted, value in overrides.items():
            node = cfg
            *parents, leaf = dotted.split(".")
            for p in parents:
                node = node[p]
            node[leaf] = value
        return cfg


class AdaptedActor(Actor, _AdapterSetup):
    """SONIC actor (G1 dims inside) driven through a joint map; outputs target-robot actions."""

    def __init__(self, env_config, algo_config, backbone, p3, **kwargs):
        p3 = _plain(p3)
        jm = self._make_joint_map(p3)
        n_t, n_s = jm.n_target, jm.n_source
        if int(env_config["robot"]["actions_dim"]) != n_t:
            raise ValueError(f"env has {env_config['robot']['actions_dim']} actions, joint map expects {n_t}")

        actor_plan = make_plan(_term_slices(env_config, "policy"), n_t, n_s)
        tok_names = list(_plain(env_config["obs"]["group_obs_names"]["tokenizer"]))
        tok_dims = _plain(env_config["obs"]["group_obs_dims"]["tokenizer"])
        tok_plan = make_plan(tokenizer_slices(tok_names, tok_dims), n_t, n_s)
        g1_tok_dims = {n: source_term_shape(n, tok_dims[n], n_t, n_s) for n in tok_names}

        g1_cfg = self._g1_env_config(env_config, {
            "robot.actions_dim": n_s,
            f"robot.algo_obs_dim_dict.{ACTOR_KEY}": actor_plan.out_dim,
            f"obs.obs_dims.{ACTOR_KEY}": actor_plan.out_dim,
            "obs.group_obs_dims.tokenizer": g1_tok_dims,
            "obs.obs_dims.tokenizer": tok_plan.out_dim,
            "robot.algo_obs_dim_dict.tokenizer": tok_plan.out_dim,
        })
        super().__init__(g1_cfg, algo_config, backbone, **kwargs)
        # the trainer sizes its action buffers from num_actions: the policy acts in target dims
        self.num_actions = n_t
        self.joint_map = jm
        self._actor_plan = actor_plan
        self._tok_plan = tok_plan
        self.p3_cfg = p3

        if p3.get("sonic_weights"):
            policy_sd, _ = load_sonic_state_dicts(p3["sonic_weights"])
            _load_pretrained(self, policy_sd, "actor")
        else:
            logger.info("[p3] actor: random initialisation (no sonic_weights)")
        if p3.get("init_std") is not None:
            with torch.no_grad():
                if self.use_log_std:
                    self.log_std.fill_(float(torch.log(torch.tensor(float(p3["init_std"])))))
                else:
                    self.std.fill_(float(p3["init_std"]))

        a = p3.get("actor", {})
        train = a.get("train", "lora")
        if train == "lora":
            names = inject_lora(self, a["lora_targets"], r=p3["lora_r"], alpha=p3["lora_alpha"])
            logger.info(f"[p3] actor LoRA (r={p3['lora_r']}, alpha={p3['lora_alpha']}) on {names}")
            patterns = [r"lora_[AB]$", r"^(log_)?std$"]
        elif train == "full":
            patterns = [r"^(?!joint_map\.).*"]
        elif train == "frozen":
            patterns = []
        else:
            raise ValueError(f"actor.train must be lora|full|frozen, got {train}")
        if jm.mode != "fixed":
            patterns = patterns + [r"^joint_map\."]
        trainable = set_trainable(self, patterns)
        total, n_train = count_params(self)
        logger.info(f"[p3] actor params: total {total:,}, trainable {n_train:,} "
                    f"({100.0 * n_train / max(total, 1):.2f}%) in {len(trainable)} tensors")

    def forward(self, obs_dict, is_training=False, **kwargs):
        obs_dict = obs_dict.copy()
        obs_dict[ACTOR_KEY] = apply_plan(obs_dict[ACTOR_KEY], self._actor_plan, self.joint_map)
        obs_dict["tokenizer"] = apply_plan(obs_dict["tokenizer"], self._tok_plan, self.joint_map)
        mean_g1 = super().forward(obs_dict, is_training=is_training, **kwargs)
        return self.joint_map.action(mean_g1)

    @property
    def get_std(self):
        return self.joint_map.action_std(Actor.get_std.fget(self))


class AdaptedCritic(Critic, _AdapterSetup):
    """SONIC critic (G1 dims inside) evaluated on target-robot observations."""

    def __init__(self, env_config, algo_config, backbone, p3, **kwargs):
        p3 = _plain(p3)
        jm = self._make_joint_map(p3)
        plan = make_plan(_term_slices(env_config, "critic"), jm.n_target, jm.n_source)
        g1_cfg = self._g1_env_config(env_config, {
            "robot.actions_dim": jm.n_source,
            f"robot.algo_obs_dim_dict.{CRITIC_KEY}": plan.out_dim,
            f"obs.obs_dims.{CRITIC_KEY}": plan.out_dim,
        })
        super().__init__(g1_cfg, algo_config, backbone, **kwargs)
        self.joint_map = jm
        self._plan = plan

        if p3.get("sonic_weights"):
            _, value_sd = load_sonic_state_dicts(p3["sonic_weights"])
            _load_pretrained(self, value_sd, "critic")

        c = p3.get("critic", {})
        train = c.get("train", "lora")
        if train == "lora":
            names = inject_lora(self, c["lora_targets"], r=p3["lora_r"], alpha=p3["lora_alpha"])
            logger.info(f"[p3] critic LoRA on {names}")
            patterns = [r"lora_[AB]$"]
        elif train == "full":
            patterns = [r"^(?!joint_map\.).*"]
        elif train == "frozen":
            patterns = []
        else:
            raise ValueError(f"critic.train must be lora|full|frozen, got {train}")
        if jm.mode != "fixed":
            patterns = patterns + [r"^joint_map\."]
        set_trainable(self, patterns)
        total, n_train = count_params(self)
        logger.info(f"[p3] critic params: total {total:,}, trainable {n_train:,}")

    def evaluate(self, obs_dict, **kwargs):
        obs_dict = obs_dict.copy()
        obs_dict[CRITIC_KEY] = apply_plan(obs_dict[CRITIC_KEY], self._plan, self.joint_map)
        return super().evaluate(obs_dict, **kwargs)
