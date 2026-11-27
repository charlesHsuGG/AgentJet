# Copyright 2025 Alibaba Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""AgentJet trainer built on the verl V1 trainer (``verl.trainer.ppo.v1``).

The V1 trainer no longer passes ``DataProto`` batches around. Every stage reads and writes
TransferQueue (TQ) fields by key, and rollout is delegated to an "agent loop manager" whose only
contract is ``generate_sequences(batch)`` plus "put the outputs into TQ". One training step:

1. ``PPOTrainer._submit_batch_to_rollout`` registers each dataloader row as a prompt group
   ``{uid}`` in TQ partition ``"train"`` (tag ``is_prompt/status/global_steps``).
2. ``AjetAgentLoopManager.generate_sequences`` runs the AgentJet rollout (blocking), tokenizes the
   context trackers and writes every sample as ``{uid}_{episode_index}_{sample_index}``, then
   marks the prompt groups ``finished``.
3. ``ReplayBuffer.sample`` -> balance -> old_log_prob -> ref -> values -> advantage -> update.
   Only the advantage stage is overridden here, to keep AgentJet's GRPO variants and the
   episode-level loss weight.

Only ``trainer.v1.trainer_mode=sync`` is supported: AgentJet's rollout returns a whole batch at
once, so the asynchronous modes would not overlap anything.
"""

import os
import time
import uuid
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import transfer_queue as tq
from beast_logger import print_dict
from loguru import logger
from tensordict import TensorDict
from torchdata.stateful_dataloader import StatefulDataLoader
from transfer_queue import KVBatchMeta
from verl import DataProto
from verl.trainer.config import AlgoConfig
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.core_algos import AdvantageEstimator
from verl.trainer.ppo.rollout_corr_helper import compute_rollout_correction_and_add_to_batch
from verl.trainer.ppo.trainer_utils import apply_kl_penalty, compute_response_mask
from verl.trainer.ppo.utils import create_rl_sampler
from verl.trainer.ppo.v1 import PPOTrainerSync
from verl.trainer.ppo.v1.replay_buffer import ReplayBuffer
from verl.utils import tensordict_utils as tu
from verl.utils.dataset.dataloader import resolve_gen_batch_size
from verl.utils.dataset.rl_dataset import collate_fn
from verl.utils.tensordict_utils import list_of_dict_to_tensordict
from verl.workers.utils.padding import response_to_nested

from ajet.context_tracker.single_agent_tracking import SingleAgentContextTracker
from ajet.schema.task import Task
from ajet.schema.trajectory import Sample
from ajet.task_reader import RouterTaskReader, dict_to_ajet_task, task_to_standard_dataset
from ajet.task_rollout.native_parallel_worker import VerlRolloutManager
from ajet.utils.metric_helper import save_trajectory_as_json_file, update_metrics

TRAIN_PARTITION = "train"
_TASK_FIELDS = ("task_id", "main_query", "env_type", "metadata", "init_messages")

# Estimators that need inputs the AgentJet rollout does not produce.
# REMAX needs a greedy baseline rollout, GDPO per-dimension rewards, the optimal-token
# baselines ``sum_pi_squared`` from the actor.
_UNSUPPORTED_ADV_ESTIMATORS = {
    AdvantageEstimator.REMAX,
    AdvantageEstimator.GDPO,
    AdvantageEstimator.OPTIMAL_TOKEN_BASELINE,
    AdvantageEstimator.TIR_OPTIMAL_TOKEN_BASELINE,
}


# #######################################
# Reward / advantage helpers (backend agnostic, operate on padded DataProto)
# #######################################


def parse_reward_from_dataproto(data: DataProto) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """
    Reward scalar -> token-level reward tensor conversion.
    """
    reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)  # (bs, reslen)

    def get_response_lengths():
        # Batch-level processing
        prompt_ids_batch = data.batch["prompts"]  # (bs, prompt_len)
        prompt_lengths = prompt_ids_batch.shape[-1]
        # Get attention masks for all items
        attention_masks = data.batch["attention_mask"]  # (bs, total_len)
        response_lengths = attention_masks[:, prompt_lengths:].sum(dim=1)  # (bs, )
        return response_lengths

    # Get scalar reward scores
    reward_scores = torch.tensor(
        [item for item in data.non_tensor_batch["reward_scores"]],
        device=reward_tensor.device, dtype=torch.float32
    )  # (bs, )

    # Use advanced indexing to assign rewards (placing reward at the last token position)
    # e.g.
    # reward_scores = [1,2,3]
    # response_lengths = [7,3,4]
    # reward_tensor = [
    #     [0,0,0,0,0,0,1,0,0],
    #     [0,0,2,0,0,0,0,0,0],
    #     [0,0,0,3,0,0,0,0,0],
    # ]
    response_lengths = get_response_lengths()
    assert len(data) == reward_tensor.shape[0]
    reward_tensor[torch.arange(reward_tensor.shape[0]), response_lengths - 1] = reward_scores

    reward_extra_keys = data.meta_info.get("reward_extra_keys", [])
    reward_extra_infos_dict = {key: data.non_tensor_batch[key] for key in reward_extra_keys}
    return reward_tensor, reward_extra_infos_dict


def compute_reward(data: DataProto) -> tuple[torch.Tensor, dict[str, Any]]:
    """
    Compute reward for a batch of data.
    Args:
        data: DataProto object containing the input data.
    Returns:
        Tuple of reward tensor and extra info dictionary.
    """
    reward_tensor, reward_extra_infos_dict = parse_reward_from_dataproto(data)
    return reward_tensor, reward_extra_infos_dict


def import_or_export_data_proto(batch: DataProto, direction: str = "export", file: str = "./tmp.pkl") -> DataProto:
    """Import or export a DataProto batch to/from a pickle file (debugging helper).

    Args:
        batch: The DataProto batch object. Used when direction is "export";
               ignored (can be None) when direction is "import".
        direction: "import" to load a batch from file, "export" to save the batch to file.
        file: Path to the pickle file. Defaults to "./tmp.pkl".

    Returns:
        The DataProto batch — either the one just loaded (import) or the one just saved (export).
    """
    import pickle
    if direction == "export":
        with open(file, "wb") as f:
            pickle.dump(batch, f)
        logger.info(f"[import_or_export_data_proto] Exported batch to {file}")
        return batch
    elif direction == "import":
        with open(file, "rb") as f:
            batch = pickle.load(f)
        logger.info(f"[import_or_export_data_proto] Imported batch from {file}")
        return batch
    else:
        raise ValueError(f"direction must be 'import' or 'export', got '{direction}'")


def compute_grpo_episode_level_outcome_advantage(
    token_level_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    index: np.ndarray,
    episode_index: np.ndarray,
    norm_adv_by_std_in_grpo: bool = True,
    epsilon: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GRPO outcome advantage with the baseline computed at *episode* scope.

    Mirrors ``verl.trainer.ppo.core_algos.compute_grpo_outcome_advantage`` but,
    instead of treating every sample equally when forming the per-task (``uid``)
    baseline, it first reduces every episode (``episode_uuids``) to its mean
    scalar reward and then computes the task baseline mean/std over those
    per-episode means. This way an episode that produced many samples does not
    dominate the baseline of an episode that produced few.

    Example (matches the documented behaviour):
        task T -> episode 1 (2 samples, reward 1) + episode 2 (1 sample, reward 0)
        sample scope baseline  = (1 + 1 + 0) / 3 = 0.667
        episode scope baseline = (mean[1, 1] + mean[0]) / 2 = (1 + 0) / 2 = 0.5

    Args:
        token_level_rewards: (bsz, response_length) reward tensor.
        response_mask: (bsz, response_length) mask of trainable response tokens.
        index: per-sample task id (``non_tensor_batch["uid"]``).
        episode_index: per-sample episode id (``non_tensor_batch["episode_uuids"]``).
        norm_adv_by_std_in_grpo: divide the centred reward by the (episode-level)
            group std when True, otherwise only subtract the group mean.
        epsilon: numerical-stability term added to the std denominator.

    Returns:
        (advantages, returns) - both (bsz, response_length); identical, as in GRPO.
    """
    scores = token_level_rewards.sum(dim=-1)  # (bs, response_length)
    bsz = scores.shape[0]

    with torch.no_grad():
        # 1) reduce each episode to its mean scalar reward
        episode_score_sum: dict = defaultdict(float)
        episode_score_cnt: dict = defaultdict(int)
        for i in range(bsz):
            ep = episode_index[i]
            episode_score_sum[ep] += scores[i].item()
            episode_score_cnt[ep] += 1
        episode_mean = {ep: episode_score_sum[ep] / episode_score_cnt[ep] for ep in episode_score_sum}

        # 2) collect, per task, the set of distinct episodes it produced
        task2episodes: dict = defaultdict(dict)  # use dict as ordered set
        for i in range(bsz):
            task2episodes[index[i]][episode_index[i]] = None

        # 3) per-task baseline = mean/std over the per-episode means.
        #    Single-episode tasks are degenerate -> follow verl's convention
        #    (mean=0, std=1) so the advantage reduces to the raw score.
        task_mean: dict = {}
        task_std: dict = {}
        for task, episodes in task2episodes.items():
            vals = torch.tensor([episode_mean[ep] for ep in episodes], dtype=torch.float32)
            if vals.numel() == 1:
                task_mean[task] = torch.tensor(0.0)
                task_std[task] = torch.tensor(1.0)
            else:
                task_mean[task] = vals.mean()
                task_std[task] = vals.std()

        # 4) centre (and optionally normalise) every sample against its task baseline
        adv = scores.clone()
        for i in range(bsz):
            task = index[i]
            if norm_adv_by_std_in_grpo:
                adv[i] = (scores[i] - task_mean[task]) / (task_std[task] + epsilon)
            else:
                adv[i] = scores[i] - task_mean[task]

        adv = adv.unsqueeze(-1) * response_mask
    return adv, adv


def compute_episode_level_loss_weight(data: DataProto) -> torch.Tensor:
    """Per-token loss weight that makes every episode contribute equally.

    Each sample belonging to an episode (same ``non_tensor_batch["episode_uuids"]``)
    that produced ``N`` samples receives weight ``1 / N``. The weights of all
    samples of one episode therefore sum to 1, so an episode that emitted many
    samples does not contribute more to the loss than one that emitted few.

    The weight is broadcast across the response dimension so it has the **same
    shape as ``advantages``** ((bsz, response_length)).

    Returns:
        A (bsz, response_length) tensor (matching ``data.batch["advantages"]``
        dtype/device) of per-token loss weights, constant along the response
        dimension for a given sample.
    """
    episode_index = data.non_tensor_batch["episode_uuids"]
    bsz = len(episode_index)
    episode_count: dict = defaultdict(int)
    for ep in episode_index:
        episode_count[ep] += 1
    advantages = data.batch["advantages"]  # (bsz, response_length)
    per_sample = torch.tensor(
        [1.0 / episode_count[episode_index[i]] for i in range(bsz)],
        dtype=advantages.dtype,
        device=advantages.device,
    )

    # per_sample = tensor([1.0000, 0.3333, 0.3333, 0.3333, 0.5000, 0.5000])
    # broadcast per-sample weight to the same shape as advantages
    weights = per_sample.view(-1, 1) * torch.ones_like(advantages)

    # expected loss_weight:
    # tensor([[1.0000, 1.0000, 1.0000, 1.0000],
    #         [0.3333, 0.3333, 0.3333, 0.3333],
    #         [0.3333, 0.3333, 0.3333, 0.3333],
    #         [0.3333, 0.3333, 0.3333, 0.3333],
    #         [0.5000, 0.5000, 0.5000, 0.5000],
    #         [0.5000, 0.5000, 0.5000, 0.5000]])
    return weights


def compute_advantage(
    data: DataProto,
    adv_estimator: AdvantageEstimator,
    gamma: float = 1.0,
    lam: float = 1.0,
    num_repeat: int = 1,
    norm_adv_by_std_in_grpo: bool = True,
    config: Optional[AlgoConfig] = None,
    advantage_estimation_episode_level: bool = False,
) -> DataProto:
    """Compute advantage estimates for policy optimization.

    Args:
        data (DataProto): The data containing batched model outputs and inputs.
        adv_estimator (AdvantageEstimator): The advantage estimator to use (e.g., GAE, GRPO, REINFORCE++).
        gamma (float, optional): Discount factor for future rewards. Defaults to 1.0.
        lam (float, optional): Lambda parameter for GAE. Defaults to 1.0.
        num_repeat (int, optional): Number of times to repeat the computation. Defaults to 1.
        norm_adv_by_std_in_grpo (bool, optional): Whether to normalize advantages by standard deviation in
            GRPO. Defaults to True.
        config (dict, optional): Configuration dictionary for algorithm settings. Defaults to None.
        advantage_estimation_episode_level (bool, optional): When True (and using the GRPO estimator),
            the GRPO baseline is computed at episode scope instead of sample scope so every episode
            contributes equally regardless of how many samples it produced. Defaults to False.

    Returns:
        DataProto: The updated data with computed advantages and returns.
    """
    # Back-compatible with trainers that do not compute response mask in fit
    if "response_mask" not in data.batch.keys():
        data.batch["response_mask"] = compute_response_mask(data)
    if advantage_estimation_episode_level and adv_estimator != AdvantageEstimator.GRPO:
        raise NotImplementedError(
            "ajet.trainer_common.advantage_estimation_episode_level is only "
            f"supported with the GRPO advantage estimator, got {adv_estimator}."
        )
    # prepare response group
    if adv_estimator == AdvantageEstimator.GAE:
        # Compute advantages and returns using Generalized Advantage Estimation (GAE)
        advantages, returns = core_algos.compute_gae_advantage_return(
            token_level_rewards=data.batch["token_level_rewards"],
            values=data.batch["values"],
            response_mask=data.batch["response_mask"],
            gamma=gamma,
            lam=lam,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
        if config.get("use_pf_ppo", False):
            data = core_algos.compute_pf_ppo_reweight_data(
                data,
                config.pf_ppo.get("reweight_method"),
                config.pf_ppo.get("weight_pow"),
            )
    elif adv_estimator == AdvantageEstimator.GRPO:
        # The V1 trainer stores the trainable-token mask as ``response_mask`` already. Batches built
        # the V0 way carry a full-sequence ``loss_mask`` instead, whose response part is used.
        grpo_calculation_mask = data.batch["response_mask"]
        if "loss_mask" in data.batch.keys():
            response_length = grpo_calculation_mask.size(1)
            grpo_calculation_mask = data.batch["loss_mask"][:, -response_length:]
        if advantage_estimation_episode_level:
            # Episode-scope baseline: every episode contributes equally to the
            # per-task baseline regardless of how many samples it produced.
            if "episode_uuids" not in data.non_tensor_batch:
                raise KeyError(
                    "advantage_estimation_episode_level is enabled but "
                    "non_tensor_batch['episode_uuids'] is missing; cannot identify "
                    "same-episode samples."
                )
            advantages, returns = compute_grpo_episode_level_outcome_advantage(
                token_level_rewards=data.batch["token_level_rewards"],
                response_mask=grpo_calculation_mask,
                index=data.non_tensor_batch["uid"],
                episode_index=data.non_tensor_batch["episode_uuids"],
                norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
            )
        else:
            # Call compute_grpo_outcome_advantage with parameters matching its definition
            advantages, returns = core_algos.compute_grpo_outcome_advantage(
                token_level_rewards=data.batch["token_level_rewards"],
                response_mask=grpo_calculation_mask,
                index=data.non_tensor_batch["uid"],
                norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
            )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    else:
        # handle all other adv estimator type other than GAE and GRPO
        adv_estimator_fn = core_algos.get_adv_estimator_fn(adv_estimator)
        adv_kwargs = {
            "token_level_rewards": data.batch["token_level_rewards"],
            "response_mask": data.batch["response_mask"],
            "config": config,
        }
        if "uid" in data.non_tensor_batch:  # optional
            adv_kwargs["index"] = data.non_tensor_batch["uid"]
        if "reward_baselines" in data.batch:  # optional
            adv_kwargs["reward_baselines"] = data.batch["reward_baselines"]
        # GDPO: pass raw data for per-dimension reward extraction
        if adv_estimator in (AdvantageEstimator.GDPO, "gdpo"):
            adv_kwargs["non_tensor_batch"] = data.non_tensor_batch
            adv_kwargs["batch"] = data.batch
        # Add sum_pi_squared for Optimal Token Baseline
        if adv_estimator in (AdvantageEstimator.OPTIMAL_TOKEN_BASELINE, AdvantageEstimator.TIR_OPTIMAL_TOKEN_BASELINE):
            # Check if sum_pi_squared is available
            assert "sum_pi_squared" in data.batch, (
                "Step-dependent optimal baseline requires sum_pi_squared from actor. "
                "Please set actor.calculate_sum_pi_squared=True in config."
            )
            adv_kwargs["sum_pi_squared"] = data.batch["sum_pi_squared"]
            # Get pre-computed rollout IS weights if available
            rollout_is_weights = data.batch.get("rollout_is_weights", None)
            adv_kwargs["rollout_is_weights"] = rollout_is_weights

        # calculate advantage estimator
        advantages, returns = adv_estimator_fn(**adv_kwargs)
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    return data


# #######################################
# TransferQueue key helpers
# #######################################


def split_trajectory_key(key: str) -> Tuple[str, str]:
    """``{uid}_{session}_{index}`` -> (``uid``, ``{uid}_{session}``).

    The session (one AgentJet episode) id is derived from the key instead of the stored
    ``episode_uuids`` field because ``upsample_batch_to_divisible_size`` copies all fields of a real
    sample into the synthetic padding samples; their keys however are unique (``pad<hex>_<i>_0``).
    """
    uid, session_id, _ = key.rsplit("_", 2)
    return uid, f"{uid}_{session_id}"


def _scalar_extra_info(reward_extra: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Keep only plain scalar entries; they travel through TQ inside ``extra_fields``."""
    out: Dict[str, Any] = {}
    for key, value in (reward_extra or {}).items():
        if isinstance(value, (bool, int, float, str, np.number)):
            out[key] = value.item() if isinstance(value, np.number) else value
    return out


# #######################################
# Rollout: AgentJet rollout -> TransferQueue
# #######################################


class AjetAgentLoopManager:
    """Replaces verl's ``AgentLoopManagerTQ`` with the AgentJet rollout engine.

    verl V1 requires only that ``generate_sequences(batch)`` eventually puts its outputs into
    TransferQueue and updates the prompt status tags. AgentJet's rollout is batch-synchronous, so
    this call blocks until every task of the batch finished.
    """

    def __init__(self, config, llm_client, tokenizer, steps_per_epoch: Optional[int] = None):
        self.config = config
        self.tokenizer = tokenizer
        self.steps_per_epoch = steps_per_epoch
        self.parallel_env = VerlRolloutManager(
            config=config,
            async_llm_client=llm_client,
            max_parallel=config.ajet.rollout.max_env_worker,
            tokenizer=tokenizer,
        )
        self._metric_buffer: Dict[str, List[float]] = defaultdict(list)

    def pop_metrics(self) -> Dict[str, float]:
        """Rollout metrics gathered since the last call (averaged over refill rounds)."""
        metrics = {key: float(np.mean(values)) for key, values in self._metric_buffer.items() if values}
        self._metric_buffer.clear()
        return metrics

    def _update_interchange_server_status_flag(self, status: str, global_steps: int):
        if self.config.ajet.enable_interchange_server and self.config.ajet.enable_swarm_mode:
            from ajet.tuner_lib.experimental.interchange_utils import \
                http_change_engine_status  # pylint: disable=import-outside-toplevel
            http_change_engine_status(self.config, status, global_step=global_steps)

    def generate_sequences(self, batch: TensorDict) -> None:
        """Run the AgentJet rollout for ``batch`` and write the samples into TransferQueue."""
        if "validate" in batch.keys() and bool(batch["validate"]):
            raise RuntimeError("AjetPPOTrainer runs validation through AjetPPOTrainer._validate, not the agent loop.")

        uids = [str(uid) for uid in batch["uid"]]
        global_steps = int(batch["global_steps"])
        columns = {key: list(batch[key]) for key in _TASK_FIELDS}
        tasks: List[Task] = [dict_to_ajet_task({key: columns[key][i] for key in _TASK_FIELDS}) for i in range(len(uids))]
        epoch = (global_steps - 1) // self.steps_per_epoch if self.steps_per_epoch else 0

        self._update_interchange_server_status_flag("ENGINE.ROLLING", global_steps)
        logger.info(f"start batch rollout, global_steps={global_steps}, task_ids={columns['task_id']}")
        self.parallel_env.current_global_steps = global_steps
        # rollout stage begin ✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨
        context_tracker_arr: List[SingleAgentContextTracker] = self.parallel_env.rollout(
            tasks, mode="sample", epoch=f"train.{epoch}"
        )
        logger.info("end batch rollout")

        num_samples = self._put_samples(context_tracker_arr, uids, columns["task_id"], global_steps)
        logger.info(f"wrote {num_samples} samples of {len(context_tracker_arr)} episodes into TransferQueue")
        self._record_rollout_metrics(context_tracker_arr, global_steps)
        self._update_interchange_server_status_flag("ENGINE.WEIGHT_SYNCING", global_steps)

    def _record_rollout_metrics(self, context_tracker_arr: List[SingleAgentContextTracker], global_steps: int):
        if not context_tracker_arr:
            return
        metrics = {
            "critic/llm_call_cnt": np.mean([traj.llm_call_cnt for traj in context_tracker_arr]),
            "critic/madness_rate": np.mean([traj.reward_structure.madness for traj in context_tracker_arr]),
            "critic/success_rate": np.mean([traj.reward_structure.success_rate for traj in context_tracker_arr]),
            "critic/real_success_rate": np.mean(context_tracker_arr[0].current_batch_success_rate),
            "critic/real_reward": np.mean(context_tracker_arr[0].current_batch_reward),
        }
        save_trajectory_as_json_file(context_tracker_arr, global_steps, self.config, prefix="train")
        update_metrics(context_tracker_arr, metrics, prefix="train_")
        for key, value in metrics.items():
            if isinstance(value, torch.Tensor) and value.numel() == 1:
                value = value.item()
            if isinstance(value, (int, float, np.number)) and not isinstance(value, bool):
                self._metric_buffer[key].append(float(value))

    def _put_samples(
        self,
        context_tracker_arr: List[SingleAgentContextTracker],
        uids: List[str],
        task_ids: List[str],
        global_steps: int,
    ) -> int:
        """Tokenize trackers, write samples and prompt status into TransferQueue."""
        samples: List[Sample] = self.parallel_env.trajectories_to_samples(
            context_tracker_arr, drop_remainder_for_world_size=False
        )
        swarm_mode = bool(self.config.ajet.enable_swarm_mode)

        if swarm_mode:
            # Swarm clients decide which tasks are rolled out; the dataloader prompts are placeholders.
            # One new prompt group per task_id plays the role of the old ``uid = task_ids``.
            tq.kv_clear(keys=uids, partition_id=TRAIN_PARTITION)
            task_to_uid: Dict[str, str] = {}

            def group_of(sample: Sample) -> Optional[str]:
                return task_to_uid.setdefault(sample.task_id, uuid.uuid4().hex)
        else:
            fallback = {task_id: uid for uid, task_id in zip(uids, task_ids)}

            def group_of(sample: Sample) -> Optional[str]:
                idx = sample.task_batch_index
                if 0 <= idx < len(uids) and task_ids[idx] == sample.task_id:
                    return uids[idx]
                return fallback.get(sample.task_id)

        sessions: Dict[str, Dict[str, int]] = defaultdict(dict)  # uid -> {episode_uuid: session index}
        sample_counter: Dict[Tuple[str, int], int] = defaultdict(int)
        keys, fields, tags = [], [], []
        for sample in samples:
            uid = group_of(sample)
            if uid is None:
                logger.warning(f"Dropping a sample of task {sample.task_id!r}: it is not part of this batch.")
                continue
            session_id = sessions[uid].setdefault(sample.episode_uuid, len(sessions[uid]))
            index = sample_counter[(uid, session_id)]
            sample_counter[(uid, session_id)] += 1
            field, tag = self._sample_to_record(sample, uid, session_id, global_steps)
            keys.append(f"{uid}_{session_id}_{index}")
            fields.append(field)
            tags.append(tag)

        if keys:
            tq.kv_batch_put(
                keys=keys, partition_id=TRAIN_PARTITION, fields=list_of_dict_to_tensordict(fields), tags=tags
            )

        # Publish the terminal status only after all trajectories are stored (same order as AgentLoopWorkerTQ).
        if swarm_mode:
            group_uids = list(task_to_uid.values())
            if not group_uids:
                raise RuntimeError("Swarm rollout produced no trainable sample.")
        else:
            group_uids = uids
        prompt_tags = [
            {"is_prompt": True, "status": "finished" if uid in sessions else "failure", "global_steps": global_steps}
            for uid in group_uids
        ]
        tq.kv_batch_put(keys=group_uids, partition_id=TRAIN_PARTITION, tags=prompt_tags)
        return len(keys)

    def _sample_to_record(
        self, sample: Sample, uid: str, session_id: int, global_steps: int
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """One AgentJet ``Sample`` -> (TQ fields, TQ tag) in the AgentLoopWorkerTQ layout."""
        max_prompt_length = self.config.ajet.data.max_prompt_length
        max_response_length = self.config.ajet.data.max_response_length
        if not sample.prompt_ids or not sample.response_ids:
            raise RuntimeError(f"Sample of task {sample.task_id!r} has an empty prompt or response.")
        if len(sample.prompt_ids) > max_prompt_length:
            raise RuntimeError(f"Sample has prompt_ids length {len(sample.prompt_ids)} > {max_prompt_length}")
        if len(sample.response_ids) > max_response_length:
            raise RuntimeError(f"Sample has response_ids length {len(sample.response_ids)} > {max_response_length}")
        assert len(sample.response_ids) == len(sample.response_loss_mask) == len(sample.response_logprobs), (
            f"Sample has mismatched response lengths: {len(sample.response_ids)=}, "
            f"{len(sample.response_loss_mask)=}, {len(sample.response_logprobs)=}"
        )

        prompts = torch.tensor(sample.prompt_ids, dtype=torch.int64)
        responses = torch.tensor(sample.response_ids, dtype=torch.int64)
        # In V1 ``response_mask`` is the trainable-token mask (1 = LLM token), i.e. AgentJet's loss mask.
        response_mask = torch.tensor(sample.response_loss_mask, dtype=torch.int64)
        input_ids = torch.cat([prompts, responses], dim=0)
        # AgentJet samples are unpadded (attention mask is all ones), so positions are 0..L-1.
        position_ids = torch.arange(input_ids.size(0), dtype=torch.int64)
        # Weights version that generated the sample: PPOTrainerSync syncs version 0 in on_init_end and
        # version N at the end of step N, so step N always rolls out with version N - 1 (no staleness).
        weights_version = global_steps - 1
        reward = float(sample.step_reward)
        rm_scores = torch.zeros(responses.size(0), dtype=torch.float32)
        rm_scores[-1] = reward
        reward_extra_info = _scalar_extra_info(sample.reward_extra)
        # names used by `algorithm.filter_groups.metric` in AgentJet configs
        reward_extra_info.setdefault("seq_reward", reward)
        reward_extra_info.setdefault("seq_final_reward", reward)

        field = {
            "prompts": prompts,
            "responses": responses,
            "response_mask": response_mask,
            "loss_mask": response_mask.clone(),
            "input_ids": input_ids,
            "position_ids": position_ids,
            "rm_scores": rm_scores,
            "rollout_log_probs": torch.tensor(sample.response_logprobs, dtype=torch.float32),
            "num_turns": len(sample.messages),
            "uid": uid,
            "session_id": session_id,
            "task_ids": sample.task_id,
            "episode_uuids": sample.episode_uuid,
            "reference_advantage": float(sample.reference_advantage),
            "global_steps": global_steps,
            "extra_fields": {
                "reward_extra_info": reward_extra_info,
                "min_global_steps": weights_version,
                "max_global_steps": weights_version,
            },
        }
        prompt_len, response_len = prompts.size(0), responses.size(0)
        tag = {
            "status": "success",
            "prompt_len": prompt_len,
            "response_len": response_len,
            "seq_len": prompt_len + response_len,
            # dataloader step of the prompt
            "global_steps": global_steps,
            # weights versions the trajectory was generated with (read by the off-policy metrics)
            "min_global_steps": weights_version,
            "max_global_steps": weights_version,
        }
        return field, tag


class AjetSwarmReplayBuffer(ReplayBuffer):
    """Take-all sampler for swarm mode.

    Swarm rollouts return a variable number of task groups per step, whereas the built-in sampler
    waits for exactly ``train_batch_size`` groups. This sampler trains on every terminal group,
    which is what the V0 AgentJet trainer did with ``discard_original_batch=True``.
    """

    def sample(self, global_steps: int, partition_id: str, batch_size: int) -> tuple[KVBatchMeta, dict]:
        last_debug_time = time.time()
        while True:
            self._sync_metadata_from_transfer_queue()
            inflight = self.pending_keys[partition_id] | self.running_keys[partition_id]
            terminal = self.finished_keys[partition_id] | self.failure_keys[partition_id]
            if terminal and not inflight:
                break
            last_debug_time = self._wait_for_next_poll(partition_id, last_debug_time)

        prompt_global_steps = self.prompt_global_steps[partition_id]
        selected = sorted(terminal, key=lambda uid: prompt_global_steps.get(uid, 0))
        return self._materialize_batch(partition_id, selected, dict(self.partitions[partition_id])), {}


# #######################################
# Trainer
# #######################################


class AjetPPOTrainer(PPOTrainerSync):
    """verl V1 synchronous PPO trainer driven by the AgentJet rollout."""

    def __init__(self, config):
        trainer_mode = config.trainer.v1.trainer_mode
        if trainer_mode != "sync":
            raise ValueError(
                f"AgentJet supports trainer.v1.trainer_mode=sync only, got {trainer_mode!r}: "
                "the AgentJet rollout returns a whole batch at once, so async modes cannot overlap it."
            )
        # [oc] swarm_mode is not compatible with `val_before_train` and `val_only`
        assert not (
            config.ajet.enable_swarm_mode
            and (config.ajet.trainer_common.val_before_train or config.ajet.trainer_common.val_only)
        ), "swarm_mode is not compatible with `val_before_train` and `val_only`"
        adv_estimator = config.algorithm.adv_estimator
        if adv_estimator in _UNSUPPORTED_ADV_ESTIMATORS:
            raise NotImplementedError(f"algorithm.adv_estimator={adv_estimator} is not supported by the AgentJet V1 trainer.")
        super().__init__(config=config)

    @property
    def parallel_env(self) -> VerlRolloutManager:
        return self.agent_loop_manager.parallel_env

    def fit(self, agent_loop_manager: AjetAgentLoopManager):
        agent_loop_manager.steps_per_epoch = self.steps_per_epoch
        super().fit(agent_loop_manager)

    # ------------------------------ data ------------------------------

    def _build_replay_buffer(self) -> ReplayBuffer:
        if not self.config.ajet.enable_swarm_mode:
            return super()._build_replay_buffer()
        filter_groups = self.config.algorithm.get("filter_groups", None)
        if filter_groups is not None and filter_groups.get("enable", False):
            raise NotImplementedError("algorithm.filter_groups is not supported together with ajet.enable_swarm_mode.")
        sampler_config = self.config.trainer.v1.sampler
        return AjetSwarmReplayBuffer(
            trainer_mode=self.trainer_mode,
            trainer_config=self.config.trainer.v1.get(self.trainer_mode, {}),
            max_off_policy_threshold=sampler_config.max_off_policy_threshold,
            max_off_policy_strategy=sampler_config.max_off_policy_strategy,
            sampler_kwargs=sampler_config.sampler_kwargs,
            poll_interval=float(sampler_config.get("poll_interval", 2.0)),
            refill_fn=self._add_prompts_to_generate,
        )

    def _init_builtin_dataloaders(self):
        """AgentJet tasks (``RouterTaskReader``) instead of verl's parquet ``RLHFDataset``."""
        task_reader = RouterTaskReader(self.config.ajet.task_reader.type, self.config.ajet.task_reader)
        self.train_dataset = task_to_standard_dataset(task_reader.generate_training_tasks)
        gen_batch_size = resolve_gen_batch_size(self.config, self.trainer_mode)
        self.train_dataloader = StatefulDataLoader(
            dataset=self.train_dataset,
            batch_size=gen_batch_size,
            num_workers=self.config.data["dataloader_num_workers"],
            drop_last=True,
            collate_fn=collate_fn,
            sampler=create_rl_sampler(self.config.data, self.train_dataset),
        )
        self.train_dataloader_it = None
        # Validation tasks are read by `get_val_dataset`, not through a dataloader.
        self.val_dataset = None
        self.val_dataloader = None
        self.steps_per_epoch = len(self.train_dataset) // self.config.data.train_batch_size
        logger.info(f"train dataloader initialized, train dataset size: {len(self.train_dataset)}")

    def _fetch_one_gen_batch(self) -> TensorDict:
        """Same as the base class, but AgentJet rows have ``task_id`` instead of ``raw_prompt``."""
        if self.train_dataloader_it is None:
            self.train_dataloader_it = iter(self.train_dataloader)
        try:
            batch_dict = next(self.train_dataloader_it)
        except StopIteration:
            self.train_dataloader_it = iter(self.train_dataloader)
            batch_dict = next(self.train_dataloader_it)
        # uuid4().hex: TQ keys are split on "_", so the uid itself must not contain one.
        batch_dict["uid"] = np.array([uuid.uuid4().hex for _ in range(len(batch_dict["task_id"]))], dtype=object)
        return tu.get_tensordict(batch_dict)

    # ------------------------------ step ------------------------------

    def step(self, metrics: dict, timing_raw: dict) -> KVBatchMeta:
        batch = super().step(metrics, timing_raw)
        # rollouts run inside prepare_step and, for DAPO refills, inside replay_buffer.sample
        metrics.update(self.agent_loop_manager.pop_metrics())
        self._apply_test_probe(metrics)
        return batch

    def _apply_test_probe(self, metrics: dict):
        if not self.config.ajet.execute_test:
            return
        from swanlab.data.run.main import \
            get_run  # pylint: disable=import-outside-toplevel, no-name-in-module  # noqa

        from ajet.utils.testing_utils import \
            _test_if_test_mode  # pylint: disable=import-outside-toplevel

        run_info = get_run().public.json()  # type: ignore
        data = {
            "step": self.global_steps,
            "reward_for_test_robot": metrics["critic/real_reward"],
            "data_dashboard_url": run_info["cloud"]["experiment_url"],
        }
        _test_if_test_mode(key="reward_probe", value=data, config=self.config)

    def _compute_advantage(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:
        """Base V1 advantage stage, with AgentJet's GRPO variants and episode-level loss weight.

        Differences to ``PPOTrainer._compute_advantage``:
        - GRPO uses every sample's own reward against its task baseline (AgentJet semantics),
          not only the last output of each session; optionally with an episode-scope baseline.
        - ``loss_weight_normalization_episode_level`` is folded into ``rollout_is_weights``, which
          ``ppo_loss`` multiplies into the per-token policy-gradient loss.
        """
        trainer_common = self.config.ajet.trainer_common
        episode_level_adv = bool(trainer_common.get("advantage_estimation_episode_level", False))
        episode_level_loss_weight = bool(trainer_common.get("loss_weight_normalization_episode_level", False))

        fields = ["response_mask", "rm_scores", "rollout_log_probs", "old_log_probs"]
        if self.use_reference_policy:
            fields.append("ref_log_prob")
        if self.use_critic:
            fields.append("values")
        data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=fields)

        response_mask = data["response_mask"]  # nested, defines each row's response length
        data = DataProto(batch=data.to_padded_tensor())
        data.batch["token_level_scores"] = data.batch["rm_scores"]
        uids, episode_ids = zip(*(split_trajectory_key(key) for key in batch.keys))
        data.non_tensor_batch["uid"] = np.array(uids, dtype=object)
        data.non_tensor_batch["episode_uuids"] = np.array(episode_ids, dtype=object)

        # 1. apply kl penalty to rewards
        if self.config.algorithm.use_kl_in_reward:
            data, kl_metrics = apply_kl_penalty(
                data, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty
            )
            metrics.update(kl_metrics)
        else:
            data.batch["token_level_rewards"] = data.batch["token_level_scores"]

        # 2. rollout correction: IS weights, rejection sampling, and metrics (decoupled mode only)
        rollout_corr_config = self.config.algorithm.get("rollout_correction", None)
        bypass_recomputing_logprobs = rollout_corr_config and rollout_corr_config.get("bypass_mode", False)
        rollout_correction = (
            rollout_corr_config is not None and "rollout_log_probs" in data.batch and not bypass_recomputing_logprobs
        )
        if rollout_correction:
            data, is_metrics = compute_rollout_correction_and_add_to_batch(data, rollout_corr_config)
            metrics.update(is_metrics)

        # 3. compute advantages ([AJET] optional episode-scope GRPO baseline)
        data = compute_advantage(
            data,
            adv_estimator=self.config.algorithm.adv_estimator,
            gamma=self.config.algorithm.gamma,
            lam=self.config.algorithm.lam,
            num_repeat=self.config.actor_rollout_ref.rollout.n,
            norm_adv_by_std_in_grpo=bool(self.config.algorithm.get("norm_adv_by_std_in_grpo", True)),
            config=self.config.algorithm,
            advantage_estimation_episode_level=episode_level_adv,
        )

        # 4. [AJET] every episode contributes equally to the policy-gradient loss
        if episode_level_loss_weight:
            loss_weight = compute_episode_level_loss_weight(data)
            is_weights = data.batch.get("rollout_is_weights", None)
            data.batch["rollout_is_weights"] = loss_weight if is_weights is None else is_weights * loss_weight

        # 5. write nested results back to TransferQueue
        out_fields = ["advantages", "returns"]
        if self.config.algorithm.use_kl_in_reward:
            out_fields.append("token_level_rewards")
        if rollout_correction:
            out_fields.append("response_mask")
        if "rollout_is_weights" in data.batch.keys():
            out_fields.append("rollout_is_weights")
        output = TensorDict(
            {name: response_to_nested(data.batch[name], response_mask) for name in out_fields},
            batch_size=len(batch),
        )
        return tq.kv_batch_put(keys=batch.keys, partition_id=batch.partition_id, fields=output)

    def _compute_metrics(self, batch: KVBatchMeta, metrics, timing_raw, global_steps, epoch):
        super()._compute_metrics(batch, metrics, timing_raw, global_steps=global_steps, epoch=epoch)
        metrics["train/num_samples"] = sum(not tag.get("is_padding", False) for tag in batch.tags)
        self._append_to_markdown(self.config.ajet.trainer_common.train_print_to_markdown_file_path, metrics)

    @staticmethod
    def _append_to_markdown(path: Optional[str], metrics: dict):
        if not path:
            return
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, mode="a+", encoding="utf-8") as f:
            f.write(str(metrics))
            f.write("\n")

    # ------------------------------ validation ------------------------------

    def _validate(self) -> dict:
        if self.config.ajet.enable_swarm_mode:
            return {}

        main_val_dataset = self.get_val_dataset()
        self.parallel_env.current_global_steps = self.global_steps
        logger.info("Starting validate rollout")
        context_tracker_arr, _, val_metrics = self._rollout_val_dataset(
            target_dataset=main_val_dataset,
            target_dataset_name="main_val_dataset",
            mode="validate",
            epoch="test.1",
        )
        logger.info("Completed validate rollout")

        samples = self.parallel_env.trajectories_to_samples(context_tracker_arr, drop_remainder_for_world_size=False)
        inputs = [self.tokenizer.decode(s.prompt_ids, skip_special_tokens=True) for s in samples]
        outputs = [self.tokenizer.decode(s.response_ids, skip_special_tokens=True) for s in samples]
        scores = [float(s.step_reward) for s in samples]
        sample_uids = [s.task_id for s in samples]
        self._maybe_log_val_generations(inputs=inputs, outputs=outputs, scores=scores)

        val_data_dir = self.config.trainer.get("validation_data_dir", None)
        if val_data_dir:
            self._dump_generations(
                inputs=inputs,
                outputs=outputs,
                gts=[None] * len(samples),
                scores=scores,
                reward_extra_infos_dict={"reward": scores, "uid": sample_uids},
                dump_path=val_data_dir,
            )

        metric_dict = {}
        if samples:
            metric_dict = self._val_metrics_update(
                data_sources=["unknown"] * len(samples),
                sample_uids=sample_uids,
                reward_extra_infos_dict={"reward": scores},
                sample_turns=[len(s.messages) for s in samples],
            )
        val_metrics = {**metric_dict, **val_metrics}
        self._append_to_markdown(self.config.ajet.trainer_common.val_print_to_markdown_file_path, val_metrics)
        return val_metrics

    def _rollout_val_dataset(self, target_dataset, target_dataset_name, mode, epoch):
        """
        Evaluate a dataset by running rollouts and computing task completion metrics.

        Args:
            target_dataset: The dataset to evaluate
            target_dataset_name: Name for logging purposes
            mode: Evaluation mode ("sample" or "validate")
            epoch: Current epoch for logging

        Returns:
            Tuple of (ctx_trackers, tasks, val_metrics)
        """
        pass_n = self.config.ajet.trainer_common.val_pass_n

        tasks = []
        for _ in range(pass_n):
            tasks += [task for task in target_dataset]

        ctx_trackers = self.parallel_env.rollout(
            tasks=tasks, mode=mode, epoch=epoch
        )  # "sample" or "validate"
        task_results = {}
        for ctx_tracker in ctx_trackers:
            reward = ctx_tracker.reward_structure.raw_reward
            task_id = ctx_tracker.task_id
            if task_id not in task_results:
                task_results[task_id] = {}
                task_results[task_id]["reward_arr"] = []
                task_results[task_id]["tag_arr"] = []
            if reward >= 1:
                ctx_tracker.tag = "success"
            elif reward == 0:
                ctx_tracker.tag = "failure"
            else:
                ctx_tracker.tag = "half_success"
            task_results[task_id]["tag_arr"] += [ctx_tracker.tag]
            task_results[task_id]["reward_arr"] += [ctx_tracker.reward_structure.raw_reward]
            task_results[task_id]["scenario"] = task_id.split("_")[0]

        repeated_success_tasks = 0
        num_all_success_tasks = 0  # number of tasks that is successful among all n attempts
        num_pass_n_tasks = 0  # number of tasks that is successful at least once among n attempts
        for task_id, task_outcomes in task_results.items():
            assert len(task_outcomes["tag_arr"]) == pass_n, f"expect {pass_n} attempts, but got {len(task_outcomes['tag_arr'])} attempts for task_id={task_id}."
            if all(tag == "success" for tag in task_outcomes["tag_arr"]):
                num_all_success_tasks += 1
            if any(tag == "success" for tag in task_outcomes["tag_arr"]):
                num_pass_n_tasks += 1
            repeated_success_tasks += task_outcomes["tag_arr"].count("success")

        # record logs
        for ctx_tracker in ctx_trackers:
            ctx_tracker.generate_log()

        rewards = [ctx_tracker.reward_structure.raw_reward for ctx_tracker in ctx_trackers]
        num_tasks = len(task_results)
        assert num_tasks == len(ctx_trackers) // pass_n

        val_metrics = {
            "global_steps": self.global_steps,
            "pass_n": pass_n,
            "total_tasks": len(task_results),
            "num_all_success_tasks": num_all_success_tasks,
            f"num_pass_n_tasks(pass@{pass_n})": num_pass_n_tasks,
            "task_pass_rate@1": repeated_success_tasks / (num_tasks * pass_n),
            f"task_pass_rate@{pass_n}": num_pass_n_tasks / num_tasks,
            f"task_pass_rate@{pass_n}-all-pass": num_all_success_tasks / num_tasks,
            "mean_reward": sum(rewards) / len(rewards) if rewards else 0,
            "std_reward": np.std(rewards) if rewards else 0,
        }
        for k in [2, 4, 8, 16]:
            if pass_n > k:
                num_pass_k = 0
                for task_id, task_outcomes in task_results.items():
                    if any(tag == "success" for tag in task_outcomes["tag_arr"][:k]):
                        num_pass_k += 1
                val_metrics[f"task_pass_rate@{k}"] = num_pass_k / num_tasks

        save_trajectory_as_json_file(ctx_trackers, self.global_steps, self.config, prefix="eval")
        update_metrics(ctx_trackers, val_metrics, prefix="eval_")
        print_dict(
            val_metrics,
            narrow=True,
            header=target_dataset_name,
            mod="evaluation",
        )

        val_metrics.update({"target_dataset_name": target_dataset_name})

        return ctx_trackers, tasks, val_metrics

    def get_val_dataset(self):
        task_reader = RouterTaskReader(
            self.config.ajet.task_reader.type,
            self.config.ajet.task_reader,
        )
        tasks = task_reader.get_validation_tasks()

        # clip validation tasks if val_max_num_task_each_validation is set
        val_max_num_task = self.config.ajet.trainer_common.val_max_num_task_each_validation
        if val_max_num_task is not None and len(tasks) > val_max_num_task:
            original_size = len(tasks)
            clip_method = self.config.ajet.trainer_common.val_max_num_task_clip_method
            if clip_method == "fix_seed_random_n":
                rng = np.random.RandomState(seed=42)  # pylint: disable=no-member
                indices = rng.choice(len(tasks), val_max_num_task, replace=False)
                tasks = [tasks[i] for i in sorted(indices)]
            elif clip_method == "random_n":
                indices = np.random.choice(len(tasks), val_max_num_task, replace=False)
                tasks = [tasks[i] for i in sorted(indices)]
            elif clip_method == "first_n":
                tasks = tasks[:val_max_num_task]
            else:
                raise ValueError(f"Unknown val_max_num_task_clip_method: {clip_method}, expected 'fix_seed_random_n', 'random_n', or 'first_n'")
            logger.info(f"Clipped validation dataset from {original_size} to {val_max_num_task} tasks using '{clip_method}'")

        self.main_val_dataset = tasks
        return self.main_val_dataset
