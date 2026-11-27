# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
"""
AgentJet entry point for the verl V1 trainer (``verl.trainer.ppo.v1``).

Mirrors ``verl.trainer.main_ppo`` (``run_ppo`` + ``TaskRunnerV1``), but builds
``AjetPPOTrainer`` and ``AjetAgentLoopManager`` so the AgentJet rollout engine produces the
training data.
"""

import atexit
import logging
import os
import socket

import hydra
import ray
from omegaconf import DictConfig, OmegaConf
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
from verl.trainer.ppo.utils import need_critic, need_reference_policy
from verl.utils.config import validate_config
from verl.utils.device import auto_set_device, is_cuda_available

from ajet.backbone.warm_up import warm_up_process
from ajet.utils.core_env_vars import get_runtime_env
from ajet.utils.launch_utils import set_loguru_default_color

set_loguru_default_color()

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


# Define a function to run the PPO-like training process
def run_ppo(config: DictConfig, task_runner_class) -> None:
    """Initialize Ray cluster and run distributed PPO training process.

    Args:
        config: Training configuration object containing all necessary parameters
                for distributed PPO training including Ray initialization settings,
                model paths, and training hyperparameters.
        task_runner_class: For recipe to change TaskRunner.
    """
    if config.ajet.enable_interchange_server:
        from ajet.tuner_lib.experimental.oai_model_server import \
            start_interchange_server
        start_interchange_server(config)

    # Propagate determinism env vars from config before ray.init() so
    # get_ppo_ray_runtime_env() forwards them to all Ray actors.
    rollout_cfg = config.actor_rollout_ref.rollout
    rm_rollout_cfg = config.reward.reward_model.rollout
    if rollout_cfg.full_determinism or (config.reward.reward_model.enable and rm_rollout_cfg.full_determinism):
        os.environ["VERL_FULL_DETERMINISM"] = "1"
        os.environ["VLLM_BATCH_INVARIANT"] = "1"
        os.environ["PYTHONHASHSEED"] = str(rollout_cfg.seed)

    trainer_logger = config.trainer.get("logger", [])
    if "rl_insight" in ([trainer_logger] if isinstance(trainer_logger, str) else trainer_logger or []):
        os.environ["VERL_RL_INSIGHT_ENABLE"] = "1"

    # The V1 trainer always runs on TransferQueue (TaskRunner.run enforces it as well); set it before
    # ray.init so the TRANSFER_QUEUE_ENABLE env var below reaches every Ray actor.
    config.transfer_queue.enable = True

    # Check if Ray is not initialized
    if not ray.is_initialized():
        # Initialize Ray with a local cluster configuration
        # Set environment variables in the runtime environment to control tokenizer parallelism,
        # NCCL debug level, VLLM logging level, and allow runtime LoRA updating
        # `num_cpus` specifies the number of CPU cores Ray can use, obtained from the configuration
        default_runtime_env = get_runtime_env(config)
        ray_init_kwargs = config.ray_kwargs.get("ray_init", {})
        runtime_env_kwargs = ray_init_kwargs.get("runtime_env", {})

        if config.transfer_queue.enable:
            # Set this on the defaults, not on ray_init.runtime_env: the latter is a struct
            # DictConfig, so adding an `env_vars` key to it raises ConfigKeyError.
            default_runtime_env.setdefault("env_vars", {})["TRANSFER_QUEUE_ENABLE"] = "1"

        runtime_env = OmegaConf.merge(default_runtime_env, runtime_env_kwargs)
        ray_init_kwargs = OmegaConf.create({**ray_init_kwargs, "runtime_env": runtime_env})
        print(f"ray init kwargs: {ray_init_kwargs}")
        ray.init(**OmegaConf.to_container(ray_init_kwargs))

    def on_shutdown():
        if ray.is_initialized():
            ray.shutdown()
        if config.ajet.enable_interchange_server:
            if config.ajet.enable_swarm_mode:
                from ajet.tuner_lib.experimental.interchange_utils import \
                    http_change_engine_status
                print("Changing engine status to OFFLINE before shutdown...")
                http_change_engine_status(config, "ENGINE.OFFLINE", global_step=0)

    atexit.register(on_shutdown)  # ray shutdown on exit

    if task_runner_class is None:
        nodes = ray.nodes()
        ray_head_node_name = os.environ.get("RAY_HEAD_NODE_NAME", None)
        try:
            target_node_id = next(node["NodeID"] for node in nodes if ray_head_node_name is not None and ray_head_node_name in node["NodeManagerHostname"])
            print(f"Scheduling main_task on node_id: {target_node_id}")
            task_runner_class = ray.remote(
                num_cpus=1, scheduling_strategy=NodeAffinitySchedulingStrategy(target_node_id, soft=False)
            )(AjetTaskRunner)  # please make sure main_task is not scheduled on head
        except StopIteration:
            print(f"No node with {ray_head_node_name} in NodeManagerHostname found. The main task will be scheduled without node affinity.")
            task_runner_class = ray.remote(num_cpus=1)(AjetTaskRunner)

    # Create a remote instance of the TaskRunner class, and
    # Execute the `run` method of the TaskRunner instance remotely and wait for it to complete
    if (
        is_cuda_available and config.global_profiler.tool == "nsys" and config.global_profiler.get("steps") is not None and len(config.global_profiler.get("steps", [])) > 0
    ):
        from verl.utils.import_utils import is_nvtx_available

        assert is_nvtx_available(), "nvtx is not available in CUDA platform. Please 'pip3 install nvtx'"
        nsight_options = OmegaConf.to_container(
            config.global_profiler.global_tool_config.nsys.controller_nsight_options
        )
        runner = task_runner_class.options(runtime_env={"nsight": nsight_options}).remote()
    else:
        runner = task_runner_class.remote()

    ray.get(runner.run.remote(config))

    # [Optional] get the path of the timeline trace file from the configuration, default to None
    # This file is used for performance analysis
    timeline_json_file = config.ray_kwargs.get("timeline_json_file", None)
    if timeline_json_file:
        ray.timeline(filename=timeline_json_file)


class AjetTaskRunner:
    """Driver process of a V1 training run (counterpart of ``verl.trainer.main_ppo.TaskRunnerV1``).

    ``TaskRunnerV1`` is itself a Ray actor class and cannot be subclassed, so its ``run`` is
    reproduced here with the AgentJet trainer and agent loop manager.
    """

    def run(self, config):
        """Initialize TransferQueue, the trainer and the AgentJet rollout, then train."""
        from pprint import pprint

        import torch
        import transfer_queue as tq
        from loguru import logger
        from verl.trainer.constants_ppo import available_physical_cores
        from verl.utils.logging_utils import configure_verl_logging

        from ajet.backbone.trainer_verl import AjetAgentLoopManager, AjetPPOTrainer

        configure_verl_logging()
        num_threads = available_physical_cores()
        os.environ["OMP_NUM_THREADS"] = str(num_threads)
        torch.set_num_threads(num_threads)

        warm_up_process(config)
        logger.info(f"TaskRunner hostname: {socket.gethostname()}, PID: {os.getpid()}")

        config.transfer_queue.enable = True
        # Print the initial configuration. `resolve=True` will evaluate symbolic values.
        pprint(OmegaConf.to_container(config, resolve=True))
        OmegaConf.resolve(config)

        tq.init(config.transfer_queue)
        trainer = None
        succeeded = False
        try:
            # workers, LLM servers, checkpoint engine, reward loop, dataloader, checkpoint resume
            trainer = AjetPPOTrainer(config=config)
            trainer.init()
            agent_loop_manager = AjetAgentLoopManager(
                config=config,
                llm_client=trainer.get_llm_client(),
                tokenizer=trainer.tokenizer,
            )
            trainer.fit(agent_loop_manager)
            succeeded = True
        finally:
            try:
                if trainer is not None:
                    trainer.close_dataloaders()
            finally:
                try:
                    tracking = getattr(trainer, "logger", None)
                    if tracking is not None:
                        tracking.finish(exit_code=0 if succeeded else 1)
                finally:
                    tq.close()


TaskRunner = ray.remote(AjetTaskRunner)


@hydra.main(config_path="config", config_name="ppo_trainer", version_base=None)
def main(config: DictConfig) -> None:
    """Main entry point for PPO training with Hydra configuration management.

    Args:
        config: Hydra configuration dictionary containing training parameters.
    """
    # Automatically set `config.trainer.device = npu` when running on Ascend NPU.
    auto_set_device(config)

    # validate config
    validate_config(
        config=config,
        use_reference_policy=need_reference_policy(config),
        use_critic=need_critic(config),
    )

    run_ppo(config, task_runner_class=TaskRunner)


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
