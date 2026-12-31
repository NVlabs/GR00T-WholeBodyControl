from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


@pytest.mark.parametrize(
    "step, skip, loaded, pass_obs, calls",
    [
        (1, None, True, True, 1),   # refresh and reset
        (1, None, False, True, 1),  # no new motions
        (0, None, True, True, 0),   # ordinary step
        (1, 2, True, True, 0),      # suppressed refresh
        (1, None, True, False, 1),  # caller without a rollout
    ],
)
def test_resample_updates_next_rollout_only_after_reset(step, skip, loaded, pass_obs, calls):
    hf = pytest.importorskip("transformers.trainer_callback")
    pytest.importorskip("trl")
    from gear_sonic.trl.callbacks.hv_callback_handler import HVCallbackHandler
    from gear_sonic.trl.callbacks.im_resample_callback import ImResampleCallback

    fresh = {
        "actor_obs": torch.ones(2, 3),
        "critic_obs": torch.ones(2, 4),
        "tokenizer": torch.ones(2, 5),
    }
    env = SimpleNamespace(resample_motion=Mock(return_value=fresh if loaded else None))
    flow = Mock(spec=hf.DefaultFlowCallback)
    flow.on_step_end.return_value = hf.TrainerControl(should_training_stop=True)
    handler = HVCallbackHandler(
        callbacks=[
            flow,
            ImResampleCallback(motion_resample_frequency=2, skip_resample_frequency=skip),
        ],
        model=None,
        processing_class=None,
        optimizer=None,
        lr_scheduler=None,
        env=env,
        accelerator=SimpleNamespace(device=torch.device("cpu")),
    )
    previous = {k: torch.zeros_like(v) for k, v in fresh.items()}
    next_obs = previous.copy()
    kwargs = {"next_obs": next_obs} if pass_obs else {}

    result = handler.on_step_end(
        None, hf.TrainerState(global_step=step), hf.TrainerControl(), **kwargs
    )

    assert result is flow.on_step_end.return_value
    assert env.resample_motion.call_count == calls
    expected = fresh if calls and loaded and pass_obs else previous
    torch.testing.assert_close(next_obs, expected)


@pytest.mark.parametrize("loaded", [True, False])
def test_resample_returns_the_single_reset_result(loaded):
    pytest.importorskip("omni")
    pytest.importorskip("pxr")
    from gear_sonic.envs.wrapper.manager_env_wrapper import ManagerEnvWrapper

    fresh = {"actor_obs": torch.ones(2, 3)}
    load = Mock(return_value=loaded)
    env = SimpleNamespace(
        num_envs=2,
        motion_command=SimpleNamespace(max_num_load_motions=1),
        _motion_lib=SimpleNamespace(load_motions_for_training=load),
        reset_all=Mock(return_value=fresh),
    )

    result = ManagerEnvWrapper.resample_motion(env)

    load.assert_called_once_with(max_num_seqs=1)
    if loaded:
        env.reset_all.assert_called_once_with()
        assert result is fresh
    else:
        env.reset_all.assert_not_called()
        assert result is None
