#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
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

import json
from pathlib import Path

import draccus
import pytest

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.pi0.configuration_pi0 import PI0Config
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig

# Field set stored by `lerobot/pi0` / `lerobot/pi0_old`. Current PI0Config rejects these names.
LEGACY_PI0_CONFIG = {
    "type": "pi0",
    "n_obs_steps": 1,
    "input_features": {
        "observation.state": {"type": "STATE", "shape": [6]},
        "observation.images.camera0": {"type": "VISUAL", "shape": [3, 480, 640]},
    },
    "output_features": {"action": {"type": "ACTION", "shape": [6]}},
    "device": "cpu",
    "chunk_size": 50,
    "n_action_steps": 50,
    "max_state_dim": 32,
    "max_action_dim": 32,
    "resize_imgs_with_padding": [224, 224],
    "empty_cameras": 0,
    "adapt_to_pi_aloha": False,
    "use_delta_joint_actions_aloha": False,
    "tokenizer_max_length": 48,
    "proj_width": 1024,
    "num_steps": 7,
    "use_cache": True,
    "attention_implementation": "eager",
    "freeze_vision_encoder": True,
    "train_expert_only": False,
    "train_state_proj": True,
}


def _write_config(directory: Path, payload: dict) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(payload))
    return directory


def test_from_pretrained_loads_legacy_pi0_config(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    config_dir = _write_config(tmp_path / "legacy_pi0", LEGACY_PI0_CONFIG)

    with caplog.at_level("WARNING"):
        config = PreTrainedConfig.from_pretrained(config_dir)

    assert isinstance(config, PI0Config)
    assert config.image_resolution == (224, 224)
    assert config.num_inference_steps == 7
    assert config.n_action_steps == 50
    assert "resize_imgs_with_padding->image_resolution" in caplog.text
    assert "num_steps->num_inference_steps" in caplog.text
    assert "adapt_to_pi_aloha" in caplog.text


def test_from_pretrained_keeps_explicit_current_pi0_fields(tmp_path: Path) -> None:
    payload = dict(LEGACY_PI0_CONFIG)
    payload["image_resolution"] = [128, 128]
    payload["num_inference_steps"] = 4
    config = PreTrainedConfig.from_pretrained(_write_config(tmp_path / "mixed_pi0", payload))

    assert isinstance(config, PI0Config)
    assert config.image_resolution == (128, 128)
    assert config.num_inference_steps == 4


def test_from_pretrained_still_rejects_unknown_pi0_fields(tmp_path: Path) -> None:
    payload = dict(LEGACY_PI0_CONFIG)
    payload["not_a_pi0_field"] = True
    with pytest.raises(draccus.utils.DecodingError, match="not_a_pi0_field"):
        PreTrainedConfig.from_pretrained(_write_config(tmp_path / "unknown_pi0", payload))


def test_from_pretrained_warns_when_dropped_legacy_value_is_not_default(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    payload = dict(LEGACY_PI0_CONFIG)
    payload["adapt_to_pi_aloha"] = True
    with caplog.at_level("WARNING"):
        PreTrainedConfig.from_pretrained(_write_config(tmp_path / "aloha_pi0", payload))
    assert "adapt_to_pi_aloha=True" in caplog.text


def test_from_pretrained_leaves_smolvla_legacy_names_intact(tmp_path: Path) -> None:
    payload = {
        "type": "smolvla",
        "device": "cpu",
        "resize_imgs_with_padding": [256, 256],
        "num_steps": 6,
        "adapt_to_pi_aloha": False,
    }
    config = PreTrainedConfig.from_pretrained(_write_config(tmp_path / "smolvla", payload))

    assert isinstance(config, SmolVLAConfig)
    assert config.resize_imgs_with_padding == (256, 256)
    assert config.num_steps == 6
