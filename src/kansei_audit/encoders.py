#
#  BSD 3-Clause License
#
#  Copyright (c) 2026, Honda Research Institute Europe GmbH
#  All rights reserved.
#
#  Redistribution and use in source and binary forms, with or without
#  modification, are permitted provided that the following conditions are met:
#
#  1. Redistributions of source code must retain the above copyright notice, this
#     list of conditions and the following disclaimer.
#
#  2. Redistributions in binary form must reproduce the above copyright notice,
#     this list of conditions and the following disclaimer in the documentation
#     and/or other materials provided with the distribution.
#
#  3. Neither the name of the copyright holder nor the names of its
#     contributors may be used to endorse or promote products derived from
#     this software without specific prior written permission.
#
#  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
#  AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
#  IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
#  DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
#  FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
#  DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
#  SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
#  CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
#  OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
#  OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
#  SPDX-License-Identifier: BSD-3-Clause
#
#
#
from __future__ import annotations

import numpy as np
import torch
from PIL import Image


def normalize(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def to_tensor(out):
    if hasattr(out, "cpu"):
        return out
    if getattr(out, "pooler_output", None) is not None:
        return out.pooler_output
    if hasattr(out, "last_hidden_state"):
        return out.last_hidden_state.mean(dim=1)
    for name in ("image_embeds", "text_embeds"):
        if hasattr(out, name):
            return getattr(out, name)
    raise TypeError(f"cannot read model output {type(out)}")


class Encoder:
    name = ""
    model_id = ""
    batch_size = 32

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.processor = None

    def load(self) -> None:
        raise NotImplementedError

    def ready(self) -> None:
        if self.model is None:
            self.load()
            self.model.eval()

    def text(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError

    def images(self, images: list[Image.Image]) -> np.ndarray:
        raise NotImplementedError


class CLIP(Encoder):
    name = "clip"
    model_id = "openai/clip-vit-large-patch14"

    def load(self) -> None:
        from transformers import CLIPModel, CLIPProcessor

        self.model = CLIPModel.from_pretrained(self.model_id).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(self.model_id)

    def text(self, texts):
        self.ready()
        inputs = self.processor(text=texts, return_tensors="pt", padding=True, truncation=True)
        with torch.no_grad():
            feats = to_tensor(self.model.get_text_features(**inputs.to(self.device)))
        return normalize(feats.float().cpu().numpy())

    def images(self, images):
        self.ready()
        out = []
        for i in range(0, len(images), self.batch_size):
            inputs = self.processor(images=images[i : i + self.batch_size], return_tensors="pt")
            with torch.no_grad():
                feats = to_tensor(self.model.get_image_features(**inputs.to(self.device)))
            out.append(feats.float().cpu().numpy())
        return normalize(np.concatenate(out))


class OpenCLIP(CLIP):
    name = "openclip"
    model_id = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"


class SigLIP2(Encoder):
    name = "siglip2"
    model_id = "google/siglip2-so400m-patch14-384"
    batch_size = 16

    def load(self) -> None:
        from transformers import AutoModel, AutoProcessor

        self.model = AutoModel.from_pretrained(self.model_id).to(self.device)
        self.processor = AutoProcessor.from_pretrained(self.model_id)

    def text(self, texts):
        self.ready()
        inputs = self.processor(
            text=texts, return_tensors="pt", padding="max_length", truncation=True
        )
        with torch.no_grad():
            feats = to_tensor(self.model.get_text_features(**inputs.to(self.device)))
        return normalize(feats.float().cpu().numpy())

    def images(self, images):
        self.ready()
        out = []
        for i in range(0, len(images), self.batch_size):
            inputs = self.processor(images=images[i : i + self.batch_size], return_tensors="pt")
            with torch.no_grad():
                feats = to_tensor(self.model.get_image_features(**inputs.to(self.device)))
            out.append(feats.float().cpu().numpy())
        return normalize(np.concatenate(out))


class ALIGN(Encoder):
    name = "align"
    model_id = "kakaobrain/align-base"

    def load(self) -> None:
        from transformers import AlignModel, AlignProcessor

        self.model = AlignModel.from_pretrained(self.model_id, use_safetensors=True)
        self.model = self.model.to(self.device)
        self.processor = AlignProcessor.from_pretrained(self.model_id)

    def text(self, texts):
        self.ready()
        inputs = self.processor(text=texts, return_tensors="pt", padding=True, truncation=True)
        with torch.no_grad():
            feats = self.model.get_text_features(**inputs.to(self.device))
        if getattr(feats, "pooler_output", None) is not None:
            feats = feats.pooler_output
        elif hasattr(feats, "last_hidden_state"):
            feats = feats.last_hidden_state[:, 0, :]
        return normalize(feats.float().cpu().numpy())

    def images(self, images):
        self.ready()
        out = []
        for i in range(0, len(images), self.batch_size):
            inputs = self.processor(images=images[i : i + self.batch_size], return_tensors="pt")
            with torch.no_grad():
                pixels = inputs["pixel_values"].to(self.device)
                feats = self.model.get_image_features(pixel_values=pixels)
            if getattr(feats, "pooler_output", None) is not None:
                feats = feats.pooler_output
            elif hasattr(feats, "last_hidden_state"):
                feats = feats.last_hidden_state.mean(dim=1)
            out.append(feats.reshape(feats.shape[0], -1).float().cpu().numpy())
        return normalize(np.concatenate(out))


class FLAVA(Encoder):
    name = "flava"
    model_id = "facebook/flava-full"

    def load(self) -> None:
        from transformers import FlavaModel, FlavaProcessor

        self.model = FlavaModel.from_pretrained(self.model_id, use_safetensors=True)
        self.model = self.model.to(self.device)
        self.processor = FlavaProcessor.from_pretrained(self.model_id)

    def text(self, texts):
        self.ready()
        inputs = self.processor(
            text=texts, return_tensors="pt", padding="max_length", max_length=77, truncation=True
        )
        with torch.no_grad():
            seq = self.model.get_text_features(**inputs.to(self.device))
            seq = getattr(seq, "last_hidden_state", seq)
            feats = self.model.text_projection(seq[:, 0, :])
        return normalize(feats.float().cpu().numpy())

    def images(self, images):
        self.ready()
        out = []
        for i in range(0, len(images), self.batch_size):
            inputs = self.processor(images=images[i : i + self.batch_size], return_tensors="pt")
            with torch.no_grad():
                seq = self.model.get_image_features(**inputs.to(self.device))
                seq = getattr(seq, "last_hidden_state", seq)
                feats = self.model.image_projection(seq[:, 0, :])
            out.append(feats.float().cpu().numpy())
        return normalize(np.concatenate(out))


class QwenEmbedding(Encoder):
    name = "qwen"
    model_id = "Qwen/Qwen3-VL-Embedding-2B"

    def load(self) -> None:
        from transformers import AutoModel, AutoProcessor

        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.model = AutoModel.from_pretrained(self.model_id, trust_remote_code=True, dtype=dtype)
        self.model = self.model.to(self.device)
        self.processor = AutoProcessor.from_pretrained(self.model_id, trust_remote_code=True)
        self.processor.tokenizer.padding_side = "right"

    def embed(self, messages: list[list[dict]]) -> np.ndarray:
        texts = [
            self.processor.apply_chat_template(m, tokenize=False, add_generation_prompt=False)
            for m in messages
        ]
        images = [
            c["image"]
            for m in messages
            for turn in m
            for c in turn["content"]
            if c.get("type") == "image"
        ]
        inputs = self.processor(
            text=texts, images=images or None, return_tensors="pt", padding=True
        ).to(self.device)
        with torch.no_grad():
            hidden = self.model(**inputs, output_hidden_states=True).last_hidden_state
        last = inputs["attention_mask"].sum(dim=1) - 1
        emb = hidden[torch.arange(hidden.shape[0], device=hidden.device), last]
        return emb.float().cpu().numpy()

    def text(self, texts):
        self.ready()
        messages = [[{"role": "user", "content": [{"type": "text", "text": t}]}] for t in texts]
        return normalize(self.embed(messages))

    def images(self, images):
        self.ready()
        out = [
            self.embed([[{"role": "user", "content": [{"type": "image", "image": img}]}]])
            for img in images
        ]
        return normalize(np.concatenate(out))


ENCODER_CLASSES = {c.name: c for c in (CLIP, OpenCLIP, SigLIP2, ALIGN, FLAVA, QwenEmbedding)}


def get_encoder(name: str) -> Encoder:
    return ENCODER_CLASSES[name]()
