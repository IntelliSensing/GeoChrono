import math
import torch
import torchvision.transforms as T
from PIL import Image
from typing import List, Dict, Any, Optional
from torchvision.transforms.functional import InterpolationMode

from .base_model import BaseModel
from data_loader import Sample, CrossRegionSample

# ── 与 EarthDial constants.py 完全一致 ──
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ── 与 EarthDial dataset.py:330-336 (inference path) 完全一致 ──
def build_transform(input_size):
    return T.Compose([
        T.Lambda(lambda img: img if img.mode == 'L' else img.convert('RGB')),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])


# ── 与 EarthDial dataset.py:764-784 完全一致 ──
def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio_diff = float('inf')
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio


# ── 与 EarthDial dataset.py:787-823 完全一致 ──
def dynamic_preprocess(image, min_num=1, max_num=6, image_size=448, use_thumbnail=False):
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height
    target_ratios = set(
        (i, j) for n in range(min_num, max_num + 1)
        for i in range(1, n + 1) for j in range(1, n + 1)
        if i * j <= max_num and i * j >= min_num
    )
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])
    target_aspect_ratio = find_closest_aspect_ratio(
        aspect_ratio, target_ratios, orig_width, orig_height, image_size)
    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]
    resized_img = image.resize((target_width, target_height))
    processed_images = []
    for i in range(blocks):
        box = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size
        )
        processed_images.append(resized_img.crop(box))
    assert len(processed_images) == blocks
    if use_thumbnail and len(processed_images) != 1:
        thumbnail_img = image.resize((image_size, image_size))
        processed_images.append(thumbnail_img)
    return processed_images


class EarthDialModel(BaseModel):
    """EarthDial model (InternVL2-based)。预处理参数全部从 model.config 读取。"""

    def __init__(self, model_name, config):
        super().__init__(model_name, config)
        self.model_path = config.get("model_path")
        self.max_new_tokens = config.get("max_new_tokens", 128)

    def load(self):
        from transformers import AutoTokenizer
        from earthdial.model.internvl_chat import InternVLChatModel
        print(f"Loading EarthDial from {self.model_path}...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path, trust_remote_code=True, use_fast=False)
        self.model = InternVLChatModel.from_pretrained(
            self.model_path, low_cpu_mem_usage=True,
            torch_dtype=torch.bfloat16).eval().cuda()

        # ── 预处理参数全部从 model.config 读取（与 EarthDial eval 一致）──
        self.image_size = (self.model.config.force_image_size
                           or self.model.config.vision_config.image_size)
        self.use_thumbnail = self.model.config.use_thumbnail
        self.dynamic = self.model.config.dynamic_image_size
        self.min_num = getattr(self.model.config, 'min_dynamic_patch', 1)
        self.max_num = getattr(self.model.config, 'max_dynamic_patch', 6)
        self.transform = build_transform(self.image_size)

        print(f"EarthDial loaded: image_size={self.image_size}, "
              f"dynamic={self.dynamic}, use_thumbnail={self.use_thumbnail}, "
              f"patches=[{self.min_num},{self.max_num}]")

    def _preprocess_image(self, img_path):
        """与 EarthDial CD_Dataset.__getitem__ 处理流程一致。"""
        image = Image.open(img_path).convert('RGB')
        if self.dynamic:
            tiles = dynamic_preprocess(
                image, image_size=self.image_size,
                use_thumbnail=self.use_thumbnail,
                min_num=self.min_num, max_num=self.max_num)
        else:
            tiles = [image]
        pixel_values = torch.stack([self.transform(t) for t in tiles])
        return pixel_values, len(tiles)

    def _build_question_single_region(self, sample):
        parts = []
        for img_path, ts in zip(sample.image_paths, sample.time_stamps):
            year = ts[:4]
            parts.append(f"{year}:<image>")
        parts.append(f"\n{sample.question}\nChoose from: {sample.options_str}")
        return "\n".join(parts)

    def _build_question_cross_region(self, sample):
        parts = ["Region#1:"]
        for img_path, ts in zip(sample.image_paths_1, sample.time_stamps_1):
            year = ts[:4]
            parts.append(f"{year}:<image>")
        parts.append("\nRegion#2:")
        for img_path, ts in zip(sample.image_paths_2, sample.time_stamps_2):
            year = ts[:4]
            parts.append(f"{year}:<image>")
        parts.append(f"\n{sample.question}\nChoose from: {sample.options_str}")
        return "\n".join(parts)

    def generate(self, sample, max_new_tokens=None):
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load() first.")
        if max_new_tokens is None:
            max_new_tokens = self.max_new_tokens

        if sample.is_cross_region and isinstance(sample, CrossRegionSample):
            all_img_paths = list(sample.image_paths_1) + list(sample.image_paths_2)
            question = self._build_question_cross_region(sample)
        else:
            all_img_paths = sample.image_paths
            question = self._build_question_single_region(sample)

        # 预处理所有图像（与 EarthDial 一致：逐图 preprocess → concat）
        all_pixel_values = []
        num_patches_list = []
        for img_path in all_img_paths:
            pv, np_ = self._preprocess_image(img_path)
            all_pixel_values.append(pv)
            num_patches_list.append(np_)
        pixel_values = torch.cat(all_pixel_values, dim=0).to(
            torch.bfloat16).cuda()

        # 设置 system prompt（与 EarthDial model_worker 一致）
        self.model.system_message = sample.system_prompt

        generation_config = dict(
            max_new_tokens=max_new_tokens,
            do_sample=False,  # greedy decoding
        )
        response = self.model.chat(
            tokenizer=self.tokenizer,
            pixel_values=pixel_values,
            question=question,
            generation_config=generation_config,
            num_patches_list=num_patches_list,
            verbose=False,
        )
        return response

    def unload(self):
        if self.model is not None:
            del self.model
            self.model = None
        if hasattr(self, 'tokenizer') and self.tokenizer is not None:
            del self.tokenizer
            self.tokenizer = None
        self.processor = None
        try:
            torch.cuda.empty_cache()
        except:
            pass
