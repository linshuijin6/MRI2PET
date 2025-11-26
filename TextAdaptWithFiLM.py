# train_text_encoder.py
# 适配 PyTorch 2.6.0+, Python 3.10
# 主要依赖：torch, torchvision, tqdm, numpy, nibabel, pillow, transformers (BiomedCLIP)
# 如果要使用 BiomedCLIP，请安装 transformers、huggingface-hub、scikit-image 等

import os
import json
import time
from pathlib import Path
from typing import List, Dict, Any
from skimage.exposure import match_histograms
import numpy as np
import nibabel as nib
from PIL import Image
from monai.transforms import LoadImage
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from torchvision import transforms
from tqdm import tqdm

# --------- ★修改：引入 HuggingFace 的 CLIPModel/Tokenizer/ImageProcessor 用于 BioMedCLIP ---------
from transformers import AutoTokenizer, AutoModel, AutoProcessor  # ★修改：替换原 clip 库，适配 BiomedCLIP
from models.text_prompt_builder import TextPromptBuilder
# ----------------------------------------------------------------------------------------------

# ---------- 超参数配置（方便快捷修改） ----------
class Config:
    # 设备与训练
    device = "cuda:0"          # 会根据 cuda_id 设置
    cuda_id = 5               # 你要使用的 GPU id（单卡）
    seed = 42
    num_workers = 4
    batch_size = 32
    num_epochs = 100
    save_dir = "./checkpoints_text_enc"
    resume_ckpt = None         # 若要继续训练，填写 checkpoint 路径

    # BiomedCLIP 模型名称（HuggingFace）；请替换为你想用的具体权重
    biomedclip_model_name = "/home/ssddata/linshuijin/replicaLT/BiomedCLIP"  # ★修改：默认使用 BiomedCLIP 模型名

    # 文本 embedding 维度（会在 runtime 根据模型推断）
    text_dim = None  # ★修改：改为 None，稍后从模型动态推断

    # prompt / context
    ctx_dim = None   # ★修改：由模型输出维度决定
    ctx_num = 8      # ★修改：CoOp-style 可学习 token 数，适配 BERT-like tokenizer 长序列

    # FiLM 映射器（score -> gate）
    film_hidden = 128

    # 对比损失温度
    learnable_tau = True
    init_tau = 0.07

    # 数据与缓存
    json_list_path = "./train_data_with_description.json"   # 你的 JSON 列表文件
    cache_dir = "./cached_npys"                # 处理后缓存目录

    # 图像输入尺寸（BiomedCLIP 的 processor 会处理大小，但我们仍保持此配置用于 2D 生成）
    image_size = 224

    # 训练频次
    save_every_epoch = 1

    # cfg = Config()
    # # ---------------------------------------------------

    # # 强制设置 CUDA 环境变量（单卡）
    # os.environ["CUDA_VISIBLE_DEVICES"] = str(cfg.cuda_id)
    # device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")

    # # 固定随机种子
    # torch.manual_seed(cfg.seed)
    # np.random.seed(cfg.seed)

def get_text_embeddings_and_encoder(model):
    """
    尝试定位 text embeddings 和 encoder 模块。
    可能路径：
      model.text_model.embeddings, model.text_model.encoder, model.text_model.final_layer_norm
    或者 model.clip.text_model...
    """
    # 常见路径
    if hasattr(model, "text_model"):
        text_model = model.text_model
    elif hasattr(model, "clip") and hasattr(model.clip, "text_model"):
        text_model = model.clip.text_model
    else:
        raise ValueError("无法找到 text_model，请 print(model) 查看属性并修改此函数。")

    embeddings = getattr(text_model, "embeddings", None)
    encoder = getattr(text_model, "encoder", None)
    final_ln = getattr(text_model, "final_layer_norm", None) or getattr(text_model, "layer_norm", None)

    if embeddings is None or encoder is None:
        raise ValueError("找不到 embeddings 或 encoder，请检查 model 结构。")

    return embeddings, encoder, final_ln


def forward_text_with_ctx(model, input_ids, ctx, device=None):
    """
    model: transformers AutoModel 已加载的 BiomedCLIP
    input_ids: LongTensor (batch, L)  原始 token ids（不含 ctx）
    ctx: FloatTensor (P, D)  可训练 context embeddings（P=context length, D=hidden_size）
    返回: encoded hidden states 或 pooled feature (依你需求)
    """
    if device is None:
        device = next(model.parameters()).device

    embeddings, encoder, final_ln = get_text_embeddings_and_encoder(model)
    input_ids = input_ids.to(device)
    ctx = ctx.to(device)

    # 1) word embedding
    word_embeds = embeddings.token_embedding(input_ids)  # (B, L, D)

    B, L, D = word_embeds.shape
    P = ctx.size(0)

    # 2) expand ctx -> (B, P, D)
    ctx_exp = ctx.unsqueeze(0).expand(B, -1, -1)

    # 3) concat: [ctx, word_embeds]
    hidden_states = torch.cat([ctx_exp, word_embeds], dim=1)  # (B, P+L, D)

    # 4) add position embeddings
    # embeddings.position_embeddings 通常接受 position ids (seq_length,)
    seq_len = hidden_states.size(1)
    # create position ids 0..seq_len-1
    pos_ids = torch.arange(seq_len, device=device).unsqueeze(0)
    pos_embeds = embeddings.position_embedding(pos_ids)  # (1, seq_len, D)
    hidden_states = hidden_states + pos_embeds

    # 5) optional: token_type_embeddings 或 LayerNorm / dropout（依据实现）
    # 有的实现还在 embeddings 中做 layernorm:
    if hasattr(embeddings, "layer_norm") or hasattr(embeddings, "LayerNorm"):
        ln = getattr(embeddings, "layer_norm", None) or getattr(embeddings, "LayerNorm", None)
        hidden_states = ln(hidden_states)
    if hasattr(embeddings, "dropout"):
        hidden_states = embeddings.dropout(hidden_states)

    # 6) 构建 attention mask：全部 1（不阻塞 ctx）
    attn_mask = torch.ones(B, seq_len, dtype=torch.long, device=device)

    # Transformer Encoder 一般接受 attention_mask (B, seq_len)
    # 不同实现接受的参数名不同，尝试几种调用方式

    # 优先： encoder(inputs_embeds=..., attention_mask=...) （如果支持）
    try:
        encoder_outputs = encoder(inputs_embeds=hidden_states, attention_mask=attn_mask)
        hidden = encoder_outputs.last_hidden_state if hasattr(encoder_outputs, "last_hidden_state") else encoder_outputs[0]
    except TypeError:
        # fallback 1: encoder(hidden_states=..., attention_mask=...)
        try:
            encoder_outputs = encoder(hidden_states=hidden_states, attention_mask=attn_mask)
            hidden = encoder_outputs.last_hidden_state if hasattr(encoder_outputs, "last_hidden_state") else encoder_outputs[0]
        except TypeError:
            # fallback 2: 手动逐层调用 encoder.layers
            if hasattr(encoder, "layers"):
                x = hidden_states
                for layer in encoder.layers:
                    # layer forward 有时返回 tuple (hidden, attn), 有时单一 tensor
                    out = layer(x, attention_mask=attn_mask)
                    # 兼容不同返回形式
                    if isinstance(out, tuple):
                        x = out[0]
                    else:
                        x = out
                hidden = x
            else:
                raise RuntimeError("encoder 不支持 inputs_embeds / hidden_states 且没有可迭代的 layers，无法继续。请打印 encoder 结构以调试。")

    # 7) final layer norm 如果有
    if final_ln is not None:
        hidden = final_ln(hidden)

    # 8) pooling -> CLIP text 通常取最后一个 token 的向量（eos）作为 pooled feature
    # 你需要找到 eos index（模型配置通常有 eos_token_id）
    eos_token_id = getattr(model.config, "eos_token_id", None)
    if eos_token_id is None:
        # 若没有 eos，则默认取最后一个位置（P+L-1）
        pooled = hidden[:, -1, :]
    else:
        # 找到每行 input_ids 中 eos 的位置（注意 ctx 在前面，原 input_ids 偏移为 P）
        # input_ids: (B, L) -> 实际序列是 [ctx(无id), input_ids]
        # 计算 eos pos = P + argwhere(input_ids==eos)
        eos_pos = (input_ids == eos_token_id).float().argmax(dim=1)  # 返回 first eos idx 或 0
        eos_pos = eos_pos + P  # 偏移
        pooled = hidden[torch.arange(B), eos_pos, :]

    # 9) optional feature normalization
    pooled = F.normalize(pooled, p=2, dim=-1)

    return hidden, pooled


# ---------- 工具函数：MRI 预处理与 3->2D 投影 ----------
def histogram_normalize(
    vol: np.ndarray,
    reference: np.ndarray,
    multichannel: bool = False
) -> np.ndarray:
    """
    对MRI做真正的直方图匹配（Histogram Matching）
    作用：将输入MRI的灰度分布迁移到reference MRI分布。
    """
    # skimage 接受 float64，内部自动处理
    matched = match_histograms(vol, reference, channel_axis=None if not multichannel else -1)
    return matched.astype(np.float32)

def make_3ch_2d_from_volume(vol: np.ndarray, out_size=224) -> Image.Image:
    """
    采用中心切片生成三个通道（轴向、冠状面、矢状面）。
    输入 vol: np.array with shape (D, H, W) or (Z, Y, X) 即 (192,160,160)
    输出 PIL.Image RGB 大小为 (out_size, out_size)
    """
    if vol.ndim != 3:
        raise ValueError("vol must be 3D numpy array")
    D, H, W = vol.shape
    cz, cy, cx = D // 2, H // 2, W // 2
    slice_axial = vol[cz, :, :]     # (H, W)
    slice_coronal = vol[:, cy, :]   # (D, W)
    slice_sagittal = vol[:, :, cx]  # (D, H) -> will transpose to (H, D) to match dims

    # Resize each to square out_size x out_size using PIL
    def to_img(arr):
        # Normalize to 0-255 for PIL conversion
        arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-12)
        arr = (arr * 255).astype(np.uint8)
        img = Image.fromarray(arr)
        img = img.resize((out_size, out_size), Image.BILINEAR)
        return img

    c1 = to_img(slice_axial)
    c2 = to_img(slice_coronal)
    c3 = to_img(slice_sagittal.T)  # ensure shape matches
    # 合并为 RGB
    img = Image.merge("RGB", (c1, c2, c3))
    return img

# ---------- Dataset ----------
class ADNIMRITextDataset(Dataset):
    def __init__(
        self,
        json_list_path: str,
        cache_dir: str,
        transform=None,
        image_size=224,
        force_recache=False,
        norm_stats_path: str = "./norm_stats.json",
        attr_norm_method: str = "minmax",
    ):
        """
        json_list_path: JSON file with list of dicts; each dict contains keys:
            name, sex, weight, age, mri (path), cdr, mmse, ...
        cache_dir: directory to store preprocessed npy
        transform: torchvision transforms for the generated PIL image (已弃用，使用 BiomedCLIP processor)
        image_size: 输出2D图片大小（会被 processor 调整）
        """
        self.size = [160, 192, 160]
        self.prompt_builder = TextPromptBuilder()
        self.classnames = self.prompt_builder.classnames
        self.attrnames = self.prompt_builder.attrnames
        self.class_prompts = self.prompt_builder.build_class_prompts()
        self.attr_prompts = self.prompt_builder.build_attribute_prompts()
        with open(json_list_path, 'r') as f:
            self.items = json.load(f)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        # ★修改：transform 不在 Dataset 内做 normalize（BiomedCLIP 会用 image_processor）
        self.transform = transform
        self.image_size = image_size
        self.force_recache = force_recache
        self.attr_norm_method = attr_norm_method
        self.attr_keys = ["mmse", "cdr", "faq", "gdscale", "npiq"]
        norm_stats_path = Path(norm_stats_path)
        if not norm_stats_path.exists():
            raise FileNotFoundError(f"Normalization stats file not found: {norm_stats_path}")
        with open(norm_stats_path, 'r') as f:
            self.norm_stats = json.load(f)
        self.class_alias = {
            "CN": self.classnames[0],
            "COGNITIVELY NORMAL": self.classnames[0],
            "NORMAL": self.classnames[0],
            "CONTROL": self.classnames[0],
            "MCI": self.classnames[1],
            "EMCI": self.classnames[1],
            "LMCI": self.classnames[1],
            "MILD COGNITIVE IMPAIRMENT": self.classnames[1],
            "AD": self.classnames[2],
            "ALZHEIMERS DISEASE": self.classnames[2],
            "ALZHEIMER'S DISEASE": self.classnames[2],
        }
        # ★修改：加载 MNI 参考模板为 numpy array（用于 histogram matching）
        self.reference = LoadImage(image_only=True)('./MNI/MNI152lin_T1_1mm_brain.nii.gz').astype(np.float32)

    def __len__(self):
        return len(self.items)
    
    @staticmethod
    def _to_float(value: Any) -> float:
        if value is None:
            return float("nan")
        try:
            return float(value)
        except (TypeError, ValueError):
            return float("nan")


    def preprocess_and_cache(self, item: Dict[str, Any]) -> Dict[str, Any]:
        """
        读取 nii.gz, 预处理并缓存 numpy 文件 (volume .npy 与 2D RGB .npy)
        返回 dict 包含 cached paths
        """
        name = item['name']
        cache_base = self.cache_dir / name
        vol_pth = cache_base.with_suffix(".vol.npy")
        img_pth = cache_base.with_suffix(".img.npy")

        if (not self.force_recache) and vol_pth.exists() and img_pth.exists():
            return {"vol_path": str(vol_pth), "img_path": str(img_pth)}

        # 读取 nii
        nii = nib.load(item['mri'])
        vol = nii.get_fdata().astype(np.float32)  # shape (Z, Y, X)
        # 若需要交换轴/调整形状，请在此处添加，但我们假设已是 (192,160,160)
        # 预处理：真正的直方图匹配到 MNI reference
        vol = histogram_normalize(vol, reference=self.reference, multichannel=False)
        # 保存体积 npy（作为后续需要）
        np.save(str(vol_pth), vol)

        # 生成 3ch 2D Image 并保存为 numpy (HxWx3)
        img = make_3ch_2d_from_volume(vol, out_size=self.image_size)
        img_np = np.array(img)  # uint8 H W 3
        np.save(str(img_pth), img_np)

        return {"vol_path": str(vol_pth), "img_path": str(img_pth)}

    def __getitem__(self, idx):
        item = self.items[idx]
        name = item['name']
        cache_base = self.cache_dir / name
        vol_pth = cache_base.with_suffix(".vol.npy")
        img_pth = cache_base.with_suffix(".img.npy")
        if (not vol_pth.exists()) or (not img_pth.exists()) or self.force_recache:
            self.preprocess_and_cache(item)

        # load cached
        vol = np.load(str(vol_pth)).astype(np.float32)  # (Z, H, W)
        x,z,y = vol.shape
        img_np = np.load(str(img_pth)).astype(np.uint8)  # (H, W, 3)
        # img = Image.fromarray(img_np)

        # ★修改：不在 Dataset 中对图像做 transforms（交给 BiomedCLIP 的 image_processor）
        # 保持返回 PIL image
        vol_tensor = torch.from_numpy(
            vol[(x - self.size[0]) // 2:(x + self.size[0]) // 2,
                (z - self.size[1]) // 2:(z + self.size[1]) // 2,
                (y - self.size[2]) // 2:(y + self.size[2]) // 2]
        ).float()
        assert vol_tensor.shape == (self.size[0], self.size[1], self.size[2]), f"Volume shape mismatch: {vol_tensor.shape}"
        vol_tensor = vol_tensor.unsqueeze(0)  # [1, 160, 192, 160]
        vol_tensor = (vol_tensor - vol_tensor.mean()) / (vol_tensor.std() + 1e-5)

        class_i = item.get('research_group', '') or ''
        class_key = str(class_i).upper()
        class_name = self.class_alias.get(class_key, self.classnames[1])
        label_i = self.classnames.index(class_name)

        raw_attr_values = torch.tensor(
            [
                self._to_float(item.get('mmse')),
                self._to_float(item.get('cdr')),
                self._to_float(item.get('faq')),
                self._to_float(item.get('gdscale')),
                self._to_float(item.get('npiq')),
            ],
            dtype=torch.float32,
        )

        sample = {
            "mri_volume": vol_tensor,
            "class_id": torch.tensor(label_i, dtype=torch.long),
            "attr_values": raw_attr_values,
            "class_text": list(self.class_prompts),
            "attr_texts": list(self.attr_prompts),
        }
        return sample

# ---------- 模型模块 ----------
class TextAdapterWithFiLM(nn.Module):
    """
    文本端适配器（适配 BiomedCLIP）：
      - 使用 frozen BiomedCLIP text encoder 得到基础文本 embedding
      - 加上可训练的 context tokens（CoOp 风格，prepend 到 inputs_embeds）
      - 对每个量表（cdr, mmse）使用小 MLP 映射分数到 gate 向量 g \in R^{D}
      - 最终 F = F_id + present_cdr * g_c * F_cdr + present_mmse * g_m * F_mmse
    """
    def __init__(self, clip_model: AutoModel, tokenizer: AutoProcessor, text_dim: int, film_hidden=128, num_ctx=8):
        super().__init__()
        # ★修改：clip_model 是 HF 的 CLIPModel（BiomedCLIP）
        self.clip = clip_model
        self.tokenizer = tokenizer
        D = text_dim
        self.D = D
        # 可学习的 context token embeddings（CoOp-like），作为 inputs_embeds prepend 使用
        self.num_ctx = num_ctx
        self.context_tokens = nn.Parameter(torch.randn(self.num_ctx, D) * 0.02)  # (num_ctx, D)

        # FiLM 映射器：输入使用两维 (score_norm, present_flag)
        self.mlp_cdr = nn.Sequential(
            nn.Linear(2, film_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(film_hidden, D),
            nn.Sigmoid()
        )
        self.mlp_mmse = nn.Sequential(
            nn.Linear(2, film_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(film_hidden, D),
            nn.Sigmoid()
        )

        # 冻结 BiomedCLIP 的参数
        for p in self.clip.parameters():
            p.requires_grad = False

    def encode_base_text(self, texts: List[str]):
        """
        使用 BiomedCLIP 的 tokenizer 和 text encoder 获取基础 embedding（未归一化）
        返回 Tensor (N, D)
        """
        device = next(self.clip.parameters()).device
        # tokenization
        inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        ).to(device)

        # 获取 word embedding 层以构造 inputs_embeds（用于 prepend context tokens）
        # CLIPModel 的 HF 实现通常包含 text_model.embeddings
        word_embeddings = self.clip.text_model.embeddings.token_embedding  # ★修改：使用 HF embedding 层

        # 原始 tokens -> embeddings
        input_embeds = word_embeddings(inputs["input_ids"])  # (N, L, D)

        # prepend context tokens（broadcast 到 batch）
        ctx = self.context_tokens.unsqueeze(0).expand(input_embeds.size(0), -1, -1)  # (N, num_ctx, D)
        inputs_embeds = torch.cat([ctx, input_embeds], dim=1)  # (N, num_ctx+L, D)
        out_puts = self.clip.get_text_features(inputs_ids=inputs_embeds)
        with torch.no_grad():
            # 使用 forward_text_with_ctx 函数
            _, outputs = forward_text_with_ctx(self.clip, inputs["input_ids"], self.context_tokens, device=device)
        # 加 position embedding
        # pos_ids = torch.arange(inputs_embeds.size(1), device=inputs_embeds.device)
        # pos_embeds = self.clip.text_model.embeddings.position_embedding(pos_ids)
        # inputs_embeds = inputs_embeds + pos_embeds
        # 注意 attention_mask 需要相应扩展（num_ctx 前部全部1）
        # if "attention_mask" in inputs:
        #     attn = inputs["attention_mask"]
        #     ctx_mask = torch.ones((attn.size(0), self.num_ctx), dtype=attn.dtype, device=attn.device)
        #     attention_mask = torch.cat([ctx_mask, attn], dim=1)
        # else:
        #     attention_mask = None

        # 使用模型的 get_text_features（HF CLIPModel 支持 inputs_embeds）
        # with torch.no_grad():
        #     encoder_out = self.clip.text_model.encoder(
        #     inputs_embeds=inputs_embeds,
        #     attention_mask=attention_mask
        #     )

        #     # 5. Layer norm
        #     outputs = self.clip.text_model.final_layer_norm(encoder_out.last_hidden_state)

        return outputs  # 未归一化，后续统一处理

    def forward(self, meta_batch: Dict[str, List[Any]]):
        """
        输入是一个 batch 的 meta（dict of lists），逐样本构建 template 文本并进行 encode。
        返回 L2 归一化的文本 embedding Tensor (N, D)
        """
        device = next(self.parameters()).device
        batch_size = len(meta_batch['name'])

        # 构建文本字符串列表
        id_texts = []
        cdr_texts = []
        mmse_texts = []
        for m in range(batch_size):
            sex = str(meta_batch['sex'][m] if 'sex' in meta_batch else 'unknown')
            age = int(meta_batch['age'][m] if 'age' in meta_batch else 0)
            weight = float(meta_batch['weight'][m] if 'weight' in meta_batch else 0.0)
            t_id = f"This is a {sex} aged {age} years, weight {weight:.1f} kg."
            id_texts.append(t_id)

            t_cdr = "The subject shows signs related to dementia severity."
            t_mmse = "The subject shows signs related to cognitive impairment."
            cdr_texts.append(t_cdr)
            mmse_texts.append(t_mmse)

        # 批量 encode（返回 Tensor on device）
        txt_id = self.encode_base_text(id_texts).to(device)       # (N, D)
        txt_cdr = self.encode_base_text(cdr_texts).to(device)
        txt_mmse = self.encode_base_text(mmse_texts).to(device)

        # 加上可学习的上下文 token 的 effect 已在 inputs_embeds 中体现（这里不重复加 context vector）

        # 准备 score tensors（归一化假设已由 Dataset 完成）
        cdr_scores = torch.tensor([m for m in meta_batch['cdr']], dtype=torch.float32, device=device).unsqueeze(1)  # (N,1)
        mmse_scores = torch.tensor([m for m in meta_batch['mmse']], dtype=torch.float32, device=device).unsqueeze(1)  # (N,1)

        # 准备 present flags
        cdr_flag = torch.tensor(meta_batch['cdr_flag'], dtype=torch.float32, device=device).unsqueeze(1)  # (N,1)
        mmse_flag = torch.tensor(meta_batch['mmse_flag'], dtype=torch.float32, device=device).unsqueeze(1)  # (N,1)

        # FiLM 输入包含 (score_norm, present_flag)
        cdr_inputs = torch.cat([cdr_scores, cdr_flag], dim=1)   # (N,2)
        mmse_inputs = torch.cat([mmse_scores, mmse_flag], dim=1) # (N,2)

        # 得到 gate vectors (N, D)
        g_c = self.mlp_cdr(cdr_inputs)    # (N, D)
        g_m = self.mlp_mmse(mmse_inputs)  # (N, D)

        # 融合并门控
        fused = (
            txt_id
            + cdr_flag * (g_c * txt_cdr)
            + mmse_flag * (g_m * txt_mmse)
        )

        # L2 归一化（和 CLIP 风格一致）
        fused = F.normalize(fused, p=2, dim=-1)
        return fused  # (N, D)


# ---------- 主训练框架 ----------
class Trainer:
    def __init__(self, cfg: Config):
        self.cfg = cfg

        # ★修改：不使用 ImageNet-style Normalize，这部分由 BiomedCLIP 的 image_processor 完成
        self.transform = None

        self.clip_model = AutoModel.from_pretrained(cfg.biomedclip_model_name, trust_remote_code=True)  # ★修改：加载 HF 模型
        self.clip_tokenizer = AutoTokenizer.from_pretrained(cfg.biomedclip_model_name, trust_remote_code=True)  # ★修改：tokenizer
        self.image_processor = AutoProcessor.from_pretrained(cfg.biomedclip_model_name, trust_remote_code=True)  # ★修改：image processor
        # -------- ★修改：加载 BiomedCLIP（HF 的 CLIPModel） -----------
        print("Loading BiomedCLIP model:", cfg.biomedclip_model_name)


        # 数据集与 dataloader
        self.dataset = ADNIMRITextDataset(cfg.json_list_path, cfg.cache_dir,
                                         transform=self.transform, image_size=cfg.image_size)
        # DataLoader 保持默认 collate：对于 PIL image 会返回 list of PIL
        self.dataloader = DataLoader(self.dataset, batch_size=cfg.batch_size, shuffle=True,
                                     num_workers=cfg.num_workers, pin_memory=True)

        # 将模型移到 device 并冻结（我们只训练 TextAdapter 与少量参数）
        self.clip_model.to(device)
        for p in self.clip_model.parameters():
            p.requires_grad = False

        # 动态获取文本 embedding 维度（通过一次前向）
        with torch.no_grad():
            dummy_txt = ["test"]
            inputs = self.clip_tokenizer(dummy_txt, return_tensors="pt", padding=True).to(device)
            # 获取 text features 维度
            d = self.clip_model.get_text_features(**inputs).shape[-1]
            # 获取 text emb 维度
            e = self.clip_model.text_model.embeddings.token_embedding.weight.shape[-1]
            cfg.emb_dim = e
            cfg.ctx_dim = d
        print("Detected text_emb dim:", cfg.emb_dim)

        # 文本适配器（可训练模块）
        self.text_adapter = TextAdapterWithFiLM(self.clip_model, self.clip_tokenizer,
                                                text_dim=cfg.emb_dim, film_hidden=cfg.film_hidden, num_ctx=cfg.ctx_num)
        self.text_adapter.to(device)

        # 可学习温度
        if cfg.learnable_tau:
            self.logit_scale = nn.Parameter(torch.log(torch.tensor(1.0 / cfg.init_tau)).to(device))
        else:
            self.logit_scale = torch.tensor(1.0 / cfg.init_tau).to(device)

        # 只优化 text_adapter params 和 logit_scale（若为可学习）
        opt_params = list(self.text_adapter.parameters())
        if cfg.learnable_tau:
            opt_params = opt_params + [self.logit_scale]
        self.optimizer = torch.optim.Adam(opt_params, lr=1e-4, weight_decay=1e-5)  # lr 可调

    def encode_images_with_clip(self, images):
        """
        images: list of PIL images (batch)
        返回 L2 归一化的图像 embedding (N, D)
        """
        device_local = next(self.clip_model.parameters()).device

        # ★修改：使用 BiomedCLIP 的 image_processor 直接批量处理 PIL 图像
        # image_processor 会返回 pixel_values Tensor (N, C, H, W)
        enc = self.image_processor(images=images, return_tensors="pt")
        pixel_values = enc["pixel_values"].to(device_local)

        with torch.no_grad():
            img_feat = self.clip_model.get_image_features(pixel_values=pixel_values)  # (N, D)
        img_feat = F.normalize(img_feat, p=2, dim=-1)
        return img_feat

    def contrastive_loss(self, image_feats, text_feats):
        """
        CLIP 对称 InfoNCE loss
        """
        # logit_scale is parameterized as log(s)
        if isinstance(self.logit_scale, nn.Parameter):
            logit_scale = self.logit_scale.exp()
        else:
            logit_scale = self.logit_scale

        logits_per_image = logit_scale * image_feats @ text_feats.t()  # (N,N)
        logits_per_text = logits_per_image.t()

        labels = torch.arange(image_feats.size(0), device=image_feats.device)
        loss_i = F.cross_entropy(logits_per_image, labels)
        loss_t = F.cross_entropy(logits_per_text, labels)
        loss = 0.5 * (loss_i + loss_t)
        return loss, logits_per_image

    def train(self):
        device_local = next(self.text_adapter.parameters()).device
        os.makedirs(self.cfg.save_dir, exist_ok=True)

        for epoch in range(self.cfg.num_epochs):
            self.text_adapter.train()
            total_loss = 0.0
            pbar = tqdm(self.dataloader, desc=f"Epoch {epoch+1}/{self.cfg.num_epochs}")
            for batch in pbar:
                imgs, vols, metas = batch  # imgs: list of PIL images, metas: dict of lists (collate)
                # 如果 dataloader 把 metas 收集为 list of dicts，统一转换为 dict of lists
                if isinstance(metas, tuple) or isinstance(metas, list):
                    # 当 DataLoader 默认 collate 时，meta 被合并为 list of dicts; 我们把它变为 dict of lists
                    # 但我们的 Dataset 返回单个 dict，DataLoader 将其 collate 为 list -> 需要转置
                    meta_list = {}
                    for k in metas[0].keys():
                        meta_list[k] = [m[k] for m in metas]
                elif isinstance(metas, dict):
                    meta_list = metas
                else:
                    raise RuntimeError("Unexpected metas format")

                # imgs is a list of PIL Images (because Dataset returns PIL and DataLoader collates into list)
                # 图像编码（frozen BiomedCLIP）
                img_feats = self.encode_images_with_clip(imgs)  # (B, D)

                # 文本编码（包含 context 与 FiLM）
                text_feats = self.text_adapter(meta_list)      # (B, D)

                loss, logits = self.contrastive_loss(img_feats, text_feats)

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.text_adapter.parameters(), max_norm=5.0)
                self.optimizer.step()

                total_loss += loss.item()
                pbar.set_postfix({"loss": f"{loss.item():.4f}"})

            avg_loss = total_loss / len(self.dataloader)
            print(f"Epoch {epoch+1} avg loss: {avg_loss:.4f}")

            # 保存 checkpoint
            if (epoch + 1) % self.cfg.save_every_epoch == 0:
                ckpt = {
                    "epoch": epoch+1,
                    "text_adapter_state": self.text_adapter.state_dict(),
                    "optimizer_state": self.optimizer.state_dict(),
                    "logit_scale": self.logit_scale.detach().cpu().numpy() if not isinstance(self.logit_scale, nn.Parameter) else self.logit_scale.detach().cpu().numpy(),
                }
                ckpt_pth = os.path.join(self.cfg.save_dir, f"text_adapter_epoch{epoch+1}.pth")
                torch.save(ckpt, ckpt_pth)
                print("Saved checkpoint:", ckpt_pth)

    def test_one_epoch(self, topk=(1,5)):
        """
        简单的测试：计算每个 image 在所有 text 上的相似度排名，并输出 top-k 的准确率（召回@k）
        注意：此函数为简单示例，实际应在独立 test set 上运行
        """
        device_local = next(self.text_adapter.parameters()).device
        self.text_adapter.eval()
        all_img_feats = []
        all_txt_feats = []
        names = []
        metas_all = []

        with torch.no_grad():
            # 先把整个数据集的 image_feats 与 text_feats 都计算出来（注意显存）
            for imgs, vols, metas in tqdm(self.dataloader, desc="Encoding dataset for test"):
                if isinstance(metas, tuple) or isinstance(metas, list):
                    meta_list = {}
                    for k in metas[0].keys():
                        meta_list[k] = [m[k] for m in metas]
                elif isinstance(metas, dict):
                    meta_list = metas
                else:
                    raise RuntimeError("Unexpected metas format")

                # imgs: list of PIL images
                img_feats = self.encode_images_with_clip(imgs)  # (B,D)
                txt_feats = self.text_adapter(meta_list)        # (B,D)

                all_img_feats.append(img_feats.cpu())
                all_txt_feats.append(txt_feats.cpu())
                for i in range(len(meta_list['name'])):
                    names.append(meta_list['name'][i])
                    metas_all.append({k: meta_list[k][i] for k in meta_list})

        all_img_feats = torch.cat(all_img_feats, dim=0)  # (N, D)
        all_txt_feats = torch.cat(all_txt_feats, dim=0)

        # 计算相似度矩阵
        sims = all_img_feats @ all_txt_feats.t()  # (N, N)
        N = sims.size(0)
        sims_np = sims.numpy()

        # 计算 Recall@k（image->text）
        ranks = np.argsort(-sims_np, axis=1)  # descending
        recalls = {}
        for k in topk:
            correct = 0
            for i in range(N):
                topk_idx = ranks[i, :k]
                if i in topk_idx:
                    correct += 1
            recalls[k] = correct / N
        print("Recall@k:", recalls)
        return recalls

# ---------- main ----------
def main():
    trainer = Trainer(cfg)
    print("Starting training on device:", device)
    trainer.train()
    # 训练完成后做一次简单测试（可选）
    print("Testing ...")
    trainer.test_one_epoch(topk=(1,5))

if __name__ == "__main__":
    train_data =  ADNIMRITextDataset(json_list_path = "./train_data_with_description.json", cache_dir='/mnt/nfsdata/nfsdata/linshuijin/PET2MRI.CoOp/cached_npys') # create your own dataset
    sample = train_data[0]
    print(type(sample))

