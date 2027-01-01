"""The three teachers. Access to paige-ai/Virchow2, MahmoodLab/UNI2-h, and MahmoodLab/TITAN has to be requested on
Hugging Face."""
import timm
import torch
import torch.nn.functional as F
from timm.layers import SwiGLUPacked
from torch import nn
from transformers import AutoModel

from model import normalize, resize


class ImageText(nn.Module):
    """CONCH v1.5 and TITAN: windows or sentences -> unit vectors (N, 768). Each window is given to TITAN as a slide."""

    def __init__(self):
        super().__init__()
        self.titan = AutoModel.from_pretrained('MahmoodLab/TITAN', trust_remote_code=True)
        self.conch, _ = self.titan.return_conch()

    def forward(self, windows):
        x, titan = self.conch(normalize(resize(windows, 448))), self.titan.vision_encoder
        with torch.autocast(x.device.type, enabled=False):
            x = titan.forward_attn_pool(titan.forward_features(x.float().view(-1, 768, 1, 1)))[0]
            return F.normalize(x @ titan.proj, dim=-1)

    def encode_text(self, sentences):
        tokens = self.titan.text_encoder.tokenizer(sentences)
        return self.titan.encode_text(tokens.to(self.titan.vision_encoder.proj.device), normalize=True)


class Teachers(nn.Module):
    """Windows (N, 3, 320, 320), RGB from 0 to 1 -> global and patch features of both visual teachers and, for the first
    half of the windows, the vectors of the image-text teacher."""

    def __init__(self):
        super().__init__()
        layers = dict(mlp_layer=SwiGLUPacked, act_layer=nn.SiLU)
        self.virchow2 = timm.create_model('hf-hub:paige-ai/Virchow2', pretrained=True, **layers)
        self.uni2h = timm.create_model(
            'hf-hub:MahmoodLab/UNI2-h', pretrained=True, img_size=224, patch_size=14, depth=24, num_heads=24,
            init_values=1e-5, embed_dim=1536, mlp_ratio=2.66667 * 2, num_classes=0, no_embed_class=True, reg_tokens=8,
            dynamic_img_size=True, **layers)
        self.image_text = ImageText()

    def forward(self, windows):
        v = self.virchow2.forward_features(normalize(F.interpolate(windows, 224, mode='bicubic'))).float()
        u = self.uni2h.forward_features(normalize(resize(windows, 224))).float()
        token, v = v[:, 0], v[:, 5:]                            # the class token and the patches, without registers
        visual = dict(virchow2=(torch.cat([token, v.mean(1)], 1), v), uni2h=(u[:, 0], u[:, 9:]))
        return visual, self.image_text(windows[:len(windows) // 2])
