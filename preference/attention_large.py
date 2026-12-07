"""Larger frozen-SigLIP reward head with learned resampling and two-way fusion.

Inspired by learned-query visual resamplers (Flamingo/BLIP-2), not a reproduction
or a claim of benchmark state of the art. All 576 image patches enter resampling.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

CONFIG = dict(width=512, heads=8, blocks=6, feedforward=1536,
              latents=64, resampler_blocks=2, dropout=.1,
              image_width=1152, text_width=1152, text_tokens=64, patches=576)


class Attention(nn.Module):
    """Multi-head attention with optional masking of padded key positions."""

    def __init__(self, c):
        super().__init__();w=c['width'];self.heads=c['heads'];self.drop=c['dropout']
        self.q=nn.Linear(w,w,bias=False);self.k=nn.Linear(w,w,bias=False)
        self.v=nn.Linear(w,w,bias=False);self.out=nn.Linear(w,w,bias=False)
    def forward(self,q,kv,mask=None):
        b,n,w=q.shape;h=self.heads
        def split(x):return x.reshape(b,-1,h,w//h).transpose(1,2)
        z=F.scaled_dot_product_attention(split(self.q(q)),split(self.k(kv)),split(self.v(kv)),
            attn_mask=None if mask is None else mask[:,None,None,:],
            dropout_p=self.drop if self.training else 0.)
        return self.out(z.transpose(1,2).reshape(b,n,w))


class FeedForward(nn.Module):
    """Apply a gated SiLU projection independently to each token."""

    def __init__(self,c):
        super().__init__();w=c['width'];f=c['feedforward']
        self.up=nn.Linear(w,2*f,bias=False);self.down=nn.Linear(f,w,bias=False)
        self.dropout=nn.Dropout(c['dropout'])
    def forward(self,x):
        gate,value=self.up(x).chunk(2,-1)
        return self.dropout(self.down(F.silu(gate)*value))


class ResampleBlock(nn.Module):
    """Update learned visual queries from patch tokens and their current latent states."""

    def __init__(self,c):
        super().__init__();w=c['width']
        self.qnorm=nn.RMSNorm(w);self.knorm=nn.RMSNorm(w);self.fnorm=nn.RMSNorm(w)
        self.attention=Attention(c);self.ff=FeedForward(c)
    def forward(self,z,image):
        z=z+self.attention(self.qnorm(z),self.knorm(torch.cat([image,z],1)))
        return z+self.ff(self.fnorm(z))


class FusionBlock(nn.Module):
    """Alternate text self-attention with cross-attention in both image–text directions."""

    def __init__(self,c):
        super().__init__();w=c['width']
        self.norms=nn.ModuleList([nn.RMSNorm(w) for _ in range(7)])
        self.text_self=Attention(c);self.text_to_image=Attention(c);self.image_to_text=Attention(c)
        self.text_ff=FeedForward(c);self.image_ff=FeedForward(c)
    def forward(self,text,image,mask):
        q=self.norms[0](text);text=text+self.text_self(q,q,mask)
        text=text+self.text_to_image(self.norms[1](text),self.norms[2](image))
        image=image+self.image_to_text(self.norms[3](image),self.norms[4](text),mask)
        text=text+self.text_ff(self.norms[5](text));image=image+self.image_ff(self.norms[6](image))
        return text,image


class LargeAttentionReward(nn.Module):
    """Score paired image and text tokens with a learned residual on native SigLIP similarity."""

    def __init__(self,config=None):
        super().__init__();self.config=dict(CONFIG if config is None else config);c=self.config;w=c['width']
        self.text_projection=nn.Sequential(nn.LayerNorm(c['text_width']),nn.Linear(c['text_width'],w))
        self.image_projection=nn.Sequential(nn.LayerNorm(c['image_width']),nn.Linear(c['image_width'],w))
        self.latents=nn.Parameter(torch.randn(c['latents'],w)/math.sqrt(w))
        self.resampler=nn.ModuleList([ResampleBlock(c) for _ in range(c['resampler_blocks'])])
        self.blocks=nn.ModuleList([FusionBlock(c) for _ in range(c['blocks'])])
        self.output=nn.Sequential(nn.RMSNorm(2*w),nn.Linear(2*w,w),nn.SiLU(),nn.Linear(w,1))
        self.log_native_weight=nn.Parameter(torch.tensor(math.log(.25)))
        nn.init.normal_(self.output[-1].weight,std=.002);nn.init.zeros_(self.output[-1].bias)
    def forward(self,text,mask,visual,native):
        text=self.text_projection(text);visual=self.image_projection(visual)
        image=self.latents[None].expand(len(text),-1,-1)
        for layer in self.resampler:image=layer(image,visual)
        for layer in self.blocks:text,image=layer(text,image,mask)
        weights=mask.to(text.dtype).unsqueeze(-1)
        pooled=(text*weights).sum(1)/weights.sum(1).clamp_min(1)
        z=torch.cat([pooled,image.mean(1)],-1)
        return self.output(z).flatten().float()+self.log_native_weight.exp()*native.float()
