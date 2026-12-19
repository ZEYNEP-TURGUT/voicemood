"""AdaBound optimizasyon algoritması (Luo vd., 2019, "Adaptive Gradient Methods with
Dynamic Bound of Learning Rate", ICLR).

Referans makale Co-LSTM'i AdaBound ile eğitiyor. PyTorch'ta hazır bulunmadığı için
algoritmayı makaledeki tanımına göre kendimiz yazıyoruz.

Fikir:
    Adam her parametre için ayrı bir adım büyüklüğü hesaplar: hızlı öğrenir ama sonlara
    doğru adımları aşırı büyüyüp küçülebilir. SGD tek bir sabit adım kullanır: yavaştır
    ama genelde daha iyi genelleşir. AdaBound, Adam'ın adımlarını bir alt ve bir üst
    sınır arasına sıkıştırır. Bu sınırlar eğitim ilerledikçe `final_lr` değerine doğru
    daralır. Böylece eğitim Adam gibi başlar ve SGD gibi biter.

        alt sınır = final_lr * (1 - 1 / (gamma * t + 1))      t=1'de ≈ 0
        üst sınır = final_lr * (1 + 1 / (gamma * t))          t=1'de çok büyük
"""

import math

import torch
from torch.optim import Optimizer


class AdaBound(Optimizer):
    def __init__(self, params, lr=1e-3, final_lr=0.1, betas=(0.9, 0.999), gamma=1e-3, eps=1e-8):
        defaults = dict(lr=lr, final_lr=final_lr, betas=betas, gamma=gamma, eps=eps)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                if not state:  # ilk adım: hareketli ortalamaları sıfırla başlat
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)      # gradyanın ortalaması (momentum)
                    state["exp_avg_sq"] = torch.zeros_like(p)   # gradyan karesinin ortalaması

                state["step"] += 1
                t = state["step"]
                exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]

                # Adam ile aynı kısım
                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                bias_correction1 = 1 - beta1 ** t
                bias_correction2 = 1 - beta2 ** t
                step_size = group["lr"] * math.sqrt(bias_correction2) / bias_correction1

                # AdaBound'un farkı: parametre başına adımı [alt, üst] aralığına sıkıştır
                final_lr = group["final_lr"]
                lower = final_lr * (1 - 1 / (group["gamma"] * t + 1))
                upper = final_lr * (1 + 1 / (group["gamma"] * t))
                denom = exp_avg_sq.sqrt().add_(group["eps"])
                per_param_step = (step_size / denom).clamp_(lower, upper)

                p.sub_(per_param_step * exp_avg)

        return loss
