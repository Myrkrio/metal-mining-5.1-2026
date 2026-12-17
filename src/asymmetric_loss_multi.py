"""
AsymmetricLoss pour classification multi-label.

Ridnik et al., "Asymmetric Loss For Multi-Label Classification", ICCV 2021.
Référence : https://github.com/Alibaba-MIIL/ASL

Pour des logits [B, C] (sigmoïde indépendante par genre) et des targets
[B, C] dans {0, 1} :

    p = sigmoid(logits)

    positifs : -log(p) * (1 - p) ** gamma_pos
    négatifs : -log(clamp(1 - p + clip, max=1)) * (1 - clamp(1 - p + clip, max=1)) ** gamma_neg

- ``gamma_neg`` (4.0 par défaut) réduit le poids des négatifs faciles,
  très majoritaires avec un ratio de déséquilibre de 74x
  (voir ``results/balance_analysis.json``).
- ``gamma_pos`` (1.0 par défaut) pondère les positifs plus doucement.
- ``clip`` (0.05, le ``m`` du papier) : probability shifting. Un négatif
  prédit avec p <= clip ne contribue plus à la perte.
- Le facteur focal est détaché du graphe, comme dans l'implémentation de
  référence (sans ses effets de bord globaux ``set_grad_enabled``).
- Réduction ``mean`` sur batch x classes, comparable à
  ``BCEWithLogitsLoss(reduction="mean")`` (la référence somme ; le facteur
  d'échelle est absorbé par le learning rate).

Avec ``gamma_pos = gamma_neg = 0`` et ``clip = 0``, cette perte est
exactement égale à BCEWithLogitsLoss.
"""

import torch
import torch.nn as nn


class AsymmetricLoss(nn.Module):
    """Asymmetric Loss multi-label pour logits [B, C] et targets [B, C]."""

    def __init__(self, gamma_neg=4.0, gamma_pos=1.0, clip=0.05, eps=1e-8,
                 reduction="mean"):
        super().__init__()
        self.gamma_neg = float(gamma_neg)
        self.gamma_pos = float(gamma_pos)
        self.clip = float(clip)
        self.eps = float(eps)
        self.reduction = reduction

    def forward(self, outputs, targets):
        # ``outputs`` : logits [B, C] bruts du modèle ; ``targets`` : 0/1 [B, C].
        targets = targets.float()

        # p_pos : probabilité sigmoid du genre présent.
        # p_neg : probabilité du genre absent, avec probability shifting
        # (``clip``) pour que les négatifs très faciles ne contribuent plus.
        p_pos = torch.sigmoid(outputs)
        p_neg = (1.0 - p_pos + self.clip).clamp(max=1.0) if self.clip > 0 else 1.0 - p_pos

        # Perte BCE décomposée positifs / négatifs, avant pondération focale.
        loss_pos = targets * torch.log(p_pos.clamp(min=self.eps))
        loss_neg = (1.0 - targets) * torch.log(p_neg.clamp(min=self.eps))
        loss = -(loss_pos + loss_neg)

        if self.gamma_pos > 0 or self.gamma_neg > 0:
            # Facteur focal asymétrique, détaché du graphe (comme la référence) :
            # il pondère la perte sans recevoir lui-même de gradient.
            pt = p_pos * targets + p_neg * (1.0 - targets)
            gamma = self.gamma_pos * targets + self.gamma_neg * (1.0 - targets)
            loss = loss * torch.pow(1.0 - pt.detach(), gamma)

        if self.reduction == "sum":
            return loss.sum()
        if self.reduction == "none":
            return loss
        return loss.mean()



