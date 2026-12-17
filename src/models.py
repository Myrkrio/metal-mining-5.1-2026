"""
Définition des modèles utilisés par les expériences CV.

Le module fournit une seule classe, `CoverEmbeddingClassifier` : un backbone
pré-entraîné (ConvNeXt-Base par défaut, DINOv2 ViT-B/14 pour les expériences
DINOv2, ConvNeXt-Tiny ou ResNet-50 en variantes possibles) suivi d'une tête
de classification personnalisée qui produit un logit par genre (sigmoïde
appliquée ensuite par la fonction de perte multi-label).

Points d'attention :
- à la construction, seul le niveau 1 est dégelé (`unfreeze_layers` niveau 1 :
  tête seule entraînable, linear probing) ; les scripts d'entraînement
  dégèlent ensuite les blocs voulus selon l'expérience ;
- `extract_embeddings` renvoie le vecteur du backbone avant la tête, utilisé
  notamment par les projections UMAP/t-SNE ;
- `get_model` est le point d'entrée unique des scripts `train_*.py`,
  `evaluate.py` et `ensemble_dinov2.py`.
"""

import torch
import torch.nn as nn
import torchvision.models as models
from transformers import ConvNextModel, Dinov2Model


class CoverEmbeddingClassifier(nn.Module):
    """
    Extrait les embeddings via un backbone (ConvNeXt-Base par defaut)
    puis applique une tete de classification personnalisee.
    """

    def __init__(self, architecture="convnext-base", num_classes=10, dropout=0.3, pretrained=True):
        super().__init__()
        self.architecture = architecture.lower()

        if self.architecture in ("convnext", "convnext-base", "convnext_base"):
            model_id = "facebook/convnext-base-224"
            print(f"Chargement de l'architecture {model_id} depuis Hugging Face...")
            self.backbone = ConvNextModel.from_pretrained(model_id)
            embed_dim = self.backbone.config.hidden_sizes[-1]  # 1024 pour convnext-base
            print(f"Dimension des embeddings : {embed_dim}")
            self.backbone_kind = "convnext"

        elif self.architecture in ("convnext-tiny", "convnext_tiny"):
            model_id = "facebook/convnext-tiny-224"
            print(f"Chargement de l'architecture {model_id} depuis Hugging Face...")
            self.backbone = ConvNextModel.from_pretrained(model_id)
            embed_dim = self.backbone.config.hidden_sizes[-1]  # 768 pour convnext-tiny
            print(f"Dimension des embeddings : {embed_dim}")
            self.backbone_kind = "convnext"

        elif self.architecture in ("dinov2-base", "dinov2_base", "dinov2"):
            # EXP-CV-06 (II.2 phase A) : DINOv2 ViT-B/14 auto-supervise, gele en premiere passe.
            model_id = "facebook/dinov2-base"
            print(f"Chargement de l'architecture {model_id} depuis Hugging Face...")
            self.backbone = Dinov2Model.from_pretrained(model_id)
            embed_dim = self.backbone.config.hidden_size  # 768 pour ViT-B/14
            print(f"Dimension des embeddings : {embed_dim}")
            self.backbone_kind = "dinov2"

        elif self.architecture == "resnet50":
            print("Chargement de l'architecture ResNet-50 (Benchmark)...")
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            resnet = models.resnet50(weights=weights)
            embed_dim = resnet.fc.in_features  # 2048 pour resnet50
            resnet.fc = nn.Identity()
            self.backbone = resnet
            self.backbone_kind = "resnet50"

        else:
            raise ValueError(
                f"Architecture non supportee : {architecture}. "
                "Choisis 'convnext-base', 'convnext-tiny', 'dinov2-base' ou 'resnet50'."
            )

        # Tete de classification personnalisee (remplace l'ancienne tete ImageNet)
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(embed_dim, 512),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(512, num_classes),
        )

        # Gel initial : Linear Probing (seule la tete personnalisee est entrainable)
        unfreeze_layers(self, architecture=self.architecture, level=1)

    def extract_embeddings(self, x):
        """Retourne les embeddings (vecteurs de features) avant la tete de classification."""
        if self.backbone_kind in ("convnext", "dinov2"):
            outputs = self.backbone(pixel_values=x)
            if outputs.pooler_output is not None:
                return outputs.pooler_output
            return outputs.last_hidden_state[:, 0]
        return self.backbone(x)

    def forward(self, x):
        embeddings = self.extract_embeddings(x)
        logits = self.classifier(embeddings)
        return logits


def get_model(architecture="convnext-base", num_classes=10, dropout=0.3, pretrained=True):
    """Instancie un `CoverEmbeddingClassifier` pour l'architecture demandée.

    ``num_classes`` est le nombre de genres du dataset courant ; il doit
    correspondre à la longueur de la liste des genres utilisée ensuite pour
    les cibles et les seuils.
    """
    return CoverEmbeddingClassifier(
        architecture=architecture,
        num_classes=num_classes,
        dropout=dropout,
        pretrained=pretrained,
    )


def build_optimizer(model, lr, weight_decay=1e-2):
    """AdamW restreint aux paramètres dégelés (``requires_grad``) du modèle.

    Construire un nouvel optimiseur après chaque changement de niveau de
    dégel est nécessaire : sinon les paramètres nouvellement dégelés ne
    recevraient pas de gradient et ceux gelés resteraient dans l'optimiseur.
    Utilisé par les quatre scripts d'entraînement (`train.py`,
    `train_dinov2.py`, `train_dinov2_phaseb.py`, `train_dinov2_4blocks.py`).
    """
    return torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr,
        weight_decay=weight_decay,
    )


def unfreeze_layers(model, architecture="convnext-base", level=1):
    """
    Gere le degel progressif des couches :
    - Level 1 : Tete personnalisee uniquement (Linear Probing)
    - Level 2 : Tete + dernier bloc profond du backbone (Degel partiel)
    - Level 3 : Tout le reseau (Full Fine-Tuning)
    """
    arch_lower = architecture.lower()

    if level == 1:
        print("Niveau 1 : Seule la tete de classification personnalisee est entrainable.")
        for p in model.parameters():
            p.requires_grad = False
        for p in model.classifier.parameters():
            p.requires_grad = True

    elif level == 2:
        print("Niveau 2 : Degel partiel (Tete + derniers blocs profonds).")
        for p in model.parameters():
            p.requires_grad = False
        for p in model.classifier.parameters():
            p.requires_grad = True

        if "convnext" in arch_lower:
            for p in model.backbone.encoder.stages[-1].parameters():
                p.requires_grad = True
        elif "dinov2" in arch_lower:
            encoder = model.backbone.encoder
            layers = getattr(encoder, "layer", None) or getattr(encoder, "layers", None)
            for p in layers[-1].parameters():
                p.requires_grad = True
        elif "resnet50" in arch_lower:
            for p in model.backbone.layer4.parameters():
                p.requires_grad = True
        else:
            raise ValueError(f"Architecture non supportee pour level=2 : {architecture}")

    elif level == 3:
        print("Niveau 3 : Degel complet (Full Fine-Tuning de tout le reseau).")
        for p in model.parameters():
            p.requires_grad = True

    else:
        raise ValueError("Niveau de degel inconnu (choisis 1, 2 ou 3).")


def unfreeze_last_n_blocks(model, architecture="dinov2-base", n_blocks=4):
    """EXP-CV-09 : tete + n derniers blocs de l'encodeur degeles (DINOv2 uniquement).

    Les autres parametres du backbone restent geles. n_blocks=1 equivaut
    au niveau 2 de unfreeze_layers.
    """
    if "dinov2" not in architecture.lower():
        raise ValueError(f"unfreeze_last_n_blocks : DINOv2 uniquement (recu {architecture}).")
    encoder = model.backbone.encoder
    layers = getattr(encoder, "layer", None) or getattr(encoder, "layers", None)
    if layers is None or not (1 <= n_blocks <= len(layers)):
        raise ValueError(f"n_blocks invalide : {n_blocks}")
    print(f"Degel des {n_blocks} derniers blocs DINOv2 (+ tete) : blocs {len(layers) - n_blocks + 1}-{len(layers)}.")
    for p in model.parameters():
        p.requires_grad = False
    for p in model.classifier.parameters():
        p.requires_grad = True
    for layer in layers[-n_blocks:]:
        for p in layer.parameters():
            p.requires_grad = True