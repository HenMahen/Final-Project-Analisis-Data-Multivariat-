import json
import os
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

PROXY_PARAMS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "proxy_params.json")

DEFAULT_STRESS_PARAMS = {
    "shear": 18.0,
    "elastic": 0.0,
    "blur": 0.0,
    "dilate": 1,
}


def load_proxy_params(path=None):
    if path is None:
        path = PROXY_PARAMS_FILE
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return {k: data[k] for k in DEFAULT_STRESS_PARAMS if k in data}
    return dict(DEFAULT_STRESS_PARAMS)


def style_transform(images, shear=18.0, elastic=0.0, blur=0.0, dilate=1, seed=42):
    rng = np.random.default_rng(seed)
    out = np.empty_like(images)
    for i, a in enumerate(images):
        img = a.astype(np.float32)
        h, w = img.shape
        if shear:
            m = np.array([[1.0, np.tan(np.deg2rad(shear))], [0.0, 1.0]])
            c = np.array([(h - 1) / 2.0, (w - 1) / 2.0])
            off = c - m @ c
            img = ndimage.affine_transform(img, m, offset=off, order=1,
                                          mode="constant", cval=0.0)
        if elastic:
            dx = ndimage.gaussian_filter(rng.uniform(-1, 1, (h, w)), 6) * elastic
            dy = ndimage.gaussian_filter(rng.uniform(-1, 1, (h, w)), 6) * elastic
            yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
            img = ndimage.map_coordinates(img, np.stack([yy + dy, xx + dx]),
                                          order=1, mode="constant", cval=0.0)
        img = np.clip(img, 0, 255).astype(np.uint8)
        for _ in range(dilate):
            img = ndimage.grey_dilation(img, size=3)
        if blur:
            img = np.clip(ndimage.gaussian_filter(img.astype(np.float32), blur),
                          0, 255).astype(np.uint8)
        out[i] = img
    return out


@torch.no_grad()
def model_confidence(model, images, device, batch_size=256):
    model.eval()
    confs, preds, entropies, margins = [], [], [], []
    for i in range(0, len(images), batch_size):
        x = torch.from_numpy(
            images[i:i + batch_size].astype(np.float32) / 255.0
        ).unsqueeze(1).to(device)
        logits = model(x)
        p = F.softmax(logits, dim=1)
        top2 = p.topk(2, dim=1).values
        p_np = p.cpu().numpy()
        ent = -(p_np * np.log(p_np + 1e-12)).sum(1)
        confs.append(top2[:, 0].cpu().numpy())
        preds.append(p_np.argmax(1))
        entropies.append(ent)
        margins.append((top2[:, 0] - top2[:, 1]).cpu().numpy())
    return (np.concatenate(confs), np.concatenate(preds),
            np.concatenate(entropies), np.concatenate(margins))


def blend_styles(target_images, target_labels, target_writers,
                 pool_images, pool_labels, pool_writers,
                 alpha=0.4, seed=42):
    rng = np.random.default_rng(seed)
    pool_by_class = {}
    for j in range(len(pool_labels)):
        pool_by_class.setdefault(int(pool_labels[j]), []).append(j)

    out = np.empty_like(target_images)
    out_labels = np.array(target_labels, dtype=np.int64)

    for i in range(len(target_images)):
        c = int(target_labels[i])
        cand = pool_by_class.get(c, [])
        src = None
        for _ in range(20):
            if not cand:
                break
            j = cand[rng.integers(len(cand))]
            if pool_writers[j] != target_writers[i]:
                src = j
                break
        if src is None:
            out[i] = target_images[i]
            continue
        a = target_images[i].astype(np.float32) / 255.0
        b = pool_images[src].astype(np.float32) / 255.0
        out[i] = np.clip((alpha * a + (1 - alpha) * b) * 255.0, 0, 255).astype(np.uint8)

    return out, out_labels


def evaluate_proxies(model, x_internal, y_internal, x_official, device,
                     stress_params=None, x_blend=None):
    if stress_params is None:
        stress_params = load_proxy_params()

    conf, pred, _, _ = model_confidence(model, x_internal, device)
    clean_acc = float((pred == y_internal).mean())

    x_stress = style_transform(x_internal, **stress_params)
    _, pred_s, _, _ = model_confidence(model, x_stress, device)
    stress_acc = float((pred_s == y_internal).mean())

    blend_acc = float("nan")
    if x_blend is not None:
        _, pred_b, _, _ = model_confidence(model, x_blend, device)
        blend_acc = float((pred_b == y_internal).mean())

    conf_o, _, ent_o, marg_o = model_confidence(model, x_official, device)
    official = {
        "official_frac_low": float((conf_o < 0.9).mean()),
        "official_conf_mean": float(conf_o.mean()),
        "official_frac_very_low": float((conf_o < 0.5).mean()),
        "official_entropy_mean": float(ent_o.mean()),
        "official_margin_mean": float(marg_o.mean()),
        "official_frac_undecided": float((marg_o < 0.5).mean()),
    }

    result = {"clean_acc": clean_acc, "stress_acc": stress_acc,
              "blend_acc": blend_acc}
    result.update(official)
    return result


def format_report(name, metrics):
    return (
        f"{name:<24} clean={metrics['clean_acc']:.4f} | "
        f"stress={metrics['stress_acc']:.4f} | "
        f"blend={metrics.get('blend_acc', float('nan')):.4f} | "
        f"ent={metrics.get('official_entropy_mean', float('nan')):.4f} | "
        f"undecided={metrics.get('official_frac_undecided', float('nan')):.4f}"
    )
