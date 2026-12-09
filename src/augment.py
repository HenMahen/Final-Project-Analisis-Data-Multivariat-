import numpy as np
from scipy import ndimage


class StrongAugmentation:
    def __init__(
        self,
        rotate_deg=15.0,
        translate_frac=0.10,
        scale_range=(0.82, 1.20),
        shear_deg=12.0,
        dilate_prob=0.35,
        erode_prob=0.25,
        blur_prob=0.40,
        elastic_prob=0.35,
        elastic_alpha=4.0,
        elastic_sigma=6.0,
        brightness=0.15,
        contrast=0.15,
        noise_std=0.015,
        p_affine=0.90,
        p_erase=0.15,
    ):
        self.rotate_deg = rotate_deg
        self.translate_frac = translate_frac
        self.scale_range = scale_range
        self.shear_deg = shear_deg
        self.dilate_prob = dilate_prob
        self.erode_prob = erode_prob
        self.blur_prob = blur_prob
        self.elastic_prob = elastic_prob
        self.elastic_alpha = elastic_alpha
        self.elastic_sigma = elastic_sigma
        self.brightness = brightness
        self.contrast = contrast
        self.noise_std = noise_std
        self.p_affine = p_affine
        self.p_erase = p_erase

    def _affine(self, img, rng):
        h, w = img.shape
        angle = np.deg2rad(rng.uniform(-self.rotate_deg, self.rotate_deg))
        shear = np.deg2rad(rng.uniform(-self.shear_deg, self.shear_deg))
        scale = rng.uniform(*self.scale_range)
        tx = rng.uniform(-self.translate_frac, self.translate_frac) * w
        ty = rng.uniform(-self.translate_frac, self.translate_frac) * h

        rot = np.array([[np.cos(angle), -np.sin(angle)],
                        [np.sin(angle), np.cos(angle)]])
        shear_m = np.array([[1.0, np.tan(shear)], [0.0, 1.0]])
        m = rot @ shear_m @ np.array([[scale, 0.0], [0.0, scale]])

        center = np.array([(h - 1) / 2.0, (w - 1) / 2.0])
        offset = center - m @ center + np.array([ty, tx])

        out = ndimage.affine_transform(
            img.astype(np.float32), m, offset=offset,
            order=1, mode="constant", cval=0.0,
            output_shape=(h, w),
        )
        return np.clip(out, 0, 255).astype(np.uint8)

    def _elastic(self, img, rng):
        h, w = img.shape
        alpha = self.elastic_alpha
        sigma = self.elastic_sigma
        dx = ndimage.gaussian_filter(rng.uniform(-1, 1, size=(h, w)), sigma) * alpha
        dy = ndimage.gaussian_filter(rng.uniform(-1, 1, size=(h, w)), sigma) * alpha
        yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
        coords = np.stack([yy + dy, xx + dx])
        out = ndimage.map_coordinates(
            img.astype(np.float32), coords, order=1, mode="constant", cval=0.0
        )
        return np.clip(out, 0, 255).astype(np.uint8)

    def _morphology(self, img, rng):
        if rng.random() < self.dilate_prob:
            img = ndimage.grey_dilation(img, size=3)
        elif rng.random() < self.erode_prob:
            img = ndimage.grey_erosion(img, size=3)
        return img

    def _erase(self, img, rng):
        h, w = img.shape
        mask = img > 100
        if not mask.any():
            return img
        ys, xs = np.where(mask)
        cy = rng.integers(ys.min(), ys.max() + 1)
        cx = rng.integers(xs.min(), xs.max() + 1)
        eh = int(rng.integers(4, 12))
        ew = int(rng.integers(4, 12))
        y0, y1 = max(0, cy - eh // 2), min(h, cy + eh // 2)
        x0, x1 = max(0, cx - ew // 2), min(w, cx + ew // 2)
        out = img.copy()
        out[y0:y1, x0:x1] = 0
        return out

    def __call__(self, img):
        rng = np.random.default_rng()
        out = img

        if rng.random() < self.p_affine:
            out = self._affine(out, rng)

        if rng.random() < self.elastic_prob:
            out = self._elastic(out, rng)

        out = self._morphology(out, rng)

        if rng.random() < self.blur_prob:
            sigma = rng.uniform(0.3, 1.0)
            out = np.clip(
                ndimage.gaussian_filter(out.astype(np.float32), sigma), 0, 255
            ).astype(np.uint8)

        if rng.random() < self.p_erase:
            out = self._erase(out, rng)

        f = img.astype(np.float32)
        c = 1.0 + rng.uniform(-self.contrast, self.contrast)
        b = rng.uniform(-self.brightness, self.brightness) * 255.0
        f = (f - f.mean()) * c + f.mean() + b
        out = np.clip(f, 0, 255)

        if self.noise_std > 0:
            f = f + rng.normal(0, self.noise_std * 255, size=f.shape)
        return np.clip(f, 0, 255).astype(np.uint8)


class TTATransform:
    def __init__(self, rotations=(-6.0, 0.0, 6.0), scales=(1.0,), shifts=((0, 0),)):
        self.rotations = rotations
        self.scales = scales
        self.shifts = shifts

    def variants(self, img):
        h, w = img.shape
        out = []
        for ang in self.rotations:
            rot = ndimage.rotate(
                img.astype(np.float32), ang, reshape=False,
                order=1, mode="constant", cval=0.0,
            )
            for s in self.scales:
                if s == 1.0:
                    scaled = rot
                else:
                    zoomed = ndimage.zoom(
                        rot, s, order=1, mode="constant", cval=0.0
                    )
                    zh, zw = zoomed.shape
                    y0 = max(0, (zh - h) // 2)
                    x0 = max(0, (zw - w) // 2)
                    scaled = zoomed[y0:y0 + h, x0:x0 + w]
                    if scaled.shape != (h, w):
                        pad = np.zeros((h, w), dtype=np.float32)
                        pad[:min(h, scaled.shape[0]), :min(w, scaled.shape[1])] = (
                            scaled[:h, :w]
                        )
                        scaled = pad
                for dy, dx in self.shifts:
                    shifted = np.roll(np.roll(scaled, dy, axis=0), dx, axis=1)
                    out.append(np.clip(shifted, 0, 255).astype(np.uint8))
        return out
