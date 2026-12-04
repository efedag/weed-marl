"""Simüle yabancı ot dedektörü modülü.

64x64 (veya genel 2D) etiket ızgaralarını girdi alır; verilen hata oranına
göre yanlış pozitif (FP) ve yanlış negatif (FN) üreterek tahmini ızgara
ve güven puanı (confidence) döndürür.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

CLASS_SOIL = 0
CLASS_CROP = 1
CLASS_WEED = 2
VALID_CLASSES = (CLASS_SOIL, CLASS_CROP, CLASS_WEED)


@dataclass(frozen=True)
class DetectionResult:
    """Dedektör çıktısını taşıyan veri yapısı."""

    predicted_grid: np.ndarray  # (H, W) uint8: 0=toprak, 1=ürün, 2=yabancı ot
    weed_mask: np.ndarray       # (H, W) bool: tespit edilen yabancı ot hücreleri
    confidence: np.ndarray        # (H, W) float32: [0.0, 1.0] arası güven puanı
    error_rate: float           # Kullanılan hedef hata oranı
    fp_count: int               # Yanlış pozitif hücre sayısı
    fn_count: int               # Yanlış negatif hücre sayısı


class SimulatedWeedDetector:
    """Hata oranı ve güven puanı üreten simüle dedektör."""

    def __init__(
        self,
        error_rate: float = 0.0,
        fp_ratio: float = 0.5,
        seed: int | None = None,
        min_confidence: float = 0.50,
        max_confidence: float = 0.99,
    ) -> None:
        self.error_rate = float(error_rate)
        self.fp_ratio = float(fp_ratio)
        self.min_confidence = float(min_confidence)
        self.max_confidence = float(max_confidence)
        self._base_seed = seed
        self._rng = np.random.default_rng(seed)
        self._validate_params()

    def _validate_params(self) -> None:
        if not (0.0 <= self.error_rate <= 1.0):
            raise ValueError(f"error_rate [0.0, 1.0] aralığında olmalı, gelen: {self.error_rate}")
        if not (0.0 <= self.fp_ratio <= 1.0):
            raise ValueError(f"fp_ratio [0.0, 1.0] aralığında olmalı, gelen: {self.fp_ratio}")
        if not (0.0 <= self.min_confidence <= self.max_confidence <= 1.0):
            raise ValueError(
                "Güven aralığı geçersiz: 0.0 <= min_confidence <= max_confidence <= 1.0 olmalı."
            )

    def set_error_rate(self, error_rate: float) -> None:
        """Çalışma sırasında hata oranını günceller (%0, %10, %20, %30 vb.)."""
        self.error_rate = float(error_rate)
        self._validate_params()

    def reset_rng(self, seed: int | None = None) -> None:
        """Rastgele sayı üreticisini verilen seed veya başlangıç seed'i ile sıfırlar."""
        target_seed = self._base_seed if seed is None else seed
        self._base_seed = target_seed
        self._rng = np.random.default_rng(target_seed)

    def _validate_grid(self, grid: np.ndarray) -> np.ndarray:
        arr = np.asarray(grid)
        if arr.ndim != 2:
            raise ValueError(f"Beklenen 2D ızgara, gelen boyut: {arr.ndim}D")
        if arr.size == 0:
            raise ValueError("Boş ızgara verilemez.")
        uniques = set(np.unique(arr).tolist())
        if not uniques.issubset(set(VALID_CLASSES)):
            raise ValueError(
                f"Geçersiz sınıf değerleri bulundu: {sorted(uniques)}. "
                f"Yalnızca {VALID_CLASSES} değerleri kabul edilir."
            )
        return arr.astype(np.uint8, copy=False)

    def detect(
        self,
        grid: np.ndarray,
        error_rate: float | None = None,
        seed: int | None = None,
        view_mask: np.ndarray | None = None,
    ) -> DetectionResult:
        """Verilen gerçek ızgara üzerinde gürültülü ot tespiti ve güven puanı üretir.

        Args:
            grid: Gerçek etiket matrisi (0: toprak, 1: ürün, 2: yabancı ot).
            error_rate: Bu çağrıya özel hata oranı; verilmezse sınıfın error_rate değeri kullanılır.
            seed: Bu çağrıya özel seed; verilmezse mevcut RNG akışı sürdürülür.
            view_mask: İsteğe bağlı (H, W) bool maskesi. Verilirse yalnızca True olan
                hücrelerde hata/tespit uygulanır; diğer hücreler gerçek halini korur.
        """
        gt = self._validate_grid(grid)
        rate = self.error_rate if error_rate is None else float(error_rate)
        if not (0.0 <= rate <= 1.0):
            raise ValueError(f"error_rate [0.0, 1.0] aralığında olmalı, gelen: {rate}")

        rng = np.random.default_rng(seed) if seed is not None else self._rng

        if view_mask is not None:
            active_mask = np.asarray(view_mask, dtype=bool)
            if active_mask.shape != gt.shape:
                raise ValueError(
                    f"view_mask boyutu {active_mask.shape}, ızgara boyutu {gt.shape} ile uyuşmuyor."
                )
        else:
            active_mask = np.ones(gt.shape, dtype=bool)

        gt_weeds = gt == CLASS_WEED
        gt_non_weeds = ~gt_weeds

        num_active = int(np.sum(active_mask))
        target_errors = int(round(num_active * rate))

        # Yanlış negatif (FN): gerçek ot (2) iken ot değil olarak etiketlenecek hücreler
        fn_candidates = np.argwhere(active_mask & gt_weeds)
        # Yanlış pozitif (FP): ot değil (0 veya 1) iken ot (2) olarak etiketlenecek hücreler
        fp_candidates = np.argwhere(active_mask & gt_non_weeds)

        desired_fp = int(round(target_errors * self.fp_ratio))
        desired_fn = target_errors - desired_fp

        actual_fn = min(desired_fn, len(fn_candidates))
        remaining_after_fn = target_errors - actual_fn
        actual_fp = min(max(desired_fp, remaining_after_fn), len(fp_candidates))
        # Toplam hatayı mümkün olduğunca target_errors seviyesinde tut
        if actual_fp + actual_fn < target_errors:
            extra_fn = min(target_errors - (actual_fp + actual_fn), len(fn_candidates) - actual_fn)
            actual_fn += extra_fn

        pred = gt.copy()
        error_map = np.zeros(gt.shape, dtype=bool)

        if actual_fn > 0:
            fn_idx = rng.choice(len(fn_candidates), size=actual_fn, replace=False)
            for r, c in fn_candidates[fn_idx]:
                # Gerçek ot kaçırıldı: toprak (0) veya ürün (1) olarak sınıflandır
                # Ürün üzerinde yanlışlıkla ot çıkmışsa önce ürünü koru, değilse toprak yap
                pred[r, c] = CLASS_SOIL
                error_map[r, c] = True

        if actual_fp > 0:
            fp_idx = rng.choice(len(fp_candidates), size=actual_fp, replace=False)
            for r, c in fp_candidates[fp_idx]:
                pred[r, c] = CLASS_WEED
                error_map[r, c] = True

        # Güven puanı (confidence): hata oranı arttıkça genel güven düşer;
        # hata yapılan (veya şüpheli) hücrelerde güven puanı daha düşük olur.
        base_conf = self.max_confidence - rate * (self.max_confidence - self.min_confidence)
        jitter = rng.uniform(-0.04, 0.04, size=gt.shape).astype(np.float32)
        confidence = np.clip(base_conf + jitter, self.min_confidence, self.max_confidence).astype(
            np.float32
        )

        # Hatalı etiketlenen hücrelerde güven puanını belirgin şekilde düşür
        if np.any(error_map):
            low_conf_cap = max(self.min_confidence, min(0.65, base_conf - 0.15))
            low_conf_floor = self.min_confidence
            if low_conf_floor > low_conf_cap:
                low_conf_floor = low_conf_cap
            err_conf = rng.uniform(low_conf_floor, low_conf_cap, size=int(np.sum(error_map)))
            confidence[error_map] = np.clip(err_conf.astype(np.float32), 0.0, 1.0)

        # Aktif olmayan hücrelerde (görüş alanı dışı) güven puanı 0.0 olsun
        if view_mask is not None:
            confidence = np.where(active_mask, confidence, 0.0).astype(np.float32)

        weed_mask = pred == CLASS_WEED
        return DetectionResult(
            predicted_grid=pred,
            weed_mask=weed_mask,
            confidence=confidence,
            error_rate=rate,
            fp_count=int(actual_fp),
            fn_count=int(actual_fn),
        )

    def __call__(
        self,
        grid: np.ndarray,
        error_rate: float | None = None,
        seed: int | None = None,
        view_mask: np.ndarray | None = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Kısa çağrı arayüzü: (predicted_grid, confidence) döndürür."""
        res = self.detect(grid=grid, error_rate=error_rate, seed=seed, view_mask=view_mask)
        return res.predicted_grid, res.confidence