import numpy as np
from PIL import Image

from core.operators import FilterDefinition, OperatorConfig, OperatorContext, OperatorResult, register_operator


@register_operator
class PhashOperator:
    @property
    def config(self) -> OperatorConfig:
        return OperatorConfig(
            name="phash",
            display_name="Perceptual Hash",
            category="quality",
            description="Computes a perceptual hash for deduplication.",
        )

    @property
    def filter_definitions(self) -> list[FilterDefinition]:
        return []

    def execute(self, ctx: OperatorContext) -> OperatorResult:
        try:
            import imagehash

            pil_img = Image.fromarray(ctx.image_rgb)
            phash = str(imagehash.phash(pil_img))

            return OperatorResult(data={"phash": phash})
        except ImportError:
            return OperatorResult(error="imagehash missing")


@register_operator
class SubjectMaskAreaOperator:
    @property
    def config(self) -> OperatorConfig:
        return OperatorConfig(
            name="mask_area",
            display_name="Subject Mask Area",
            category="quality",
            description="Measures percentage of image covered by the subject mask.",
            requires_mask=True,
        )

    @property
    def filter_definitions(self) -> list[FilterDefinition]:
        from core.operators.base import FilterDefinition

        return [
            FilterDefinition(
                key="mask_area_pct",
                filter_type="min",
                metadata_path=("mask_area_pct",),
                default_min=1.0,
                enabled_key="mask_area_enabled",
                reason_low="mask_too_small",
                histogram_range=(0.0, 100.0),
            )
        ]

    def execute(self, ctx: OperatorContext) -> OperatorResult:
        if ctx.mask is None:
            return OperatorResult(metrics={"mask_area_pct": 0.0}, warnings=["Missing mask"])

        h, w = ctx.mask.shape[:2]
        total_area = h * w
        if total_area == 0:
            return OperatorResult(metrics={"mask_area_pct": 0.0})

        mask_pixels = np.sum(ctx.mask > 128)
        pct = (mask_pixels / total_area) * 100.0

        return OperatorResult(metrics={"mask_area_pct": float(pct)})
