
import os
import json
from pathlib import Path
from typing import List, Union

import numpy as np
from PIL import Image
from paddleocr import PaddleOCRVL


def extract_formulas_from_images(
    image_list: List[Union[str, Path]],
    output_dir: str = "formula_crops",
    batch_size: int = 4,
    margin: int = 6,
    save_crops: bool = True,
    save_json: bool = True,
):
    """
    使用 PaddleOCR-VL-1.6 检测公式区域并识别 LaTeX。

    参数:
        image_list: 图片路径列表
        output_dir: 公式裁剪图片保存目录
        batch_size: 每批输入的页面数量
        margin: 裁剪边界扩展像素
        save_crops: 是否保存公式图片
        save_json: 是否保存识别结果 JSON
    """

    output_dir = Path(output_dir)

    if save_crops:
        output_dir.mkdir(parents=True, exist_ok=True)

    if save_json:
        output_dir.mkdir(parents=True, exist_ok=True)

    # 初始化 PaddleOCR-VL-1.6
    pipeline = PaddleOCRVL(
        pipeline_version="v1.6",
        device="gpu:0",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_layout_detection=True,
    )

    all_results = []

    total_images = len(image_list)

    # 分批输入多张图片
    for batch_start in range(0, total_images, batch_size):

        batch_paths = image_list[
            batch_start:batch_start + batch_size
        ]

        print(
            f"\n正在处理批次 "
            f"{batch_start // batch_size + 1}，"
            f"图片数量：{len(batch_paths)}"
        )

        # 关键：一次性输入多张图片
        outputs = pipeline.predict(
            [str(p) for p in batch_paths]
        )

        for img_idx, (img_path, output) in enumerate(
            zip(batch_paths, outputs)
        ):

            img_path = Path(img_path)

            print(f"\n正在处理：{img_path.name}")

            original_img = Image.open(img_path).convert("RGB")

            # 获取结构化识别结果
            result_json = output.json

            # 兼容结果外层包装
            if "res" in result_json:
                result_json = result_json["res"]

            parsing_results = result_json.get(
                "parsing_res_list", []
            )

            formula_results = []

            for box_idx, item in enumerate(parsing_results):

                label = str(
                    item.get("block_label", "")
                ).lower()

                # 仅提取公式区域
                if "formula" not in label:
                    continue

                bbox = item.get("block_bbox")

                if bbox is None:
                    continue

                bbox = np.asarray(bbox).reshape(-1)

                if len(bbox) < 4:
                    continue

                # 坐标格式：[x1, y1, x2, y2]
                x1, y1, x2, y2 = map(
                    float, bbox[:4]
                )

                # 扩大裁剪边界
                left = max(
                    0, int(x1) - margin
                )
                top = max(
                    0, int(y1) - margin
                )
                right = min(
                    original_img.width,
                    int(x2) + margin
                )
                bottom = min(
                    original_img.height,
                    int(y2) + margin
                )

                if right <= left or bottom <= top:
                    continue

                # 裁剪公式图片
                formula_img = original_img.crop(
                    (left, top, right, bottom)
                )

                crop_path = None

                if save_crops:
                    crop_filename = (
                        f"{img_path.stem}_formula_"
                        f"{box_idx:03d}.png"
                    )

                    crop_path = output_dir / crop_filename

                    formula_img.save(crop_path)

                # 获取公式识别内容
                latex = str(
                    item.get("block_content", "")
                ).strip()

                formula_results.append({
                    "latex": latex,
                    "type": label,
                    "bbox": [
                        left, top, right, bottom
                    ],
                    "crop_path": (
                        str(crop_path)
                        if crop_path else None
                    ),
                })

            page_result = {
                "image_index": batch_start + img_idx,
                "image_name": img_path.stem,
                "formulas": formula_results,
                "formula_count": len(formula_results),
            }

            all_results.append(page_result)

            print(
                f"  检测到 {len(formula_results)} 个公式"
            )

            # 保存单页 JSON
            if save_json:
                json_path = (
                    output_dir /
                    f"{img_path.stem}_formulas.json"
                )

                with open(
                    json_path,
                    "w",
                    encoding="utf-8"
                ) as f:
                    json.dump(
                        page_result,
                        f,
                        ensure_ascii=False,
                        indent=2,
                    )

    return all_results
if __name__ == "__main__":
    imgs = [
        './imgs/page_008_formula_60.png'
    ]

    extract_formulas_from_images(imgs)