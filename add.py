
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

# =========================
# 配置
# =========================

FORMULAS_DIR = Path("./data/formulas")
LABELS_DIR = Path("./data/labels")

OUTPUT_FILE = Path("./data/formula_dataset.parquet")

RECURSIVE = True
SKIP_EMPTY_LABELS = True

COMPRESSION = "zstd"


# =========================
# 文件扫描
# =========================

def get_files(directory, extensions):

    iterator = directory.rglob("*") if RECURSIVE else directory.glob("*")

    return [
        p for p in iterator
        if p.is_file() and p.suffix.lower() in extensions
    ]


# =========================
# 图片读取
# =========================

def read_formula_image(image_path):

    with Image.open(image_path) as image:

        # 灰度化
        image = image.convert("L")

        # 转换为 NumPy uint8 数组
        array = np.asarray(image, dtype=np.uint8)

        # NumPy 原始位图 bytes
        image_bytes = array.tobytes()

        return image_bytes


# =========================
# 标签读取
# =========================

def read_label(label_path):

    return label_path.read_text(
        encoding="utf-8"
    ).strip()


# =========================
# 主流程
# =========================

def main():

    if not FORMULAS_DIR.exists():
        raise FileNotFoundError(FORMULAS_DIR)

    if not LABELS_DIR.exists():
        raise FileNotFoundError(LABELS_DIR)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    print("========== 扫描文件 ==========")

    formula_files = get_files(
        FORMULAS_DIR,
        {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
    )

    label_files = get_files(
        LABELS_DIR,
        {".txt"}
    )

    formula_map = {
        p.relative_to(FORMULAS_DIR).with_suffix("").as_posix(): p
        for p in formula_files
    }

    label_map = {
        p.relative_to(LABELS_DIR).with_suffix("").as_posix(): p
        for p in label_files
    }

    matched_keys = sorted(
        set(formula_map) & set(label_map)
    )

    print(f"图片数量: {len(formula_map)}")
    print(f"标签数量: {len(label_map)}")
    print(f"匹配数量: {len(matched_keys)}")

    print("\n========== 开始转换 ==========")

    formula_bytes_list = []
    labels_list = []

    skipped = 0
    failed = 0

    for index, key in enumerate(matched_keys, start=1):

        try:

            image_path = formula_map[key]
            label_path = label_map[key]

            label = read_label(label_path)

            if SKIP_EMPTY_LABELS and not label:
                skipped += 1
                continue

            image_bytes = read_formula_image(image_path)

            formula_bytes_list.append(image_bytes)
            labels_list.append(label)

        except Exception as e:

            failed += 1
            print(f"[ERROR] {key}: {e}")

        if index % 1000 == 0:

            print(
                f"进度: {index}/{len(matched_keys)} "
                f"成功: {len(labels_list)} "
                f"跳过: {skipped} "
                f"失败: {failed}"
            )

    print("\n========== 写入 Parquet ==========")

    table = pa.table({

        "formulas": pa.array(
            formula_bytes_list,
            type=pa.binary()
        ),

        "labels": pa.array(
            labels_list,
            type=pa.string()
        )

    })

    pq.write_table(
        table,
        OUTPUT_FILE,
        compression=COMPRESSION
    )

    print("\n========== 完成 ==========")

    print(f"输出文件: {OUTPUT_FILE}")
    print(f"样本数量: {len(labels_list)}")
    print(f"跳过数量: {skipped}")
    print(f"失败数量: {failed}")
    print(
        f"文件大小: "
        f"{OUTPUT_FILE.stat().st_size / 1024 / 1024:.2f} MB"
    )


if __name__ == "__main__":
    main()
