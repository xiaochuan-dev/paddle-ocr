
import json
import shutil
from pathlib import Path

import pymupdf
from PIL import Image
from huggingface_hub import HfApi, hf_hub_download
from paddleocr import LayoutDetection, FormulaRecognition


# ============================================================
# 1. 配置
# ============================================================

REPO_ID = "xiaochuan-dev/raw-pdf"
REPO_TYPE = "dataset"

# Hugging Face 数据集中的 PDF 完整路径
PDF_REPO_PATH = "26李林880题-试题册（数一）.pdf"

# Hugging Face Token，公开数据集留空
HF_TOKEN = None

# GPU
DEVICE = "gpu:0"

# PDF 渲染分辨率
RENDER_DPI = 250

# 模型
LAYOUT_MODEL_NAME = "PP-DocLayout-L"
FORMULA_MODEL_NAME = "PP-FormulaNet_plus-M"

# 公式检测阈值
DETECTION_THRESHOLD = 0.35

# 裁剪边界扩展
CROP_PADDING_X = 0.025
CROP_PADDING_Y = 0.08

# 公式识别批量大小
BATCH_SIZE = 32

# 输出目录
PDF_DIR = Path("./data/pdf")
PAGE_DIR = Path("./data/pages")
FORMULA_DIR = Path("./data/formulas")
LABEL_DIR = Path("./data/labels")


# ============================================================
# 2. 创建目录
# ============================================================

for directory in [
    PDF_DIR,
    PAGE_DIR,
    FORMULA_DIR,
    LABEL_DIR,
]:
    directory.mkdir(
        parents=True,
        exist_ok=True,
    )


# ============================================================
# 3. 获取 Hugging Face PDF 文件列表
# ============================================================

def list_pdf_files():

    api = HfApi(token=HF_TOKEN)

    files = api.list_repo_files(
        repo_id=REPO_ID,
        repo_type=REPO_TYPE,
    )

    pdf_files = [
        filename
        for filename in files
        if filename.lower().endswith(".pdf")
    ]

    print("\n========== 数据集 PDF 文件 ==========")

    for index, filename in enumerate(pdf_files):
        print(f"[{index}] {filename}")

    print(f"\n共找到 {len(pdf_files)} 个 PDF")

    return pdf_files


# ============================================================
# 4. 下载指定 PDF
# ============================================================

def download_pdf():

    pdf_files = list_pdf_files()

    if PDF_REPO_PATH not in pdf_files:
        raise FileNotFoundError(
            f"数据集中不存在：{PDF_REPO_PATH}"
        )

    filename = Path(PDF_REPO_PATH).name

    local_path = PDF_DIR / filename

    if local_path.exists():

        print(f"\n[跳过下载] {local_path}")

        return local_path

    print(f"\n[下载] {PDF_REPO_PATH}")

    downloaded_path = hf_hub_download(
        repo_id=REPO_ID,
        repo_type=REPO_TYPE,
        filename=PDF_REPO_PATH,
        token=HF_TOKEN,
        local_dir=str(PDF_DIR),
    )

    downloaded_path = Path(downloaded_path)

    if downloaded_path.resolve() != local_path.resolve():

        shutil.copy2(
            downloaded_path,
            local_path,
        )

    print(f"[下载完成] {local_path}")

    return local_path


# ============================================================
# 5. 使用 PyMuPDF 渲染 PDF
# ============================================================

def render_pdf(pdf_path):

    pdf_name = Path(pdf_path).stem

    output_dir = PAGE_DIR / pdf_name

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    document = pymupdf.open(str(pdf_path))

    page_paths = []

    zoom = RENDER_DPI / 72

    matrix = pymupdf.Matrix(
        zoom,
        zoom,
    )

    print("\n========== PDF 渲染 ==========")

    try:

        total_pages = len(document)

        for page_index, page in enumerate(document):

            page_number = page_index + 1

            output_path = (
                output_dir / f"page_{page_number}.png"
            )

            if not output_path.exists():

                pix = page.get_pixmap(
                    matrix=matrix,
                    colorspace=pymupdf.csRGB,
                    alpha=False,
                    annots=True,
                )

                pix.save(str(output_path))

            page_paths.append(output_path)

            print(
                f"[渲染] {page_number}/{total_pages}"
            )

    finally:

        document.close()

    return page_paths


# ============================================================
# 6. 初始化模型
# ============================================================

def load_models():

    print("\n========== 加载模型 ==========")

    print("[加载] PP-DocLayout")

    layout_model = LayoutDetection(
        model_name=LAYOUT_MODEL_NAME,
        device=DEVICE,
    )

    print("[加载] PP-FormulaNet")

    formula_model = FormulaRecognition(
        model_name=FORMULA_MODEL_NAME,
        device=DEVICE,
    )

    print("[完成] 模型加载完成")

    return layout_model, formula_model


# ============================================================
# 7. 解析模型返回结果
# ============================================================

def get_result_dict(result):

    data = result.json

    if isinstance(data, str):
        data = json.loads(data)

    if not isinstance(data, dict):
        raise TypeError(
            f"无法解析模型结果：{type(data)}"
        )

    if isinstance(data.get("res"), dict):
        data = data["res"]

    return data


# ============================================================
# 8. PP-DocLayout 公式检测
# ============================================================

def detect_formulas(
    layout_model,
    image_path,
):

    results = layout_model.predict(
        input=str(image_path),
        batch_size=1,
        threshold=DETECTION_THRESHOLD,
        layout_nms=True,
    )

    formula_boxes = []

    for result in results:

        data = get_result_dict(result)

        boxes = data.get("boxes", [])

        for item in boxes:

            label = str(
                item.get("label", "")
            ).strip().lower()

            if label not in {
                "formula",
                "inline_formula",
                "display_formula",
            }:
                continue

            score = float(
                item.get("score", 0)
            )

            if score < DETECTION_THRESHOLD:
                continue

            coordinate = item.get("coordinate")

            if (
                not coordinate
                or len(coordinate) != 4
            ):
                continue

            formula_boxes.append({
                "coordinate": coordinate,
                "score": score,
                "label": label,
            })

    # 阅读顺序排序
    formula_boxes.sort(
        key=lambda item: (
            round(item["coordinate"][1] / 15),
            item["coordinate"][0],
        )
    )

    return formula_boxes


# ============================================================
# 9. 裁剪公式
# ============================================================

def crop_formula(
    image_path,
    coordinate,
    output_path,
):

    with Image.open(image_path) as source:

        image = source.convert("RGB")

    width, height = image.size

    x1, y1, x2, y2 = coordinate

    # 扩展裁剪区域
    padding_x = (
        x2 - x1
    ) * CROP_PADDING_X

    padding_y = (
        y2 - y1
    ) * CROP_PADDING_Y

    x1 = max(
        0,
        int(x1 - padding_x),
    )

    y1 = max(
        0,
        int(y1 - padding_y),
    )

    x2 = min(
        width,
        int(x2 + padding_x),
    )

    y2 = min(
        height,
        int(y2 + padding_y),
    )

    if x2 <= x1 or y2 <= y1:
        return False

    cropped = image.crop(
        (x1, y1, x2, y2)
    )

    cropped.save(
        output_path,
        format="PNG",
    )

    return True


# ============================================================
# 10. 单张公式识别（批量失败时备用）
# ============================================================

def recognize_single(
    formula_model,
    image_path,
):

    results = formula_model.predict(
        input=str(image_path),
        batch_size=1,
    )

    for result in results:

        data = get_result_dict(result)

        latex = data.get(
            "rec_formula",
            "",
        )

        return str(latex).strip() if latex else ""

    return ""


# ============================================================
# 11. 批量公式识别
# ============================================================

def recognize_batch(
    formula_model,
    tasks,
):

    image_paths = [
        str(item["image_path"])
        for item in tasks
    ]

    # 一次提交多张图片
    results = formula_model.predict(
        input=image_paths,
        batch_size=BATCH_SIZE,
    )

    results = list(results)

    if len(results) != len(tasks):

        raise RuntimeError(
            f"批量识别结果数量不匹配："
            f"输入 {len(tasks)} 张，"
            f"输出 {len(results)} 条"
        )

    outputs = []

    # 按输入顺序对应输出
    for result in results:

        data = get_result_dict(result)

        latex = data.get(
            "rec_formula",
            "",
        )

        outputs.append(
            str(latex).strip() if latex else ""
        )

    return outputs


# ============================================================
# 12. 保存识别结果
# ============================================================

def save_label(
    latex,
    output_path,
):

    output_path.write_text(
        latex + "\n",
        encoding="utf-8",
    )


# ============================================================
# 13. 第一阶段：遍历所有页面并裁剪全部公式
# ============================================================

def detect_and_crop_all(
    layout_model,
    page_paths,
    pdf_name,
    formula_dir,
):

    tasks = []

    stats = {
        "detected": 0,
        "cropped": 0,
        "failed": 0,
        "pages": {},
    }

    print("\n")
    print("=" * 60)
    print("第一阶段：检测并裁剪全部公式")
    print("=" * 60)

    for page_index, page_path in enumerate(page_paths):

        page_number = page_index + 1

        print(
            f"\n[页面] {page_number}/{len(page_paths)}"
        )

        # 检测当前页全部公式
        boxes = detect_formulas(
            layout_model,
            page_path,
        )

        print(
            f"[检测] 找到 {len(boxes)} 个公式"
        )

        # 每页独立编号
        formula_index = 0

        stats["pages"][str(page_number)] = {
            "detected": len(boxes),
            "cropped": 0,
            "failed": 0,
            "recognized": 0,
        }

        for item in boxes:

            formula_index += 1

            stats["detected"] += 1

            # PDF名称_page_PDF页码_页内公式序号
            base_name = (
                f"{pdf_name}_page_"
                f"{page_number}_{formula_index}"
            )

            image_path = (
                formula_dir / f"{base_name}.png"
            )

            label_path = (
                LABEL_DIR / pdf_name / f"{base_name}.txt"
            )

            try:

                success = crop_formula(
                    page_path,
                    item["coordinate"],
                    image_path,
                )

                if not success:

                    stats["failed"] += 1

                    stats["pages"][
                        str(page_number)
                    ]["failed"] += 1

                    continue

                stats["cropped"] += 1

                stats["pages"][
                    str(page_number)
                ]["cropped"] += 1

                # 记录图片和对应标签路径
                tasks.append({
                    "page_number": page_number,
                    "formula_index": formula_index,
                    "image_path": image_path,
                    "label_path": label_path,
                })

            except Exception as error:

                stats["failed"] += 1

                stats["pages"][
                    str(page_number)
                ]["failed"] += 1

                print(
                    f"[裁剪失败] {base_name}: {error}"
                )

        print(
            f"[完成] 第 {page_number} 页，"
            f"成功裁剪 "
            f"{stats['pages'][str(page_number)]['cropped']} 个"
        )

    print("\n========== 第一阶段完成 ==========")

    print(f"检测总数：{stats['detected']}")
    print(f"裁剪成功：{stats['cropped']}")
    print(f"裁剪失败：{stats['failed']}")

    return tasks, stats


# ============================================================
# 14. 第二阶段：批量识别所有公式
# ============================================================

def recognize_all(
    formula_model,
    tasks,
    stats,
):

    total = len(tasks)

    if total == 0:

        print("\n[提示] 没有需要识别的公式")

        return

    print("\n")
    print("=" * 60)
    print("第二阶段：批量识别全部公式")
    print("=" * 60)

    print(f"公式总数：{total}")
    print(f"批量大小：{BATCH_SIZE}")
    print(
        f"预计批次数："
        f"{(total + BATCH_SIZE - 1) // BATCH_SIZE}"
    )

    batch_count = (
        total + BATCH_SIZE - 1
    ) // BATCH_SIZE

    for batch_index in range(batch_count):

        start = batch_index * BATCH_SIZE

        end = min(
            start + BATCH_SIZE,
            total,
        )

        batch_tasks = tasks[start:end]

        print(
            f"\n[批次] {batch_index + 1}/{batch_count} "
            f"图片 {start + 1}-{end}/{total}"
        )

        # ----------------------------------------------------
        # 批量推理
        # ----------------------------------------------------

        try:

            latex_results = recognize_batch(
                formula_model,
                batch_tasks,
            )

            # 保存结果
            for task, latex in zip(
                batch_tasks,
                latex_results,
            ):

                if not latex:

                    stats["failed"] += 1

                    stats["pages"][
                        str(task["page_number"])
                    ]["failed"] += 1

                    print(
                        f"[空结果] {task['image_path'].name}"
                    )

                    continue

                save_label(
                    latex,
                    task["label_path"],
                )

                stats["recognized"] += 1

                stats["pages"][
                    str(task["page_number"])
                ]["recognized"] += 1

                print(
                    f"[成功] {task['image_path'].name}"
                )

        # ----------------------------------------------------
        # 批量推理失败时，回退到单张识别
        # ----------------------------------------------------

        except Exception as error:

            print(
                f"[批量识别异常] {error}"
            )

            print(
                "[备用模式] 当前批次改为逐张识别"
            )

            for task in batch_tasks:

                try:

                    latex = recognize_single(
                        formula_model,
                        task["image_path"],
                    )

                    if not latex:

                        stats["failed"] += 1

                        stats["pages"][
                            str(task["page_number"])
                        ]["failed"] += 1

                        continue

                    save_label(
                        latex,
                        task["label_path"],
                    )

                    stats["recognized"] += 1

                    stats["pages"][
                        str(task["page_number"])
                    ]["recognized"] += 1

                    print(
                        f"[成功] {task['image_path'].name}"
                    )

                except Exception as single_error:

                    stats["failed"] += 1

                    stats["pages"][
                        str(task["page_number"])
                    ]["failed"] += 1

                    print(
                        f"[识别失败] "
                        f"{task['image_path'].name}: "
                        f"{single_error}"
                    )

        print(
            f"[进度] 已完成 {end}/{total}"
        )


# ============================================================
# 15. 处理指定 PDF
# ============================================================

def process_pdf():

    # 下载 PDF
    pdf_path = download_pdf()

    pdf_name = Path(pdf_path).stem

    # 输出目录
    formula_dir = FORMULA_DIR / pdf_name
    label_dir = LABEL_DIR / pdf_name

    formula_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    label_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # PDF 渲染
    page_paths = render_pdf(pdf_path)

    # 初始化模型
    layout_model, formula_model = load_models()

    # 统计信息
    stats = {
        "pdf": str(pdf_path),
        "total_pages": len(page_paths),
        "detected": 0,
        "cropped": 0,
        "recognized": 0,
        "failed": 0,
        "pages": {},
    }

    # ========================================================
    # 第一阶段：先裁剪所有公式
    # ========================================================

    tasks, crop_stats = detect_and_crop_all(
        layout_model=layout_model,
        page_paths=page_paths,
        pdf_name=pdf_name,
        formula_dir=formula_dir,
    )

    stats["detected"] = crop_stats["detected"]
    stats["cropped"] = crop_stats["cropped"]
    stats["failed"] = crop_stats["failed"]
    stats["pages"] = crop_stats["pages"]

    # ========================================================
    # 第二阶段：批量识别
    # ========================================================

    recognize_all(
        formula_model=formula_model,
        tasks=tasks,
        stats=stats,
    )

    # ========================================================
    # 保存统计信息
    # ========================================================

    stats_path = label_dir / "statistics.json"

    stats_path.write_text(
        json.dumps(
            stats,
            ensure_ascii=False,
            indent=4,
        ),
        encoding="utf-8",
    )

    # ========================================================
    # 输出统计
    # ========================================================

    print("\n")
    print("=" * 60)
    print("全部处理完成")
    print("=" * 60)

    print(f"PDF：{pdf_path}")
    print(f"总页数：{stats['total_pages']}")
    print(f"检测公式：{stats['detected']}")
    print(f"裁剪成功：{stats['cropped']}")
    print(f"识别成功：{stats['recognized']}")
    print(f"失败数量：{stats['failed']}")

    print(f"\nPDF 目录：{PDF_DIR}")
    print(f"页面目录：{PAGE_DIR / pdf_name}")
    print(f"公式图片目录：{formula_dir}")
    print(f"公式标签目录：{label_dir}")
    print(f"统计文件：{stats_path}")


# ============================================================
# 16. 程序入口
# ============================================================

if __name__ == "__main__":

    process_pdf()
