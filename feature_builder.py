import json
import math
import pickle
import re
from pathlib import Path

import pandas as pd
from lightfm.data import Dataset
from scipy.sparse import coo_matrix, csr_matrix

from data_loader import load_data
from interaction_builder import build_interactions


# ============================================================
# 1. 基础配置
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"

MODEL_DATA_PATH = ARTIFACTS_DIR / "model_data.pkl"
REPORT_PATH = ARTIFACTS_DIR / "feature_report.json"


# ============================================================
# 2. 通用数据处理
# ============================================================

def is_missing(value):
    """安全判断数据库或 pandas 返回的空值。"""

    if value is None:
        return True

    try:
        result = pd.isna(value)

        # 避免 dict、list 等复杂对象造成布尔判断异常。
        if isinstance(result, bool):
            return result

        if hasattr(result, "item") and getattr(result, "ndim", 1) == 0:
            return bool(result.item())

        return False

    except (TypeError, ValueError):
        return False


def normalize_category(value):
    """
    将类别转换为稳定的特征名称。

    示例：
        "TV Short" -> "tv-short"
        "Action"   -> "action"
        "Sci-Fi"   -> "sci-fi"
    """

    if is_missing(value):
        return None

    value = str(value).strip().lower()

    if not value:
        return None

    value = re.sub(r"[\s/]+", "-", value)
    value = re.sub(r"[^\w-]", "", value, flags=re.UNICODE)
    value = value.strip("-_")

    return value or None


def normalize_user_id(value):
    """
    User 实体使用 Long 主键，所以将用户 ID 统一为整数。
    """

    if is_missing(value):
        raise ValueError("发现空 user_id。")

    try:
        numeric_value = float(value)
        result = int(numeric_value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(
            f"无法将 user_id 转换为整数：{value!r}"
        ) from exc

    if not math.isfinite(numeric_value) or numeric_value != result:
        raise ValueError(f"user_id 不是有效整数：{value!r}")

    return result


# ============================================================
# 3. 年份分桶
# ============================================================

def get_year_bucket(value):
    """
    将具体年份转换为类别特征，避免每个年份都成为一个孤立特征。

    1970 -> before-1980
    1995 -> 1990-1999
    2012 -> 2010-2014
    2026 -> 2025-2029
    """

    if is_missing(value):
        return None

    try:
        numeric_value = float(value)
        year = int(numeric_value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"无效的 release_year：{value!r}") from exc

    if not math.isfinite(numeric_value) or numeric_value != year:
        raise ValueError(f"无效的 release_year：{value!r}")

    if year < 1980:
        return "before-1980"

    if year < 2000:
        start = (year // 10) * 10
        return f"{start}-{start + 9}"

    start = (year // 5) * 5
    return f"{start}-{start + 4}"


# ============================================================
# 4. 解析 anime.tags JSON
# ============================================================

def parse_tags(value, anime_id):
    """
    将 tags 转换成字符串列表。

    兼容以下常见格式：
        ["action", "romance"]
        [{"name": "action"}, {"slug": "romance"}]
        {"tags": ["action", "romance"]}

    如果 JSON 字符串本身无效，会明确报错，
    避免悄悄丢失动漫标签。
    """

    if is_missing(value):
        return []

    if isinstance(value, str):
        if not value.strip():
            return []

        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"动漫 {anime_id} 的 tags 不是有效 JSON：{value!r}"
            ) from exc

    result = []

    def visit(node):
        if is_missing(node):
            return

        if isinstance(node, str):
            normalized = normalize_category(node)

            if normalized:
                result.append(normalized)

            return

        if isinstance(node, list):
            for item in node:
                visit(item)

            return

        if isinstance(node, dict):
            # 优先使用真正具有标签含义的字段。
            preferred_keys = (
                "slug",
                "name",
                "tag",
                "value",
                "label",
            )

            for key in preferred_keys:
                if key in node and not is_missing(node[key]):
                    visit(node[key])
                    return

            # 兼容外层包含 tags/items/values 的 JSON 对象。
            for key in ("tags", "items", "values"):
                if key in node:
                    visit(node[key])
                    return

            return

    visit(value)

    # 一个动漫的同名标签只保留一次。
    return sorted(set(result))


# ============================================================
# 5. 构建动漫内容特征
# ============================================================

def build_anime_feature_tokens(data):
    """
    为每部动漫构建特征集合。

    使用：
        genre:<slug>
        tag:<tag>
        type:<anime_type>
        season:<season>
        year:<年份区间>
        status:<anime_status>

    is_adult 不作为普通推荐偏好特征处理，
    它应该在推荐候选阶段作为强制过滤条件。
    """

    anime_df = data["anime"]
    genres_df = data["genres"]

    features_by_anime = {
        str(anime_id): set()
        for anime_id in anime_df["id"]
    }

    # 5.1 单部动漫的基本类别特征
    for _, row in anime_df.iterrows():
        anime_id = str(row["id"])
        features = features_by_anime[anime_id]

        category_fields = {
            "anime_type": "type",
            "season": "season",
            "anime_status": "status",
        }

        for column, prefix in category_fields.items():
            token = normalize_category(row[column])

            if token:
                features.add(f"{prefix}:{token}")

        year_bucket = get_year_bucket(row["release_year"])

        if year_bucket:
            features.add(f"year:{year_bucket}")

        for tag in parse_tags(row["tags"], anime_id):
            features.add(f"tag:{tag}")

    # 5.2 通过 anime_genres 关联表添加类型特征
    known_anime_ids = set(features_by_anime)

    for _, row in genres_df.iterrows():
        anime_id = str(row["anime_id"])

        if anime_id not in known_anime_ids:
            raise ValueError(
                f"anime_genres 引用了不存在的动漫：{anime_id}"
            )

        slug = normalize_category(row["genre_slug"])

        # slug 为空时，使用 genres.name 作为备用。
        if not slug:
            slug = normalize_category(row["genre_name"])

        if slug:
            features_by_anime[anime_id].add(f"genre:{slug}")

    return features_by_anime


# ============================================================
# 6. 建立 LightFM 数据集及矩阵
# ============================================================

def build_model_data(data, interaction_result):
    """
    将原始数据转换为 LightFM 的训练数据。

    返回：
        dataset
        interactions
        sample_weights
        item_features
        ID 映射
    """

    anime_df = data["anime"]
    users_df = data["users"]
    positive_df = interaction_result["positive_interactions"]

    if anime_df.empty:
        raise ValueError("anime 表没有动漫数据，无法构建物品特征。")

    if users_df.empty:
        raise ValueError("users 表没有用户数据，无法构建用户索引。")

    # 6.1 统一主键格式，并生成确定的 ID 列表。
    user_ids = sorted({
        normalize_user_id(value)
        for value in users_df["id"]
    })

    item_ids = sorted({
        str(value)
        for value in anime_df["id"]
    })

    if len(user_ids) != len(users_df):
        raise ValueError("users 表存在重复用户 ID。")

    if len(item_ids) != len(anime_df):
        raise ValueError("anime 表存在重复动漫 ID。")

    # 6.2 建立动漫的类别特征。
    features_by_anime = build_anime_feature_tokens(data)

    # 收集所有出现过的内容特征，建立统一的特征词表。
    item_feature_vocabulary = sorted({
        feature
        for features in features_by_anime.values()
        for feature in features
    })

    # 6.3 初始化 LightFM Dataset。
    #
    # identity_features=True 表示保留每个用户、动漫自己的身份特征。
    # 内容特征则让模型可以学习不同动漫之间的相似性。
    dataset = Dataset(
        user_identity_features=True,
        item_identity_features=True,
    )

    dataset.fit(
        users=user_ids,
        items=item_ids,
        item_features=item_feature_vocabulary,
    )

    # 6.4 构建正向交互。
    # 每一项是 (user_id, anime_id, confidence)。
    interaction_tuples = []

    for _, row in positive_df.iterrows():
        user_id = normalize_user_id(row["user_id"])
        anime_id = str(row["anime_id"])
        confidence = float(row["confidence"])

        if not math.isfinite(confidence) or confidence <= 0:
            raise ValueError(
                f"发现无效交互权重：{confidence}"
            )

        interaction_tuples.append(
            (user_id, anime_id, confidence)
        )

    if interaction_tuples:
        interactions, sample_weights = dataset.build_interactions(
            interaction_tuples
        )
        # 保留 COO 顺序，LightFM 要求交互与权重矩阵坐标顺序一致。

    else:
        # 即使暂时没有正向交互，也可以完成特征构建。
        # 但此时还不能进行有意义的模型训练。
        matrix_shape = (len(user_ids), len(item_ids))

        interactions = csr_matrix(
            matrix_shape,
            dtype="int32",
        )

        sample_weights = coo_matrix(
            matrix_shape,
            dtype="float32",
        )

    # 6.5 为所有动漫创建内容特征矩阵。
    item_feature_rows = [
        (
            anime_id,
            sorted(features_by_anime[anime_id]),
        )
        for anime_id in item_ids
    ]

    item_features = dataset.build_item_features(
        item_feature_rows,
        normalize=True,
    ).tocsr()

    # 6.6 保存映射，供训练及线上推荐复用。
    (
        user_id_map,
        user_feature_map,
        item_id_map,
        item_feature_map,
    ) = dataset.mapping()

    return {
        "dataset": dataset,
        "interactions": interactions,
        "sample_weights": sample_weights,
        "item_features": item_features,
        "user_ids": user_ids,
        "item_ids": item_ids,
        "user_id_map": user_id_map,
        "item_id_map": item_id_map,
        "user_feature_map": user_feature_map,
        "item_feature_map": item_feature_map,
        "item_feature_vocabulary": item_feature_vocabulary,
    }


# ============================================================
# 7. 保存模型训练数据和报告
# ============================================================

def save_model_data(model_data, interaction_result):
    """将中间产物保存到本地 artifacts 目录。"""

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # 该文件包含 Python 对象及稀疏矩阵。
    # 只加载自己生成且可信的 pickle 文件。
    with MODEL_DATA_PATH.open("wb") as file:
        pickle.dump(
            model_data,
            file,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    report = {
        "users": len(model_data["user_ids"]),
        "anime": len(model_data["item_ids"]),
        "positive_interactions": int(
            model_data["interactions"].nnz
        ),
        "suppression_records": len(
            interaction_result["suppression"]
        ),
        "seen_pairs": len(
            interaction_result["seen_pairs"]
        ),
        "content_feature_vocabulary_size": len(
            model_data["item_feature_vocabulary"]
        ),
        "user_item_matrix_shape": list(
            model_data["interactions"].shape
        ),
        "item_feature_matrix_shape": list(
            model_data["item_features"].shape
        ),
        "model_data_file": MODEL_DATA_PATH.name,
    }

    with REPORT_PATH.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            ensure_ascii=False,
            indent=2,
        )

    return report


# ============================================================
# 8. 执行入口
# ============================================================

if __name__ == "__main__":
    print("正在从 MySQL 加载数据……")

    data = load_data()

    print("正在计算用户行为权重……")

    interaction_result = build_interactions(data)

    print("正在构建动漫内容特征和 ID 映射……")

    model_data = build_model_data(
        data,
        interaction_result,
    )

    report = save_model_data(
        model_data,
        interaction_result,
    )

    print("\n特征构建完成！")
    print("=" * 45)

    for key, value in report.items():
        print(f"{key}: {value}")

    if report["positive_interactions"] == 0:
        print(
            "\n警告：当前没有正向交互。"
            "请检查用户行为数据，暂时不要训练模型。"
        )

    print(f"\n训练数据已保存到：{MODEL_DATA_PATH}")
    print(f"检查报告已保存到：{REPORT_PATH}")