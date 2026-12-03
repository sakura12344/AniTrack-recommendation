from datetime import datetime

import pandas as pd

from data_loader import load_data


# ============================================================
# 1. 定义行为权重规则
# ============================================================

STATUS_WEIGHTS = {
    "PLANNED": 0.5,
    "PAUSED": 1.0,
    "WATCHING": 2.0,
    "COMPLETED": 3.0,
}

RATING_BONUSES = {
    4: 0.0,
    5: 0.0,
    6: 0.0,
    7: 0.5,
    8: 1.5,
    9: 2.5,
    10: 3.5,
}

MIN_WEIGHT = 0.5
MAX_WEIGHT = 8.0
MAX_PROGRESS_BONUS = 1.5
FAVORITE_BONUS = 1.5

TIME_DECAY_FLOOR = 0.25
TIME_DECAY_HALF_LIFE_DAYS = 180


# ============================================================
# 2. 处理空值、数字、布尔值和时间
# ============================================================

def is_missing(value):
    """判断数据库读取出来的值是否为空。"""
    return value is None or bool(pd.isna(value))


def to_int_or_none(value):
    """将值转换为整数；空值返回 None。"""
    if is_missing(value):
        return None

    return int(value)


def to_float_or_none(value):
    """将值转换为浮点数；空值返回 None。"""
    if is_missing(value):
        return None

    return float(value)


def to_bool(value):
    """
    兼容 MySQL 返回的布尔值、数字和 BIT 二进制值。

    不能直接对字符串 '0' 使用 bool()，
    因为 bool('0') 的结果是 True。
    """
    if is_missing(value):
        return False

    if isinstance(value, (bytes, bytearray, memoryview)):
        return int.from_bytes(bytes(value), "big") != 0

    if isinstance(value, str):
        normalized = value.strip().lower()

        if normalized in {"1", "true", "yes", "y"}:
            return True

        if normalized in {"0", "false", "no", "n", ""}:
            return False

        raise ValueError(f"无法识别的布尔值：{value!r}")

    return bool(value)


def to_datetime_or_none(value):
    """把时间转换为 datetime，空值返回 None。"""
    if is_missing(value):
        return None

    timestamp = pd.to_datetime(value, errors="raise")
    result = timestamp.to_pydatetime()

    # 当前实体使用 LocalDateTime，通常不带时区。
    # 如果驱动返回带时区的时间，先移除时区信息，
    # 以便与本地的 LocalDateTime 保持一致。
    if result.tzinfo is not None:
        result = result.replace(tzinfo=None)

    return result


# ============================================================
# 3. 计算观看进度奖励
# ============================================================

def calculate_progress_bonus(current_episode, episode_count):
    """
    进度奖励最高为 1.5。

    progress = current_episode / episode_count
    progress_bonus = 1.5 * progress

    没有有效总集数时，不计算进度奖励。
    """
    current = to_float_or_none(current_episode)
    total = to_float_or_none(episode_count)

    if current is None or total is None:
        return 0.0

    if total <= 0 or current < 0:
        return 0.0

    progress = current / total
    progress = max(0.0, min(progress, 1.0))

    return MAX_PROGRESS_BONUS * progress


# ============================================================
# 4. 计算评分奖励
# ============================================================

def calculate_rating_bonus(rating):
    """
    空评分不加分。
    1-3 分由主流程识别为低分抑制，不在这里加分。
    4-10 分按照既定规则返回奖励。
    """
    if rating is None:
        return 0.0

    if rating in (1, 2, 3):
        return 0.0

    if rating not in RATING_BONUSES:
        raise ValueError(
            f"评分超出预期范围：{rating}。"
            "请检查数据库评分是否为 1-10。"
        )

    return RATING_BONUSES[rating]


# ============================================================
# 5. 计算时间衰减
# ============================================================

def get_reference_time(row):
    """
    按优先级选取时间：
    1. last_watched_at
    2. started_at
    3. created_at
    """
    for column in (
        "last_watched_at",
        "started_at",
        "created_at",
    ):
        value = to_datetime_or_none(row[column])

        if value is not None:
            return value

    raise ValueError(
        "用户动漫记录缺少 last_watched_at、"
        "started_at 和 created_at，无法计算时间衰减。"
    )


def calculate_time_decay(reference_time, current_time):
    """
    半衰期为 180 天，最低衰减系数为 0.25。

    age_days = max(0, 当前时间 - 参考时间)
    decay = max(0.25, 2 ** (-age_days / 180))
    """
    age_days = (
        current_time - reference_time
    ).total_seconds() / 86400.0

    age_days = max(0.0, age_days)

    decay = 2 ** (
        -age_days / TIME_DECAY_HALF_LIFE_DAYS
    )

    return max(TIME_DECAY_FLOOR, decay)


# ============================================================
# 6. 构建正向交互和抑制集合
# ============================================================

def build_interactions(data, current_time=None):
    """
    参数 data:
        data_loader.load_data() 返回的字典。

    返回:
        positive_interactions: 模型可使用的正向交互。
        suppression: 低分、弃番抑制记录。
        seen_pairs: 用户已经记录过的全部动漫。
    """
    anime_df = data["anime"]
    interactions_df = data["interactions"]

    if current_time is None:
        current_time = datetime.now()
    elif current_time.tzinfo is not None:
        current_time = current_time.replace(tzinfo=None)

    # 构建动漫 ID -> 总集数的映射。
    episode_count_map = (
        anime_df.set_index("id")["episode_count"].to_dict()
    )

    # 保存所有已经有记录的用户-动漫组合。
    # 普通推荐会过滤这些动漫，不只是过滤已完成的动漫。
    seen_pairs = interactions_df[
        ["user_id", "anime_id"]
    ].drop_duplicates().copy()

    positive_rows = []
    suppression_rows = []

    for _, row in interactions_df.iterrows():
        user_id = row["user_id"]
        anime_id = row["anime_id"]

        if is_missing(user_id) or is_missing(anime_id):
            raise ValueError(
                "user_anime 记录中存在空 user_id 或 anime_id。"
            )

        # 统一状态格式。
        if is_missing(row["watch_status"]):
            raise ValueError(
                f"用户 {user_id} 的动漫 {anime_id} 缺少观看状态。"
            )

        status = str(row["watch_status"]).strip().upper()

        if status not in STATUS_WEIGHTS and status != "DROPPED":
            raise ValueError(
                f"未知的观看状态：{status!r}。"
                "请检查 WatchStatus 枚举和数据库数据。"
            )

        # 检查评分。
        rating = to_int_or_none(row["rating"])

        if rating is not None and not 1 <= rating <= 10:
            raise ValueError(
                f"用户 {user_id} 对动漫 {anime_id} 的评分 "
                f"为 {rating}，不符合 1-10 分规则。"
            )

        # 低分和弃番都加入独立抑制集合。
        reasons = []

        if status == "DROPPED":
            reasons.append("DROPPED")

        if rating is not None and rating <= 3:
            reasons.append("LOW_RATING")

        # 两类抑制原因都保留。
        # 即使同时收藏、进度很高或状态为 COMPLETED，
        # 也不会生成正向交互。
        if reasons:
            suppression_rows.append({
                "user_id": user_id,
                "anime_id": anime_id,
                "suppression_reason": "|".join(reasons),
            })
            continue

        # 计算基础状态权重。
        status_weight = STATUS_WEIGHTS[status]

        # 计算观看进度奖励。
        episode_count = episode_count_map.get(anime_id)

        progress_bonus = calculate_progress_bonus(
            row["current_episode"],
            episode_count,
        )

        # 计算评分奖励。
        rating_bonus = calculate_rating_bonus(rating)

        # 计算收藏奖励。
        favorite_bonus = (
            FAVORITE_BONUS
            if to_bool(row["is_favorite"])
            else 0.0
        )

        # 合成原始权重。
        raw_weight = (
            status_weight
            + progress_bonus
            + rating_bonus
            + favorite_bonus
        )

        # 将原始权重限制在 0.5 到 8.0 之间。
        bounded_weight = max(
            MIN_WEIGHT,
            min(raw_weight, MAX_WEIGHT),
        )

        # 计算时间衰减。
        reference_time = get_reference_time(row)

        time_decay = calculate_time_decay(
            reference_time,
            current_time,
        )

        # 最终置信度作为 LightFM 的正向交互权重。
        confidence = bounded_weight * time_decay

        positive_rows.append({
            "user_id": user_id,
            "anime_id": anime_id,
            "watch_status": status,
            "rating": rating,
            "is_favorite": to_bool(row["is_favorite"]),
            "status_weight": status_weight,
            "progress_bonus": progress_bonus,
            "rating_bonus": rating_bonus,
            "favorite_bonus": favorite_bonus,
            "raw_weight": raw_weight,
            "bounded_weight": bounded_weight,
            "time_decay": time_decay,
            "reference_time": reference_time,
            "confidence": confidence,
        })

    # 指定列名，保证即使结果为空也有稳定的数据结构。
    positive_columns = [
        "user_id",
        "anime_id",
        "watch_status",
        "rating",
        "is_favorite",
        "status_weight",
        "progress_bonus",
        "rating_bonus",
        "favorite_bonus",
        "raw_weight",
        "bounded_weight",
        "time_decay",
        "reference_time",
        "confidence",
    ]

    suppression_columns = [
        "user_id",
        "anime_id",
        "suppression_reason",
    ]

    positive_interactions = pd.DataFrame(
        positive_rows,
        columns=positive_columns,
    )

    suppression = pd.DataFrame(
        suppression_rows,
        columns=suppression_columns,
    )

    return {
        "positive_interactions": positive_interactions,
        "suppression": suppression,
        "seen_pairs": seen_pairs,
    }


# ============================================================
# 7. 运行和检查结果
# ============================================================

if __name__ == "__main__":
    # 从 MySQL 读取真实数据。
    data = load_data()

    # 构建推荐系统交互数据。
    result = build_interactions(data)

    positive_df = result["positive_interactions"]
    suppression_df = result["suppression"]
    seen_df = result["seen_pairs"]

    print("=" * 55)
    print("AniTrack 用户行为权重构建完成")
    print("=" * 55)

    print(f"原始用户动漫记录：{len(data['interactions'])}")
    print(f"正向交互记录：{len(positive_df)}")
    print(f"抑制记录：{len(suppression_df)}")
    print(f"已记录的用户-动漫组合：{len(seen_df)}")

    if not suppression_df.empty:
        print("\n抑制原因统计：")
        print(
            suppression_df["suppression_reason"]
            .value_counts()
            .to_string()
        )

    if not positive_df.empty:
        print("\n正向交互权重统计：")
        print(
            positive_df["confidence"].describe().to_string()
        )

        print("\n正向交互示例：")
        print(
            positive_df[
                [
                    "user_id",
                    "anime_id",
                    "watch_status",
                    "rating",
                    "is_favorite",
                    "raw_weight",
                    "time_decay",
                    "confidence",
                ]
            ].head(10).to_string(index=False)
        )
    else:
        print(
            "\n当前没有可用于训练的正向交互。"
            "请检查用户行为数据和过滤规则。"
        )