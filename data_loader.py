
import uuid

import mysql.connector
import pandas as pd

from config import DB_CONFIG


# 1. 读取动漫信息
ANIME_SQL = """
SELECT
    id,
    title,
    original_title,
    anime_type,
    anime_status,
    season,
    release_year,
    episode_count,
    is_adult,
    is_official,
    tags,
    external_score,
    popularity,
    trending,
    favourites,
    source
FROM anime
"""


# 2. 读取用户对动漫的当前记录
# 不读取 note 和 note_images，避免将私人笔记带入推荐数据。
USER_ANIME_SQL = """
SELECT
    user_id,
    anime_id,
    watch_status,
    current_episode,
    is_favorite,
    rating,
    last_watched_at,
    started_at,
    completed_at,
    created_at,
    updated_at
FROM user_anime
"""


# 3. 读取每部动漫的类型
# Genre.java 中的 slug 可用作 LightFM 的类别特征。
GENRE_SQL = """
SELECT
    ag.anime_id,
    g.name AS genre_name,
    g.slug AS genre_slug
FROM anime_genres AS ag
JOIN genres AS g
    ON ag.genre_id = g.id
"""


# 4. 读取用户过滤设置
# adult_filter 和 exclude_unlicensed 来自现有 User 实体。
USERS_SQL = """
SELECT
    id,
    adult_filter,
    exclude_unlicensed
FROM users
"""

# 5. 用户明确屏蔽的推荐动漫
RECOMMENDATION_EXCLUSIONS_SQL = """
SELECT
    user_id,
    anime_id
FROM user_recommendation_exclusion
"""


def query_dataframe(connection, sql):
    """执行只读 SQL，并将结果转换为 DataFrame。"""

    cursor = connection.cursor(dictionary=True)

    try:
        cursor.execute(sql)

        # 即使查询结果为空，也保留列名。
        columns = [
            item[0]
            for item in cursor.description
        ]

        rows = cursor.fetchall()

        return pd.DataFrame(rows, columns=columns)

    finally:
        cursor.close()


def normalize_uuid(value):
    """
    将 MySQL BINARY(16) UUID 转换成统一的 UUID 字符串。

    user_id 不在这里转换，因为你现有的 User 实体
    使用 Long 类型的主键。
    """

    if value is None:
        return None

    if isinstance(value, uuid.UUID):
        return str(value)

    if isinstance(value, (bytes, bytearray, memoryview)):
        raw = bytes(value)

        if len(raw) == 16:
            return str(uuid.UUID(bytes=raw))

        # 兼容驱动返回 UUID 文本的情况。
        value = raw.decode("utf-8")

    try:
        return str(uuid.UUID(str(value)))
    except (ValueError, AttributeError) as exc:
        raise ValueError(
            f"无法解析 UUID：{value!r}"
        ) from exc


def normalize_ids(
    anime_df,
    interactions_df,
    genres_df,
    recommendation_exclusions_df,
):
    """
    统一动漫主键的格式。

    anime.id、user_anime.anime_id 和 anime_genres.anime_id
    必须使用同一种格式，后面才能正确建立推荐索引。
    """

    anime_df["id"] = anime_df["id"].map(normalize_uuid)

    interactions_df["anime_id"] = (
        interactions_df["anime_id"].map(normalize_uuid)
    )

    genres_df["anime_id"] = (
        genres_df["anime_id"].map(normalize_uuid)
    )

    recommendation_exclusions_df["anime_id"] = (
        recommendation_exclusions_df["anime_id"].map(normalize_uuid)
    )

    return anime_df, interactions_df, genres_df, recommendation_exclusions_df


def validate_data(anime_df, interactions_df, users_df):
    """检查关键数据，尽早发现主键和关联问题。"""

    # 动漫主键不应为空。
    if anime_df["id"].isna().any():
        raise ValueError("anime 表中存在空 id。")

    # 检查动漫 ID 是否重复。
    if anime_df["id"].duplicated().any():
        raise ValueError("anime 表中存在重复 id。")

    # 每个用户对同一部动漫只能有一条当前记录。
    # 这也与 UserAnime 中的唯一约束保持一致。
    duplicate_mask = interactions_df.duplicated(
        subset=["user_id", "anime_id"],
        keep=False,
    )

    if duplicate_mask.any():
        examples = interactions_df.loc[
            duplicate_mask,
            ["user_id", "anime_id"],
        ].head(10)

        raise ValueError(
            "user_anime 中存在重复的用户-动漫记录，"
            "请检查数据库唯一约束。示例：\n"
            + examples.to_string(index=False)
        )

    # 用户行为引用的动漫必须存在。
    known_anime_ids = set(anime_df["id"].dropna())

    referenced_anime_ids = set(
        interactions_df["anime_id"].dropna()
    )

    missing_anime_ids = referenced_anime_ids - known_anime_ids

    if missing_anime_ids:
        raise ValueError(
            "user_anime 中存在找不到对应动漫的记录，"
            f"示例 ID：{list(missing_anime_ids)[:5]}"
        )

    # 数据库用户 ID 来自 User 的 Long 主键。
    known_user_ids = set(users_df["id"].dropna())
    referenced_user_ids = set(
        interactions_df["user_id"].dropna()
    )

    missing_user_ids = referenced_user_ids - known_user_ids

    if missing_user_ids:
        raise ValueError(
            "user_anime 中存在找不到对应用户的记录，"
            f"示例 ID：{list(missing_user_ids)[:5]}"
        )


def load_data():
    """读取 AniTrack 推荐系统需要的原始数据。"""

    connection = mysql.connector.connect(**DB_CONFIG)

    try:
        anime_df = query_dataframe(
            connection,
            ANIME_SQL,
        )

        interactions_df = query_dataframe(
            connection,
            USER_ANIME_SQL,
        )

        genres_df = query_dataframe(
            connection,
            GENRE_SQL,
        )

        users_df = query_dataframe(
            connection,
            USERS_SQL,
        )

        recommendation_exclusions_df = query_dataframe(
            connection,
            RECOMMENDATION_EXCLUSIONS_SQL,
        )

    finally:
        connection.close()

    # 统一 BINARY(16) UUID 格式。
    (
        anime_df,
        interactions_df,
        genres_df,
        recommendation_exclusions_df,
    ) = normalize_ids(
        anime_df,
        interactions_df,
        genres_df,
        recommendation_exclusions_df,
    )

    # 检查读取结果之间的关联关系。
    validate_data(
        anime_df,
        interactions_df,
        users_df,
    )

    return {
        "anime": anime_df,
        "interactions": interactions_df,
        "genres": genres_df,
        "users": users_df,
        "recommendation_exclusions": recommendation_exclusions_df,
    }


if __name__ == "__main__":
    data = load_data()

    print("数据库读取成功！")
    print("-" * 40)

    for name, dataframe in data.items():
        print(f"{name}: {len(dataframe)} 条记录")

    print("-" * 40)
    print("动漫数据示例：")

    print(
        data["anime"][
            ["id", "title", "anime_type", "is_adult"]
        ].head(5).to_string(index=False)
    )

    print("\n用户行为数据示例：")

    print(
        data["interactions"][
            [
                "user_id",
                "anime_id",
                "watch_status",
                "current_episode",
                "rating",
                "is_favorite",
            ]
        ].head(5).to_string(index=False)
    )

    print("\n动漫类型关联示例：")

    print(
        data["genres"][
            ["anime_id", "genre_name", "genre_slug"]
        ].head(5).to_string(index=False)
    )
