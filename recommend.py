"""
AniTrack 推荐批量写库脚本。

流程：
    读取 MySQL -> 构建交互 -> 构建特征 -> 训练 LightFM -> 逐用户 Top-N 预测
    -> 过滤(已看/抑制/成年/非授权) -> upsert 回 user_recommend_anime 表

后端无需感知 Python，只需从表 user_recommend_anime 读取即可。
"""

from collections import defaultdict

import mysql.connector
from lightfm import LightFM

from config import DB_CONFIG
from data_loader import load_data
from interaction_builder import build_interactions
from feature_builder import build_model_data, is_missing

# 每位用户持久化 50 条候补；API 按排名只返回前 10 条。
RECOMMENDATION_POOL_SIZE = 50

# 推荐脚本打主表。anime_id 列为 BINARY(16)，通过 UUID_TO_BIN 写入。
MERGE_SQL = """
INSERT INTO user_recommend_anime
    (user_id, anime_id, anime_name, recommendation_rank)
SELECT %s,
       UUID_TO_BIN(%s),
       (SELECT title FROM anime WHERE id = UUID_TO_BIN(%s)),
       %s
ON DUPLICATE KEY UPDATE
    anime_name = VALUES(anime_name),
    recommendation_rank = VALUES(recommendation_rank)
"""


def build_candidate_map(anime_df):
    """
    构建 anime_id 的原数据查询，用于过滤候选。
    返回:
        adult_map  : anime_id -> is_adult
        licensed_map: anime_id -> is_official
    """
    adult_map = {}
    licensed_map = {}

    for _, row in anime_df.iterrows():
        anime_id = str(row["id"])
        adult_map[anime_id] = bool(row.get("is_adult"))
        licensed_map[anime_id] = bool(row.get("is_official"))

    return adult_map, licensed_map


def predict_top_k_for_user(
    model,
    model_data,
    user_internal_id,
    exclude_ids,
    top_k,
):
    """
    对单个用户返回 Top-K 推荐（anime_id, score）。
    exclude_ids 为候选需要过滤掉的动漫集合。
    """
    # LightFM predict 的 item_ids 需要传入内部索引。
    # item_id_map 的反向映射 internal -> 外部 anime_id。
    item_id_map = model_data["item_id_map"]

    internal_to_external = {
        internal: external
        for external, internal in item_id_map.items()
    }

    internal_item_ids = list(internal_to_external.keys())

    scores = model.predict(
        user_ids=user_internal_id,
        item_ids=internal_item_ids,
        item_features=model_data["item_features"],
        num_threads=1,
    )

    ranked = sorted(
        zip(internal_item_ids, scores),
        key=lambda pair: pair[1],
        reverse=True,
    )

    result = []
    for internal_id, score in ranked:
        anime_id = internal_to_external[internal_id]
        if anime_id in exclude_ids:
            continue
        result.append((anime_id, float(score)))
        if len(result) >= top_k:
            break

    return result


def run():
    print("正在从 MySQL 加载数据……", flush=True)

    data = load_data()

    print("正在计算用户行为权重……", flush=True)

    interaction_result = build_interactions(data)

    print("正在构建特征与 ID 映射……", flush=True)

    model_data = build_model_data(data, interaction_result)

    positive_count = model_data["interactions"].nnz

    if positive_count == 0:
        print("警告：没有正向交互数据，跳过训练和写库。", flush=True)
        return

    print("正在训练 LightFM 模型……", flush=True)

    model = LightFM(
        loss="logistic",
        no_components=16,
        random_state=42,
    )

    model.fit(
        model_data["interactions"],
        sample_weight=model_data["sample_weights"],
        item_features=model_data["item_features"],
        epochs=15,
        num_threads=1,
        verbose=False,
    )

    print("训练完成，开始生成推荐……", flush=True)

    # 用户过滤: adult 和 exclusive-license
    users_df = data["users"]
    adult_map, licensed_map = build_candidate_map(data["anime"])

    # 每个用户的已看动漫(user_id -> set(anime_id))
    seen_by_user = defaultdict(set)
    for _, row in interaction_result["seen_pairs"].iterrows():
        seen_by_user[row["user_id"]].add(str(row["anime_id"]))

    # 每个用户的抑制动漫(弃番/低分)
    suppressed_by_user = defaultdict(set)
    for _, row in interaction_result["suppression"].iterrows():
        suppressed_by_user[row["user_id"]].add(str(row["anime_id"]))

    for _, row in data["recommendation_exclusions"].iterrows():
        suppressed_by_user[int(row["user_id"])].add(str(row["anime_id"]))

    user_id_map = model_data["user_id_map"]
    user_records = defaultdict(list)

    for _, row in users_df.iterrows():
        user_external = int(row["id"])

        if user_external not in user_id_map:
            continue

        user_internal = user_id_map[user_external]

        # 构建候选黑名单
        exclude_ids = set(seen_by_user.get(user_external, set()))
        exclude_ids |= suppressed_by_user.get(user_external, set())

        wants_adult = False
        raw_adult = row.get("adult_filter")
        if not is_missing(raw_adult):
            wants_adult = str(raw_adult).strip().upper() in {
                "INCLUDE_ADULT", "SHOW",
            }

        exclude_unlicensed = bool(row.get("exclude_unlicensed"))

        candidate_exclusions = set(exclude_ids)
        candidate_exclusions.update(
            anime_id
            for anime_id, is_adult in adult_map.items()
            if is_adult and not wants_adult
        )
        candidate_exclusions.update(
            anime_id
            for anime_id, is_official in licensed_map.items()
            if exclude_unlicensed and not is_official
        )

        recommendations = predict_top_k_for_user(
            model,
            model_data,
            user_internal,
            candidate_exclusions,
            RECOMMENDATION_POOL_SIZE,
        )

        user_records[user_external] = [
            str(anime_id)
            for anime_id, _ in recommendations
        ]

    print("正在写回 user_recommend_anime 表……", flush=True)

    save_recommendations(user_records)

    print("完成！")
    print("=" * 45)

    for user_id, anime_ids in user_records.items():
        print(f"用户 {user_id}: {len(anime_ids)} 条")

    print(f"共处理 {len(user_records)} 个用户。")


def save_recommendations(user_records):
    """先清空推荐表，再按模型排名写入各用户的候补列表。"""

    connection = mysql.connector.connect(**DB_CONFIG)
    cursor = connection.cursor()

    try:
        # 直接删除旧推荐，避免残留已失效记录。
        cursor.execute("DELETE FROM user_recommend_anime")

        for user_id, anime_ids in user_records.items():
            for rank, anime_id in enumerate(anime_ids, start=1):
                cursor.execute(
                    MERGE_SQL,
                    (user_id, anime_id, anime_id, rank),
                )

        connection.commit()

    finally:
        cursor.close()
        connection.close()


if __name__ == "__main__":
    run()