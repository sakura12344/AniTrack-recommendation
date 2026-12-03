import os

# MySQL 数据库连接配置。
# 建议通过系统环境变量配置密码，不要把真实密码提交到 Git。
DB_CONFIG = {
    "host": os.getenv("MYSQL_HOST", "127.0.0.1"),
    "port": int(os.getenv("MYSQL_PORT", "3306")),
    "user": os.getenv("MYSQL_USER", "root"),
    "password": os.getenv("MYSQL_PASSWORD", ""),
    "database": os.getenv("MYSQL_DATABASE", "anitrack"),
    "charset": "utf8mb4",
    "connection_timeout": 10,
}