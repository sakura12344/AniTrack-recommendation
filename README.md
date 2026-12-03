# Recommendation

## Install dependencies with GCC on Windows

In an MSYS2 UCRT64 terminal, install the GCC toolchain:

```bash
pacman -S --needed mingw-w64-ucrt-x86_64-gcc
```

Make sure `C:\msys64\ucrt64\bin` is on `PATH`, then run `install_gcc.bat` from this directory.

The script creates or reuses `.venv`, installs the dependencies in `requirements.txt`, and forces LightFM 1.17 to build from source with setuptools' `mingw32` compiler. For 64-bit Python it defines `MS_WIN64`, allowing the Windows Python headers to select their 64-bit configuration when compiled with GCC. It fails with an explicit message if `gcc` or `g++` is unavailable.

## Run the recommender

Copy `.env.example` to `.env` and set the MySQL connection values there. The
workspace VS Code settings load `Recommendation/.env` for Python run commands.
Do not commit `.env`; it contains credentials.

For a PowerShell run, set the same `MYSQL_HOST`, `MYSQL_PORT`, `MYSQL_USER`,
`MYSQL_PASSWORD`, and `MYSQL_DATABASE` environment variables in that terminal,
then run:

```bat
.venv\Scripts\python.exe recommend.py
```

The script does not schedule refreshes itself; run it manually or configure an
external scheduler. Each run trains on the current database data and replaces
the contents of `user_recommend_anime` after generating recommendations.
The backend creates the `user_recommendation_exclusion` table on startup
(`spring.jpa.hibernate.ddl-auto=update`). For a manual database setup, run
`AniTrack-backend/Anitrack/src/main/resources/db/manual/create-user-recommendation-exclusion.sql`.
The backend also adds the `recommendation_rank` column to
`user_recommend_anime` on startup. For a manual database setup, run
`AniTrack-backend/Anitrack/src/main/resources/db/manual/add-recommendation-rank.sql`.
Run the recommender after applying the schema changes to generate a 50-item
ranked candidate pool per user. The API displays the first 10; dismissing one
refreshes the list and promotes the next candidate. Exclusions remain stored
separately and are filtered from every future training run.

Interaction weights use the most recent available time in this order:
`last_watched_at`, `started_at`, then `created_at`. The weight decays with a
180-day half-life, down to a minimum factor of 0.25.
