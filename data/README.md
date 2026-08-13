# Data privacy

This project uses personal Apple Health, Apple Watch, calendar, and location-based weather data.

The following directories are intentionally excluded from Git:

- `data/raw/` — Apple Health XML and calendar exports
- `data/processed/` — dated daily health and recovery tables

To reproduce the project privately, place the source exports in `data/raw/` and run the notebooks in numerical order. Do not commit those files unless they have been independently anonymized and reviewed.

Weather coordinates are also private. Set the variables listed in `.env.example` in the shell that launches Jupyter; do not place real values in the example file.
