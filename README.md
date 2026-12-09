# fufu-voice

Fufu Kindy voice lines via GitHub Actions + Fish Audio.

- Put a per-character script in `jobs/<project>.txt` and push to `main`.
- The workflow writes mp3 lines + `index.csv` to branch `audio` under `out/<project>/`.
- The Fish key lives only in the repo secret `FISH_API_KEY`. No keys in this repo.
