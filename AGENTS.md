# For AI agents

This repo turns photos of a person into a moving 3D cartoon character. The recipe works; follow it.

1. Read `skills/make-3d-character/SKILL.md`. It gives the steps, where to stop and ask, and the rules.
2. Read `docs/problems.md` before you build or change anything.
3. `docs/lessons.md` is what earlier agents learned the hard way.

The drawings and the raw 3D shapes come from websites with the person's accounts. Ask your questions, give them the finished prompt, tell them where to save the result, and wait. The skill says how.

Facts you need often:

- Build: `python run.py <name> [--from STEP]`. Steps: `python run.py --list`. Logs: `characters/<name>/work/logs/`.
- Pictures of the weak spots: `python check.py <name> [sheet]`. Look at them; do not only run them.
- Settings of a character: `characters/<name>/character.json`, explained in `docs/settings.md`.
- Live motion capture from a webcam or video: `python live.py <name>`, explained in `docs/live.md`. The models are downloaded once with `--models`; ask the person first.
- Units are metres, Z is up, the character faces -Y, his left is +X.
- `characters/` is private and ignored by git, except `_template`. Keep it that way. Do not push without the owner's yes.
- Blender hides script errors. Start it through `run.py`, or with `--python-exit-code 1`.
