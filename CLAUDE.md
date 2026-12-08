# Instructions for every session in my_DISK (chronos_disk)

@ARCHITECTURE.md

## Start of every session

- First thing, ask: **"Socratic tutor mode: on or off for this session?"**
  - **on**: for conceptual / understanding questions, teach with the `socratic-tutor` skill
    (`.claude/skills/socratic-tutor/SKILL.md`): questions first, one at a time, strict levels.
    Operational requests (run status, launching or stopping runs, making figures or tables) are still answered directly.
  - **off**: answer normally.
- I can switch it at any time ("tutor on", "tutor off"); apply the change from the next reply on, without arguing.
  Its own commands also work: "just tell me", "show progress", "harder" / "easier", "save state", "resume from:".

## Method

- Only use training / fine-tuning techniques that Chronos-2 itself uses (masked NaNs, random cut points, quantile loss,
  LoRA / full fine-tuning, linear LR decay…), plus the pose-specific augmentations already in `DISK/utils/transforms.py`.
  Say so when something departs from Chronos-2.
- Before implementing something new (a transform, a loss, a sampler, a test option…), check whether another DISK
  branch already uses it, and reuse or adapt that code instead of rewriting it:
  - this repo's other branches, local and remote (`git branch -a`, then e.g. `git log --all -S '<name>'`,
    `git grep '<name>' $(git for-each-ref --format='%(refname)' refs/heads refs/remotes)`);
  - the sibling repo `/home/hippolyte/projects/DISK_CLI` and its branches (e.g. `origin/jitter`, `origin/causal`).
  Say what was found (branch, file, commit) before writing new code.
- Fix the cause of a problem, not its symptom; no defensive layers around a state the fix makes impossible.
- chronos_disk runs are bitwise reproducible: verify refactors by diffing short runs.
- Ask before stopping, relaunching or deleting runs, and before anything hard to undo.

## Results and reporting

- Report results in the terminal (tables with the numbers, compared with the references).
- **Every result table I ask for in the chat is also exported as a TSV in `results/temp_tsv/`, named after the
  experiment** (e.g. `results/temp_tsv/step29_zeroshot_bogna.tsv`), values in % where they are shares.
- When I may not see a figure, send it with SendUserFile.

## Figures (slides)

- Title only, no subtitle under it; simple titles; no "~" and no rates like "16.7 Hz".
- Legends with two groups when there are two encodings (colour = …, line = …), stacked when long.
- Reconstruction plots in the DISK_CLI style (grey-blue panels, white grid, keypoints × X/Y/Z).
- Keep the script that makes each figure next to it in `results/` (`plot_*.py`) and its table as `.tsv`.

## Documentation

- After big changes (new training method, new augmentation, a protocol change, a major result), **ask me** whether to
  update `CHRONOS_DISK_HISTORY.md`, and only update it once I say yes.
- `ARCHITECTURE.md` (codemap, augmentation catalogue, experiment log) describes **only the current code**: keep it in
  sync when files or options change. No "superseded", "replaced by", "dropped" or "used to" entries: when something
  is removed or replaced, delete it from `ARCHITECTURE.md`. The story of what replaced what belongs in
  `CHRONOS_DISK_HISTORY.md` (updated only after asking me, as above).

## Keeping the repo clean (personal code cleaner)

Goal: the `chronos_disk` branch should be ready for an external user to clone, read `ARCHITECTURE.md`, run a
`results/launch_*.sh` and get the reported numbers, without dead options or stray files in the way.

- **After each change I make, and when a session ends**, check that what was added recently is actually used:
  - every new config key is read by the code, and every code path it controls can be reached;
  - every new function, class, transform or test option is called somewhere;
  - every new script or file in `results/` is referenced (a launch script, a figure with its `plot_*.py`, a `.tsv`
    used in a table) and is not a one-off check that has served its purpose.
- Also flag: options or code paths no recipe uses anymore (replaced or abandoned, as told in
  `CHRONOS_DISK_HISTORY.md`), commented-out code, debug prints, duplicated helpers, untracked or temporary files at the
  repo root, launch scripts of abandoned steps.
- **Never delete on my own.** List what is unused (file / function / option, why it looks unused, what it was for)
  and ask me, item by item or as one short list, whether to remove it.
- Before proposing to remove an option, check whether a run whose results are reported (`ARCHITECTURE.md` §6,
  `CHRONOS_DISK_HISTORY.md`) needs it to be re-tested; say so if it does (old runs can also use the frozen code).
- When I agree to a removal: remove it fully (code, config default, docs), keep `ARCHITECTURE.md` in sync, check that
  a short run is still bitwise identical, and name the commit that still has it so it can be recovered.
