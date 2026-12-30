# `sensors/` — Sensory Input Folder (`inbox/`)

Drop external files into **`sensors/inbox/`** for `euglena` to perceive and ingest.

- **Default watcher command:**
  ```bash
  ./euglena watch ./sensors/inbox .
  ```
- **Supported triggers:** Any new or modified non-dotfile inside `sensors/inbox/` wakes `euglena` immediately via Linux `inotify` (`IN_CLOSE_WRITE | IN_CREATE | IN_MODIFY | IN_MOVED_TO`), identifies its format (`known -> file --mime-type -> online`), updates the Vector+Graph dictionary and semantic deltas, and records hypotheses/thoughts into `../innerworld/`.
- **Clean boundary:** Keeping raw stimuli in `sensors/inbox/` prevents feedback loops against `innerworld/thoughts.tsv` and `innerworld/dictionary_state.tsv`.
