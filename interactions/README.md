# `interactions/` — Interlocutor-Aware Timestamped Interaction Memory

`interactions/` stores timestamped question/answer dialogue logs (`interactions.tsv`) separate from static ingested files (`sensors/inbox/`) and canonical reality (`outsideworld/`).

- **Learning from interactions:** Every question asked by an interlocutor is parsed through `adn/` + `ConceptDictionary` (attaching new concepts, links, and question focus) before searching files and prior interactions.
- **Interlocutor differentiation:** Each turn tags `--speaker <id>` (default `user`, switchable with `/speaker <id>` in interactive mode). `euglena` maintains separate per-interlocutor topic affinities and sentiment in `../innerworld/interlocutors.tsv`.
