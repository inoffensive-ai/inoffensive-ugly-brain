#!/usr/bin/env bash
# Sanitized audit + clean-tree push script for inoffensive-ugly-brain (no PAT/local usernames stored in repo).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REMOTE_URL="${GITHUB_REMOTE_URL:-https://github.com/inoffensive-ai/inoffensive-ugly-brain.git}"
PAT_FILE="${GITHUB_PAT_FILE:-$HOME/.config/credentials/github-protonme6072.pat}"
BLOCKLIST_FILE="${AUDIT_BLOCKLIST_FILE:-$HOME/.config/credentials/audit-blocklist.regex}"
GIT_USER="${GIT_AUTHOR_NAME:-protonme6072}"
GIT_EMAIL="${GIT_AUTHOR_EMAIL:-6072@proton.me}"
COMMIT_MSG="${1:-Update inoffensive-ugly-brain}"

if [ ! -f "$PAT_FILE" ]; then
  echo "Missing PAT credential file: $PAT_FILE" >&2
  exit 1
fi

WORK_TMP="$(mktemp -d /tmp/inoffensive-ugly-brain-push.XXXXXX)"
EXPORT_TAR="$(mktemp /tmp/inoffensive-ugly-brain-export.XXXXXX.tar)"
ASKPASS_SH="$(mktemp /tmp/askpass-brain.XXXXXX.sh)"

cleanup() {
  rm -rf "$WORK_TMP" "$EXPORT_TAR" "$ASKPASS_SH"
}
trap cleanup EXIT

cd "$REPO_DIR"
AUDIT_REGEX='[g]hp_|[g]ithub_pat_|BEGIN [R]SA PRIVATE KEY|BEGIN [P]RIVATE KEY|x-oauth-[b]asic|/home/[a-zA-Z0-9._-]+'
if [ -f "$BLOCKLIST_FILE" ]; then
  EXTRA_REGEX="$(tr '\n' '|' < "$BLOCKLIST_FILE" | sed 's/|$//')"
  if [ -n "$EXTRA_REGEX" ]; then
    AUDIT_REGEX="${AUDIT_REGEX}|${EXTRA_REGEX}"
  fi
fi

if grep -rnE --exclude-dir=target --exclude-dir=.git "$AUDIT_REGEX" .; then
  echo "AUDIT_FAILED: sensitive token or local path detected." >&2
  exit 1
fi
echo "CLEAN_AUDIT"

tar --exclude='target' --exclude='.git' -cf "$EXPORT_TAR" .

cat > "$ASKPASS_SH" <<EOF
#!/bin/sh
case "\$1" in
  *Username*) printf '%s\n' "$GIT_USER" ;;
  *) cat "$PAT_FILE" ;;
esac
EOF
chmod 700 "$ASKPASS_SH"

export GIT_ASKPASS="$ASKPASS_SH"
export GIT_TERMINAL_PROMPT=0

git clone "$REMOTE_URL" "$WORK_TMP/repo"
cd "$WORK_TMP/repo"
git config user.name "$GIT_USER"
git config user.email "$GIT_EMAIL"

find . -mindepth 1 -maxdepth 1 ! -name '.git' -exec rm -rf {} +
tar -xf "$EXPORT_TAR" -C .
git add -A

if git diff --cached --quiet; then
  echo "NO_CHANGES"
else
  git commit -m "$COMMIT_MSG"
  git push origin HEAD:main
  echo "PUSH_OK"
fi

git log -1 --oneline
git ls-tree -r --name-only HEAD
