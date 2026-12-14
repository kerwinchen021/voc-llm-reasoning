#!/usr/bin/env bash
# Publish only the allowlisted project to the named personal account.
# This script runs on your computer; it does not use ChatGPT's connection.
set -euo pipefail
export GH_HOST=github.com

OWNER="kerwinchen021"
REPO="${OWNER}/voc-llm-reasoning"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK=""

fail() { printf '\nERROR: %s\n' "$*" >&2; exit 1; }
on_error() {
  local status=$?
  printf '\nPublishing did not complete (exit %s).\n' "$status" >&2
  if [[ -n "$WORK" ]]; then
    printf 'Local work is retained at: %s\n' "$WORK" >&2
    printf 'The remote may have been created before a later step failed; inspect before retrying.\n' >&2
  fi
  exit "$status"
}
trap on_error ERR

command -v git >/dev/null 2>&1 || fail "Install Git first."
command -v gh >/dev/null 2>&1 ||
  fail "Install GitHub CLI first. On a Mac with Homebrew: brew install gh"

if ! LOGIN="$(gh api --hostname github.com user --jq .login 2>/dev/null)"; then
  printf 'Browser login: choose the GitHub account %s.\n' "$OWNER"
  gh auth login --hostname github.com --git-protocol https --web
  LOGIN="$(gh api --hostname github.com user --jq .login)"
fi

if [[ "$LOGIN" != "$OWNER" ]]; then
  printf 'Active account: %s. Required: %s.\n' "$LOGIN" "$OWNER" >&2
  printf 'For an already logged-in account, run:\n' >&2
  printf '  gh auth switch --hostname github.com --user %s\n' "$OWNER" >&2
  fail "Wrong account. Nothing was uploaded. Otherwise log in using gh auth login."
fi

# Refuse existing repositories, including repositories with only a README.
if gh repo view "$REPO" --json nameWithOwner >/dev/null 2>&1; then
  fail "$REPO already exists. No files were changed; use a reviewed branch-based upload instead."
fi

USER_ID="$(gh api --hostname github.com user --jq .id)"
case "$USER_ID" in ''|*[!0-9]*) fail "Could not verify the account ID." ;; esac

# Validate every source before copying; never include credentials or extra files.
MANIFEST="$ROOT/scripts/publish-files.txt"
[[ -f "$MANIFEST" ]] || fail "Missing file allowlist."
while IFS= read -r relative || [[ -n "$relative" ]]; do
  [[ -n "$relative" ]] || continue
  case "$relative" in
    /*|*..*|.git/*|.env|.env.*) fail "Unsafe manifest path: $relative" ;;
  esac
  [[ -f "$ROOT/$relative" && ! -L "$ROOT/$relative" ]] ||
    fail "Missing or symlinked file: $relative"
done < "$MANIFEST"

WORK="$(mktemp -d "${TMPDIR:-/tmp}/voc-github-upload.XXXXXX")"
while IFS= read -r relative || [[ -n "$relative" ]]; do
  [[ -n "$relative" ]] || continue
  mkdir -p "$WORK/$(dirname "$relative")"
  cp "$ROOT/$relative" "$WORK/$relative"
done < "$MANIFEST"

git -C "$WORK" init --quiet
git -C "$WORK" symbolic-ref HEAD refs/heads/main
git -C "$WORK" config user.name "Zhuowei Chen"
git -C "$WORK" config user.email "${USER_ID}+${OWNER}@users.noreply.github.com"

# Configure authentication for this fresh repository only, not global Git settings.
git -C "$WORK" config credential.https://github.com.helper ""
git -C "$WORK" config --add credential.https://github.com.helper '!gh auth git-credential'

git -C "$WORK" add -- .
git -C "$WORK" -c commit.gpgsign=false commit --quiet \
  -m "Add proposal-aligned VoC fixed-budget baseline"

printf 'Creating private repository %s and uploading the baseline project...\n' "$REPO"
gh repo create "$REPO" --private --source "$WORK" --remote origin --push \
  --description "Value of Computation: Counterfactual Action-Value Learning for Efficient LLM Reasoning"

LOCAL_SHA="$(git -C "$WORK" rev-parse HEAD)"
REMOTE_SHA="$(git -C "$WORK" ls-remote origin refs/heads/main | awk '{print $1}')"
[[ "$LOCAL_SHA" == "$REMOTE_SHA" ]] || fail "Remote commit verification failed."
PRIVATE="$(gh api --hostname github.com "repos/$REPO" --jq .private)"
[[ "$PRIVATE" == "true" ]] || fail "Could not confirm private repository visibility."

printf '\nVerified upload: https://github.com/%s\n' "$REPO"
printf 'Branch: main\nCommit: %s\nLocal checkout: %s\n' "$LOCAL_SHA" "$WORK"
