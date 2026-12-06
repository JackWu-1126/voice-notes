#!/usr/bin/env bash
# 專案的驗證入口。只有最後印出 PASS 才算通過。
# 平行的 worktree 會同時跑這支腳本：建置輸出請放在專案內或用 mktemp，不要用固定的共用路徑。
set -u
cd "$(dirname "$0")/.."

# check-verify.sh 的副本沒有 .venv，用主專案的環境
ROOT="${VERIFY_SOURCE_ROOT:-$(pwd)}"
PY="$ROOT/.venv/Scripts/python"
[ -x "$PY" ] || PY="$ROOT/.venv/bin/python"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1

# 私人資料一定要被 git 忽略（AC-13）
# check-verify.sh 的副本不是 git repo，所以在暫存 repo 裡用這份 .gitignore 檢查
check_ignored() {
  local repo path status=0
  repo="$(mktemp -d)" || return 1
  git -C "$repo" init -q && cp .gitignore "$repo/.gitignore" || { rm -rf "$repo"; return 1; }
  for path in inbox/x.m4a output/x/transcript.md voiceprints/x/s.json .env .venv/x; do
    if ! git -C "$repo" check-ignore -q --no-index "$path"; then
      echo "not ignored by git: $path"
      status=1
    fi
  done
  rm -rf "$repo"
  return $status
}

# 每項一行，格式：名稱|指令。例如 "unit tests|npm test"
CHECKS=(
  "private data ignored|check_ignored"
  "ruff lint|\"$PY\" -m ruff check --no-cache ."
  "ruff format|\"$PY\" -m ruff format --no-cache --check ."
  "unit tests|\"$PY\" -m pytest -q -p no:cacheprovider"
)

if [ "${#CHECKS[@]}" -eq 0 ]; then
  echo "FAIL: no checks configured, edit CHECKS in scripts/verify.sh"
  exit 1
fi

for check in "${CHECKS[@]}"; do
  name="${check%%|*}"
  command="${check#*|}"
  echo "== $name"
  if ! eval "$command"; then
    echo "FAIL: $name"
    exit 1
  fi
done

echo "PASS"
