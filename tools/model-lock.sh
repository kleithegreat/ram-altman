# One local inference process across the active launchers; keep this descriptor across exec.
exec 9>"${XDG_RUNTIME_DIR:-$HOME}/.ram-altman-model.lock"
flock -n 9 || { echo "Cannot lock GPU queue; stop the other ram-altman server first" >&2; exit 1; }
