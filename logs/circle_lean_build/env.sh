# Isolation: own toolchain folder, empty home folder, own cache folder. No personal data in any variable.
W=LEAN_BUILD_DIR
export ELAN_HOME="$W/elan_home"
export HOME="$W/fakehome"
export XDG_CACHE_HOME="$W/fakehome/.cache"
export GIT_CONFIG_NOSYSTEM=1
export GIT_TERMINAL_PROMPT=0
export PATH="/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin"
unset SSH_AUTH_SOCK GITHUB_TOKEN GH_TOKEN
