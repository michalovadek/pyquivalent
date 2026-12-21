#!/usr/bin/env bash
# The Linux sandbox for `pyquivalent run --sandbox systemd`: the side users, their areas and
# the checks. The engine starts every side process as a transient systemd service of the
# side's user (pyquivalent/sandbox/__init__.py); this script prepares the machine for that.
#
#   sudo bash linux-sides.sh setup [UV]        users pyq-a and pyq-b, /srv/pyq, a copy of uv
#   sudo bash linux-sides.sh verify RUNNER_TEMP check, from inside a unit of each side, what
#                                              it must not be able to do
#   sudo bash linux-sides.sh stop              stop every unit and process of the sides
#   sudo bash linux-sides.sh teardown          undo setup
#
# Who runs what. The runner user (SUDO_USER) runs `pyquivalent run`, which needs
# passwordless sudo: it starts units with `sudo -n systemd-run`, stops them with
# `systemctl`, creates the directories a process may write (`install -d -o pyq-a`) and takes
# them back (`chown`). GitHub-hosted runners give the runner that. The side users get no
# sudo, no login shell, no admin group, no cron or at jobs and a cap on their processes.
#
# Directories. /srv/pyq belongs to the runner and the group pyq (setgid, mode 2750), so the
# sides can read it but change nothing in it:
#   tools/          the tool environment, the Pythons uv installs (tools/python) and a copy
#                   of uv (tools/bin/uv) that units can run; the runner's own copy may live
#                   in its home, which units cannot see
#   handoff/        files the runner gives a unit to read (an R install script)
#   side/<s>/       the side's own area: envs/ (its environments), uv-cache/, home/ (HOME)
#                   and numba/ (NUMBA_CACHE_DIR), owned by the side user
#   cache/, out/    the engine's cache and output, written by the runner
# A unit can write only the paths the engine names for it (ReadWritePaths): its process's
# output directory and its side's home and numba directories when it executes code, its
# side's envs, uv-cache and home when it installs. /home is an empty tmpfs inside a unit,
# so the runner's home (and RUNNER_TEMP in it) is out of sight; /tmp is the unit's own; a
# unit that executes code has no network at all (its own network namespace), so no DNS.
set -euo pipefail

SIDES=(pyq-a pyq-b)
GROUP=pyq
ROOT=/srv/pyq
TOOLS=$ROOT/tools
LIMITS=/etc/security/limits.d/pyq-sides.conf
NPROC=4096
PROBES=(https://pypi.org/simple/ https://1.1.1.1/)
PRIVILEGED_GROUPS=" root sudo admin wheel adm docker lxd libvirt kvm disk shadow systemd-journal "

die() {
  echo "linux-sides.sh: $*" >&2
  exit 1
}

need_root() {
  [ "$(id -u)" -eq 0 ] || die "run this as root (through sudo)"
}

runner_user() {
  local u="${SUDO_USER:-}"
  if [ -z "$u" ] || [ "$u" = root ]; then
    die "run this through sudo from the runner user"
  fi
  printf '%s' "$u"
}

side_of() {
  case "$1" in
    pyq-a) printf a ;;
    pyq-b) printf b ;;
    *) die "not a side user: $1" ;;
  esac
}

# Run a command in a unit of a side user, with the properties the engine gives a unit that
# executes code (no network; writes only its own home). Quiet; its exit status is the
# command's.
in_unit() {
  local user="$1" area
  shift
  area="$ROOT/side/$(side_of "$user")"
  systemd-run --quiet --wait --pipe --collect --service-type=exec \
    --uid="$user" --gid="$user" \
    -p WorkingDirectory="$area/home" -p NoNewPrivileges=yes -p ProtectSystem=strict \
    -p ProtectHome=tmpfs -p PrivateTmp=yes -p PrivateNetwork=yes \
    -p KillMode=control-group -p TasksMax=$NPROC -p ReadWritePaths="$area/home" \
    --setenv=HOME="$area/home" --setenv=PATH=/usr/local/bin:/usr/bin:/bin \
    -- "$@" </dev/null >/dev/null 2>&1
}

# The command must fail inside a unit of the side user: if it succeeds, the sandbox is broken.
must_fail() {
  local user="$1"
  shift
  if in_unit "$user" "$@"; then
    die "$user could run: $* (the sandbox does not hold)"
  fi
}

kill_sides() {
  local u i
  for u in "${SIDES[@]}"; do
    id "$u" >/dev/null 2>&1 || continue
    for i in 1 2 3 4 5 6 7 8 9 10; do
      pkill -STOP -u "$u" >/dev/null 2>&1 || true
      pkill -KILL -u "$u" >/dev/null 2>&1 || true
      pgrep -u "$u" >/dev/null 2>&1 || break
      sleep 1
    done
    if pgrep -u "$u" >/dev/null 2>&1; then
      die "processes of $u survived $i rounds of SIGKILL"
    fi
  done
}

stop_units() {
  local u
  for u in "${SIDES[@]}"; do
    systemctl kill --signal=SIGKILL --kill-whom=all "$u-*.service" >/dev/null 2>&1 || true
    systemctl stop "$u-*.service" >/dev/null 2>&1 || true
  done
}

setup() {
  need_root
  local runner u g f s d uv_bin
  runner="$(runner_user)"
  uv_bin="${1:-$(command -v uv || true)}"
  [ -n "$uv_bin" ] && [ -x "$uv_bin" ] || die "uv not found: give its path (setup /path/to/uv)"
  command -v systemd-run >/dev/null || die "systemd-run is missing: the sandbox needs systemd"
  [ "$(ps -o comm= -p 1)" = systemd ] || die "systemd is not PID 1: units cannot be started"
  getent group "$GROUP" >/dev/null || groupadd --system "$GROUP"
  for u in "${SIDES[@]}"; do
    if ! id "$u" >/dev/null 2>&1; then
      useradd --create-home --shell /usr/sbin/nologin --user-group --groups "$GROUP" "$u"
    fi
    for g in $(id -nG "$u"); do
      case "$PRIVILEGED_GROUPS" in
        *" $g "*) die "$u is in the privileged group $g" ;;
      esac
    done
    if grep -q "may run" < <(sudo -n -l -U "$u" 2>/dev/null || true); then
      die "$u may use sudo"
    fi
    chmod 0750 "$(getent passwd "$u" | cut -d: -f6)"
  done

  install -d -o "$runner" -g "$GROUP" -m 2750 "$ROOT"
  install -d -o "$runner" -g "$GROUP" -m 2755 "$TOOLS" "$TOOLS/bin" "$TOOLS/python" \
    "$ROOT/handoff"
  install -o "$runner" -g "$GROUP" -m 0755 "$uv_bin" "$TOOLS/bin/uv"
  install -d -o root -g "$GROUP" -m 0755 "$ROOT/side"
  for u in "${SIDES[@]}"; do
    s="$ROOT/side/$(side_of "$u")"
    install -d -o "$u" -g "$u" -m 0755 "$s"
    for d in envs uv-cache home numba; do
      install -d -o "$u" -g "$u" -m 0755 "$s/$d"
    done
  done
  # The runner's home holds RUNNER_TEMP (logs, the uv cache, the step files) and the
  # runner's own state: closed to the side users, who are "other" there.
  chmod o-rwx "$(getent passwd "$runner" | cut -d: -f6)"

  : >"$LIMITS"
  for u in "${SIDES[@]}"; do
    printf '%s hard nproc %s\n' "$u" "$NPROC" >>"$LIMITS"
    for f in /etc/cron.deny /etc/at.deny; do
      grep -qx "$u" "$f" 2>/dev/null || echo "$u" >>"$f"
    done
  done

  sudo -u "$runner" -- sudo -n true || die "$runner cannot use sudo without a password"
  for u in "${SIDES[@]}"; do
    in_unit "$u" true || die "a unit of $u does not start (systemd-run with PrivateNetwork)"
  done
  echo "side users: pyq-a (uid $(id -u pyq-a)), pyq-b (uid $(id -u pyq-b)); work directory $ROOT"
}

# Check, from inside a unit of each side, that the sandbox holds: no writes to the tools,
# the output, the handoff directory or the other side's area; no runner home or RUNNER_TEMP;
# no network and no name lookups. And that a side can write its own home and read the tools.
verify() {
  need_root
  local temp u other own d loose
  temp="${1:-}"
  if [ -z "$temp" ] || [ ! -d "$temp" ]; then
    die "usage: linux-sides.sh verify RUNNER_TEMP (an existing directory)"
  fi
  [ "$(sysctl -n fs.protected_hardlinks)" = 1 ] || die "fs.protected_hardlinks is not 1"
  [ "$(sysctl -n fs.protected_symlinks)" = 1 ] || die "fs.protected_symlinks is not 1"
  # Nothing under the root may be writable by group or others, or carry an ACL, except in
  # the side areas: a side owns its area and may set its own modes there, while units can
  # write only the paths the engine names (ProtectSystem=strict), so another side cannot
  # use them. Symbolic links are skipped: their own mode is always 0777 and never used. So
  # are uv's lock files, which uv makes writable by everyone on purpose: empty, never read.
  loose="$(find "$ROOT" -path "$ROOT/side" -prune -o ! -type l \
    ! \( -type f -name .lock -empty \) -perm /022 -print)"
  [ -z "$loose" ] || die "writable by group or others: ${loose//$'\n'/ }"
  if command -v getfacl >/dev/null; then
    loose="$(getfacl -R -P -s -p "$ROOT" 2>/dev/null | sed -n 's/^# file: //p' |
      grep -v -e "^$ROOT/side/" || true)"
    [ -z "$loose" ] || die "ACLs under $ROOT: ${loose//$'\n'/ }"
  fi
  command -v curl >/dev/null || die "curl is missing, so the network block cannot be checked"
  for u in "${SIDES[@]}"; do
    own="$ROOT/side/$(side_of "$u")"
    if [ "$u" = pyq-a ]; then other="$ROOT/side/b"; else other="$ROOT/side/a"; fi
    for d in "$ROOT" "$TOOLS" "$TOOLS/bin" "$ROOT/handoff" "$other/home" "$other/envs" \
      "$own/envs" "$own"; do
      must_fail "$u" touch "$d/.pyq-probe"
    done
    if [ -d "$ROOT/out" ]; then
      must_fail "$u" touch "$ROOT/out/.pyq-probe"
    fi
    must_fail "$u" ls "$temp"
    must_fail "$u" sh -c 'cat /proc/1/environ'
    for url in "${PROBES[@]}"; do
      must_fail "$u" curl --silent --max-time 5 --output /dev/null "$url"
    done
    must_fail "$u" getent hosts pypi.org
    in_unit "$u" touch "$own/home/.pyq-probe" || die "$u cannot write its own home"
    in_unit "$u" rm -f "$own/home/.pyq-probe" || die "$u cannot clean its own home"
    in_unit "$u" "$TOOLS/bin/uv" --version || die "$u cannot run the tools' uv"
    if [ -f "$TOOLS/venv/pyvenv.cfg" ]; then
      in_unit "$u" cat "$TOOLS/venv/pyvenv.cfg" || die "$u cannot read the tool environment"
    fi
  done
  echo "sandbox verified for ${SIDES[*]}"
}

stop() {
  need_root
  stop_units
  kill_sides
  echo "units and processes of ${SIDES[*]} stopped"
}

teardown() {
  need_root
  local u f
  stop_units
  kill_sides
  for u in "${SIDES[@]}"; do
    id "$u" >/dev/null 2>&1 || continue
    userdel --remove "$u" 2>/dev/null || true
    for f in /etc/cron.deny /etc/at.deny; do
      [ -f "$f" ] && sed -i "/^${u}\$/d" "$f"
    done
  done
  rm -f "$LIMITS"
  rm -rf "$ROOT"
  if getent group "$GROUP" >/dev/null; then
    groupdel "$GROUP" || true
  fi
  echo "sandbox removed"
}

case "${1:-}" in
  setup) setup "${2:-}" ;;
  verify) verify "${2:-}" ;;
  stop) stop ;;
  teardown) teardown ;;
  *) die "usage: linux-sides.sh setup [UV]|verify RUNNER_TEMP|stop|teardown" ;;
esac
