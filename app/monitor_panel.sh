#!/bin/bash
# Live 1Hz Hi3403 Silicon Telemetry Panel for 1080p Desktop Coexistence Demo
export LANG=C.UTF-8
export LC_ALL=C.UTF-8

read_cpu() {
  awk '/^cpu /{idle=$5+$6; total=0; for(i=2;i<=NF;i++) total+=$i; print total, idle}' /proc/stat
}

prev=($(read_cpu))
while true; do
  sleep 1
  cur=($(read_cpu))
  dt=$((cur[0] - prev[0]))
  di=$((cur[1] - prev[1]))
  if [ "$dt" -gt 0 ]; then
    cpu_pct=$(awk -v dt="$dt" -v di="$di" 'BEGIN{printf "%.1f", 100.0*(dt-di)/dt}')
  else
    cpu_pct="0.0"
  fi
  prev=("${cur[@]}")

  now=$(date '+%Y-%m-%d %H:%M:%S')
  loadavg=$(awk '{print $1, $2, $3}' /proc/loadavg)
  mem_line=$(free -h | awk '/^Mem:/{printf "Used %s / %s (Avail %s)", $3, $2, $7}')
  mmz_info=$(python3 -c '
import re, pathlib
t = pathlib.Path("/proc/umap/media-mem").read_text(errors="replace")
m = re.search(r"total size=(\d+)KB.*?used=(\d+)KB.*?remain=(\d+)KB.*?block_number=(\d+)", t, re.S)
if m:
    tot, used, rem, blks = map(int, m.groups())
    pct = 100.0 * used / tot
    filled = int(round(pct / 4.0))
    bar = "#" * filled + "-" * (25 - filled)
    print(f"Total : {tot/1024:.1f} MiB ({tot} KB)")
    print(f"Used  : {used/1024:.2f} MiB ({used} KB) [{pct:.1f}%]")
    print(f"Remain: {rem/1024:.2f} MiB | Blocks: {blks}")
    print(f"MMZ   : [{bar}]")
' 2>/dev/null || echo "MMZ: unavailable")
  vo_status=$(aifly-desktop-switch status 2>/dev/null | grep -E "Live VO|lightdm|NPU/MPP|GFBG0|HDMI0" || true)
  temp_c=$(awk '{printf "%.1f C", $1/1000.0}' /sys/class/thermal/thermal_zone0/temp 2>/dev/null || echo "N/A")

  printf '\033[H\033[2J'
  printf '\033[1;96m=========================================\033[0m\n'
  printf '\033[1;96m  Orange Pi Ai Fly — Live Silicon Monitor\033[0m\n'
  printf '\033[1;96m=========================================\033[0m\n'
  printf '\033[93mTime  :\033[0m %s\n' "$now"
  printf '\033[93mHost  :\033[0m %s (%s)\n' "$(hostname)" "$(uname -r)"
  printf '\033[93mSoC   :\033[0m Hi3403 / SS928V100 (Temp: %s)\n' "$temp_c"
  printf '\n\033[1;92m[4-Core Cortex-A55 CPU & Linux RAM]\033[0m\n'
  printf '  CPU Usage : \033[1;97m%s%%\033[0m  (load: %s)\n' "$cpu_pct" "$loadavg"
  printf '  RAM       : %s\n' "$mem_line"
  printf '\n\033[1;95m[Hi3403 MMZ (/proc/umap/media-mem)]\033[0m\n'
  echo "$mmz_info" | sed 's/^/  /'
  printf '\n\033[1;94m[1080p HDMI Desktop Coexistence]\033[0m\n'
  echo "$vo_status" | sed 's/^/  /'
  printf '\n\033[2mLive 1080p XFCE + SVP_NNN NPU Coexistence\033[0m\n'
done
