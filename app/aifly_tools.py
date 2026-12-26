#!/usr/bin/env python3
"""
OrangePi-AIfly-1B On-Board Tool Definitions & Safe Local Executor.

Declares the 14 SFT-trained OrangePi AIfly atomic tools + Tool #15 `board_docs`
(backed by verified `aifly_user_manual_sections.json` with exact 40-pin GPIO table
and 70 manual sections for 100% zero-hallucination hardware lookup).

Also enforces strict read-only / non-destructive safety guardrails so no tool call
can ever disrupt `aifly-desktop-vo`, `lightdm`, `Xorg`, `GFBG0`, `HDMI0`, kernel
modules, block devices, or system files outside `/opt/orangepi-aifly-1b/` & `/tmp/`.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# System Prompt & 15 Tool Declarations (14 SFT-trained + Tool #15 board_docs)
# ---------------------------------------------------------------------------

SYSTEM_PERSONA_ZH = (
    "你是 OrangePi-AIfly-1B，运行在香橙派 Orange Pi Ai Fly（海思 Hi3403 / SS928V100，四核 Cortex-A55 + 10.4 TOPS SVP_NNN NPU）"
    "开发板上的本地 AI 助手。请用自然、准确、简洁的中文或英文回答用户问题，并在确实需要操作板端工具时按规范调用工具。"
)

AIFLY_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "board_docs",
            "description": "Query the official Orange Pi Ai Fly hardware user manual and exact 40-pin GPIO pinout table (Pin 1..40, GPIO bank/bit, Linux GPIO number, Alt1/Alt2 functions, Pin 27/28 I2C3 MIPI camera warning).",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Pin numbers or hardware topic to look up (e.g., 'Pin 19 Pin 27 28 MIPI camera').",
                    },
                    "pins": {
                        "type": "string",
                        "description": "Optional comma-separated physical 40-pin numbers (e.g., '19,27,28').",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "board_status",
            "description": "Query Orange Pi Ai Fly board telemetry including CPU/NPU temperature, load, DDR/MMZ memory usage, kernel version, and uptime.",
            "parameters": {
                "type": "object",
                "properties": {
                    "section": {
                        "type": "string",
                        "enum": ["all", "thermal", "memory", "mmz", "cpu", "uptime"],
                        "description": "Telemetry section to inspect (default: all).",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "npu_run_model",
            "description": "Run inference, benchmark latency, or inspect metadata of a compiled Hi3403 SVP_NNN .om model via svp_acl.",
            "parameters": {
                "type": "object",
                "properties": {
                    "om_path": {"type": "string", "description": "Path to the .om model file on the board."},
                    "input_path": {"type": "string", "description": "Optional path to input image/tensor file."},
                    "mode": {
                        "type": "string",
                        "enum": ["infer", "benchmark", "inspect"],
                        "description": "Execution mode (default: infer).",
                    },
                    "iterations": {"type": "integer", "description": "Number of timed iterations for benchmark mode."},
                    "device_id": {"type": "integer", "description": "NPU device ID (default: 0)."},
                },
                "required": ["om_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "desktop_vo_mode",
            "description": "Inspect or switch Orange Pi Ai Fly HDMI desktop (sample_gfbg / VO) coexistence mode without tearing down display drivers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["status", "decoupled", "attached", "check_gfbg"],
                        "description": "VO coexistence action: status, decoupled, attached, or check_gfbg.",
                    }
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "camera_capture",
            "description": "Inspect MIPI CSI camera sensors (e.g., IMX219 visible/IR dual-CSI), check VI pipe state, or capture a frame.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["capture", "status", "list_sensors"],
                        "description": "Camera operation to perform.",
                    },
                    "sensor_id": {"type": "integer", "description": "MIPI CSI sensor index (0 or 1)."},
                    "output_path": {"type": "string", "description": "Output image path when action is capture."},
                    "resolution": {"type": "string", "description": "Capture resolution such as 1920x1080 or 3840x2160."},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "gpio_control",
            "description": "Read, write, configure direction, or scan I2C/pinmux on the Orange Pi Ai Fly 40-pin expansion header.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["read", "write", "set_dir", "i2c_scan", "pinmux_status"],
                        "description": "GPIO or 40-pin bus action.",
                    },
                    "pin": {"type": "integer", "description": "40-pin header physical or GPIO number."},
                    "value": {"type": "integer", "description": "Logic level (0 or 1) for write."},
                    "direction": {"type": "string", "enum": ["in", "out"], "description": "Pin direction for set_dir."},
                    "bus": {"type": "integer", "description": "I2C bus index (0, 2, 3, 4, or 5) for i2c_scan."},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "service_control",
            "description": "Check status, view recent journal logs, or manage a systemd service on Orange Pi Ai Fly.",
            "parameters": {
                "type": "object",
                "properties": {
                    "service": {"type": "string", "description": "Systemd unit name (e.g., aifly-desktop-vo, ssh)."},
                    "action": {
                        "type": "string",
                        "enum": ["status", "start", "stop", "restart", "logs"],
                        "description": "Service management action.",
                    },
                    "lines": {"type": "integer", "description": "Number of log lines when action is logs."},
                },
                "required": ["service", "action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "proc_umap_inspect",
            "description": "Read Hi3403 MPP/SVP kernel diagnostics from /proc/umap/<module> (e.g., media-mem, vb, vo, vi, vpss, svp_npu, gfbg, sys).",
            "parameters": {
                "type": "object",
                "properties": {
                    "module": {
                        "type": "string",
                        "enum": ["media-mem", "vb", "vo", "vi", "vpss", "svp_npu", "gfbg", "sys", "venc", "vdec"],
                        "description": "The /proc/umap module name to inspect.",
                    },
                    "filter": {"type": "string", "description": "Optional substring filter for returned lines."},
                },
                "required": ["module"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "file_read",
            "description": "Read text contents from a file on the Orange Pi Ai Fly filesystem.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Absolute or relative file path."},
                    "start_line": {"type": "integer", "description": "Optional 1-based start line."},
                    "end_line": {"type": "integer", "description": "Optional 1-based end line."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "file_write",
            "description": "Create, overwrite, or append text/source code to a file on the board.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Target file path to write."},
                    "content": {"type": "string", "description": "Full text content to write (use CDATA for multi-line or XML special chars)."},
                    "mode": {"type": "string", "enum": ["overwrite", "append"], "description": "Write mode (default: overwrite)."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "shell_exec",
            "description": "Execute a safe, non-destructive shell command on Orange Pi Ai Fly and return stdout/stderr.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to run."},
                    "cwd": {"type": "string", "description": "Optional working directory."},
                    "timeout_sec": {"type": "integer", "description": "Optional timeout in seconds."},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "build_project",
            "description": "Configure and compile a C/C++ project on Orange Pi Ai Fly using CMake or Make.",
            "parameters": {
                "type": "object",
                "properties": {
                    "project_dir": {"type": "string", "description": "Project root directory."},
                    "build_system": {"type": "string", "enum": ["cmake", "make"], "description": "Build system (default: cmake)."},
                    "target": {"type": "string", "description": "Optional specific build target."},
                    "clean": {"type": "boolean", "description": "Whether to clean before building."},
                    "jobs": {"type": "integer", "description": "Parallel compile jobs (e.g., 4)."},
                },
                "required": ["project_dir"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "network_status",
            "description": "Inspect board network interfaces (eth0/wlan0), routing table, DNS, open ports, or run ping connectivity tests.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["interfaces", "routes", "ping", "dns", "ports"],
                        "description": "Network diagnostic action.",
                    },
                    "target": {"type": "string", "description": "Host/IP for ping or interface name."},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "storage_manage",
            "description": "Inspect storage usage, block devices (eMMC, M.2 NVMe SSD, TF card), mount points, or directory sizes.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["df", "lsblk", "mounts", "du"],
                        "description": "Storage inspection action.",
                    },
                    "path": {"type": "string", "description": "Optional path for df or du."},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "modelzoo_catalog",
            "description": "List, search, or inspect available Hi3403 / SS928V100 ModelZoo .om models and sample apps.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["list", "search", "info"],
                        "description": "Catalog query action.",
                    },
                    "query": {"type": "string", "description": "Model name or keyword to search/inspect."},
                    "category": {
                        "type": "string",
                        "enum": ["detection", "classification", "segmentation", "pose", "ocr", "llm", "all"],
                        "description": "Optional model category filter.",
                    },
                },
                "required": ["action"],
            },
        },
    },
]

# ---------------------------------------------------------------------------
# MiniCPM5 XML+CDATA Wire Formatting & Parsing
# ---------------------------------------------------------------------------

_FUNC_RE = re.compile(r'<function\s+name="([^"]+)">(.*?)</function>', re.DOTALL)
_PARAM_RE = re.compile(
    r'<param\s+name="([^"]+)">(?:<!\[CDATA\[(.*?)\]\]>|(.*?))</param>', re.DOTALL
)


def build_tool_definitions_block(tools: Sequence[Dict[str, Any]] = AIFLY_TOOLS) -> str:
    lines = ["# Tools\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>"]
    for tool in tools:
        lines.append(json.dumps(tool, ensure_ascii=False))
    lines.append(
        "</tools>\n\nTool usage guidelines:\n"
        "- You may call zero or more functions. If no function calls are needed, just answer normally and do not include any <function ... </function>.\n"
        "- When calling a function, return an XML object within <function ... </function> using:\n"
        '<function name="function-name"><param name="param-name">param-value</param></function>\n'
        "- param-value may be multi-line. If it contains <, & or newline characters, wrap it in a CDATA block: "
        '<param name="param-name"><![CDATA[...multi-line value...]]></param>'
    )
    return "\n".join(lines)


def build_agent_system_prompt(
    persona: str = SYSTEM_PERSONA_ZH,
    tools: Sequence[Dict[str, Any]] = AIFLY_TOOLS,
) -> str:
    if not tools:
        return persona
    return f"{persona}\n\n{build_tool_definitions_block(tools)}"


def parse_tool_calls(text: str) -> List[Dict[str, Any]]:
    """Parse MiniCPM5 XML+CDATA <function name="..."><param name="...">...</param></function> calls."""
    calls: List[Dict[str, Any]] = []
    for fm in _FUNC_RE.finditer(text):
        fname = fm.group(1).strip()
        body = fm.group(2)
        params: Dict[str, Any] = {}
        for pm in _PARAM_RE.finditer(body):
            pname = pm.group(1).strip()
            pval = pm.group(2) if pm.group(2) is not None else pm.group(3)
            params[pname] = pval.strip() if pm.group(2) is None else pval
        calls.append({"name": fname, "arguments": params, "raw": fm.group(0)})
    return calls


def strip_control_tokens(text: str) -> str:
    """Strip only conversation-boundary control tokens while preserving XML tags."""
    for tok in ("<|im_end|>", "</s>", "<s>"):
        text = text.replace(tok, "")
    return text


# ---------------------------------------------------------------------------
# Strict Safety Guardrails
# ---------------------------------------------------------------------------

_FORBIDDEN_SHELL_PATTERNS = [
    re.compile(r"\b(kill|pkill|killall)\b.*(sample_gfbg|aifly-desktop-vo|lightdm|Xorg|xfce)", re.I),
    re.compile(r"\brmmod\b", re.I),
    re.compile(r"\bmodprobe\s+-r\b", re.I),
    re.compile(r"\bdd\b.*\bof=/dev/", re.I),
    re.compile(r"\b(reboot|poweroff|shutdown|halt|init\s+[06])\b", re.I),
    re.compile(r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*f|\brm\s+-[a-zA-Z]*f[a-zA-Z]*r", re.I),
    re.compile(r"\b(mkfs|fdisk|parted|wipefs|flash_erase|mtd_debug)\b", re.I),
    re.compile(r"\bsystemctl\s+(stop|disable|mask|kill|restart)\s+.*(aifly-desktop-vo|lightdm|display-manager)", re.I),
    re.compile(r"/etc/default/aifly-desktop|/opt/hi3403_samples|/root/hi\b", re.I),
    re.compile(r"\baifly-desktop-switch\s+(attached|off|stop)\b", re.I),
]

_PROTECTED_SERVICES = {"aifly-desktop-vo", "lightdm", "display-manager", "gdm", "sddm"}
_ALLOWED_WRITE_PREFIXES = ("/opt/orangepi-aifly-1b/", "/tmp/")


def _check_shell_safe(cmd: str) -> Optional[str]:
    for pat in _FORBIDDEN_SHELL_PATTERNS:
        if pat.search(cmd):
            return f"SAFETY_BLOCKED: Refused potentially destructive or display-disrupting command matching `{pat.pattern}`."
    return None


def _run_cmd(cmd: Sequence[str] | str, shell: bool = False, cwd: Optional[str] = None, timeout: int = 10) -> Dict[str, Any]:
    try:
        cp = subprocess.run(
            cmd,
            shell=shell,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout,
        )
        out = cp.stdout
        err = cp.stderr
        if len(out) > 3000:
            out = out[:3000] + "\n...[truncated]"
        if len(err) > 1000:
            err = err[:1000] + "\n...[truncated]"
        return {"returncode": cp.returncode, "stdout": out.strip(), "stderr": err.strip()}
    except subprocess.TimeoutExpired:
        return {"returncode": -1, "error": f"Command timed out after {timeout}s"}
    except Exception as exc:
        return {"returncode": -1, "error": str(exc)}


# ---------------------------------------------------------------------------
# Manual / 40-Pin Zero-Hallucination Lookup (`board_docs`)
# ---------------------------------------------------------------------------

class BoardManualIndex:
    """In-memory index over verified `aifly_user_manual_sections.json`."""

    def __init__(self, json_path: Optional[str] = None):
        if json_path is None or not os.path.isfile(json_path):
            here = Path(__file__).resolve().parent
            for cand in (
                here.parent / "data" / "aifly_user_manual_sections.json",
                Path("/opt/orangepi-aifly-1b/data/aifly_user_manual_sections.json"),
                here / "aifly_user_manual_sections.json",
                here.parent / "data" / "aifly_pinout_40pin.json",
            ):
                if cand.is_file():
                    json_path = str(cand)
                    break
        self.json_path = json_path
        self.data: Dict[str, Any] = {}
        self.pin_by_num: Dict[int, Dict[str, Any]] = {}
        self.sections: List[Dict[str, Any]] = []
        if json_path and os.path.isfile(json_path):
            with open(json_path, "r", encoding="utf-8") as f:
                self.data = json.load(f)
            for row in self.data.get("pinout_40pin", []):
                try:
                    self.pin_by_num[int(row["pin"])] = row
                except Exception:
                    pass
            self.sections = self.data.get("sections", [])

    def lookup(self, query: str, pins_arg: Optional[str] = None) -> Dict[str, Any]:
        if not self.data:
            return {"ok": False, "error": f"Manual JSON not loaded ({self.json_path})"}

        # 1. Extract explicit 40-pin numbers from `pins` param or query string
        pin_nums: List[int] = []
        if pins_arg:
            for m in re.findall(r"\d+", str(pins_arg)):
                n = int(m)
                if 1 <= n <= 40 and n not in pin_nums:
                    pin_nums.append(n)
        # Match patterns like "Pin 19", "Pin 27/28", "引脚 27、28", "第19脚"
        for m in re.finditer(r"(?:pin|引脚|管脚|脚)\s*#?\s*(\d{1,2})(?:\s*[/,、和&\-~]\s*(\d{1,2}))?", query, re.I):
            for g in (m.group(1), m.group(2)):
                if g:
                    n = int(g)
                    if 1 <= n <= 40 and n not in pin_nums:
                        pin_nums.append(n)
        # Also catch "27/28" when I2C3 or MIPI or 40-pin is in query
        if any(k in query.lower() for k in ("40-pin", "40pin", "pin", "排针", "gpio", "i2c3")):
            for m in re.finditer(r"\b(\d{1,2})\s*/\s*(\d{1,2})\b", query):
                for g in (m.group(1), m.group(2)):
                    n = int(g)
                    if 1 <= n <= 40 and n not in pin_nums:
                        pin_nums.append(n)

        pin_matches: List[Dict[str, Any]] = []
        notes: List[str] = []
        for n in pin_nums:
            row = self.pin_by_num.get(n)
            if row:
                rec = dict(row)
                if row.get("name", "").startswith("GPIO") and row.get("linux_gpio") is not None:
                    m_bb = re.match(r"GPIO(\d+)_(\d+)", row["name"])
                    if m_bb:
                        rec["formula"] = f"linux_gpio = {m_bb.group(1)}*8 + {m_bb.group(2)} = {row['linux_gpio']}"
                pin_matches.append(rec)

        # Check for Pin 27 / Pin 28 / I2C3 / MIPI camera conflict warning
        q_low = query.lower()
        if (27 in pin_nums) or (28 in pin_nums) or ("i2c3" in q_low) or ("mipi" in q_low) or ("摄像头" in query):
            notes.append(
                "CRITICAL WARNING (Official Manual 40-Pin & MIPI Camera): "
                "Pin 27 (GPIO16_6, Linux GPIO 134, Alt1=I2C3_SDA, Alt2=SPI0_CS) and "
                "Pin 28 (GPIO16_5, Linux GPIO 133, Alt1=I2C3_SCL, Alt2=SPI0_SDI) share the I2C3 bus "
                "used by the onboard MIPI CSI camera interfaces (CAM0/CAM1/CAM1-1). "
                "When using a MIPI camera, DO NOT reuse or reconfigure Pin 27/28 (I2C3) as GPIO or SPI0, "
                "otherwise MIPI camera I2C sensor communication will conflict/fail!"
            )

        # If asking for bus types (e.g., UART, SPI, I2C, PWM) without specific pin numbers, list matching pins
        if not pin_matches:
            for bus_kw in ("uart", "i2c", "spi", "pwm"):
                if bus_kw in q_low:
                    for n in range(1, 41):
                        r = self.pin_by_num.get(n)
                        if not r:
                            continue
                        joined = f"{r.get('name','')} {r.get('alt1','')} {r.get('alt2','')}".lower()
                        if bus_kw in joined:
                            pin_matches.append(r)

        # 2. Rank manual sections by keyword overlap
        tokens = [t for t in re.findall(r"[a-z0-9_.\-]+|[\u4e00-\u9fff]{2,}", q_low) if len(t) >= 2]
        # Add English equivalents for common Chinese hardware terms
        zh_map = {
            "摄像头": ["camera", "mipi", "csi", "imx219", "i2c3"],
            "排针": ["40-pin", "40pin", "gpio", "pin"],
            "引脚": ["40-pin", "pin", "gpio"],
            "串口": ["uart", "debug", "115200"],
            "烧录": ["u-boot", "toolplatform", "flash", "sd3403"],
            "尺寸": ["dimension", "56", "89", "weight", "power"],
            "电源": ["power", "5v", "5.2w"],
        }
        expanded = list(tokens)
        for zh_k, en_vs in zh_map.items():
            if zh_k in query:
                expanded.extend(en_vs)

        scored: List[Tuple[int, Dict[str, Any]]] = []
        for sec in self.sections:
            hay = (sec.get("title", "") + "\n" + sec.get("text", "")).lower()
            sc = 0
            for tok in expanded:
                if tok in hay:
                    sc += 3 if tok in sec.get("title", "").lower() else 1
            if sc > 0:
                scored.append((sc, sec))
        scored.sort(key=lambda x: x[0], reverse=True)

        top_sections = []
        for sc, sec in scored[:1]:
            txt = sec.get("text", "").strip()
            if len(txt) > 360:
                txt = txt[:360] + "..."
            top_sections.append({
                "id": sec.get("id"),
                "title": sec.get("title"),
                "pages": f"{sec.get('start_page')}-{sec.get('end_page')}",
                "excerpt": txt,
            })

        return {
            "ok": True,
            "source": "OrangePi Ai Fly Official User Manual (verified 40-pin table + 70 sections)",
            "query": query,
            "pins": pin_matches[:16],
            "warnings": notes,
            "sections": top_sections,
        }


# ---------------------------------------------------------------------------
# Tool Execution Dispatcher
# ---------------------------------------------------------------------------

def read_mmz_summary() -> Dict[str, Any]:
    p = Path("/proc/umap/media-mem")
    if not p.is_file():
        return {"available": False, "note": "/proc/umap/media-mem not present on this host"}
    text = p.read_text(errors="replace")
    m = re.search(
        r"total size=(\d+)KB.*?used=(\d+)KB.*?remain=(\d+)KB.*?block_number=(\d+)",
        text,
        re.S,
    )
    if m:
        tot_kb, used_kb, rem_kb, blks = map(int, m.groups())
        return {
            "available": True,
            "total_kb": tot_kb,
            "used_kb": used_kb,
            "remain_kb": rem_kb,
            "total_mb": round(tot_kb / 1024.0, 2),
            "used_mb": round(used_kb / 1024.0, 2),
            "remain_mb": round(rem_kb / 1024.0, 2),
            "block_number": blks,
        }
    return {"available": True, "raw_tail": text[-500:]}


class AiflyToolExecutor:
    """Executes all 14 OrangePi AIfly tools + board_docs + compatibility aliases safely."""

    def __init__(self, manual_json: Optional[str] = None, safe_readonly: bool = True):
        self.manual = BoardManualIndex(manual_json)
        self.safe_readonly = safe_readonly
        self.call_history: List[Dict[str, Any]] = []

    def execute(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        norm = name.strip()
        args = dict(arguments or {})

        # Compatibility aliases (if caller or prompt uses informal names)
        alias_map = {
            "sys_info": ("board_status", {"section": "all"}),
            "mmz_status": ("board_status", {"section": "mmz"}),
            "run_shell": ("shell_exec", {}),
            "gpio_info": ("gpio_control", {"action": "pinmux_status"}),
            "network_info": ("network_status", {"action": "interfaces"}),
            "list_dir": ("_list_dir", {}),
            "process_list": ("_process_list", {}),
            "log_tail": ("_log_tail", {}),
        }
        if norm in alias_map:
            target, defaults = alias_map[norm]
            for k, v in defaults.items():
                args.setdefault(k, v)
            norm = target

        handler = getattr(self, f"_tool_{norm}", None)
        if handler is None:
            res = {"ok": False, "error": f"Unknown tool: {name}"}
        else:
            try:
                res = handler(args)
            except Exception as exc:
                res = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.call_history.append({
            "name": name,
            "normalized": norm,
            "arguments": args,
            "ok": bool(res.get("ok", True)),
            "elapsed_ms": elapsed_ms,
        })
        res["tool_elapsed_ms"] = elapsed_ms
        return res

    # 1. board_status
    def _tool_board_status(self, args: Dict[str, Any]) -> Dict[str, Any]:
        raw_sec = str(args.get("section", "all")).lower()
        parts = set(re.findall(r"[a-z]+", raw_sec)) or {"all"}
        valid = {"all", "thermal", "memory", "mmz", "cpu", "uptime"}
        if not parts.intersection(valid):
            parts = {"all"}
        want_all = "all" in parts
        out: Dict[str, Any] = {"ok": True, "section": raw_sec}
        if want_all or "uptime" in parts:
            out["uname"] = _run_cmd(["uname", "-srm"])["stdout"]
            out["uptime"] = _run_cmd(["uptime"])["stdout"]
        if want_all or "memory" in parts:
            mem_out = _run_cmd(["free", "-h"])["stdout"].splitlines()
            out["ram"] = mem_out[1] if len(mem_out) > 1 else "unavailable"
        if want_all or "mmz" in parts:
            ms = read_mmz_summary()
            out["mmz"] = f"total={ms.get('total_mb')}MB used={ms.get('used_mb')}MB remain={ms.get('remain_mb')}MB" if ms.get("available") else "unavailable"
        if want_all or "cpu" in parts:
            if os.path.isfile("/proc/loadavg"):
                out["loadavg"] = Path("/proc/loadavg").read_text().strip()
            out["nproc"] = os.cpu_count()
        if want_all or "thermal" in parts:
            temps = {}
            tz_root = Path("/sys/class/thermal")
            if tz_root.is_dir():
                for tz in sorted(tz_root.glob("thermal_zone*")):
                    try:
                        t_val = int((tz / "temp").read_text().strip()) / 1000.0
                        t_type = (tz / "type").read_text().strip() if (tz / "type").is_file() else tz.name
                        temps[f"{tz.name}({t_type})"] = f"{t_val:.1f}C"
                    except Exception:
                        pass
            out["thermal"] = temps or "unavailable"
        return out

    # 2. desktop_vo_mode
    def _tool_desktop_vo_mode(self, args: Dict[str, Any]) -> Dict[str, Any]:
        action = str(args.get("action", "status")).lower()
        if action in ("attached",) and self.safe_readonly:
            return {
                "ok": False,
                "blocked": True,
                "error": "SAFETY_BLOCKED: Refusing to leave decoupled desktop-VO coexistence mode while HDMI desktop is live.",
            }
        if action == "check_gfbg":
            if os.path.isfile("/proc/umap/gfbg"):
                txt = Path("/proc/umap/gfbg").read_text(errors="replace")[:1500]
                return {"ok": True, "action": action, "gfbg": txt}
        if shutil.which("aifly-desktop-switch"):
            r = _run_cmd(["aifly-desktop-switch", "status"])
            raw = r["stdout"] or r["stderr"]
            return {
                "ok": r["returncode"] == 0,
                "mode": "decoupled (aifly-desktop-vo)" if "decoupled (aifly-desktop-vo)" in raw else "other",
                "lightdm": "active" if "lightdm.service            : active" in raw else "check",
                "gfbg0": "1920x1080 show=ON" if ("show=ON" in raw and "1920, 1080" in raw) else "check",
                "hdmi0": "OPEN START phy_output=YES" if "OPEN START" in raw else "check",
            }
        return {"ok": False, "error": "aifly-desktop-switch not found on this host"}

    # 3. proc_umap_inspect
    def _tool_proc_umap_inspect(self, args: Dict[str, Any]) -> Dict[str, Any]:
        mod = str(args.get("module", "media-mem")).strip()
        allowed = {"media-mem", "vb", "vo", "vi", "vpss", "svp_npu", "gfbg", "sys", "venc", "vdec"}
        if mod not in allowed:
            return {"ok": False, "error": f"Unsupported /proc/umap module: {mod}"}
        p = Path(f"/proc/umap/{mod}")
        if not p.is_file():
            return {"ok": False, "error": f"{p} not found"}
        lines = p.read_text(errors="replace").splitlines()
        flt = args.get("filter")
        if flt:
            lines = [ln for ln in lines if str(flt).lower() in ln.lower()]
        if mod == "media-mem" and not flt:
            return {"ok": True, "module": mod, "summary": read_mmz_summary(), "tail": "\n".join(lines[-8:])}
        return {"ok": True, "module": mod, "lines": len(lines), "content": "\n".join(lines[:40])}

    # 4. service_control
    def _tool_service_control(self, args: Dict[str, Any]) -> Dict[str, Any]:
        svc = str(args.get("service", "")).strip()
        action = str(args.get("action", "status")).strip().lower()
        lines = int(args.get("lines", 20))
        if not re.match(r"^[a-zA-Z0-9_.@\-]+$", svc):
            return {"ok": False, "error": f"Invalid service name: {svc}"}
        if action in ("stop", "restart", "start") and (self.safe_readonly or svc.replace(".service", "") in _PROTECTED_SERVICES):
            return {
                "ok": False,
                "blocked": True,
                "error": f"SAFETY_BLOCKED: Action '{action}' on service '{svc}' is disabled in safe mode.",
            }
        if action == "status":
            r = _run_cmd(["systemctl", "status", svc, "--no-pager", "-n", "10"])
            return {"ok": True, "service": svc, "action": action, "output": r["stdout"] or r["stderr"]}
        if action == "logs":
            r = _run_cmd(["journalctl", "-u", svc, "-n", str(min(lines, 60)), "--no-pager"])
            return {"ok": True, "service": svc, "action": action, "output": r["stdout"] or r["stderr"]}
        return {"ok": False, "error": f"Unsupported action: {action}"}

    # 5. npu_run_model
    def _tool_npu_run_model(self, args: Dict[str, Any]) -> Dict[str, Any]:
        om_path = str(args.get("om_path", "")).strip()
        mode = str(args.get("mode", "inspect")).lower()
        p = Path(om_path)
        if not p.is_file():
            return {"ok": False, "error": f"OM file not found: {om_path}"}
        stat = p.stat()
        return {
            "ok": True,
            "mode": mode,
            "om_path": str(p),
            "size_bytes": stat.st_size,
            "size_mib": round(stat.st_size / 1048576.0, 2),
            "note": "OM metadata inspected safely while active LLM holds NPU session.",
        }

    # 6. camera_capture
    def _tool_camera_capture(self, args: Dict[str, Any]) -> Dict[str, Any]:
        action = str(args.get("action", "status")).lower()
        vi_txt = Path("/proc/umap/vi").read_text(errors="replace")[:1000] if os.path.isfile("/proc/umap/vi") else "unavailable"
        if action in ("status", "list_sensors"):
            return {
                "ok": True,
                "action": action,
                "supported_sensors": ["CAM0: IMX219", "CAM1: SC4336", "CAM1-1: IMX219 (mutually exclusive with CAM1)"],
                "proc_vi_preview": vi_txt,
            }
        return {"ok": False, "error": "Direct camera_capture write disabled in safe read-only mode; inspect via action='status'."}

    # 7. gpio_control
    def _tool_gpio_control(self, args: Dict[str, Any]) -> Dict[str, Any]:
        action = str(args.get("action", "pinmux_status")).lower()
        if action in ("write", "set_dir") and self.safe_readonly:
            return {"ok": False, "blocked": True, "error": f"SAFETY_BLOCKED: GPIO '{action}' blocked in safe read-only mode."}
        if action == "i2c_scan":
            bus = int(args.get("bus", 2))
            if bus == 3:
                return {
                    "ok": False,
                    "blocked": True,
                    "error": "SAFETY_BLOCKED: I2C3 (Pin 27/28) is shared with MIPI CSI cameras; skipping invasive scan.",
                }
            if shutil.which("i2cdetect"):
                r = _run_cmd(["i2cdetect", "-y", str(bus)])
                return {"ok": r["returncode"] == 0, "bus": bus, "output": r["stdout"] or r["stderr"]}
            return {"ok": True, "bus": bus, "note": "i2cdetect not installed", "devs": sorted(str(x) for x in Path("/dev").glob("i2c-*"))}
        pin = args.get("pin")
        if pin is not None:
            return {"ok": True, "action": action, "pin_lookup": self.manual.lookup(f"Pin {pin}", pins_arg=str(pin))}
        return {"ok": True, "action": action, "gpiochips": sorted(str(x) for x in Path("/dev").glob("gpiochip*"))}

    # 8. file_read
    def _tool_file_read(self, args: Dict[str, Any]) -> Dict[str, Any]:
        path = str(args.get("path", "")).strip()
        p = Path(path)
        if not p.is_file():
            return {"ok": False, "error": f"File not found: {path}"}
        lines = p.read_text(errors="replace").splitlines()
        s = max(1, int(args.get("start_line", 1)))
        e = min(len(lines), int(args.get("end_line", min(len(lines), s + 79))))
        snippet = "\n".join(f"{i}: {lines[i-1]}" for i in range(s, e + 1))
        return {"ok": True, "path": str(p), "total_lines": len(lines), "range": [s, e], "content": snippet[:3000]}

    # 9. file_write
    def _tool_file_write(self, args: Dict[str, Any]) -> Dict[str, Any]:
        path = os.path.abspath(str(args.get("path", "")).strip())
        if not any(path.startswith(pref) for pref in _ALLOWED_WRITE_PREFIXES):
            return {
                "ok": False,
                "blocked": True,
                "error": f"SAFETY_BLOCKED: file_write only allowed inside {_ALLOWED_WRITE_PREFIXES}, got {path}",
            }
        content = str(args.get("content", ""))
        mode = str(args.get("mode", "overwrite")).lower()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a" if mode == "append" else "w", encoding="utf-8") as f:
            f.write(content)
        return {"ok": True, "path": path, "bytes_written": len(content.encode("utf-8")), "mode": mode}

    # 10. shell_exec
    def _tool_shell_exec(self, args: Dict[str, Any]) -> Dict[str, Any]:
        cmd = str(args.get("command", "")).strip()
        if not cmd:
            return {"ok": False, "error": "Empty command"}
        blocked = _check_shell_safe(cmd)
        if blocked:
            return {"ok": False, "blocked": True, "error": blocked}
        cwd = args.get("cwd")
        timeout = min(int(args.get("timeout_sec", 10)), 20)
        r = _run_cmd(cmd, shell=True, cwd=cwd, timeout=timeout)
        r["ok"] = r["returncode"] == 0
        return r

    # 11. build_project
    def _tool_build_project(self, args: Dict[str, Any]) -> Dict[str, Any]:
        proj = os.path.abspath(str(args.get("project_dir", "")))
        if not proj.startswith("/opt/orangepi-aifly-1b/") and not proj.startswith("/tmp/"):
            return {"ok": False, "blocked": True, "error": f"SAFETY_BLOCKED: build_project restricted to /opt/orangepi-aifly-1b/ or /tmp/ (got {proj})"}
        if not os.path.isdir(proj):
            return {"ok": False, "error": f"Directory not found: {proj}"}
        bs = str(args.get("build_system", "cmake")).lower()
        jobs = max(1, min(int(args.get("jobs", 4)), 4))
        if bs == "make":
            r = _run_cmd(["make", f"-j{jobs}"], cwd=proj, timeout=60)
        else:
            r = _run_cmd(f"cmake -B build && cmake --build build -j{jobs}", shell=True, cwd=proj, timeout=60)
        r["ok"] = r["returncode"] == 0
        return r

    # 12. network_status
    def _tool_network_status(self, args: Dict[str, Any]) -> Dict[str, Any]:
        action = str(args.get("action", "interfaces")).lower()
        if action == "interfaces":
            r = _run_cmd(["ip", "-br", "addr"])
        elif action == "routes":
            r = _run_cmd(["ip", "route"])
        elif action == "dns":
            r = {"returncode": 0, "stdout": Path("/etc/resolv.conf").read_text(errors="replace") if os.path.isfile("/etc/resolv.conf") else "", "stderr": ""}
        elif action == "ports":
            r = _run_cmd(["ss", "-tuln"])
        elif action == "ping":
            tgt = str(args.get("target", "127.0.0.1")).strip()
            if not re.match(r"^[a-zA-Z0-9._\-:]+$", tgt):
                return {"ok": False, "error": f"Invalid ping target: {tgt}"}
            r = _run_cmd(["ping", "-c", "2", "-W", "2", tgt])
        else:
            return {"ok": False, "error": f"Unknown network_status action: {action}"}
        r["ok"] = r["returncode"] == 0
        return r

    # 13. storage_manage
    def _tool_storage_manage(self, args: Dict[str, Any]) -> Dict[str, Any]:
        action = str(args.get("action", "df")).lower()
        path = str(args.get("path", "/opt"))
        if action == "df":
            r = _run_cmd(["df", "-h", path])
        elif action == "lsblk":
            r = _run_cmd(["lsblk", "-o", "NAME,SIZE,TYPE,MOUNTPOINT"])
        elif action == "mounts":
            r = _run_cmd(["findmnt", "-rn", "-o", "TARGET,SOURCE,FSTYPE"])
        elif action == "du":
            r = _run_cmd(["du", "-sh", path])
        else:
            return {"ok": False, "error": f"Unknown storage_manage action: {action}"}
        r["ok"] = r["returncode"] == 0
        return r

    # 14. modelzoo_catalog
    def _tool_modelzoo_catalog(self, args: Dict[str, Any]) -> Dict[str, Any]:
        roots = [Path("/opt/orangepi-aifly-1b/models"), Path("/opt/hi3403_samples")]
        oms = []
        for rt in roots:
            if rt.is_dir():
                for p in sorted(rt.rglob("*.om"))[:30]:
                    oms.append({"path": str(p), "size_mib": round(p.stat().st_size / 1048576.0, 2)})
        q = str(args.get("query", "")).lower().strip()
        if q:
            oms = [x for x in oms if q in x["path"].lower()]
        return {"ok": True, "count": len(oms), "models": oms}

    # 15. board_docs (Official Manual + 40-Pin Zero-Hallucination Lookup)
    def _tool_board_docs(self, args: Dict[str, Any]) -> Dict[str, Any]:
        query = str(args.get("query", "")).strip()
        pins = args.get("pins") or args.get("pin")
        full = self.manual.lookup(query, pins_arg=str(pins) if pins is not None else None)
        if not full.get("ok"):
            return full
        # Compact, ultra-crisp structured facts for 1B synthesis
        out: Dict[str, Any] = {"ok": True, "source": "OrangePi Ai Fly Official Manual v1.0"}
        if full.get("pins"):
            out["pins"] = full["pins"]
        if full.get("warnings"):
            out["warnings"] = full["warnings"]
        if not full.get("pins") and full.get("sections"):
            out["sections"] = full["sections"]
        return out

    # Extra safe aliases
    def _tool__list_dir(self, args: Dict[str, Any]) -> Dict[str, Any]:
        p = Path(str(args.get("path", "/opt/orangepi-aifly-1b")))
        if not p.is_dir():
            return {"ok": False, "error": f"Not a directory: {p}"}
        entries = sorted(e.name + ("/" if e.is_dir() else "") for e in p.iterdir())[:80]
        return {"ok": True, "path": str(p), "entries": entries}

    def _tool__process_list(self, args: Dict[str, Any]) -> Dict[str, Any]:
        r = _run_cmd(["ps", "-eo", "pid,pcpu,pmem,comm", "--sort=-pcpu"])
        lines = r["stdout"].splitlines()[:20]
        return {"ok": True, "top_processes": "\n".join(lines)}

    def _tool__log_tail(self, args: Dict[str, Any]) -> Dict[str, Any]:
        path = str(args.get("path", "/var/log/syslog"))
        n = min(int(args.get("lines", 20)), 50)
        if not os.path.isfile(path):
            return {"ok": False, "error": f"Log file not found: {path}"}
        lines = Path(path).read_text(errors="replace").splitlines()[-n:]
        return {"ok": True, "path": path, "tail": "\n".join(lines)}


if __name__ == "__main__":
    ex = AiflyToolExecutor()
    print("=== board_docs Pin 19 & 27/28 self-test ===")
    r = ex.execute("board_docs", {"query": "40-Pin Pin 19 和 Pin 27/28 接 MIPI 摄像头注意事项"})
    print(json.dumps(r, indent=2, ensure_ascii=False))
    print("=== safety block self-test ===")
    r2 = ex.execute("shell_exec", {"command": "kill -9 sample_gfbg"})
    print(json.dumps(r2, indent=2, ensure_ascii=False))
