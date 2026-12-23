<!-- LIANGSHUYUAN:BADGE:START -->
<div align="center">

[![量枢院](https://img.shields.io/static/v1?label=%E9%87%8F%E6%9E%A2%E9%99%A2&message=Quant+Pivot+Academy&color=0f172a&style=for-the-badge)](https://lsy.quant789.com/)
[![期次](https://img.shields.io/static/v1?label=%E6%9C%9F%E6%AC%A1&message=%E9%87%8F%E6%9E%A2%E9%99%A2%E4%BA%8C%E6%9C%9F&color=0e6ba8&style=for-the-badge)](https://github.com/quantskills/LiangShuYuan)
[![成员](https://img.shields.io/static/v1?label=%E9%87%8F%E6%9E%A2%E9%99%A2%E6%88%90%E5%91%98&message=%E6%9E%97%E6%9C%A8%E8%8C%82%E7%9B%9B%F0%9F%8C%B3&color=d97706&style=for-the-badge)](https://lsy.quant789.com/honors)

**🏛️ 量枢院（Quant Pivot Academy）共创成果** · **量枢院二期（2026年7月）** · 编号 `JUL-10` · 作者：**林木茂盛🌳**

量枢院是 PandaAI 生态中的 AI 量化研究共建社区 · [🏛️ 量枢院官网](https://lsy.quant789.com/) · [🏆 公开荣誉榜](https://lsy.quant789.com/honors) · [📚 全部往期成果](https://github.com/quantskills/LiangShuYuan) · [🌐 三平台策略展厅](https://quantskills.github.io/LiangShuYuan/)

</div>

---
<!-- LIANGSHUYUAN:BADGE:END -->

# skill-dl-autoencoder-anomaly

Claude Code skill for a daily post-market unsupervised anomaly detection on CSI300 constituents. A small MLP autoencoder is retrained every run on the trailing 60 trading days and scores today's 20-day windows by reconstruction error. See `SKILL.md` for full usage. Design lives in `docs/superpowers/specs/2026-07-30-dl-autoencoder-anomaly-design.md`; implementation plan in `docs/superpowers/plans/2026-07-30-dl-autoencoder-anomaly.md`.

## Runtime and dependencies

The validated runtime is CPython 3.10 in the `pandaai` environment:

| Component | Validated version |
|---|---:|
| Python | 3.10.20 |
| numpy | 1.26.4 |
| pandas | 2.3.3 |
| torch | 2.13.0 |
| panda_data | 0.0.12 |
| pytest | 9.0.2 |

`panda_data` is a private package and still requires configured credentials for live data.
The exact top-level dependencies are declared in `requirements.txt`.

## Quick start

```bash
cd /Users/since/Code/quantskills/skill-dl-autoencoder-anomaly
PYTHON_BIN=/opt/miniconda3/envs/pandaai/bin/python
$PYTHON_BIN -m pip install -r requirements.txt
$PYTHON_BIN -m scripts.check_env                         # dependency/import/device check
$PYTHON_BIN -m pytest tests/ -q                          # unit + offline end-to-end
```

The offline end-to-end test runs the actual feature pipeline, PyTorch training, scoring,
and CSV/Markdown writers with deterministic synthetic data; it needs no network or credentials.
Run it alone with:

```bash
$PYTHON_BIN -m pytest tests/test_scan_e2e.py -v
```

For a live panda_data scan, first source credentials and run the field self-check:

```bash
set -a && source ~/.zshrc >/dev/null 2>&1 && set +a
$PYTHON_BIN -m scripts.check_env
$PYTHON_BIN -m scripts.data --self-check --date 20260729
$PYTHON_BIN scripts/scan.py --date 20260729 --seed 42
test -s output/anomaly_20260729.csv
test -s output/anomaly_20260729.md
```

Outputs land in `output/anomaly_YYYYMMDD.csv` + `.md`. The complete verification runbook is
in [`docs/verification.md`](docs/verification.md).

## 发行与维护

本发行包按 [GPL-3.0-only](LICENSE) 分发。第三方依赖和数据仍受各自条款约束。QuantSkills 发布维护者为 [abgyjaguo](https://github.com/abgyjaguo)。

[English](README.en.md) · [Cursor、Claude Code、Codex、Hermes 与 OpenClaw 加载说明](agents/portable-loader.md)
