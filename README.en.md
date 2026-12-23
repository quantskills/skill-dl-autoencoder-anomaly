# skill-dl-autoencoder-anomaly

[简体中文](README.md)

深度自编码器无监督异常检测 —— 用户问「今天哪些股票走势最异常」「沪深300 异常股」「AE 跑一下」「找不像自己往常样子的股票」类问题时触发。对沪深300成分股用最近60日窗口重训一个MLP自编码器，输出T日重建误差Top-10异常股，按「样式② 结构化播报」呈现。

## Usage

Read the [SKILL.md](SKILL.md) for the input schema, parameter choices, commands and expected outputs. Follow the examples in the [project guide](README.md) with data you are authorized to use. Verify timestamps, coverage, units and missing values before interpreting a result.

## Limitations

This community project supports research and education. Its results depend on data availability, assumptions and sample selection. Historical results cannot establish future returns. This is not investment advice.

## Distribution and maintenance

This distribution uses [GPL-3.0-only](LICENSE). Third-party data and dependencies retain their own terms. The QuantSkills release is maintained by [abgyjaguo](https://github.com/abgyjaguo).

[Runtime instructions for Cursor, Claude Code, Codex, Hermes and OpenClaw](agents/portable-loader.md)
